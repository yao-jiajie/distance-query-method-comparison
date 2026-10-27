#include "sampled_field.h"
#include "accelerated_query.h"
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <iostream>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <limits>
#include <numeric>
#include <map>
#include <functional>

namespace method04 {
namespace {
void write_at(int fd, const void* data, std::size_t bytes, uint64_t offset) {
  auto p=static_cast<const char*>(data);
  while(bytes) {
    const auto n=pwrite(fd,p,bytes,off_t(offset));
    if(n<0 && errno==EINTR) continue;
    if(n<=0) throw std::runtime_error("Cannot write sampled LSE grid");
    p+=n;bytes-=n;offset+=n;
  }
}
struct Grid {
  std::array<uint64_t,3> dims, tile;
  std::array<double,3> origin;
  double h;
  struct Span {uint64_t first,size;};
  struct Task {std::array<uint64_t,3> first{},size{};uint64_t parent=0,children=0;};
  std::array<std::vector<Span>,3> axes;
  std::vector<Task> jobs,parents;
  unsigned hierarchy_levels=0;
  unsigned adaptive_levels=0;
  uint64_t adaptive_min_nodes=20000,adaptive_min_points=1024,adaptive_plan_bytes=32*1024*1024;
  double adaptive_cost_ratio=.85;
  bool streaming=false;
  uint64_t chunk=65536;
  double tail_budget=0,region_extent=.05;
  uint64_t count=1, tasks=1;
  explicit Grid(const Json& q) {
    dims=q.at("sample_dims_xyz").get<decltype(dims)>();
    tile=q.at("sample_tile_xyz").get<decltype(tile)>();
    origin=q.at("sample_origin_m").get<decltype(origin)>();
    h=float(q.at("resolution_m").get<double>());
    if(!std::isfinite(h) || h<=0) throw std::runtime_error("Invalid sampling resolution");
    for(int d=0;d<3;++d) {
      origin[d]=float(origin[d]);
      if(dims[d]<2 || dims[d]>1000000 || !tile[d] || tile[d]>4096 || !std::isfinite(origin[d]))
        throw std::runtime_error("Invalid sampling grid");
      if(count>uint64_t(INT32_MAX)/dims[d]) throw std::runtime_error("Grid exceeds SHUA int32 index range");
      count*=dims[d];tasks*=(dims[d]+tile[d]-1)/tile[d];
    }
    if(tile[0]*tile[1]*tile[2]>65536) throw std::runtime_error("Sampling tile too large");
    if(count*4>q.at("sample_max_bytes").get<uint64_t>()) throw std::runtime_error("Sampled grid byte guard");
    const auto schedule=q.value("sample_scheduling",std::string{"regions"});
    if(schedule!="regions" && schedule!="tiles") throw std::runtime_error("Unknown sampling schedule");
    streaming=schedule=="regions";
    chunk=q.value("sample_chunk_points",uint64_t{65536});
    tail_budget=q.value("sample_tail_budget_m",0.);
    region_extent=q.value("sample_region_extent_m",.05);
    hierarchy_levels=q.value("sample_hierarchy_levels",0u);
    adaptive_levels=q.value("sample_adaptive_levels",0u);
    adaptive_min_nodes=q.value("sample_adaptive_min_nodes",uint64_t{20000});
    adaptive_min_points=q.value("sample_adaptive_min_points",uint64_t{1024});
    adaptive_plan_bytes=q.value("sample_adaptive_plan_bytes",uint64_t{32*1024*1024});
    adaptive_cost_ratio=q.value("sample_adaptive_cost_ratio",.85);
    if(!chunk || chunk>65536 || !std::isfinite(region_extent) || region_extent<h || region_extent>.128 ||
       !std::isfinite(tail_budget) || tail_budget<0 || tail_budget>.001 || (!streaming && tail_budget!=0) ||
       hierarchy_levels>1 || (!streaming && hierarchy_levels))
      throw std::runtime_error("Invalid region sampling configuration");
    if(adaptive_levels>2 || (!streaming && adaptive_levels) ||
       !adaptive_min_nodes || adaptive_min_nodes>8000000 ||
       !adaptive_min_points || adaptive_min_points>65536 ||
       adaptive_plan_bytes<1024 || adaptive_plan_bytes>64*1024*1024 ||
       !std::isfinite(adaptive_cost_ratio) || adaptive_cost_ratio<=0 || adaptive_cost_ratio>1)
      throw std::runtime_error("Invalid adaptive sampling configuration");
    tasks=1;
    for(int d=0;d<3;++d) {
      uint64_t first=0;
      while(first<dims[d]) {
        uint64_t end=first+1;
        if(streaming) {
          const auto key=std::floor((static_cast<long double>(origin[d])+first*h)/region_extent);
          while(end<dims[d] && std::floor((static_cast<long double>(origin[d])+end*h)/region_extent)==key) ++end;
        } else end=std::min(dims[d],first+tile[d]);
        axes[d].push_back({first,end-first});first=end;
      }
      tasks*=axes[d].size();
    }
    if(hierarchy_levels) {
      if(tasks>1000000) throw std::runtime_error("Hierarchical task metadata guard");
      std::map<std::array<int64_t,3>,uint64_t> groups;
      jobs.reserve(tasks);
      for(const auto& z:axes[2]) for(const auto& y:axes[1]) for(const auto& x:axes[0]) {
        Task task{{x.first,y.first,z.first},{x.size,y.size,z.size}};
        std::array<int64_t,3> key{};
        for(int d=0;d<3;++d) {
          const auto a=std::floor((static_cast<long double>(origin[d])+task.first[d]*h)/(4*region_extent));
          const auto b=std::floor((static_cast<long double>(origin[d])+(task.first[d]+task.size[d]-1)*h)/(4*region_extent));
          if(a!=b || a<INT64_MIN || a>=INT64_MAX) throw std::runtime_error("Invalid parent partition");
          key[d]=int64_t(a);
        }
        const auto inserted=groups.emplace(key,parents.size());
        task.parent=inserted.first->second;
        if(inserted.second) parents.push_back(task);
        auto& parent=parents[task.parent];++parent.children;
        for(int d=0;d<3;++d) {
          const auto end=std::max(parent.first[d]+parent.size[d],task.first[d]+task.size[d]);
          parent.first[d]=std::min(parent.first[d],task.first[d]);parent.size[d]=end-parent.first[d];
        }
        jobs.push_back(task);
      }
      // All children of a parent are adjacent. The parent can be released as
      // soon as its final child finishes, with no persistent/global LRU.
      std::stable_sort(jobs.begin(),jobs.end(),[](const Task& a,const Task& b){return a.parent<b.parent;});
    }
  }
};
}
int sample_lse(const Json& request) {
  const auto preflight_started=Clock::now();
  const Grid grid(request); // All size guards precede file creation and DAG loading.
  if(request.at("threads")!=8) throw std::runtime_error("Sampling requires eight workers");
  const std::filesystem::path dir=request.at("sample_directory").get<std::string>();
  if(std::filesystem::exists(dir/"field.json") || std::filesystem::exists(dir/"field.unsealed.json"))
    throw std::runtime_error("Sample destination already published");
  const auto started=Clock::now();
  Field source(std::filesystem::path(request.at("field_directory").get<std::string>())/"field.json");
  Json settings=request;
  settings["query_spatial_bounds"]=false;
  AcceleratedQuery evaluator(source,settings);
  std::filesystem::create_directories(dir);
  const auto partial=dir/"field.float32.bin.partial";
  const int fd=open(partial.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
  if(fd<0) throw std::runtime_error("Cannot create sampled LSE partial file");
  std::atomic<uint64_t> next{0}, completed{0}, points_done{0};
  std::atomic<bool> failed{false};
  std::mutex mutex;
  std::condition_variable changed;
  std::condition_variable parents_changed;
  std::exception_ptr error;
  std::array<double,8> quantization{},tail_errors{};
  std::array<uint64_t,8> regions_done{},compact_regions{},full_regions{},tail_refs{},peak_plan_bytes{};
  std::array<H::RegionPruningStatistics,8> statistics{};
  std::array<std::array<uint64_t,5>,8> arities{};
  std::array<double,8> value_seconds{},pack_seconds{},write_seconds{};
  std::array<uint64_t,8> cse_input{},cse_output{},cse_removed{},cse_plans{},cse_skips{},cse_scratch{};
  std::array<double,8> cse_seconds{};
  std::array<uint64_t,8> adaptive_trials{},adaptive_splits{},adaptive_rejections{},adaptive_memory_rejections{},
      adaptive_probe_regions{},leaf_regions{},peak_adaptive_bytes{};
  std::array<std::array<uint64_t,3>,8> leaf_depths{};
  std::vector<std::thread> workers;
  struct Parent {std::shared_ptr<AcceleratedQuery::RegionSession> session;bool building=false;uint64_t remaining=0;};
  std::vector<Parent> parents(grid.parents.size());
  for(std::size_t i=0;i<parents.size();++i) parents[i].remaining=grid.parents[i].children;
  std::size_t active_parents=0,peak_active_parents=0,parent_bytes=0,peak_parent_bytes=0;
  std::atomic<uint64_t> parents_built{0};
  std::atomic<uint64_t> full_parents{0},parent_retained_nodes{0};
  std::array<double,8> parent_wait{};
  const std::array<uint64_t,3> nt{{grid.axes[0].size(),grid.axes[1].size(),grid.axes[2].size()}};
  const auto loaded=Clock::now();
  auto progress=[&](bool done) {
    Json p={{"phase",done?"lse_sampling_complete":"lse_sampling"},{"completed_nodes",points_done.load()},
      {"total_nodes",grid.count},{"completed_tiles",completed.load()},{"total_tiles",grid.tasks},
      {"sampling_schedule",grid.streaming?"regions":"tiles"},{"tail_budget_m",grid.tail_budget},
      {"sample_hierarchy_levels",grid.hierarchy_levels},{"completed_parent_regions",parents_built.load()},
      {"sample_adaptive_levels",grid.adaptive_levels},
      {"sampling_wall_seconds_so_far",seconds(loaded,Clock::now())},{"threads",8},{"complete",done}};
    write_json(dir/"progress.json",p);std::cout<<p.dump()<<std::endl;
  };
  try {
    if(ftruncate(fd,off_t(grid.count*4))) throw std::runtime_error("Cannot size sampled LSE file");
    for(unsigned lane=0;lane<8;++lane) workers.emplace_back([&,lane] {
      try {
        auto work=evaluator.workspace();
        while(!failed) {
          const auto task=next.fetch_add(1);if(task>=grid.tasks) break;
          const std::array<uint64_t,3> indices{{task%nt[0],task/nt[0]%nt[1],task/(nt[0]*nt[1])}};
          std::array<uint64_t,3> first{},size{};
          if(grid.hierarchy_levels) {first=grid.jobs[task].first;size=grid.jobs[task].size;}
          else for(int d=0;d<3;++d) {const auto span=grid.axes[d][indices[d]];first[d]=span.first;size[d]=span.size;}
          AcceleratedQuery::RegionSession region;
          if(grid.streaming) {
            H::Vec3 lo{grid.origin[0]+first[0]*grid.h,grid.origin[1]+first[1]*grid.h,grid.origin[2]+first[2]*grid.h};
            H::Vec3 hi{lo.x+(size[0]-1)*grid.h,lo.y+(size[1]-1)*grid.h,lo.z+(size[2]-1)*grid.h};
            // Compute endpoints with exactly the same arithmetic as node points.
            hi={grid.origin[0]+(first[0]+size[0]-1)*grid.h,grid.origin[1]+(first[1]+size[1]-1)*grid.h,
                grid.origin[2]+(first[2]+size[2]-1)*grid.h};
            std::shared_ptr<AcceleratedQuery::RegionSession> parent;
            if(grid.hierarchy_levels) {
              const auto id=grid.jobs[task].parent;
              const auto waited=Clock::now();
              std::unique_lock<std::mutex> lock(mutex);
              parents_changed.wait(lock,[&]{return failed || parents[id].session ||
                  (!parents[id].building && active_parents<8);});
              parent_wait[lane]+=seconds(waited,Clock::now());
              if(failed) throw std::runtime_error("Parent construction cancelled");
              if(parents[id].session) parent=parents[id].session;
              else {
                parents[id].building=true;++active_parents;
                peak_active_parents=std::max(peak_active_parents,active_parents);
                lock.unlock();
                const auto& box=grid.parents[id];
                const H::Vec3 a{grid.origin[0]+box.first[0]*grid.h,grid.origin[1]+box.first[1]*grid.h,grid.origin[2]+box.first[2]*grid.h};
                const H::Vec3 b{grid.origin[0]+(box.first[0]+box.size[0]-1)*grid.h,
                    grid.origin[1]+(box.first[1]+box.size[1]-1)*grid.h,grid.origin[2]+(box.first[2]+box.size[2]-1)*grid.h};
                // A parent spends at most half the total tail budget. Children
                // receive only the remainder after its ACTUAL propagated bound.
                parent=std::make_shared<AcceleratedQuery::RegionSession>(
                    evaluator.prepare_region(a,b,grid.tail_budget/2,nullptr,false));
                work->totals+=parent->construction;
                full_parents+=parent->retained_nodes==source.smooth->nodeCount();
                parent_retained_nodes+=parent->retained_nodes;
                lock.lock();parents[id].session=parent;parents[id].building=false;
                parent_bytes+=parent->bytes;peak_parent_bytes=std::max(peak_parent_bytes,parent_bytes);
                ++parents_built;lock.unlock();parents_changed.notify_all();
              }
            }
            region=evaluator.prepare_region(lo,hi,grid.tail_budget,parent.get(),!grid.adaptive_levels);
            work->totals+=region.construction;++regions_done[lane];
            // Leaf counters are filled after adaptive selection, including the
            // final compiled plan rather than rejected speculative children.
          }
          uint64_t held_adaptive_bytes=0;
          std::function<void(const Grid::Task&,AcceleratedQuery::RegionSession,unsigned)> sample_box;
          sample_box=[&](const Grid::Task& box,AcceleratedQuery::RegionSession current,unsigned depth) {
            const auto first=box.first,size=box.size;
            const uint64_t total=size[0]*size[1]*size[2];
            if(failed) throw std::runtime_error("Adaptive sampling cancelled");
            if(grid.streaming && depth<grid.adaptive_levels &&
               current.retained_nodes>=grid.adaptive_min_nodes && total>=grid.adaptive_min_points &&
               (size[0]>1 || size[1]>1 || size[2]>1)) {
              ++adaptive_trials[lane];
              struct Child {Grid::Task box;AcceleratedQuery::RegionSession session;};
              std::vector<Child> children;children.reserve(8);
              uint64_t charged=0;
              struct Release {uint64_t& held;uint64_t& charged;~Release(){held-=charged;}} release{held_adaptive_bytes,charged};
              long double child_cost=0;
              bool fits=true;
              for(unsigned z=0;z<(size[2]>1?2u:1u) && fits;++z)
                for(unsigned y=0;y<(size[1]>1?2u:1u) && fits;++y)
                  for(unsigned x=0;x<(size[0]>1?2u:1u) && fits;++x) {
                    Grid::Task child;const unsigned half[3]={x,y,z};
                    for(int d=0;d<3;++d) {
                      const auto lower=size[d]>1?size[d]/2:size[d];
                      child.first[d]=first[d]+(half[d]?lower:0);
                      child.size[d]=half[d]?size[d]-lower:lower;
                    }
                    const H::Vec3 a{grid.origin[0]+child.first[0]*grid.h,grid.origin[1]+child.first[1]*grid.h,
                        grid.origin[2]+child.first[2]*grid.h};
                    const H::Vec3 b{grid.origin[0]+(child.first[0]+child.size[0]-1)*grid.h,
                        grid.origin[1]+(child.first[1]+child.size[1]-1)*grid.h,
                        grid.origin[2]+(child.first[2]+child.size[2]-1)*grid.h};
                    auto session=evaluator.prepare_region(a,b,grid.tail_budget,&current,false);
                    work->totals+=session.construction;++adaptive_probe_regions[lane];
                    if(session.bytes>grid.adaptive_plan_bytes-held_adaptive_bytes) {fits=false;break;}
                    held_adaptive_bytes+=session.bytes;charged+=session.bytes;
                    peak_adaptive_bytes[lane]=std::max(peak_adaptive_bytes[lane],held_adaptive_bytes);
                    child_cost+=static_cast<long double>(session.retained_nodes)*child.size[0]*child.size[1]*child.size[2];
                    children.push_back({child,std::move(session)});
                  }
              const long double original_cost=static_cast<long double>(current.retained_nodes)*total;
              if(fits && child_cost<=original_cost*grid.adaptive_cost_ratio) {
                ++adaptive_splits[lane];
                for(auto& child:children) sample_box(child.box,std::move(child.session),depth+1);
                return;
              }
              ++adaptive_rejections[lane];adaptive_memory_rejections[lane]+=!fits;
              // Rejected probes and their work remain in the timing/counters.
            }
            if(grid.streaming) {
              work->totals+=evaluator.compile_region(current);
              ++leaf_regions[lane];++leaf_depths[lane][depth];
              compact_regions[lane]+=current.compact;
              full_regions[lane]+=current.retained_nodes==source.smooth->nodeCount();
              peak_plan_bytes[lane]=std::max<uint64_t>(peak_plan_bytes[lane],current.bytes);
              tail_refs[lane]+=current.tail_pruned_references;
              tail_errors[lane]=std::max(tail_errors[lane],current.tail_error_bound_m);
              for(int k=0;k<5;++k) arities[lane][k]+=current.arities[k];
              cse_input[lane]+=current.cse.input_nodes;cse_output[lane]+=current.cse.output_nodes;
              cse_removed[lane]+=current.cse.removed_nodes;cse_plans[lane]+=current.cse.attempted;
              cse_skips[lane]+=current.cse.skipped;cse_seconds[lane]+=current.cse.seconds;
              cse_scratch[lane]=std::max<uint64_t>(cse_scratch[lane],current.cse.scratch_estimate_bytes);
            }
            for(uint64_t begin=0;begin<total;begin+=grid.chunk) {
            if(failed) throw std::runtime_error("Sampling cancelled");
            const uint64_t end=std::min(total,begin+grid.chunk);
            std::vector<H::Vec3> points;points.reserve(end-begin);
            for(uint64_t i=begin;i<end;++i) {
              const auto x=i%size[0],y=i/size[0]%size[1],z=i/(size[0]*size[1]);
              points.push_back({grid.origin[0]+(first[0]+x)*grid.h,grid.origin[1]+(first[1]+y)*grid.h,
                  grid.origin[2]+(first[2]+z)*grid.h});
            }
            std::vector<double> values(points.size());
            if(grid.streaming) evaluator.evaluate_region(points,values,*work,current);
            else evaluator.evaluate(points,values,*work);
            const auto packing_started=Clock::now();
            std::vector<float> packed(values.size());
            for(std::size_t i=0;i<values.size();++i) {
              packed[i]=float(values[i]);
              if(!std::isfinite(values[i]) || !std::isfinite(packed[i])) throw std::runtime_error("Nonfinite sampled LSE node");
              quantization[lane]=std::max(quantization[lane],std::abs(values[i]-double(packed[i])));
            }
            const auto writing_started=Clock::now();pack_seconds[lane]+=seconds(packing_started,writing_started);
            for(uint64_t i=begin;i<end;) {
              const auto x=i%size[0],y=i/size[0]%size[1],z=i/(size[0]*size[1]);
              const auto length=std::min(end-i,size[0]-x);
              const auto offset=((first[2]+z)*grid.dims[1]+first[1]+y)*grid.dims[0]+first[0]+x;
              write_at(fd,packed.data()+i-begin,length*4,offset*4);i+=length;
            }
            write_seconds[lane]+=seconds(writing_started,Clock::now());
            points_done+=points.size();
          }
          };
          sample_box(Grid::Task{first,size},std::move(region),0);
          ++completed;changed.notify_one();
          if(grid.hierarchy_levels) {
            std::lock_guard<std::mutex> lock(mutex);auto& parent=parents[grid.jobs[task].parent];
            if(!--parent.remaining) {
              parent_bytes-=parent.session->bytes;parent.session.reset();--active_parents;
              parents_changed.notify_all();
            }
          }
        }
        statistics[lane]=work->totals;
        value_seconds[lane]=work->value_seconds;
      } catch(...) {
        failed=true;std::lock_guard<std::mutex> lock(mutex);if(!error) error=std::current_exception();
        changed.notify_one();parents_changed.notify_all();
      }
    });
    {
      std::unique_lock<std::mutex> lock(mutex);
      auto tick=Clock::now()+std::chrono::seconds(5);
      while(!failed && completed<grid.tasks) {
        if(changed.wait_until(lock,tick)==std::cv_status::timeout) {
          lock.unlock();progress(false);lock.lock();tick=Clock::now()+std::chrono::seconds(5);
        }
      }
    }
    for(auto& worker:workers) worker.join();
    if(error) std::rethrow_exception(error);
    if(points_done!=grid.count) throw std::runtime_error("Incomplete LSE sampling");
    if(fsync(fd)) throw std::runtime_error("Cannot sync sampled grid");
    close(fd);
  } catch(...) {
    failed=true;parents_changed.notify_all();for(auto& worker:workers) if(worker.joinable()) worker.join();close(fd);
    // A failed partial file is never a loadable field; preserve it for diagnostics.
    throw;
  }
  const auto sampling_seconds=seconds(loaded,Clock::now());
  std::filesystem::rename(partial,dir/"field.float32.bin");
  const double quant=std::nextafter(*std::max_element(quantization.begin(),quantization.end()),INFINITY);
  const double interpolation=std::nextafter(source.smooth->lipschitzBound()*std::sqrt(3.)*grid.h/2,INFINITY);
  H::RegionPruningStatistics total;for(const auto& s:statistics) total+=s;
  const double tail_error=*std::max_element(tail_errors.begin(),tail_errors.end());
  auto sum=[](const auto& rows){return std::accumulate(rows.begin(),rows.end(),uint64_t{0});};
  auto sum_time=[](const auto& rows){return std::accumulate(rows.begin(),rows.end(),0.);};
  std::array<uint64_t,5> arity_totals{};
  for(const auto& row:arities)for(int k=0;k<5;++k)arity_totals[k]+=row[k];
  std::array<uint64_t,3> depth_totals{};
  for(const auto& row:leaf_depths)for(int k=0;k<3;++k)depth_totals[k]+=row[k];
  Json meta={{"complete",true},{"field_kind","sampled_lse_trilinear"},{"dtype","float32"},
    {"axis_order","z,y,x; x contiguous"},{"data_file","field.float32.bin"},{"field_bytes",grid.count*4},
    {"grid_points",grid.count},{"dims_xyz",grid.dims},{"origin_m",grid.origin},{"resolution_m",grid.h},
    {"requested_resolution_m",request.at("resolution_m")},{"source_beta_per_m",source.smooth->beta()},
    {"source_smoothing_error_bound_m",source.smooth->errorBound()},
    {"source_value_offset_m",source.value_offset_m},{"source_lipschitz_bound",source.smooth->lipschitzBound()},
    {"ideal_interpolation_error_bound_m",interpolation},{"node_storage_error_bound_m",quant},
    {"ideal_hard_minus_sampled_interval_m",{-interpolation-quant,source.smooth->errorBound()+interpolation+quant}},
    {"bound_scope","Hard proxy is 1-Lipschitz; every approximate node remains within its original one-sided smoothing budget. Exact trilinear arithmetic plus FP32 node storage rounding; floating evaluation and lookup arithmetic are not interval certified. Hard proxy is not Euclidean/FCL distance."},
    {"gradient_scope","Derivative of the same trilinear interpolant; piecewise gradient, no analytic-gradient error guarantee"},
    {"sampling_scope",request.at("sampling_scope")},{"whole_dataset_field",request.at("whole_dataset_field")},
    {"whole_scene_geometry",source.metadata.value("whole_scene_geometry",false)},
    {"source_field_metadata_sha256",request.value("source_field_metadata_sha256",std::string{})},
    {"sampling_schedule",grid.streaming?"regions":"tiles"},{"sample_region_extent_m",grid.region_extent},
    {"sample_hierarchy_levels",grid.hierarchy_levels},{"sample_parent_region_extent_m",grid.hierarchy_levels?4*grid.region_extent:0.},
    {"sample_adaptive_levels",grid.adaptive_levels},{"sample_adaptive_min_nodes",grid.adaptive_min_nodes},
    {"sample_adaptive_min_points",grid.adaptive_min_points},{"sample_adaptive_plan_bytes",grid.adaptive_plan_bytes},
    {"sample_adaptive_cost_ratio",grid.adaptive_cost_ratio},
    {"sample_chunk_points",grid.chunk},{"tail_budget_m",grid.tail_budget},{"analytic_approximation_error_bound_m",tail_error},
    {"preserves_hard_proxy_smoothing_bound",true},
    {"approximation_scope","Positive interval gap preserves every hard extremum. Original MIN arity/bias retained. Root tail error follows maximum-path nonexpansive propagation; ideal arithmetic, not floating interval certification."},
    {"ideal_original_lse_minus_sampled_interval_m",{-interpolation-tail_error-quant,interpolation+tail_error+quant}},
    {"streaming_profile",{{"regions",sum(regions_done)},{"compact_regions",sum(compact_regions)},
      {"cse_input_nodes",sum(cse_input)},{"cse_output_nodes",sum(cse_output)},
      {"cse_removed_nodes",sum(cse_removed)},{"cse_plans",sum(cse_plans)},{"cse_skipped_plans",sum(cse_skips)},
      {"cse_worker_seconds_sum",sum_time(cse_seconds)},
      {"cse_peak_scratch_estimate_bytes",*std::max_element(cse_scratch.begin(),cse_scratch.end())},
      {"sampled_leaf_regions",sum(leaf_regions)},{"adaptive_trials",sum(adaptive_trials)},
      {"adaptive_splits",sum(adaptive_splits)},{"adaptive_rejections",sum(adaptive_rejections)},
      {"adaptive_memory_rejections",sum(adaptive_memory_rejections)},
      {"adaptive_probe_regions",sum(adaptive_probe_regions)},
      {"sum_worker_peak_adaptive_held_plan_bytes",sum(peak_adaptive_bytes)},
      {"sampled_leaf_depth_counts",depth_totals},
      {"full_kernel_regions",sum(full_regions)},{"tail_pruned_references",sum(tail_refs)},
      {"parent_regions",parents_built.load()},{"peak_active_parent_regions",peak_active_parents},
      {"full_kernel_parent_regions",full_parents.load()},{"parent_retained_nodes_sum",parent_retained_nodes.load()},
      {"peak_parent_plan_bytes",peak_parent_bytes},{"resident_parent_plan_bytes_after_sampling",parent_bytes},
      {"parent_wait_worker_seconds_sum",std::accumulate(parent_wait.begin(),parent_wait.end(),0.)},
      {"retained_node_arity_counts",arity_totals},{"arity_labels",{"leaf","unary","binary","ternary","larger"}},
      {"value_evaluation_worker_seconds_sum",sum_time(value_seconds)},
      {"node_packing_worker_seconds_sum",sum_time(pack_seconds)},
      {"grid_write_worker_seconds_sum",sum_time(write_seconds)},
      {"sum_worker_peak_plan_bytes",sum(peak_plan_bytes)}}},
    {"threads",8},{"tile_xyz",grid.tile},{"source_loading_seconds",seconds(started,loaded)},
    {"sampling_grid_preflight_seconds",seconds(preflight_started,started)},
    {"lse_grid_sampling_seconds",sampling_seconds},{"mesh_to_occupancy_seconds_this_run",0},
    {"occupancy_and_analytic_field_reused",true},{"error_validation_performed",false},
    {"distance_error_acceptance_passed",nullptr},{"query_region_cache",evaluator.cache_statistics()},
    {"query_acceleration_statistics",AcceleratedQuery::statistics(total)}};
  write_json(dir/"field.unsealed.json",meta);progress(true);
  return 0;
}
int sampled_query_points(const Json& request) {
  if(request.at("threads")!=8) throw std::runtime_error("Point queries require eight workers");
  const auto start=Clock::now();
  const std::filesystem::path dir=request.at("output_directory").get<std::string>();
  method02::Field field(std::filesystem::path(request.at("sample_directory").get<std::string>())/"field.json");
  const std::filesystem::path path=request.at("query_points_binary").get<std::string>();
  const auto bytes=std::filesystem::file_size(path);
  if(!bytes || bytes%(3*sizeof(float)) || bytes/12>2000000) throw std::runtime_error("Expected FP32 xyz points");
  std::vector<std::array<float,3>> points(bytes/12);
  std::ifstream in(path,std::ios::binary);in.exceptions(std::ios::badbit|std::ios::failbit);
  in.read(reinterpret_cast<char*>(points.data()),bytes);
  std::vector<std::array<double,4>> result(points.size());
  std::atomic<std::size_t> next{0},unknown{0};std::vector<std::thread> threads;
  const auto query_start=Clock::now();
  for(int lane=0;lane<8;++lane) threads.emplace_back([&] {
    for(;;) {
      const auto i=next.fetch_add(1);if(i>=points.size()) break;
      float value=NAN;double g[3]={NAN,NAN,NAN};
      if(!field.sample(points[i].data(),0,value,g) || !std::isfinite(g[0]) ||
          !std::isfinite(g[1]) || !std::isfinite(g[2])) {
        ++unknown;value=NAN;g[0]=g[1]=g[2]=NAN;
      }
      result[i]={value,g[0],g[1],g[2]};
    }
  });
  for(auto& t:threads) t.join();
  const double query_seconds=seconds(query_start,Clock::now());
  std::ofstream output(dir/"function_values_gradients.float64.bin",std::ios::binary);
  output.exceptions(std::ios::badbit|std::ios::failbit);
  output.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(result[0]));output.close();
  write_json(dir/"point_query.json",{{"complete",true},{"points",points.size()},{"unknown",unknown.load()},
    {"threads",8},{"query_wall_seconds",query_seconds},{"input_and_field_load_seconds",seconds(start,query_start)},
    {"gradient_scope",field.metadata.at("gradient_scope")},{"analytic_dag_loaded",false}});
  return 0;
}
}
