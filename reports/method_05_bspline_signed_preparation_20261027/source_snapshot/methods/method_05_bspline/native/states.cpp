// Bounded trials and explicit full queries. SHUA follows the pinned method02
// adapter; scalar-array kinematics/self kernels use the identical source/flags.
#include "bspline.h"
#include <shua/core.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <sys/resource.h>

using Json=nlohmann::json;
using State=std::array<double,6>;
using Clock=std::chrono::steady_clock;
using namespace method05;
using namespace shua::core;
namespace {
double seconds(Clock::time_point a){return std::chrono::duration<double>(Clock::now()-a).count();}
Json read(const std::filesystem::path& p){std::ifstream f(p);Json j;if(!f || !(f>>j))throw std::runtime_error("Cannot read JSON");return j;}
void save(const std::filesystem::path& p,const Json& j){std::ofstream f(p);f.exceptions(std::ios::badbit|std::ios::failbit);f<<j.dump(2)<<'\n';}
bool save_progress(const std::filesystem::path& path,const Json& value) noexcept {
  try {auto temporary=path;temporary+=".tmp";save(temporary,value);std::filesystem::rename(temporary,path);return true;}
  catch(...){return false;}
}
Pose pose(const Json& data){Pose out{};for(int i=0;i<4;++i)for(int j=0;j<4;++j)out[4*i+j]=data.at(i).at(j);return out;}
CompiledModel compile_self(const Json& model) {
  KinematicsDescription kin;kin.dof=6;kin.base=pose(model.at("base"));
  for(const auto& row:model.at("nodes")) {
    shua_node_v1 n{};n.id=row.at("id");n.parent=row.at("parent");n.kind=row.at("kind");n.q_index=row.at("q_index");
    const auto home=pose(row.at("home"));std::copy(home.begin(),home.end(),n.home);
    for(int i=0;i<6;++i)n.twist[i]=row.at("twist").at(i);
    kin.nodes.push_back(n);
  }
  CollisionDescription col;
  for(const auto& row:model.at("bodies")) {
    shua_body_v1 b{};b.id=row.at("id");b.robot_id=0;b.link_id=b.id;b.node=row.at("node");
    const auto frame=pose(row.at("transform"));std::copy(frame.begin(),frame.end(),b.transform);col.bodies.push_back(b);
  }
  for(const auto& row:model.at("spheres")) {
    shua_sphere_v1 s{};s.id=row.at("id");s.body=row.at("body");s.radius=row.at("radius_m").get<float>();
    for(int i=0;i<3;++i)s.center[i]=row.at("center_m").at(i);
    col.spheres.push_back(s);
  }
  for(const auto& row:model.at("pairs"))if(row.at("kind")==0) {
    shua_pair_v1 p{};p.id=row.at("id");p.map_id=row.at("map_id");p.body_a=row.at("body_a");p.body_b=row.at("body_b");p.kind=row.at("kind");p.category=row.at("category");col.pairs.push_back(p);
  }
  if(col.spheres.size()!=1064 || col.pairs.size()!=17)throw std::invalid_argument("Require original 1064 spheres and 17 self pairs");
  return CompileModel(kin,col);
}
struct Row {
  double proxy=NAN,raw=NAN,radius=NAN,self=NAN;Point center{},gradient{};
  std::int64_t sphere=-1,self_a=-1,self_b=-1;bool unknown=false,valid=false,cap=false,self_valid=false,safe=false;
  unsigned status=0;std::uint64_t self_checks=0;double fk_seconds=0,environment_seconds=0,self_seconds=0;
};
enum class CoarseMode { Reference, Scalar, Simd };
class Worker {
 public:
  Worker(const CompiledModel& model,const Json& data,const Field& field,bool pruned=false,CoarseMode coarse=CoarseMode::Simd,
      bool compact_selection=true)
      :field_(field),pruned_(pruned),coarse_(coarse),compact_selection_(compact_selection),xyz_(3192) {
    Check(shua_v1_context_create(model.NativeHandle(),nullptr,0,1,&self_));
    try {Check(shua_v1_context_set_nearest_filter(self_,0));}catch(...){shua_v1_context_destroy(self_);throw;}
    cfg_.abi_version=1;cfg_.struct_size=sizeof(cfg_);cfg_.calculate_collision=1;cfg_.calculate_self_collision=1;cfg_.calculate_distance=1;
    cfg_.distance_threshold=.012;cfg_.self_distance_threshold=.001;cfg_.compute_distance_early_exit=0;
    for(std::size_t i=0;i<data.at("spheres").size();++i) {
      const auto& s=data.at("spheres")[i];ids_all_.push_back(s.at("id"));radii_all_.push_back(s.at("radius_m").get<float>());
      indices_[s.at("id").get<std::int64_t>()]=i;
      if(s.at("body")!=0){eligible_.push_back(i);ids_.push_back(ids_all_.back());radii_.push_back(radii_all_.back());}
    }
    if(eligible_.size()!=1037)throw std::invalid_argument("Wrong base-sphere exclusion");
    points_.resize(eligible_.size());
    if(pruned_ && coarse_!=CoarseMode::Reference)field_.prepare_sphere_cache(radii_,pruned_cache_);
  }
  ~Worker(){if(self_)shua_v1_context_destroy(self_);}
  void centers(const State& q){Check(shua_v1_sphere_centers(self_,q.data(),6,xyz_.data(),1064));}
  void reset_cache(){
    cache_=QueryCache{};
    const auto prepared=pruned_cache_.statistics.offset_preparations;
    const auto preparation_seconds=pruned_cache_.statistics.offset_preparation_seconds;
    pruned_cache_.statistics=QueryStats{};
    pruned_cache_.statistics.offset_preparations=prepared;
    pruned_cache_.statistics.offset_preparation_seconds=preparation_seconds;
  }
  void warmup(const State& q){centers(q);const auto i=eligible_.front();field_.sample({xyz_[3*i],xyz_[3*i+1],xyz_[3*i+2]});
    shua_result_v1 hit{};Check(shua_v1_query_centers(self_,xyz_.data(),1064,&cfg_,&hit,nullptr,0));reset_cache();}
  Row run(const State& q) {
    Row out;auto t=Clock::now();centers(q);out.fk_seconds=seconds(t);t=Clock::now();
    for(std::size_t i=0;i<eligible_.size();++i){const auto s=eligible_[i];points_[i]={xyz_[3*s],xyz_[3*s+1],xyz_[3*s+2]};}
    try {
      const auto m=!pruned_?minimum(field_,points_,radii_,ids_,cache_,true):coarse_==CoarseMode::Reference?
          minimum_pruned(field_,points_,radii_,ids_,pruned_cache_,true):
          minimum_pruned_fast(field_,points_,radii_,ids_,pruned_cache_,coarse_==CoarseMode::Simd,true,compact_selection_);
      out.proxy=m.clearance;out.raw=m.field_value;out.sphere=m.sphere_id;out.radius=radii_[m.index];out.center=points_[m.index];out.gradient=m.gradient;
      out.valid=std::isfinite(out.proxy) && std::all_of(out.gradient.begin(),out.gradient.end(),[](double x){return std::isfinite(x);});
      out.cap=m.active_support_all_cap;out.unknown=!out.valid || out.cap;out.status=out.cap?2:!out.valid?4:0;
    }catch(const std::out_of_range&){out.unknown=true;out.status=1;}
    out.environment_seconds=seconds(t);t=Clock::now();
    shua_result_v1 hit{};Check(shua_v1_query_centers(self_,xyz_.data(),1064,&cfg_,&hit,nullptr,0));
    out.self=hit.minimum_distance;out.self_a=hit.distance_witness.sphere_a;out.self_b=hit.distance_witness.sphere_b;out.self_checks=hit.checks;
    out.self_valid=hit.status!=2 && hit.distance_complete && std::isfinite(out.self) && indices_.count(out.self_a) && indices_.count(out.self_b);
    if(out.self_valid) {
      const auto a=indices_.at(out.self_a),b=indices_.at(out.self_b);double norm=0;
      for(int d=0;d<3;++d){const auto delta=double(xyz_[3*a+d])-xyz_[3*b+d];norm+=delta*delta;}
      out.self_valid=std::isfinite(norm) && norm>0;
    }
    if(!out.self_valid){out.unknown=true;out.status|=8;}
    out.self_seconds=seconds(t);out.safe=!out.unknown && out.proxy>=.012 && out.self>=.001;return out;
  }
  const std::vector<float>& xyz()const{return xyz_;}
  const std::vector<float>& radii_all()const{return radii_all_;}
  const std::vector<Point>& points()const{return points_;}
  const std::vector<double>& radii()const{return radii_;}
  const std::vector<std::int64_t>& ids()const{return ids_;}
  QueryStats statistics()const{return pruned_?pruned_cache_.statistics:cache_.statistics;}
 private:
  const Field& field_;bool pruned_;CoarseMode coarse_;bool compact_selection_;void* self_=nullptr;shua_config_v1 cfg_{};std::vector<float> xyz_,radii_all_;
  std::vector<std::size_t> eligible_;std::vector<Point> points_;std::vector<double> radii_;std::vector<std::int64_t> ids_,ids_all_;
  std::unordered_map<std::int64_t,std::size_t> indices_;QueryCache cache_;PrunedCache pruned_cache_;
};
Json adapter_checks(const Json& model,const Json& baseline,const CompiledModel& compiled,const Field& field,const std::vector<State>& states,bool pruned,CoarseMode coarse,bool compact_selection) {
  auto t=Clock::now();Worker worker(compiled,model,field,pruned,coarse,compact_selection);double center_max=0,scalar_max=0,gradient_max=0,self_max=0;
  std::unordered_map<std::string,std::size_t> sources;
  for(std::size_t i=0;i<model.at("spheres").size();++i)sources[model.at("spheres")[i].at("source_id")]=i;
  for(const auto& reference:baseline.at("sphere_reference_cases")) {
    worker.centers(reference.at("q_internal_rad").get<State>());
    for(const auto& s:reference.at("spheres")){const auto i=sources.at(s.at("id"));for(int a=0;a<3;++a)
      center_max=std::max(center_max,std::abs(double(worker.xyz()[3*i+a])-s.at("center_world_m")[a].get<double>()));}
  }
  for(std::size_t j=0;j<8;++j) {
    const auto actual=worker.run(states[j*(states.size()-1)/7]);if(actual.unknown)throw std::runtime_error("Adapter-check state is Unknown");
    double best=INFINITY;std::int64_t winner=-1;
    for(std::size_t i=0;i<worker.points().size();++i){const auto v=field.value(worker.points()[i])-worker.radii()[i];
      if(v<best || (v==best && worker.ids()[i]<winner)){best=v;winner=worker.ids()[i];}}
    scalar_max=std::max(scalar_max,std::abs(best-actual.proxy));if(winner!=actual.sphere)throw std::runtime_error("State minimum sphere differs from scalar enumeration");
    for(int a=0;a<3;++a){auto lo=actual.center,hi=actual.center;lo[a]-=1e-7;hi[a]+=1e-7;
      gradient_max=std::max(gradient_max,std::abs((field.value(hi)-field.value(lo))/2e-7-actual.gradient[a]));}
    double direct=INFINITY;
    for(const auto& pair:model.at("pairs"))if(pair.at("kind")==0) {
      for(std::size_t a=0;a<1064;++a)if(model.at("spheres")[a].at("body")==pair.at("body_a"))
        for(std::size_t b=0;b<1064;++b)if(model.at("spheres")[b].at("body")==pair.at("body_b")) {
          double squared=0;for(int d=0;d<3;++d){const auto delta=double(worker.xyz()[3*a+d])-worker.xyz()[3*b+d];squared+=delta*delta;}
          direct=std::min(direct,std::sqrt(squared)-worker.radii_all()[a]-worker.radii_all()[b]);
        }
    }
    self_max=std::max(self_max,std::abs(direct-actual.self));
  }
  if(center_max>2e-6 || scalar_max!=0 || gradient_max>2e-6 || self_max>5e-6)throw std::runtime_error("Real-state adapter check exceeded numeric tolerance");
  return {{"passed",true},{"reference_center_max_error_m",center_max},{"scalar_minimum_max_error_m",scalar_max},
    {"spatial_gradient_finite_difference_max_error",gradient_max},{"self_exhaustive_max_error_m",self_max},
    {"states_checked",8},{"wall_seconds",seconds(t)},{"scope","Shared calibrated sphere centers, scalar enumeration, gradient finite differences and analytic self pairs; no mesh/FCL distance acceptance"}};
}
}

int main(int argc,char** argv) {
 try {
  if(argc!=2)throw std::invalid_argument("Usage: bspline_states request.json");
  const auto request=read(argv[1]);const std::filesystem::path out=request.at("output_directory").get<std::string>();
  const auto count=request.at("state_count").get<std::size_t>();
  const bool whole=request.value("whole_dataset_evaluation",false);
  const auto batch=request.value("batch_size",std::size_t(64));
  if((whole?count!=963979:count<8 || count>8192) || request.at("threads")!=8 || request.at("repeats")!=1 ||
      batch!=(whole?4096U:64U) || request.at("environment_margin_m")!=.012 || request.at("self_margin_m")!=.001)
    throw std::invalid_argument("State policy:8..8192 trial or explicit 963979 full,8workers,1round,batch64/4096,12/1mm");
  const auto ids=request.at("baseline_state_indices").get<std::vector<std::size_t>>();
  if(whole?!ids.empty():ids.size()!=count)throw std::invalid_argument("Wrong baseline index mapping");
  const auto source=request.at("states_binary").get<std::string>();
  if(std::filesystem::file_size(source)!=count*sizeof(State))throw std::invalid_argument("Wrong state byte count");
  if(whole) {
    const auto baseline=read(request.at("baseline_request").get<std::string>());
    if(baseline.at("state_count")!=count || !std::filesystem::equivalent(source,baseline.at("states_binary").get<std::string>()))
      throw std::invalid_argument("Full query must use the original saved state file");
  }
  std::size_t progress_errors=0;
  auto progress=[&](const char* phase,std::size_t completed,double query_seconds=0,bool query_complete=false) noexcept {
    try {if(!save_progress(out/"progress.json",{{"complete",false},{"phase",phase},{"completed",completed},{"total",count},
        {"whole_dataset_evaluation",whole},{"query_complete",query_complete},{"query_wall_seconds",query_seconds}}))++progress_errors;}
    catch(...){++progress_errors;}
  };
  progress("initializing",0);
  auto t=Clock::now();std::vector<State> states(count);std::ifstream input(source,std::ios::binary);
  if(!input.read(reinterpret_cast<char*>(states.data()),count*sizeof(State)))throw std::runtime_error("Cannot read states");
  for(const auto& q:states)for(auto x:q)if(!std::isfinite(x))throw std::invalid_argument("Nonfinite state");
  const auto load_seconds=seconds(t);t=Clock::now();
  const std::filesystem::path field_path=request.at("field_metadata").get<std::string>();const auto meta=read(field_path);
  const bool signed_samples=meta.at("field_kind")=="static_signed_distance_bspline";
  if(!meta.at("complete").get<bool>() || !meta.at("whole_dataset_field").get<bool>() ||
      (!signed_samples && meta.at("field_kind")!="static_distance_bspline_lower_bound"))throw std::invalid_argument("Need complete-domain B-spline field");
  if(signed_samples && (meta.at("cover_radius_m")!=0 || meta.at("interpolation_correction_m")!=0 || meta.at("negative_distance_truncated")!=false))
    throw std::invalid_argument("Signed distance samples must have zero occupancy corrections and untruncated negative distances");
  Policy policy(meta.at("resolution_m"),meta.at("cap_m"),signed_samples);Box bounds{meta.at("control_lower").get<Key>(),meta.at("control_upper_exclusive").get<Key>()};
  Field field(policy,bounds,field_path.parent_path()/meta.at("data_file").get<std::string>());
  const bool pruned=request.value("query_acceleration",true);
  const auto coarse_name=request.value("coarse_mode",std::string("simd"));
  if(coarse_name!="reference" && coarse_name!="scalar" && coarse_name!="simd")throw std::invalid_argument("Invalid coarse query mode");
  const auto coarse=coarse_name=="reference"?CoarseMode::Reference:coarse_name=="scalar"?CoarseMode::Scalar:CoarseMode::Simd;
  const auto selection_name=request.value("selection_mode",std::string("compact"));
  if(selection_name!="reference" && selection_name!="compact")throw std::invalid_argument("Invalid candidate selection mode");
  const bool compact_selection=selection_name=="compact";
  Json certificate=nullptr;
  bool bounds_cache_reused=false;double bounds_restore_seconds=0,bounds_prefault_seconds=0,original_scan_seconds=0;
  std::string bounds_cache_status=request.value("bounds_cache_status",std::string("absent"));
  if(pruned) {
    if(request.contains("verified_bounds_certificate") && !request.at("verified_bounds_certificate").is_null()) {
      const auto restore_start=Clock::now();
      try {
        const auto& c=request.at("verified_bounds_certificate");
        if(c.at("format")!="method05_actual_control_bounds_v1" || c.at("field_metadata_sha256")!=request.at("field_metadata_sha256") ||
            c.at("data_sha256")!=meta.at("data_sha256"))throw std::invalid_argument("Cached field/content identity mismatch");
        ControlBounds b;b.adjacent_difference=c.at("adjacent_difference_m").get<Point>();
        b.coefficient_min=c.at("coefficient_min_m");b.coefficient_max=c.at("coefficient_max_m");
        b.support_deviation=c.at("support_deviation_m");b.arithmetic_guard=c.at("arithmetic_guard_m");
        b.controls_scanned=c.at("controls_scanned");original_scan_seconds=c.at("preparation_seconds");
        field.restore_verified_bounds(b);bounds_cache_reused=true;bounds_cache_status="reused";
      }catch(const std::exception& e){bounds_cache_status=std::string("native_rejected: ")+e.what();}
      bounds_restore_seconds=seconds(restore_start);
    }
    const auto& b=field.prepare_query_bounds(8);
    if(bounds_cache_reused)bounds_prefault_seconds=field.prefault_controls();else original_scan_seconds=b.preparation_seconds;
    certificate={{"format","method05_actual_control_bounds_v1"},{"field_metadata",field_path.string()},
      {"data_sha256",meta.at("data_sha256")},{"controls_scanned",b.controls_scanned},{"threads",8},
      {"controls_scanned_this_run",bounds_cache_reused?0:b.controls_scanned},{"cache_reused",bounds_cache_reused},
      {"original_scan_seconds",original_scan_seconds},
      {"adjacent_difference_m",b.adjacent_difference},{"coefficient_min_m",b.coefficient_min},{"coefficient_max_m",b.coefficient_max},
      {"support_deviation_m",b.support_deviation},{"arithmetic_guard_m",b.arithmetic_guard},
      {"preparation_seconds",b.preparation_seconds},{"coordinate_policy","Nearest control of the same computed u=x/h-0.5 used by the cubic weights"},
      {"scope","Actual coefficients of this read-only Field; strict lower-bound pruning only, no mesh/FCL error certificate"}};
    save(out/"query_bounds.json",certificate);
  }
  const auto data=read(request.at("model_json").get<std::string>());const auto compiled=compile_self(data);
  std::vector<std::unique_ptr<Worker>> workers;for(int i=0;i<8;++i)workers.push_back(std::make_unique<Worker>(compiled,data,field,pruned,coarse,compact_selection));
  const auto initialization_seconds=seconds(t);t=Clock::now();
  // Same bounded warmup goal as prior methods: initialize FK/self and one field point.
  for(std::size_t i=0;i<workers.size();++i)workers[i]->warmup(states[i]);
  const auto warm_seconds=seconds(t);
  const auto setup_start=Clock::now();std::vector<Row> rows(count);std::vector<std::thread> pool;std::mutex mutex;std::condition_variable ready,go,done;
  bool start=false;std::size_t waiting=0,finished=0;std::atomic<std::size_t> next{0},completed{0};std::atomic<bool> failed{false};std::exception_ptr error;
  try {for(std::size_t lane=0;lane<8;++lane)pool.emplace_back([&,lane]{
    {std::unique_lock<std::mutex> lock(mutex);++waiting;ready.notify_one();go.wait(lock,[&]{return start;});}
    try{while(!failed){const auto first=next.fetch_add(batch);if(first>=count)break;const auto end=std::min(count,first+batch);
      for(auto i=first;i<end;++i){rows[i]=workers[lane]->run(states[i]);}
      completed.fetch_add(end-first);}}
    catch(...){failed=true;std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();}
    {std::lock_guard<std::mutex> lock(mutex);++finished;done.notify_one();}
  });}catch(...){failed=true;{std::lock_guard<std::mutex> lock(mutex);start=true;}go.notify_all();for(auto& p:pool)p.join();throw;}
  {std::unique_lock<std::mutex> lock(mutex);ready.wait(lock,[&]{return waiting==8;});}
  const auto setup_seconds=seconds(setup_start);progress("querying",0);
  t=Clock::now();{std::lock_guard<std::mutex> lock(mutex);start=true;}go.notify_all();
  {std::unique_lock<std::mutex> lock(mutex);while(!done.wait_for(lock,std::chrono::seconds(1),[&]{return finished==8;})) {
    lock.unlock();if(whole)progress("querying",completed.load(),seconds(t));lock.lock();}}
  const auto query_seconds=seconds(t);for(auto& p:pool)p.join();if(error)std::rethrow_exception(error);
  if(completed.load()!=count)throw std::runtime_error("Incomplete query traversal");
  progress("writing_csv",count,query_seconds,true);
  std::size_t unknown=0,safe=0,invalid=0,invalid_self=0,truncated=0,outside=0;double fk=0,environment=0,self=0;QueryStats stats;
  for(const auto& row:rows){unknown+=row.unknown;safe+=row.safe;invalid+=!row.valid;invalid_self+=!row.self_valid;truncated+=row.cap;outside+=bool(row.status&1);
    fk+=row.fk_seconds;environment+=row.environment_seconds;self+=row.self_seconds;}
  for(const auto& w:workers){const auto s=w->statistics();stats.refreshed_stencils+=s.refreshed_stencils;stats.reused_stencils+=s.reused_stencils;stats.coefficient_reads+=s.coefficient_reads;stats.gradient_queries+=s.gradient_queries;stats.simd_points+=s.simd_points;
    stats.coarse_coefficient_reads+=s.coarse_coefficient_reads;stats.evaluated_spheres+=s.evaluated_spheres;stats.pruned_spheres+=s.pruned_spheres;
    stats.coarse_simd_points+=s.coarse_simd_points;stats.coarse_scalar_points+=s.coarse_scalar_points;stats.coarse_reference_fallbacks+=s.coarse_reference_fallbacks;
    stats.coarse_rounding_fallbacks+=s.coarse_rounding_fallbacks;stats.offset_preparations+=s.offset_preparations;stats.offset_preparation_seconds+=s.offset_preparation_seconds;
    stats.coarse_support_keys+=s.coarse_support_keys;stats.candidate_key_recomputations+=s.candidate_key_recomputations;
    stats.candidate_simd_scanned_points+=s.candidate_simd_scanned_points;
    stats.seed_seconds+=s.seed_seconds;stats.candidate_filter_seconds+=s.candidate_filter_seconds;
    stats.bound_seconds+=s.bound_seconds;stats.support_seconds+=s.support_seconds;stats.value_seconds+=s.value_seconds;stats.gradient_seconds+=s.gradient_seconds;}
  t=Clock::now();std::ofstream csv(out/"results.csv");csv.exceptions(std::ios::failbit|std::ios::badbit);csv<<std::setprecision(17);
  csv<<"state_index,baseline_state_index,safe,unknown,winning_sphere_id,sphere_radius_m,query_x_m,query_y_m,query_z_m,function_value_m,gradient_x,gradient_y,gradient_z,function_gradient_valid,environment_proxy_m,environment_barrier_m,self_distance_m,self_a,self_b,self_witness_valid,environment_truncated,status_bits\n";
  for(std::size_t i=0;i<count;++i){const auto& row=rows[i];csv<<i<<','<<(whole?i:ids[i])<<','<<row.safe<<','<<row.unknown<<','<<row.sphere<<','<<row.radius;
    for(auto x:row.center)csv<<','<<x;
    csv<<','<<row.raw;for(auto x:row.gradient)csv<<','<<x;
    csv<<','<<row.valid<<','<<row.proxy<<','<<row.proxy-.012<<','<<row.self<<','<<row.self_a<<','<<row.self_b<<','<<row.self_valid<<','<<row.cap<<','<<row.status<<'\n';}
  csv.close();const auto output_seconds=seconds(t);
  progress("adapter_checks",count,query_seconds,true);
  // Adapter checks run after the sole measured round and cannot warm it.
  const auto checks=adapter_checks(data,read(request.at("baseline_request").get<std::string>()),compiled,field,states,pruned,coarse,compact_selection);
  save(out/"adapter_checks.json",checks);rusage usage{};getrusage(RUSAGE_SELF,&usage);
  Json result={{"complete",true},{"query_complete",true},{"field_kind",meta.at("field_kind")},{"distance_is_conservative_lower_bound",!signed_samples},{"whole_dataset_evaluation",whole},{"states",count},{"threads",8},{"repeats",1},{"batch_size",batch},
    {"query_acceleration",pruned},{"coarse_mode",pruned?coarse_name:"exhaustive"},{"query_bounds",certificate},
    {"selection_mode",pruned && coarse!=CoarseMode::Reference?selection_name:"reference"},
    {"bounds_cache_reused",bounds_cache_reused},{"bounds_cache_status",bounds_cache_status},
    {"bounds_restore_seconds",bounds_restore_seconds},{"bounds_prefault_seconds",bounds_prefault_seconds},
    {"query_wall_seconds",query_seconds},{"amortized_seconds_per_state",query_seconds/count},
    {"input_read_seconds",load_seconds},{"initialization_seconds",initialization_seconds},{"warmup_seconds",warm_seconds},{"dispatch_preparation_seconds",setup_seconds},
    {"output_write_seconds",output_seconds},{"progress_write_errors",progress_errors},
    {"unknown",unknown},{"safe",safe},{"unsafe",count-unknown-safe},{"invalid_function_gradients",invalid},{"invalid_self_witnesses",invalid_self},{"truncated",truncated},{"outside",outside},
    {"peak_process_rss_bytes",usage.ru_maxrss*1024ull},{"environment_margin_m",.012},{"self_margin_m",.001},
    {"worker_seconds_sum",{{"fk_and_centers",fk},{"environment_values_and_active_gradient",environment},{"self_query_and_validity",self}}},
    {"query_statistics",{{"refreshed_stencils",stats.refreshed_stencils},{"reused_stencils",stats.reused_stencils},{"coefficient_reads",stats.coefficient_reads},{"gradient_queries",stats.gradient_queries},{"simd_points",stats.simd_points},
      {"coarse_coefficient_reads",stats.coarse_coefficient_reads},{"evaluated_spheres",stats.evaluated_spheres},{"pruned_spheres",stats.pruned_spheres},
      {"coarse_simd_points",stats.coarse_simd_points},{"coarse_scalar_points",stats.coarse_scalar_points},
      {"coarse_reference_fallbacks",stats.coarse_reference_fallbacks},{"coarse_rounding_fallbacks",stats.coarse_rounding_fallbacks},
      {"offset_preparations",stats.offset_preparations},{"offset_preparation_seconds",stats.offset_preparation_seconds},
      {"coarse_support_keys",stats.coarse_support_keys},{"candidate_key_recomputations",stats.candidate_key_recomputations},
      {"candidate_simd_scanned_points",stats.candidate_simd_scanned_points},
      {"seed_seconds_sum",stats.seed_seconds},{"candidate_filter_seconds_sum",stats.candidate_filter_seconds},
      {"bound_seconds_sum",stats.bound_seconds},{"support_seconds_sum",stats.support_seconds},{"value_seconds_sum",stats.value_seconds},{"gradient_seconds_sum",stats.gradient_seconds}}},
    {"adapter_checks",checks},{"error_validation_performed",false},{"query_outputs_valid",unknown==0 && invalid==0 && invalid_self==0},
    {"timing_scope","One 8-worker pass: dispatch+shared calibrated FK+global minimum over 1037 spheres+active spatial gradient+same self kernel+row buffer writes. Full queries include master progress updates (about once/second); trials use batch64 and full queries batch4096. Bounds scan or verified restoration plus mmap prefault is included in initialization. Input read, initialization, warmup, row allocation/thread setup, CSV output and adapter checks are separately recorded and excluded from query. Worker stage sums are not wall time."},
    {"numeric_scope","FP64 calibrated FK; same FP32 sphere centers/radii as methods02/03/04; FP64 B-spline value/gradient. Raw gradient may be zero; no synthetic environment closest point."},
    {"coarse_bound_policy","Fast modes cache outward offsets with an extra 64*epsilon magnitude envelope; finite binary64 neighbor operation is inline, exceptional values fall back to libm. SIMD retains x/h-0.5, checks all real supports and uses four independent scalar coefficient loads. Offset preparation belongs to initialization."},
    {"selection_policy","Compact selection validates every support but only recomputes candidate keys; SIMD <= masks retain equality and increasing-index candidates. Seed selection retains the scalar lowest-ID/earliest-index rule. Seed time is nested in bound time; candidate filter time is separate. Reference selection retains all keys and scalar candidate scans."},
    {"cap_policy","Winning support all at cap flags truncated/Unknown, raw proxy remains recorded; zero gradient alone is valid."}};
  save(out/"native_summary.json",result);std::cout<<result.dump(2)<<'\n';return 0;
 }catch(const std::exception& e){std::cerr<<"Method05 state trial: "<<e.what()<<'\n';return 1;}
}
