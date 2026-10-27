#include "query.h"
#include <mora/common/logger_helper.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <sys/resource.h>

namespace method01 {
namespace {
void write_json(const std::filesystem::path& path,const Json& data) {
  auto temporary=path;temporary+=".tmp";
  std::ofstream stream(temporary);stream.exceptions(std::ios::failbit|std::ios::badbit);
  stream<<data.dump(2)<<'\n';stream.close();std::filesystem::rename(temporary,path);
}

class Pool {
 public:
  Pool(const Json& request,const std::vector<State>& states,std::vector<Result>& results)
      : request_(request),states_(states),results_(results),batch_size_(request.at("batch_size")),full_(request.at("mode")=="full") {
    const std::size_t count=request.at("threads");
    for(std::size_t i=0;i<count;++i)scenes_.push_back(std::make_unique<Scene>(request));
    timings_.resize(count);
    for(std::size_t i=0;i<count;++i)workers_.emplace_back([this,i]{worker(i);});
  }
  ~Pool() {
    {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}
    start_.notify_all();for(auto& thread:workers_)thread.join();
  }
  void warmup() {
    for(std::size_t i=0;i<scenes_.size();++i) {
      if(full_)scenes_[i]->query(states_[i%states_.size()]);
      else scenes_[i]->native_safe(states_[i%states_.size()]);
    }
  }
  double run() {
    for(auto& records:timings_)records.clear();
    next_=0;failed_=false;exception_=nullptr;
    const auto t=Clock::now();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      remaining_=workers_.size();++generation_;
    }
    start_.notify_all();
    {std::unique_lock<std::mutex> lock(mutex_);done_.wait(lock,[this]{return remaining_==0;});}
    const auto elapsed=seconds(t,Clock::now());
    if(exception_)std::rethrow_exception(exception_);
    return elapsed;
  }
  Scene& scene(){return *scenes_.front();}
  Json timings() const {
    Json records=Json::array();for(const auto& worker:timings_)for(const auto& row:worker)records.push_back(row);
    return records;
  }
 private:
  void worker(std::size_t lane) {
    std::size_t seen=0;
    for(;;) {
      {std::unique_lock<std::mutex> lock(mutex_);start_.wait(lock,[&]{return stop_ || seen!=generation_;});if(stop_)return;seen=generation_;}
      try {
        while(!failed_) {
          const auto first=next_.fetch_add(batch_size_);
          if(first>=states_.size())break;
          const auto end=std::min(states_.size(),first+batch_size_);
          const auto t=Clock::now();
          for(std::size_t i=first;i<end;++i) {
            if(full_)results_[i]=scenes_[lane]->query(states_[i],request_.at("profile_stages"));
            else {results_[i]=Result{};results_[i].safe=scenes_[lane]->native_safe(states_[i]);}
          }
          timings_[lane].push_back({{"worker",lane},{"first",first},{"count",end-first},{"wall_seconds",seconds(t,Clock::now())}});
        }
      } catch(...) {
        failed_=true;std::lock_guard<std::mutex> lock(mutex_);if(!exception_)exception_=std::current_exception();
      }
      {std::lock_guard<std::mutex> lock(mutex_);if(--remaining_==0)done_.notify_one();}
    }
  }
  const Json& request_;
  const std::vector<State>& states_;
  std::vector<Result>& results_;
  std::size_t batch_size_;
  bool full_;
  std::vector<std::unique_ptr<Scene>> scenes_;
  std::vector<std::thread> workers_;
  std::vector<std::vector<Json>> timings_;
  std::atomic<std::size_t> next_{0};
  std::atomic<bool> failed_{false};
  std::exception_ptr exception_;
  std::mutex mutex_;
  std::condition_variable start_,done_;
  bool stop_{false};
  std::size_t generation_{0},remaining_{0};
};

void check_distance(double actual,double expected,const std::string& label) {
  if(std::isinf(actual) && std::isinf(expected))return;
  if(!std::isfinite(actual) || !std::isfinite(expected) || std::abs(actual-expected)>1e-6)
    throw std::runtime_error("Distance reference mismatch for "+label+": "+std::to_string(actual)+" vs "+std::to_string(expected));
}

Json verify(Pool& pool,const Json& request,const std::vector<State>& states,const std::vector<Result>& results) {
  Json flags=Json::array(),exhaustive=Json::array();
  double maximum_pose_error=0.,maximum_fixed_pose_error=0.;
  for(const auto& reference:request.at("fk_reference_cases")) {
    const auto current=pool.scene().inspect(reference.at("q_internal_rad").get<State>());
    const auto& actual=current.at("link_poses");const auto& expected=reference.at("link_poses");
    if(actual.size()!=expected.size())throw std::runtime_error("SHUA FK link count mismatch");
    for(std::size_t k=0;k<actual.size();++k)for(int r=0;r<4;++r)for(int c=0;c<4;++c)
      maximum_pose_error=std::max(maximum_pose_error,std::abs(actual[k][r][c].get<double>()-expected[k][r][c].get<double>()));
    for(const auto& fixed:request.at("fixed_pieces")) {
      auto found=std::find_if(current.at("pieces").begin(),current.at("pieces").end(),[&](const Json& p){return p.at("id")==fixed.at("id");});
      if(found==current.at("pieces").end())throw std::runtime_error("Missing frozen fixed object");
      for(int r=0;r<4;++r)for(int c=0;c<4;++c)
        maximum_fixed_pose_error=std::max(maximum_fixed_pose_error,std::abs(found->at("world_from_collision")[r][c].get<double>()-fixed.at("world_from_geometry")[r][c].get<double>()));
    }
  }
  if(maximum_pose_error>1e-12 || maximum_fixed_pose_error>1e-12)
    throw std::runtime_error("Calibrated FK or frozen world pose reference mismatch");
  if(!pool.scene().uses_spheres())for(const auto& value:request.at("reference_indices")) {
    const auto i=value.get<std::size_t>();const bool native=pool.scene().native_safe(states.at(i));
    flags.push_back({{"index",i},{"adapter_safe",results[i].safe},{"mora_safe",native}});
    if(native!=results[i].safe)throw std::runtime_error("MORA native safety label mismatch at index "+std::to_string(i));
  }
  double maximum_sphere_center_error=0.;
  if(pool.scene().uses_spheres())for(const auto& reference:request.at("sphere_reference_cases")) {
    const auto current=pool.scene().inspect(reference.at("q_internal_rad").get<State>());
    std::unordered_map<std::string,std::array<double,3>> positions;
    for(const auto& piece:current.at("pieces")) {
      const auto& m=piece.at("world_from_collision");
      positions.emplace(piece.at("id").get<std::string>(),std::array<double,3>{m[0][3],m[1][3],m[2][3]});
    }
    for(const auto& sphere:reference.at("spheres")) {
      const auto& actual=positions.at(sphere.at("id").get<std::string>());
      for(int axis=0;axis<3;++axis)
        maximum_sphere_center_error=std::max(maximum_sphere_center_error,
          std::abs(actual[axis]-sphere.at("center_world_m")[axis].get<double>()));
    }
  }
  if(maximum_sphere_center_error>1e-8)throw std::runtime_error("Supplied sphere frame/origin reference mismatch");
  if(request.at("mode")=="full")for(const auto& value:request.at("audit_indices")) {
    const auto i=value.get<std::size_t>();const auto brute=pool.scene().exhaustive(states.at(i));
    check_distance(results[i].environment.distance,brute.environment.distance,"environment");
    check_distance(results[i].self.distance,brute.self.distance,"self");
    if(results[i].safe!=brute.safe)throw std::runtime_error("Exhaustive safety label mismatch");
    if(pool.scene().uses_spheres())check_distance(brute.self.distance,pool.scene().analytic_sphere_self(),"analytic sphere self");
    exhaustive.push_back({{"index",i},{"environment_distance_m",brute.environment.distance},
      {"self_distance_m",brute.self.distance},{"environment_pairs_checked",brute.environment_checks},
      {"self_pairs_checked",brute.self_checks}});
  }
  return {{"passed",true},{"mora_native_labels",flags},{"exhaustive_fcl_distances",exhaustive},
    {"distance_comparison_tolerance_m",1e-6},{"shua_fk_reference_states",request.at("fk_reference_cases").size()},
    {"maximum_link_pose_matrix_difference",maximum_pose_error},{"maximum_frozen_pose_matrix_difference",maximum_fixed_pose_error},
    {"sphere_center_reference_cases",request.value("sphere_reference_cases",Json::array()).size()},
    {"maximum_sphere_center_coordinate_difference_m",maximum_sphere_center_error},
    {"analytic_sphere_self_checked",pool.scene().uses_spheres()},
    {"mora_native_label_scope",pool.scene().uses_spheres() ? "not applicable: native predicate retains original convex geometry" : "same original convex geometry"}};
}

void csv_hit(std::ostream& stream,const Hit& hit) {
  if(hit.a<0){stream<<",,,,,,,,,";return;}
  stream<<hit.distance<<','<<hit.a<<','<<hit.b<<','<<(hit.witness_valid ? 1 : 0)<<',';
  if(hit.witness_valid)stream<<hit.point_a.x()<<','<<hit.point_a.y()<<','<<hit.point_a.z()<<','<<hit.point_b.x()<<','<<hit.point_b.y()<<','<<hit.point_b.z();
  else stream<<",,,,,";
}
}

int run(const std::filesystem::path& request_path) {
  const auto process_start=Clock::now();
  std::ifstream input(request_path);input.exceptions(std::ios::badbit);
  const auto request=Json::parse(input);
  const std::filesystem::path output=request.at("output_directory").get<std::string>();
  mora::SetLogDirectory(request.at("log_directory"));mora::SetLoggerLevel(mora::LogLevel::kSilence);
  const auto count=request.at("state_count").get<std::size_t>();
  if(count<1 || count>963979)throw std::runtime_error("Unexpected state count");
  if(request.at("threads").get<int>()<1 || request.at("threads").get<int>()>8 || request.at("batch_size").get<int>()<1)
    throw std::runtime_error("Invalid parallel configuration");
  if(request.at("repeats").get<int>()!=1)
    throw std::runtime_error("Only one query round is supported");
  if(request.value("moving_representation",std::string("convex"))=="spheres" && request.at("mode")!="full")
    throw std::runtime_error("Sphere implementation requires full-distance mode");
  const auto load_start=Clock::now();
  std::vector<State> states(count);
  const std::filesystem::path binary=request.at("states_binary").get<std::string>();
  if(std::filesystem::file_size(binary)!=sizeof(State)*count)throw std::runtime_error("Wrong joint-state binary size");
  std::ifstream data(binary,std::ios::binary);data.exceptions(std::ios::badbit|std::ios::failbit);
  data.read(reinterpret_cast<char*>(states.data()),sizeof(State)*count);
  for(const auto& q:states)for(double x:q)if(!std::isfinite(x))throw std::runtime_error("Nonfinite input state");
  std::vector<Result> results(count);
  const auto input_seconds=seconds(load_start,Clock::now());
  const auto initialization_start=Clock::now();
  Pool pool(request,states,results);
  const auto initialization_seconds=seconds(initialization_start,Clock::now());
  const auto export_start=Clock::now();auto inventory=pool.scene().inventory();
  write_json(output/"model_inventory.json",inventory);
  write_json(output/"home_kinematics.json",pool.scene().inspect(request.at("robot").at("home_internal_rad").get<State>()));
  const auto initialization_export_seconds=seconds(export_start,Clock::now());
  const auto warm_start=Clock::now();pool.warmup();const auto warmup_seconds=seconds(warm_start,Clock::now());
  Json rounds=Json::array(),batches=Json::array();
  std::cout<<Json({{"phase","query"},{"round",1},{"states",count},{"threads",request.at("threads")}}).dump()<<std::endl;
  const auto elapsed=pool.run();
  {
    std::size_t safe=0,invalid_witnesses=0;std::uint64_t ec=0,sc=0;double update=0,env=0,self=0;
    for(const auto& result:results) {
      safe+=result.safe;ec+=result.environment_checks;sc+=result.self_checks;
      update+=result.update_seconds;env+=result.environment_seconds;self+=result.self_seconds;
      if(request.at("mode")=="full")invalid_witnesses+=(result.environment.a>=0 && !result.environment.witness_valid)+(result.self.a>=0 && !result.self.witness_valid);
    }
    Json profile=nullptr;
    if(request.at("mode")=="full" && request.at("profile_stages").get<bool>())
      profile={{"joint_fk_aabb_update",update},{"environment_distance",env},{"self_distance",self}};
    rounds.push_back({{"round",1},{"wall_seconds",elapsed},{"states_per_second",count/elapsed},
      {"amortized_seconds_per_state",elapsed/count},{"safe",safe},{"unsafe",count-safe},
      {"environment_narrowphase_checks",ec},{"self_narrowphase_checks",sc},
      {"invalid_witness_channels",invalid_witnesses},
      {"profile_worker_seconds_sum",profile}});
    batches.push_back({{"round",1},{"batches",pool.timings()}});
  }
  const auto validation_start=Clock::now();
  Json validation=nullptr;
  if(request.at("validate"))validation=verify(pool,request,states,results);
  const auto validation_seconds=seconds(validation_start,Clock::now());
  const auto write_start=Clock::now();
  std::ofstream csv(output/"results.csv");csv.exceptions(std::ios::failbit|std::ios::badbit);csv<<std::setprecision(17);
  csv<<"state_index,safe,environment_distance_m,environment_a,environment_b,environment_witness_valid,environment_ax,environment_ay,environment_az,environment_bx,environment_by,environment_bz,self_distance_m,self_a,self_b,self_witness_valid,self_ax,self_ay,self_az,self_bx,self_by,self_bz\n";
  for(std::size_t i=0;i<count;++i) {
    csv<<i<<','<<(results[i].safe?1:0)<<',';
    csv_hit(csv,results[i].environment);csv<<',';csv_hit(csv,results[i].self);csv<<'\n';
  }
  csv.close();write_json(output/"batch_timings.json",batches);
  Json samples=Json::array();
  for(auto i:request.at("audit_indices")) {
    auto index=i.get<std::size_t>();samples.push_back({{"state_index",index},{"q_internal_rad",states[index]},
      {"result",result_json(results[index],pool.scene().engine().pieces(),request.at("environment_margin_m"),request.at("self_margin_m"))},
      {"kinematics",pool.scene().inspect(states[index])}});
  }
  write_json(output/"sample_results.json",samples);
  const auto output_seconds=initialization_export_seconds+seconds(write_start,Clock::now());
  rusage usage{};getrusage(RUSAGE_SELF,&usage);
  Json report={{"complete",true},{"method_id","method_01_mora"},
    {"implementation_id",inventory.at("implementation_id")},{"moving_representation",inventory.at("moving_representation")},
    {"backend",request.at("mode")=="full" ?
       (pool.scene().uses_spheres() ? "Supplied 1064 spheres + MORA calibrated FK/filter + FCL uncensored signed distances" : "MORA convex geometry/kinematics/filter + FCL uncensored signed distances") : "MORA native DetectCollision predicate"},
    {"mode",request.at("mode")},{"states",count},{"threads",request.at("threads")},{"batch_size",request.at("batch_size")},
    {"stage_profiling",request.at("mode")=="full" && request.at("profile_stages").get<bool>()},
    {"fixed_environment_pieces",inventory.at("fixed_pieces")},{"moving_pieces",inventory.at("moving_pieces")},
    {"fixed_stage_angle_rad",0.},{"environment_margin_m",request.at("environment_margin_m")},{"self_margin_m",request.at("self_margin_m")},
    {"input_binary_read_seconds",input_seconds},{"scene_initialization_seconds",initialization_seconds},
    {"warmup_seconds",warmup_seconds},{"query_rounds",rounds},{"query_wall_seconds",elapsed},
    {"validation_seconds",validation_seconds},{"output_write_seconds",output_seconds},
    {"validation",validation},{"peak_process_rss_bytes",usage.ru_maxrss*1024ull},
    {"native_measured_process_seconds",seconds(process_start,Clock::now())},
    {"timing_note","Query wall time includes dispatch, FK/AABB, FCL and result-buffer writes. Initialization, warmup, validation and disk output are separate. Profile sums are worker elapsed sums, not wall time or per-state latency."}};
  write_json(output/"summary.json",report);
  std::cout<<Json({{"phase","complete"},{"states",count},{"query_wall_seconds",elapsed},{"peak_process_rss_bytes",report.at("peak_process_rss_bytes")}}).dump()<<std::endl;
  return 0;
}
}  // namespace method01

int main(int argc,char** argv) {
  try {if(argc!=2)throw std::runtime_error("Usage: mora_query request.json");return method01::run(argv[1]);}
  catch(const std::exception& error){std::cerr<<"Method 01 failed: "<<error.what()<<'\n';return 1;}
}
