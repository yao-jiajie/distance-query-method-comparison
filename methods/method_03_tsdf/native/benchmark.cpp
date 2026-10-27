#include "tsdf.h"
#include <atomic>
#include <condition_variable>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <sys/resource.h>

namespace method03 {
namespace {
struct Hit {
  double distance{NAN};int64_t a{-1},b{-1};std::array<double,3> pa{},pb{};bool valid{false};
};
struct Row {
  Hit environment,self;bool unknown{false},safe{false};unsigned band_status{0};
  double update_seconds{0},environment_seconds{0},self_seconds{0};
  uint64_t environment_checks{0},self_checks{0};
};
class Worker {
 public:
  Worker(const CompiledModel& environment,const CompiledModel& self,const Field& field,const Json& model,const Json& request)
      : env_(environment,field,request.at("nearest_filter")),self_(self),field_(field),xyz_(3192),
        cfg_(collision_config(request.at("environment_margin_m"),request.at("self_margin_m"))) {
    for(std::size_t i=0;i<model.at("spheres").size();++i) {
      const auto& s=model.at("spheres")[i];index_.emplace(s.at("id"),i);radii_.push_back(s.at("radius_m").get<float>());if(s.at("body")!=0)eligible_.push_back(i);
    }
  }
  Row run(const State& q) {
    Row out;const auto start=Clock::now();self_.centers(q,xyz_);const auto updated=Clock::now();
    const auto e=env_.query(xyz_,cfg_);out.environment.distance=e.minimum_distance;out.environment.a=e.distance_witness.sphere_a;
    out.environment_checks=e.checks;
    if(e.status==2 || !e.coverage_complete || !e.distance_complete || !std::isfinite(e.minimum_distance)){out.unknown=true;out.band_status|=1;}
    else {
      const auto i=index_.at(out.environment.a);const float* a=xyz_.data()+3*i;double gradient[3];float value;
      out.band_status|=band_flags(field_,xyz_,eligible_,i);
      if(out.band_status)out.unknown=true;
      if(out.unknown || !field_.sample(a,radii_[i],value,gradient))out.unknown=true;
      else {
        const double norm=std::sqrt(gradient[0]*gradient[0]+gradient[1]*gradient[1]+gradient[2]*gradient[2]);
        out.environment.valid=std::isfinite(norm) && norm>1e-12;
        if(!out.environment.valid){out.unknown=true;out.band_status|=8;}
        if(out.environment.valid)for(int d=0;d<3;++d) {
          const double direction=gradient[d]/norm;
          out.environment.pa[d]=a[d]-radii_[i]*direction;
          out.environment.pb[d]=a[d]-(e.minimum_distance+radii_[i])*direction;
        }
      }
    }
    if(out.unknown){out.environment.distance=NAN;out.environment.valid=false;}
    const auto environment_done=Clock::now();
    const auto s=self_.query(xyz_,cfg_);out.self.distance=s.minimum_distance;out.self.a=s.distance_witness.sphere_a;out.self.b=s.distance_witness.sphere_b;
    out.self_checks=s.checks;
    if(s.status==2 || !s.distance_complete || !std::isfinite(s.minimum_distance))out.unknown=true;
    else {
      const auto ia=index_.at(out.self.a),ib=index_.at(out.self.b);double normal[3],norm=0;
      for(int d=0;d<3;++d){normal[d]=double(xyz_[3*ia+d])-xyz_[3*ib+d];norm+=normal[d]*normal[d];}
      norm=std::sqrt(norm);out.self.valid=std::isfinite(norm) && norm>0;
      if(out.self.valid)for(int d=0;d<3;++d) {
        normal[d]/=norm;out.self.pa[d]=xyz_[3*ia+d]-radii_[ia]*normal[d];out.self.pb[d]=xyz_[3*ib+d]+radii_[ib]*normal[d];
      }
    }
    const auto done=Clock::now();
    out.update_seconds=seconds(start,updated);out.environment_seconds=seconds(updated,environment_done);out.self_seconds=seconds(environment_done,done);
    out.safe=!out.unknown && out.environment.distance>=cfg_.distance_threshold && out.self.distance>=cfg_.self_distance_threshold;
    return out;
  }
 private:
  EnvironmentContext env_;method02::Context self_;const Field& field_;std::vector<float> xyz_,radii_;shua_config_v1 cfg_;
  std::unordered_map<int64_t,std::size_t> index_;std::vector<std::size_t> eligible_;
};
class Pool {
 public:
  Pool(const CompiledModel& em,const CompiledModel& sm,const Field& field,const Json& model,const Json& request,
       const std::vector<State>& states,std::vector<Row>& out):request_(request),states_(states),out_(out) {
    const unsigned n=request.at("threads");if(n!=8)throw std::runtime_error("Formal and smoke query policy requires eight workers");
    for(unsigned i=0;i<n;++i)engines_.push_back(std::make_unique<Worker>(em,sm,field,model,request));
    timings_.resize(n);
    for(unsigned i=0;i<n;++i)threads_.emplace_back([this,i]{work(i);});
  }
  ~Pool(){ {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}start_.notify_all();for(auto& t:threads_)t.join();}
  void warmup(){for(std::size_t i=0;i<engines_.size();++i)engines_[i]->run(states_[i%states_.size()]);}
  double run() {
    const auto t=Clock::now();{std::lock_guard<std::mutex> lock(mutex_);pending_=threads_.size();running_=true;}
    start_.notify_all();{std::unique_lock<std::mutex> lock(mutex_);done_.wait(lock,[&]{return pending_==0;});}
    const auto elapsed=seconds(t,Clock::now());if(exception_)std::rethrow_exception(exception_);return elapsed;
  }
  Json timings()const {Json out=Json::array();for(const auto& v:timings_)for(const auto& b:v)out.push_back(b);return out;}
 private:
  void work(std::size_t lane) {
    {std::unique_lock<std::mutex> lock(mutex_);start_.wait(lock,[&]{return stop_ || running_;});if(stop_)return;}
    try {
      const std::size_t batch=request_.at("batch_size");
      while(!failed_) {
        auto first=next_.fetch_add(batch);if(first>=states_.size())break;const auto end=std::min(states_.size(),first+batch);const auto t=Clock::now();
        for(auto i=first;i<end;++i)out_[i]=engines_[lane]->run(states_[i]);
        timings_[lane].push_back({{"worker",lane},{"first",first},{"count",end-first},{"wall_seconds",seconds(t,Clock::now())}});
        const auto count=completed_.fetch_add(end-first)+end-first;
        if(count%65536<batch || count==states_.size()) {
          std::lock_guard<std::mutex> lock(log_mutex_);
          std::cout<<Json({{"phase","query_progress"},{"completed",count},{"total",states_.size()}}).dump()<<std::endl;
        }
      }
    }catch(...){failed_=true;std::lock_guard<std::mutex> lock(mutex_);if(!exception_)exception_=std::current_exception();}
    {std::lock_guard<std::mutex> lock(mutex_);if(--pending_==0)done_.notify_one();}
    std::unique_lock<std::mutex> lock(mutex_);start_.wait(lock,[&]{return stop_;});
  }
  const Json& request_;const std::vector<State>& states_;std::vector<Row>& out_;
  std::vector<std::unique_ptr<Worker>> engines_;std::vector<std::thread> threads_;std::vector<std::vector<Json>> timings_;
  std::atomic<std::size_t> next_{0},completed_{0};std::atomic<bool> failed_{false};
  std::mutex mutex_,log_mutex_;std::condition_variable start_,done_;bool running_{false},stop_{false};std::size_t pending_{0};std::exception_ptr exception_;
};
void csv_hit(std::ostream& csv,const Hit& hit) {
  csv<<hit.distance<<','<<hit.a<<','<<hit.b<<','<<int(hit.valid);
  for(int d=0;d<3;++d)csv<<','<<(hit.valid ? hit.pa[d] : NAN);
  for(int d=0;d<3;++d)csv<<','<<(hit.valid ? hit.pb[d] : NAN);
}
}

int benchmark(const Json& request) {
  const std::filesystem::path out=request.at("output_directory").get<std::string>(),cache=request.at("field_directory").get<std::string>();
  if(request.at("repeats")!=1)throw std::runtime_error("Only one query round is supported");
  const auto load=Clock::now();const auto states=load_states(request.at("states_binary").get<std::string>(),request.at("state_count"));std::vector<Row> rows(states.size());
  const auto input_seconds=seconds(load,Clock::now());const auto t=Clock::now();Field field(cache/"field.json");
  const auto model=read_json(cache/"model.json");const auto em=compile(model,"environment"),sm=compile(model,"self");
  Pool pool(em,sm,field,model,request,states,rows);const auto init_seconds=seconds(t,Clock::now());
  const auto warm=Clock::now();pool.warmup();const auto warm_seconds=seconds(warm,Clock::now());
  std::cout<<Json({{"phase","query"},{"round",1},{"states",states.size()},{"threads",8}}).dump()<<std::endl;
  const auto query_seconds=pool.run();
  std::size_t safe=0,unsafe=0,unknown=0,invalid_environment=0,invalid_self=0,truncated=0;uint64_t ec=0,sc=0;double update=0,environment=0,self=0;
  for(const auto& r:rows) {
    if(r.unknown)++unknown;else if(r.safe)++safe;else ++unsafe;
    truncated+=bool(r.band_status&6u);invalid_environment+=!r.environment.valid;invalid_self+=!r.self.valid;ec+=r.environment_checks;sc+=r.self_checks;
    update+=r.update_seconds;environment+=r.environment_seconds;self+=r.self_seconds;
  }
  const auto writing=Clock::now();std::ofstream csv(out/"results.csv");csv.exceptions(std::ios::badbit|std::ios::failbit);csv<<std::setprecision(17);
  csv<<"state_index,baseline_state_index,safe,unknown,environment_distance_m,environment_a,environment_b,environment_witness_valid,environment_ax,environment_ay,environment_az,environment_bx,environment_by,environment_bz,self_distance_m,self_a,self_b,self_witness_valid,self_ax,self_ay,self_az,self_bx,self_by,self_bz,environment_distance_complete,environment_truncated,environment_status_bits\n";
  const auto indices=request.at("baseline_state_indices").get<std::vector<std::size_t>>();
  for(std::size_t i=0;i<rows.size();++i){const auto& r=rows[i];csv<<i<<','<<(indices.empty()?i:indices.at(i))<<','<<int(r.safe)<<','<<int(r.unknown)<<',';csv_hit(csv,r.environment);csv<<',';csv_hit(csv,r.self);csv<<','<<int(!r.unknown)<<','<<int(bool(r.band_status&6u))<<','<<r.band_status<<'\n';}
  csv.close();write_json(out/"batch_timings.json",Json::array({{{"round",1},{"batches",pool.timings()}}}));
  const auto output_seconds=seconds(writing,Clock::now());rusage usage{};getrusage(RUSAGE_SELF,&usage);
  Json summary={{"complete",false},{"method_id","method_03_tsdf"},{"query_complete",true},{"validation_pending",true},{"backend","Mesh-derived normalized TSDF; shared SHUA native FP32 queries; one shared metric decode; full 1064 spheres"},
    {"states",states.size()},{"threads",8},{"batch_size",request.at("batch_size")},{"query_rounds",Json::array({{{"round",1},{"wall_seconds",query_seconds}}})},
    {"query_wall_seconds",query_seconds},{"states_per_second",states.size()/query_seconds},{"amortized_seconds_per_state",query_seconds/states.size()},
    {"safe",safe},{"unsafe",unsafe},{"unknown",unknown},{"truncated_states",truncated},{"invalid_environment_witnesses",invalid_environment},{"invalid_self_witnesses",invalid_self},
    {"environment_field_checks",ec},{"self_sphere_checks",sc},{"input_binary_read_seconds",input_seconds},{"scene_initialization_seconds",init_seconds},
    {"tsdf_decode_seconds_in_initialization",field.decode_seconds},{"decoded_field_bytes",field.decoded_bytes()},{"warmup_seconds",warm_seconds},{"output_write_seconds",output_seconds},{"peak_process_rss_bytes",usage.ru_maxrss*1024ull},
    {"profile_worker_seconds_sum",{{"joint_fk_and_centers",update},{"environment_field_and_witness",environment},{"self_distance_and_witness",self}}},
    {"environment_margin_m",request.at("environment_margin_m")},{"self_margin_m",request.at("self_margin_m")},{"field",field.metadata},
    {"preparation",read_json(cache/"preflight.json")},{"nearest_filter",request.at("nearest_filter")},
    {"environment_witness_scope","sphere ID plus map ID 0; b=-1; point_b and normal EstimatedFromField, not exact convex-piece ownership"},
    {"numeric_scope","FP64 calibrated native FK; FP32 sphere centers, radii and query kernels; safety uses baseline >= threshold convention"},
    {"timing_note","One eight-worker traversal includes dispatch, FK, center transforms, both geometry channels, winning-point reconstruction and result-buffer writes. Build, preparation, context setup, warmup, verification and output separate. Worker sums are not wall time. Progress logging included."}};
  write_json(out/"summary.json",summary);
  std::cout<<Json({{"phase","complete"},{"query_wall_seconds",query_seconds},{"states",states.size()},{"unknown",unknown}}).dump()<<std::endl;
  // Preserve Unknown rows and continue independent checks; the runner determines acceptance.
  return 0;
}

int verify(const Json& request) {
  const std::filesystem::path out=request.at("output_directory").get<std::string>(),cache=request.at("field_directory").get<std::string>();
  const auto started=Clock::now();const auto model=read_json(cache/"model.json");Field field(cache/"field.json");
  const auto em=compile(model,"environment"),sm=compile(model,"self");Worker worker(em,sm,field,model,request);
  const auto baseline=read_json(request.at("baseline_request").get<std::string>());method01::Scene reference(baseline);
  const auto states=load_states(request.at("states_binary").get<std::string>(),request.at("state_count"));
  const double emargin=request.at("environment_margin_m"),smargin=request.at("self_margin_m");
  double env_max=0,self_max=0,env_sum=0,env_squared=0;std::size_t mismatches=0,false_safe=0;
  Json cases=Json::array();std::size_t unknown=0;
  const auto baseline_indices=request.at("baseline_state_indices").get<std::vector<std::size_t>>();
  for(auto value:request.at("validation_indices")) {
    const auto i=value.get<std::size_t>();const auto actual=worker.run(states.at(i));const auto exact=reference.query(states.at(i),false);
    const auto e=std::abs(actual.environment.distance-exact.environment.distance),s=std::abs(actual.self.distance-exact.self.distance);
    if(actual.unknown || !std::isfinite(e) || !std::isfinite(s)){++unknown;cases.push_back({{"state_index",i},{"unknown",true},{"band_status",actual.band_status}});continue;}
    env_max=std::max(env_max,e);self_max=std::max(self_max,s);env_sum+=e;env_squared+=e*e;
    const bool mismatch=actual.safe!=exact.safe;mismatches+=mismatch;false_safe+=actual.safe && !exact.safe;
    cases.push_back({{"state_index",i},{"baseline_state_index",baseline_indices.empty()?i:baseline_indices.at(i)},{"environment_fcl_m",exact.environment.distance},{"environment_tsdf_m",actual.environment.distance},{"self_fcl_m",exact.self.distance},
      {"self_shua_m",actual.self.distance},{"fcl_safe",exact.safe},{"tsdf_safe",actual.safe},{"environment_error_m",e},{"self_error_m",s}});
  }
  const bool passed=unknown==0 && env_max<=request.at("validation_max_environment_abs_error_m").get<double>() && self_max<=request.at("validation_max_self_abs_error_m").get<double>();
  const auto n=cases.size();const auto valid=n-unknown;
  Json report={{"passed",passed},{"validation_complete",true},{"states_checked",n},{"unknown",unknown},{"environment_max_abs_error_m",env_max},
    {"environment_mean_abs_error_m",valid?env_sum/valid:0.},{"environment_rmse_m",valid?std::sqrt(env_squared/valid):0.},
    {"self_max_abs_error_m",self_max},{"label_mismatches",mismatches},{"false_safe_in_sample",false_safe},
    {"environment_margin_m",emargin},{"self_margin_m",smargin},{"thresholds_relaxed",false},
    {"verification_seconds",seconds(started,Clock::now())},{"cases",cases},
    {"scope","Fresh independent FCL queries for selected states, including known Method02 discrepancies; separate from comparison to saved Method1B rows"}};
  write_json(out/"validation.json",report);std::cout<<Json({{"phase","validation_complete"},{"passed",passed},{"environment_max_error_m",env_max},{"self_max_error_m",self_max},{"mismatches",mismatches}}).dump()<<std::endl;return 0;
}
} // namespace method03
