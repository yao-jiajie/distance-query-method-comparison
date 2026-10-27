#include "accelerated_query.h"
#include "lse.h"
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <fcl/narrowphase/distance.h>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sys/resource.h>
#include <thread>
#include <unordered_map>

namespace method04 {
namespace {
struct Hit {
  double distance{NAN};
  int64_t a{-1}, b{-1};
  std::array<double, 3> pa{}, pb{};
  bool valid{false};
};
struct Row {
  Hit environment, self;
  bool unknown{false}, safe{false};
  unsigned band_status{0};
  double update_seconds{0}, environment_seconds{0}, self_seconds{0};
  uint64_t environment_checks{0}, self_checks{0};
  double winning_hard_proxy{NAN}, winning_smoothing_gap{NAN}, field_value{NAN},
      sphere_radius{NAN};
  std::array<double, 3> spatial_gradient{NAN, NAN, NAN}, center{NAN, NAN, NAN};
};
class Worker {
public:
  Worker(const CompiledModel &, const CompiledModel &self, const Field &field,
         const Json &model, const Json &request,
         const AcceleratedQuery *accelerated = nullptr)
      : self_(self), field_(&field), xyz_(3*model.at("spheres").size()),
        cfg_(collision_config(request.at("environment_margin_m"),
                              request.at("self_margin_m"))),
        workspace_(field.workspace()), accelerated_(accelerated) {
    hard_bound_check_ = request.value("query_hard_bound_check", true);
    exact_refinement_ = request.value("query_exact_refinement", true);
    gradient_value_check_ = request.value("query_gradient_value_check", true);
    for (std::size_t i = 0; i < model.at("spheres").size(); ++i) {
      const auto &row = model.at("spheres")[i];
      index_.emplace(row.at("id"), i);
      radii_.push_back(row.at("radius_m").get<float>());
      ids_.push_back(row.at("id"));
      if (row.at("body") != 0)
        eligible_.push_back(i);
    }
    if (accelerated_) {
      accelerated_workspace_ = accelerated_->workspace();
      if (request.value("query_sphere_pruning", true) &&
          field.trusted_query_arithmetic) {
        std::vector<double> radii;
        std::vector<int64_t> ids;
        for (auto i : eligible_) {
          radii.push_back(radii_[i]);
          ids.push_back(ids_[i]);
        }
        sphere_search_ = std::make_unique<SphereMinimum>(
            radii, ids, field.smooth->lipschitzBound() * (1 + 1e-12),
            request.value("query_sphere_bound_roundoff_m", 1e-8));
      }
    }
  }
  Worker(const CompiledModel &em, const CompiledModel &sm, const method02::Field &field,
         const Json &model, const Json &request)
      : self_(sm), xyz_(3*model.at("spheres").size()),
        cfg_(collision_config(request.at("environment_margin_m"), request.at("self_margin_m"))),
        sampled_(&field), map_context_(std::make_unique<method02::Context>(em,&field,
            request.value("sampled_nearest_filter",true))) {
    hard_bound_check_=exact_refinement_=gradient_value_check_=false;
    for(std::size_t i=0;i<model.at("spheres").size();++i) {
      const auto &row=model.at("spheres")[i];index_.emplace(row.at("id"),i);
      radii_.push_back(row.at("radius_m").get<float>());ids_.push_back(row.at("id"));
      if(row.at("body")!=0) eligible_.push_back(i);
    }
  }
  bool hard_bound_check_=true;
  bool exact_refinement_=true,gradient_value_check_=true;
  Row run(const State &q) {
    Row out;
    const auto start = Clock::now();
    self_.centers(q, xyz_);
    const auto updated = Clock::now();
    out.environment.distance = INFINITY;
    std::size_t winner = 0;
    if (sampled_) {
      const auto hit=map_context_->query(xyz_,cfg_);
      out.environment.distance=hit.minimum_distance;
      out.environment.a=hit.distance_witness.sphere_a;
      out.environment_checks=hit.checks;
      out.unknown=hit.status==2 || !hit.distance_complete || !std::isfinite(hit.minimum_distance);
      if(!out.unknown) {
        winner=index_.at(out.environment.a);
        float raw=NAN;
        out.environment.valid=sampled_->sample(xyz_.data()+3*winner,0,raw,out.spatial_gradient.data());
        out.field_value=raw;out.sphere_radius=radii_[winner];
        for(int d=0;d<3;++d) out.center[d]=xyz_[3*winner+d];
        out.environment.valid=out.environment.valid && std::all_of(out.spatial_gradient.begin(),
            out.spatial_gradient.end(),[](double x){return std::isfinite(x);});
        out.unknown=!out.environment.valid;
      }
    } else if (sphere_search_) {
      auto &w = *accelerated_workspace_;
      w.points.clear();
      for (auto i : eligible_)
        w.points.push_back({xyz_[3 * i], xyz_[3 * i + 1], xyz_[3 * i + 2]});
      accelerated_->lower_bounds(w.points,w);
      SphereMinimum::Evaluator refinement;
      if (exact_refinement_)
        refinement = [&](const auto &p, auto &v) {
            for (std::size_t i = 0; i < p.size(); ++i)
              v[i] = field_->checked_value(p[i], workspace_.value);
          };
      const auto hit = sphere_search_->query(
          w.points,
          [&](const auto &p, auto &v) { accelerated_->evaluate(p, v, w); },
          refinement,w.lower);
      winner = eligible_[hit.index];
      out.environment.distance = hit.clearance;
      out.environment.a = ids_[winner];
      out.environment_checks = hit.queries + hit.refinements;
      out.field_value = hit.raw;
      out.sphere_radius = radii_[winner];
      for (int d = 0; d < 3; ++d)
        out.center[d] = xyz_[3 * winner + d];
      sphere_pruned_ += hit.pruned;
      sphere_nodes_ += hit.node_visits;
      sphere_refinements_ += hit.refinements;
    } else if (accelerated_) {
      auto &w = *accelerated_workspace_;
      w.points.clear();
      w.values.resize(eligible_.size());
      for (auto i : eligible_)
        w.points.push_back({xyz_[3 * i], xyz_[3 * i + 1], xyz_[3 * i + 2]});
      accelerated_->evaluate(w.points, w.values, w);
    }
    std::size_t scalar_index = 0;
    if (!sampled_ && !sphere_search_)
      for (auto i : eligible_) {
        const double raw = accelerated_
                               ? accelerated_workspace_->values[scalar_index++]
                               : field_->value(xyz_.data() + 3 * i, workspace_);
        const double value = raw - radii_[i];
        ++out.environment_checks;
        if (!std::isfinite(value)) {
          out.unknown = true;
          break;
        }
        if (value < out.environment.distance ||
            (value == out.environment.distance &&
             ids_[i] < out.environment.a)) {
          out.environment.distance = value;
          out.environment.a = ids_[i];
          winner = i;
          out.field_value = raw;
          out.sphere_radius = radii_[i];
          for (int d = 0; d < 3; ++d)
            out.center[d] = xyz_[3 * i + d];
        }
      }
    if (!sampled_ && !out.unknown) {
      const float *center = xyz_.data() + 3 * winner;
      const auto sample =
          accelerated_
              ? accelerated_->gradient({center[0], center[1], center[2]},
                                       workspace_.gradient,
                                       *accelerated_workspace_)
              : field_->gradient(center, workspace_);
      if (!std::isfinite(sample.value) || !std::isfinite(sample.gradient.x) ||
          !std::isfinite(sample.gradient.y) ||
          !std::isfinite(sample.gradient.z) ||
          (gradient_value_check_ && std::abs(sample.value - out.field_value) > 1e-12))
        throw std::runtime_error("Invalid active-sphere spatial gradient");
      out.spatial_gradient = {sample.gradient.x, sample.gradient.y,
                              sample.gradient.z};
      if (hard_bound_check_) {
        out.winning_hard_proxy =
            -field_->program->evaluate({center[0], center[1], center[2]},
                                      workspace_.value) -
            radii_[winner];
        out.winning_smoothing_gap =
            out.winning_hard_proxy + field_->value_offset_m - out.environment.distance;
        if (out.winning_smoothing_gap < -1e-12 ||
            out.winning_smoothing_gap > field_->smooth->errorBound() + 1e-12)
          throw std::runtime_error("Winning LSE scalar smoothing bound failed");
      }
      // The raw spatial derivative is the requested output. A zero gradient is
      // valid; do not turn it into a unit direction or invent a closest point.
      out.environment.valid =
          std::all_of(out.spatial_gradient.begin(), out.spatial_gradient.end(),
                      [](double x) { return std::isfinite(x); });
    }
    if (out.unknown) {
      out.environment.distance = NAN;
      out.environment.valid = false;
      out.band_status = 1;
    }
    const auto environment_done = Clock::now();
    const auto s = self_.query(xyz_, cfg_);
    out.self.distance = s.minimum_distance;
    out.self.a = s.distance_witness.sphere_a;
    out.self.b = s.distance_witness.sphere_b;
    out.self_checks = s.checks;
    if (s.status == 2 || !s.distance_complete ||
        !std::isfinite(s.minimum_distance))
      out.unknown = true;
    else {
      const auto ia = index_.at(out.self.a), ib = index_.at(out.self.b);
      double normal[3], norm = 0;
      for (int d = 0; d < 3; ++d) {
        normal[d] = double(xyz_[3 * ia + d]) - xyz_[3 * ib + d];
        norm += normal[d] * normal[d];
      }
      norm = std::sqrt(norm);
      out.self.valid = std::isfinite(norm) && norm > 0;
      if (out.self.valid)
        for (int d = 0; d < 3; ++d) {
          normal[d] /= norm;
          out.self.pa[d] = xyz_[3 * ia + d] - radii_[ia] * normal[d];
          out.self.pb[d] = xyz_[3 * ib + d] + radii_[ib] * normal[d];
        }
    }
    const auto done = Clock::now();
    out.update_seconds = seconds(start, updated);
    out.environment_seconds = seconds(updated, environment_done);
    out.self_seconds = seconds(environment_done, done);
    out.safe = !out.unknown &&
               out.environment.distance >= cfg_.distance_threshold &&
               out.self.distance >= cfg_.self_distance_threshold;
    return out;
  }
  H::RegionPruningStatistics query_statistics() const {
    return accelerated_workspace_ ? accelerated_workspace_->totals
                                  : H::RegionPruningStatistics{};
  }
  Json query_profile() const {
    return accelerated_workspace_ ? accelerated_->profile(*accelerated_workspace_) : Json::object();
  }
  void reset_statistics() {
    if (accelerated_workspace_) {
      accelerated_workspace_->totals = {};
      accelerated_workspace_->value_seconds=0;
      accelerated_workspace_->gradient_seconds=0;
      accelerated_workspace_->bounds_seconds=0;
      accelerated_workspace_->bound_statistics={};
    }
    if (sphere_search_)
      sphere_search_->reset_history();
    sphere_pruned_ = sphere_nodes_ = sphere_refinements_ = 0;
  }
  Json sphere_statistics() const {
    return {{"pruned_spheres", sphere_pruned_},
            {"bvh_node_visits", sphere_nodes_},
            {"checked_refinements", sphere_refinements_},
            {"enabled", bool(sphere_search_)}};
  }
  void warmup(const State &q) {
    self_.centers(q, xyz_);
    const auto i = eligible_.front();
    if (sampled_) {
      map_context_->query(xyz_,cfg_);float raw;double gradient[3];
      sampled_->sample(xyz_.data()+3*i,0,raw,gradient);
    } else if (accelerated_) {
      auto &w = *accelerated_workspace_;
      std::vector<H::Vec3> p{{xyz_[3 * i], xyz_[3 * i + 1], xyz_[3 * i + 2]}};
      std::vector<double> v(1);
      accelerated_->evaluate(p, v, w);
      accelerated_->gradient(p[0], workspace_.gradient, w);
    } else {
      field_->value(xyz_.data() + 3 * i, workspace_);
      field_->gradient(xyz_.data() + 3 * i, workspace_);
    }
    self_.query(xyz_, cfg_);
  }

private:
  method02::Context self_;
  const Field *field_=nullptr;
  std::vector<float> xyz_, radii_;
  shua_config_v1 cfg_;
  std::unordered_map<int64_t, std::size_t> index_;
  std::vector<std::size_t> eligible_;
  std::vector<int64_t> ids_;
  Field::Workspace workspace_;
  const AcceleratedQuery *accelerated_=nullptr;
  const method02::Field* sampled_=nullptr;
  std::unique_ptr<method02::Context> map_context_;
  std::unique_ptr<AcceleratedQuery::Workspace> accelerated_workspace_;
  std::unique_ptr<SphereMinimum> sphere_search_;
  uint64_t sphere_pruned_ = 0, sphere_nodes_ = 0, sphere_refinements_ = 0;
};
class Pool {
public:
  Pool(const CompiledModel &em, const CompiledModel &sm, const Field *field,
       const Json &model, const Json &request, const std::vector<State> &states,
       std::vector<Row> &out, const AcceleratedQuery *accelerated,
       const method02::Field *sampled = nullptr)
      : request_(request), states_(states), out_(out) {
    const unsigned n = request.at("threads");
    if (n != 8)
      throw std::runtime_error(
          "Formal and smoke query policy requires eight workers");
    for (unsigned i = 0; i < n; ++i)
      engines_.push_back(sampled
          ? std::make_unique<Worker>(em, sm, *sampled, model, request)
          : std::make_unique<Worker>(em, sm, *field, model, request, accelerated));
    timings_.resize(n);
    for (unsigned i = 0; i < n; ++i)
      threads_.emplace_back([this, i] { work(i); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    start_.notify_all();
    for (auto &t : threads_)
      t.join();
  }
  void warmup() {
    for (std::size_t i = 0; i < engines_.size(); ++i)
      engines_[i]->warmup(states_[i % states_.size()]);
  }
  double run() {
    const auto t = Clock::now();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_ = threads_.size();
      running_ = true;
    }
    start_.notify_all();
    {
      std::unique_lock<std::mutex> lock(mutex_);
      while (!done_.wait_for(lock, std::chrono::seconds(5),
                             [&] { return pending_ == 0; })) {
        lock.unlock();
        progress(t, false);
        lock.lock();
      }
    }
    const auto elapsed = seconds(t, Clock::now());
    if (exception_)
      std::rethrow_exception(exception_);
    progress(t, true);
    return elapsed;
  }
  Json timings() const {
    Json out = Json::array();
    for (const auto &v : timings_)
      for (const auto &b : v)
        out.push_back(b);
    return out;
  }
  Json query_profile() const {
    Json total=Json::object();
    for(const auto& e:engines_) {
      const auto profile=e->query_profile();
      for(const auto& item:profile.items())
        total[item.key()]=total.value(item.key(),0.)+item.value().get<double>();
    }
    return total;
  }
  H::RegionPruningStatistics query_statistics() const {
    H::RegionPruningStatistics total;
    for (const auto &e : engines_)
      total += e->query_statistics();
    return total;
  }
  void reset_statistics() {
    for (auto &e : engines_)
      e->reset_statistics();
  }
  Json sphere_statistics() const {
    Json out = Json::array();
    for (const auto &e : engines_)
      out.push_back(e->sphere_statistics());
    return out;
  }

private:
  void progress(const Clock::time_point &start, bool complete) {
    const auto count = completed_.load(std::memory_order_relaxed);
    const auto elapsed = seconds(start, Clock::now());
    Json state = {{"phase", complete ? "query_complete" : "query"},
                  {"completed", count}, {"total", states_.size()},
                  {"query_complete", complete}, {"threads", 8}, {"round", 1},
                  {"query_wall_seconds_so_far", elapsed},
                  {"states_per_second_so_far", elapsed > 0 ? count / elapsed : 0},
                  {"distance_error_acceptance_passed", nullptr}};
    const std::filesystem::path output =
        request_.at("output_directory").get<std::string>();
    write_json(output / "progress.json.tmp", state);
    std::filesystem::rename(output / "progress.json.tmp", output / "progress.json");
    std::cout << state.dump() << std::endl;
  }
  void work(std::size_t lane) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      start_.wait(lock, [&] { return stop_ || running_; });
      if (stop_)
        return;
    }
    try {
      const std::size_t batch = request_.at("batch_size");
      while (!failed_) {
        auto first = next_.fetch_add(batch);
        if (first >= states_.size())
          break;
        const auto end = std::min(states_.size(), first + batch);
        const auto t = Clock::now();
        for (auto i = first; i < end; ++i) {
          out_[i] = engines_[lane]->run(states_[i]);
          completed_.fetch_add(1, std::memory_order_relaxed);
        }
        timings_[lane].push_back({{"worker", lane},
                                  {"first", first},
                                  {"count", end - first},
                                  {"wall_seconds", seconds(t, Clock::now())}});
      }
    } catch (...) {
      failed_ = true;
      std::lock_guard<std::mutex> lock(mutex_);
      if (!exception_)
        exception_ = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (--pending_ == 0)
        done_.notify_one();
    }
    std::unique_lock<std::mutex> lock(mutex_);
    start_.wait(lock, [&] { return stop_; });
  }
  const Json &request_;
  const std::vector<State> &states_;
  std::vector<Row> &out_;
  std::vector<std::unique_ptr<Worker>> engines_;
  std::vector<std::thread> threads_;
  std::vector<std::vector<Json>> timings_;
  std::atomic<std::size_t> next_{0}, completed_{0};
  std::atomic<bool> failed_{false};
  std::mutex mutex_;
  std::condition_variable start_, done_;
  bool running_{false}, stop_{false};
  std::size_t pending_{0};
  std::exception_ptr exception_;
};
void csv_hit(std::ostream &csv, const Hit &hit) {
  csv << hit.distance << ',' << hit.a << ',' << hit.b << ',' << int(hit.valid);
  for (int d = 0; d < 3; ++d)
    csv << ',' << (hit.valid ? hit.pa[d] : NAN);
  for (int d = 0; d < 3; ++d)
    csv << ',' << (hit.valid ? hit.pb[d] : NAN);
}
} // namespace

int calibrate(const Json &request) {
  const std::filesystem::path cache=request.at("field_directory").get<std::string>();
  const auto cases=request.at("calibration_cases");
  if (cases.size()!=16 || request.at("threads")!=8)
    throw std::runtime_error("Calibration requires 8 training + 8 held-out states and eight workers");
  Field field(cache/"field.json");
  const auto model=read_json(cache/"model.json");
  const auto em=compile(model,"environment"),sm=compile(model,"self");
  const double initial_beta=field.smooth->beta();
  Json configuration=request;
  configuration["query_hard_bound_check"]=false;
  Json measurements=Json::array();
  const auto all_start=Clock::now();
  for (const auto &factor:request.at("calibration_beta_multipliers")) {
    const double beta=initial_beta*factor.get<double>();
    if (!(beta>0) || !std::isfinite(beta))
      throw std::runtime_error("Invalid calibration beta");
    field.smooth=std::make_unique<H::SmoothTree>(field.program,
        H::SmoothTreeOptions{beta,0,true,true,true,false});
    field.value_offset_m=0;
    AcceleratedQuery accelerated(field,configuration);
    std::vector<std::unique_ptr<Worker>> engines;
    for (int lane=0;lane<8;++lane)
      engines.push_back(std::make_unique<Worker>(em,sm,field,model,configuration,&accelerated));
    std::vector<Row> rows(cases.size());
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::exception_ptr error;
    std::atomic<std::size_t> next{0},completed{0};
    std::atomic<bool> failed{false};
    const auto start=Clock::now();
    std::cout<<Json({{"phase","calibration_beta_start"},{"beta_per_m",beta},
                    {"states",cases.size()},{"threads",8}}).dump()<<std::endl;
    for (int lane=0;lane<8;++lane) threads.emplace_back([&,lane] {
      try {
        while (!failed) {
          const auto i=next.fetch_add(1);
          if (i>=cases.size()) break;
          rows[i]=engines[lane]->run(cases[i].at("q_internal_rad").get<State>());
          const auto count=completed.fetch_add(1)+1;
          std::lock_guard<std::mutex> lock(mutex);
          const Json progress={{"phase","fcl_parameter_calibration"},{"beta_per_m",beta},
              {"completed",count},{"total",cases.size()},
              {"elapsed_seconds_this_beta",seconds(start,Clock::now())}};
          write_json(cache/"calibration_progress.json",progress);
          std::cout<<progress.dump()<<std::endl;
        }
      } catch (...) {
        failed=true;std::lock_guard<std::mutex> lock(mutex);
        if (!error) error=std::current_exception();
      }
    });
    for (auto &thread:threads) thread.join();
    if (error) std::rethrow_exception(error);
    Json values=Json::array();
    for (std::size_t i=0;i<cases.size();++i) {
      if (rows[i].unknown || !rows[i].environment.valid)
        throw std::runtime_error("Unknown/nonfinite calibration state");
      values.push_back({{"baseline_state_index",cases[i].at("baseline_state_index")},
          {"split",cases[i].at("split")},{"fcl_clearance_m",cases[i].at("fcl_clearance_m")},
          {"unshifted_lse_clearance_m",rows[i].environment.distance},
          {"winning_sphere_id",rows[i].environment.a},
          {"raw_spatial_gradient",rows[i].spatial_gradient}});
    }
    measurements.push_back({{"beta_per_m",beta},{"scalar_error_bound_m",field.smooth->errorBound()},
        {"calibration_wall_seconds",seconds(start,Clock::now())},
        {"cases",values},{"region_cache",accelerated.cache_statistics()}});
    write_json(cache/"calibration_measurements.json",{{"complete",false},{"candidates",measurements}});
  }
  write_json(cache/"calibration_measurements.json",{{"complete",true},{"threads",8},
      {"formal_trajectory_evaluation",false},{"candidates",measurements},
      {"calibration_elapsed_seconds",seconds(all_start,Clock::now())},
      {"timing_scope","Parameter fitting only; eight workers, one traversal per beta; not a query benchmark"}});
  return 0;
}

int benchmark(const Json &request) {
  const std::filesystem::path
      out = request.at("output_directory").get<std::string>(),
      cache = request.at("field_directory").get<std::string>();
  if (request.at("repeats") != 1)
    throw std::runtime_error("Only one query round is supported");
  const auto load = Clock::now();
  const auto states =
      load_states(request.at("states_binary").get<std::string>(),
                  request.at("state_count"));
  std::vector<Row> rows(states.size());
  const auto input_seconds = seconds(load, Clock::now());
  const auto t = Clock::now();
  const bool sampled=request.value("query_representation",std::string{})=="sampled_lse_trilinear";
  std::unique_ptr<Field> field;
  std::unique_ptr<method02::Field> grid;
  if(sampled) {
    grid=std::make_unique<method02::Field>(cache/"field.json");
    if(grid->metadata.at("field_kind")!="sampled_lse_trilinear") throw std::runtime_error("Wrong sampled field kind");
    if(request.value("whole_dataset_evaluation",false) && !grid->metadata.at("whole_dataset_field").get<bool>())
      throw std::runtime_error("Formal evaluation requires complete query domain");
  } else field=std::make_unique<Field>(cache/"field.json");
  const auto model = read_json(cache / "model.json");
  const auto em = compile(model, "environment"), sm = compile(model, "self");
  std::unique_ptr<AcceleratedQuery> accelerated;
  if (!sampled && request.value("query_acceleration_enabled", true))
    accelerated = std::make_unique<AcceleratedQuery>(*field, request);
  Pool pool(em, sm, field.get(), model, request, states, rows, accelerated.get(), grid.get());
  const auto init_seconds = seconds(t, Clock::now());
  const auto warm = Clock::now();
  if(accelerated) accelerated->persistence_enabled(false);
  pool.warmup();
  const auto warm_seconds = seconds(warm, Clock::now());
  const auto warmup_cache =
      accelerated ? accelerated->cache_statistics() : Json();
  if (accelerated)
    accelerated->clear_cache();
  if(accelerated) accelerated->persistence_enabled(true);
  pool.reset_statistics();
  std::cout << Json({{"phase", "query"},
                     {"round", 1},
                     {"states", states.size()},
                     {"threads", 8}})
                   .dump()
            << std::endl;
  const auto query_seconds = pool.run();
  std::size_t safe = 0, unsafe = 0, unknown = 0, invalid_environment = 0,
              invalid_self = 0;
  uint64_t ec = 0, sc = 0;
  double update = 0, environment = 0, self = 0;
  for (const auto &r : rows) {
    if (r.unknown)
      ++unknown;
    else if (r.safe)
      ++safe;
    else
      ++unsafe;
    invalid_environment += !r.environment.valid;
    invalid_self += !r.self.valid;
    ec += r.environment_checks;
    sc += r.self_checks;
    update += r.update_seconds;
    environment += r.environment_seconds;
    self += r.self_seconds;
  }
  const auto writing = Clock::now();
  std::ofstream csv(out / "results.csv");
  csv.exceptions(std::ios::badbit | std::ios::failbit);
  csv << std::setprecision(17);
  csv << "state_index,baseline_state_index,safe,unknown,winning_sphere_id,"
         "sphere_radius_m,query_x_m,query_y_m,query_z_m,function_value_m,"
         "gradient_x,gradient_y,gradient_z,function_gradient_valid,environment_"
         "proxy_m,environment_barrier_m,winning_hard_proxy_m,winning_smoothing_"
         "gap_m,self_distance_m,self_a,self_b,self_witness_valid,self_ax,self_"
         "ay,self_az,self_bx,self_by,self_bz\n";
  const auto indices =
      request.at("baseline_state_indices").get<std::vector<std::size_t>>();
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto &r = rows[i];
    csv << i << ',' << (indices.empty() ? i : indices.at(i)) << ','
        << int(r.safe) << ',' << int(r.unknown) << ',' << r.environment.a << ','
        << r.sphere_radius;
    for (double x : r.center)
      csv << ',' << x;
    csv << ',' << r.field_value;
    for (double x : r.spatial_gradient)
      csv << ',' << x;
    csv << ',' << int(r.environment.valid) << ',' << r.environment.distance
        << ','
        << (r.environment.distance -
            request.at("environment_margin_m").get<double>())
        << ',' << r.winning_hard_proxy << ',' << r.winning_smoothing_gap << ',';
    csv_hit(csv, r.self);
    csv << '\n';
  }
  csv.close();
  write_json(out / "batch_timings.json",
             Json::array({{{"round", 1}, {"batches", pool.timings()}}}));
  const auto output_seconds = seconds(writing, Clock::now());
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  Json summary = {
      {"complete", false},
      {"method_id", "method_04_lse"},
      {"query_complete", true},
      {"validation_pending", request.value("error_validation_enabled",true)},
      {"backend",
       "Native biased LSE DAG values; shared calibrated SHUA FK and sphere "
       "self queries; raw spatial derivatives; no link smooth-min"},
      {"states", states.size()},
      {"threads", 8},
      {"batch_size", request.at("batch_size")},
      {"query_rounds",
       Json::array({{{"round", 1}, {"wall_seconds", query_seconds}}})},
      {"query_wall_seconds", query_seconds},
      {"states_per_second", states.size() / query_seconds},
      {"amortized_seconds_per_state", query_seconds / states.size()},
      {"safe", safe},
      {"unsafe", unsafe},
      {"unknown", unknown},
      {"invalid_function_gradients", invalid_environment},
      {"invalid_self_witnesses", invalid_self},
      {"environment_field_checks", ec},
      {"self_sphere_checks", sc},
      {"input_binary_read_seconds", input_seconds},
      {"scene_initialization_seconds", init_seconds},
      {"warmup_seconds", warm_seconds},
      {"output_write_seconds", output_seconds},
      {"peak_process_rss_bytes", usage.ru_maxrss * 1024ull},
      {"profile_worker_seconds_sum",
       {{"joint_fk_and_centers", update},
        {"environment_field_and_witness", environment},
        {"self_distance_and_witness", self}}},
      {"environment_margin_m", request.at("environment_margin_m")},
      {"self_margin_m", request.at("self_margin_m")},
      {"field", sampled ? grid->metadata : field->metadata},
      {"preparation", read_json(cache / "preflight.json")},
      {"environment_evaluation",
       "all_1037_function_values; raw spatial gradient for the hard-min active "
       "sphere only"},
      {"output_contract",
       "global_minimum_proxy_and_active_sphere_spatial_gradient"},
      {"gradient_scope",
       "Raw partial derivatives of the LSE field with respect to world x/y/z; "
       "zero gradient valid; no environment closest-point reconstruction"},
      {"value_kind", "smooth_clearance_proxy_not_euclidean_sdf"},
      {"numeric_scope",
       "Same FP64 calibrated FK, FP32 sphere centers/radii and self kernel; "
       "FP64 LSE values and raw spatial derivatives at the shared FP32 sphere "
       "centers; >=threshold convention"},
      {"timing_note",
       "One eight-worker traversal includes dispatch, FK, center transforms, "
       "both geometry channels, scalar sphere queries, active-sphere raw "
       "spatial gradient, configured diagnostics/refinement and result-buffer writes. Build, "
       "preparation, context setup, warmup, verification and output separate. "
       "Worker sums are not wall time. Progress logging included."}};
  summary["query_acceleration_enabled"] = bool(accelerated);
  summary["query_hard_bound_check"] = request.value("query_hard_bound_check",true);
  summary["query_exact_refinement"] = request.value("query_exact_refinement",true);
  summary["query_gradient_value_check"] = request.value("query_gradient_value_check",true);
  summary["tie_scope"] = request.value("query_exact_refinement",true)
      ? "Near-minimum candidates recomputed with original scalar kernel"
      : "Minimum of accelerated floating-point values; equal computed values use lowest sphere ID; no original-kernel tie refinement";
  summary["warmup_region_cache"] = warmup_cache;
  summary["region_cache_reset_after_warmup"] = bool(accelerated);
  summary["warmup_scope"] =
      "One eligible sphere and the shared FK/self channel per worker; regional "
      "cache cleared before the timed traversal";
  if (accelerated) {
    summary["query_acceleration_statistics"] =
        AcceleratedQuery::statistics(pool.query_statistics());
    summary["query_region_cache"] = accelerated->cache_statistics();
    summary["query_profile_worker_seconds_sum"]=pool.query_profile();
    summary["query_profile_scope"]="Worker elapsed sums, not wall time; plan build/wait/disk work is included in value or gradient time and must not be added again";
  }
  summary["sphere_pruning_statistics"] = pool.sphere_statistics();
  summary["environment_evaluation"] =
      "Lipschitz sphere BVH and cached function samples; computed hard-min result "
      "with deterministic sphere-ID ties; active-sphere spatial gradient only";
  if(sampled) {
    summary["implementation_id"]="method_04_lse_sampled";
    summary["query_representation"]="sampled_lse_trilinear";
    summary["backend"]="Pre-sampled LSE FP32 nodes; same SHUA trilinear/AVX2 and nearest-node filter as method03; calibrated FK and sphere self kernel";
    summary["gradient_scope"]=grid->metadata.at("gradient_scope");
    summary["numeric_scope"]="Same FP32 centers/radii and trilinear value/gradient kernel as method03; LSE nodes, no TSDF distance reuse or truncation";
    summary["environment_evaluation"]="Shared SHUA grid hard-min over 1037 eligible spheres; derivative of interpolant at the active sphere";
    summary["analytic_dag_loaded"]=false;
    summary["query_hard_bound_check"]=false;summary["query_exact_refinement"]=false;
    summary["query_gradient_value_check"]=false;
    summary["tie_scope"]="Shared SHUA grid kernel tie convention";
    summary["warmup_scope"]="One state query and shared self channel per worker; grid pages remain warm";
  }
  write_json(out / "summary.json", summary);
  std::cout << Json({{"phase", "complete"},
                     {"query_wall_seconds", query_seconds},
                     {"states", states.size()},
                     {"unknown", unknown}})
                   .dump()
            << std::endl;
  // Preserve Unknown rows and continue independent checks; the runner
  // determines acceptance.
  return 0;
}

int verify(const Json &request) {
  const std::filesystem::path
      out = request.at("output_directory").get<std::string>(),
      cache = request.at("field_directory").get<std::string>();
  const auto started = Clock::now();
  const auto model = read_json(cache / "model.json");
  Field field(cache / "field.json");
  const auto em = compile(model, "environment"), sm = compile(model, "self");
  std::unique_ptr<AcceleratedQuery> accelerated;
  if (request.value("query_acceleration_enabled", true))
    accelerated = std::make_unique<AcceleratedQuery>(field, request);
  Worker worker(em, sm, field, model, request, accelerated.get());
  const auto baseline =
      read_json(request.at("baseline_request").get<std::string>());
  method01::Scene reference(baseline);
  const auto states =
      load_states(request.at("states_binary").get<std::string>(),
                  request.at("state_count"));
  const double emargin = request.value("reference_environment_margin_m", .012),
               smargin = request.at("self_margin_m");
  double env_max = 0, self_max = 0, env_sum = 0, env_squared = 0,
         gradient_error_max = 0, formula_error_max = 0;
  std::size_t mismatches = 0, false_safe = 0;
  Json cases = Json::array();
  std::size_t unknown = 0, underestimate_violations = 0;
  double min_underestimate = INFINITY, max_underestimate = -INFINITY;
  const auto baseline_indices =
      request.at("baseline_state_indices").get<std::vector<std::size_t>>();
  for (auto value : request.at("validation_indices")) {
    const auto i = value.get<std::size_t>();
    const auto actual = worker.run(states.at(i));
    auto exact = reference.query(states.at(i), false);
    if (!field.metadata.at("whole_scene_geometry").get<bool>()) {
      double best = INFINITY;
      const auto &pieces = reference.engine().pieces();
      const auto chosen =
          field.metadata.at("source_part_ids").get<std::vector<std::string>>();
      for (const auto &p : pieces)
        if (p.moving && p.group.find("/base_link") == std::string::npos)
          for (const auto &fixed : pieces)
            if (!fixed.moving && std::find(chosen.begin(), chosen.end(),
                                           fixed.id) != chosen.end()) {
              fcl::DistanceRequestd req;
              req.enable_signed_distance = true;
              req.enable_nearest_points = true;
              req.gjk_solver_type = fcl::GST_LIBCCD;
              fcl::DistanceResultd result;
              fcl::distance(p.fcl, fixed.fcl, req, result);
              if (!std::isfinite(result.min_distance) ||
                  result.min_distance == std::numeric_limits<double>::max())
                throw std::runtime_error("Invalid subset FCL distance");
              best = std::min(best, result.min_distance);
            }
      if (!std::isfinite(best))
        throw std::runtime_error("No selected subset FCL geometry");
      exact.environment.distance = best;
      exact.safe = best >= emargin && exact.self.distance >= smargin;
    }
    const H::Vec3 point{actual.center[0], actual.center[1], actual.center[2]};
    auto scalar_work = field.smooth->makeValueWorkspace();
    const double scalar_value = field.checked_value(point, scalar_work);
    const double value_error = std::abs(scalar_value - actual.field_value);
    formula_error_max = std::max(formula_error_max, value_error);
    const double step = std::min(1e-7, 1e-3 / field.smooth->beta());
    double gradient_error = 0;
    for (int d = 0; d < 3; ++d) {
      auto left = point, right = point;
      double *lp[] = {&left.x, &left.y, &left.z};
      double *rp[] = {&right.x, &right.y, &right.z};
      *lp[d] -= step;
      *rp[d] += step;
      const double numeric = (field.checked_value(right, scalar_work) -
                              field.checked_value(left, scalar_work)) /
                             (2 * step);
      gradient_error = std::max(gradient_error,
                                std::abs(numeric - actual.spatial_gradient[d]));
    }
    gradient_error_max = std::max(gradient_error_max, gradient_error);
    if (!std::isfinite(gradient_error) || !actual.environment.valid)
      throw std::runtime_error("Invalid spatial gradient in validation");
    const auto e = std::abs(actual.environment.distance -
                            exact.environment.distance),
               s = std::abs(actual.self.distance - exact.self.distance);
    if (actual.unknown || !std::isfinite(e) || !std::isfinite(s)) {
      ++unknown;
      cases.push_back({{"state_index", i},
                       {"unknown", true},
                       {"band_status", actual.band_status}});
      continue;
    }
    env_max = std::max(env_max, e);
    self_max = std::max(self_max, s);
    env_sum += e;
    env_squared += e * e;
    const double underestimate =
        exact.environment.distance - actual.environment.distance;
    min_underestimate = std::min(min_underestimate, underestimate);
    max_underestimate = std::max(max_underestimate, underestimate);
    const double tol = request.value("environment_error_roundoff_m", 2e-7);
    underestimate_violations +=
        underestimate <
            request.value("environment_underestimate_min_m", 0.) - tol ||
        underestimate >
            request.value("environment_underestimate_max_m", .006) + tol;
    const bool mismatch = actual.safe != exact.safe;
    mismatches += mismatch;
    false_safe += actual.safe && !exact.safe;
    cases.push_back(
        {{"state_index", i},
         {"baseline_state_index",
          baseline_indices.empty() ? i : baseline_indices.at(i)},
         {"environment_fcl_m", exact.environment.distance},
         {"environment_lse_proxy_m", actual.environment.distance},
         {"self_fcl_m", exact.self.distance},
         {"function_value_m", actual.field_value},
         {"spatial_gradient", actual.spatial_gradient},
         {"gradient_finite_difference_max_abs_error", gradient_error},
         {"scalar_gradient_value_error_m", value_error},
         {"self_shua_m", actual.self.distance},
         {"fcl_safe", exact.safe},
         {"lse_safe", actual.safe},
         {"environment_error_m", e},
         {"environment_underestimate_m", underestimate},
         {"self_error_m", s}});
  }
  const bool function_passed =
      unknown == 0 &&
      formula_error_max <=
          request.at("function_validation_abs_tolerance").get<double>() &&
      gradient_error_max <=
          request.at("gradient_validation_abs_tolerance").get<double>() &&
      self_max <= request.at("validation_max_self_abs_error_m").get<double>();
  const bool passed = function_passed && underestimate_violations == 0;
  const auto n = cases.size();
  const auto valid = n - unknown;
  Json report = {
      {"passed", passed},
      {"function_gradient_passed", function_passed},
      {"distance_error_acceptance_passed",
       unknown == 0 && underestimate_violations == 0},
      {"environment_underestimate_violations", underestimate_violations},
      {"environment_underestimate_min_m", min_underestimate},
      {"environment_underestimate_max_m", max_underestimate},
      {"reference_environment_margin_m", emargin},
      {"lse_environment_margin_m", request.at("environment_margin_m")},
      {"acceptance_contract",
       "raw_function_gradient_and_FCL_minus_LSE_in_0_to_6mm"},
      {"environment_euclidean_error_used_for_acceptance", true},
      {"gradient_finite_difference_max_abs_error", gradient_error_max},
      {"scalar_gradient_value_max_abs_error_m", formula_error_max},
      {"euclidean_diagnostic_within_previous_budget",
       env_max <=
           request.at("validation_max_environment_abs_error_m").get<double>()},
      {"validation_complete", true},
      {"states_checked", n},
      {"unknown", unknown},
      {"environment_max_abs_error_m", env_max},
      {"environment_mean_abs_error_m", valid ? env_sum / valid : 0.},
      {"environment_rmse_m", valid ? std::sqrt(env_squared / valid) : 0.},
      {"self_max_abs_error_m", self_max},
      {"label_mismatches", mismatches},
      {"false_safe_in_sample", false_safe},
      {"environment_margin_m", emargin},
      {"self_margin_m", smargin},
      {"thresholds_relaxed", false},
      {"verification_seconds", seconds(started, Clock::now())},
      {"cases", cases},
      {"scope", "Acceptance: function/gradient correctness AND signed FCL "
                "minus LSE in [0,6]mm. Label comparison explicitly uses FCL "
                "12mm and LSE 6mm, and does not isolate approximation error."}};
  write_json(out / "validation.json", report);
  std::cout << Json({{"phase", "validation_complete"},
                     {"passed", passed},
                     {"environment_max_error_m", env_max},
                     {"self_max_error_m", self_max},
                     {"mismatches", mismatches}})
                   .dump()
            << std::endl;
  return 0;
}
} // namespace method04
