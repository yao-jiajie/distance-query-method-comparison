#include "accelerated_query.h"
#include <atomic>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sys/resource.h>
#include <thread>

namespace method04 {
namespace {
H::RegionPruningOptions options(const Json &q) {
  H::RegionPruningOptions o;
  o.stream_builders=q.value("sample_plan_builders",2u);
  o.stream_retained_error=q.value("sample_tail_retained_error",true);
  o.stream_tail_shortcuts=q.value("sample_tail_shortcuts",true);
  o.stream_tail_retries=q.value("sample_tail_budget_retries",0u);
  o.stream_cse=q.value("sample_common_subexpressions",false);
  o.stream_coordinate_reuse=q.value("sample_coordinate_reuse",false);
  o.stream_cse_max_nodes=q.value("sample_cse_max_nodes",std::size_t{250000});
  o.stream_cse_scratch_bytes=q.value("sample_cse_scratch_bytes",std::size_t{32*1024*1024});
  o.bulk_points=q.value("sample_bulk_points",32u);
  o.bulk_specialized=q.value("sample_specialized_ops",true);
  o.bulk_jit=q.value("sample_bulk_jit",false);
  o.bulk_jit_min_points=q.value("sample_bulk_jit_min_points",std::size_t{4096});
  o.bulk_jit_max_nodes=q.value("sample_bulk_jit_max_nodes",std::size_t{65536});
  o.cell_size = q.value("query_region_cell_size_m", .05);
  o.cache_capacity = q.value("query_region_cache_entries", std::size_t{4096});
  o.cache_byte_budget =
      q.value("query_region_cache_bytes", std::size_t{256 * 1024 * 1024});
  o.max_plan_bytes =
      q.value("query_region_max_plan_bytes", std::size_t{32 * 1024 * 1024});
  o.hierarchy_levels = q.value("query_region_hierarchy_levels", 2u);
  o.min_region_queries = q.value("query_region_min_queries", std::size_t{32});
  o.compact = q.value("query_compact_tape", true);
  o.simd = q.value("query_avx2", true);
  o.jit = q.value("query_jit", true);
  o.jit_min_calls = q.value("query_jit_min_calls", std::size_t{512});
  o.jit_max_nodes = q.value("query_jit_max_nodes", std::size_t{2048});
  o.persistent_directory=q.value("query_plan_cache_directory",std::string{});
  o.persistent_identity=q.value("query_plan_cache_identity",std::string{});
  o.persistent_byte_budget=q.value("query_plan_disk_bytes",std::size_t{256*1024*1024});
  return o;
}
bool finite(const H::Vec3 &p) {
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}
template <class Function> double parallel_eight(Function &&fn) {
  std::exception_ptr error;
  std::mutex mutex;
  std::vector<std::thread> threads;
  const auto t = Clock::now();
  for (unsigned lane = 0; lane < 8; ++lane)
    threads.emplace_back([&, lane] {
      try {
        fn(lane);
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!error)
          error = std::current_exception();
      }
    });
  for (auto &thread : threads)
    thread.join();
  if (error)
    std::rethrow_exception(error);
  return seconds(t, Clock::now());
}
} // namespace
AcceleratedQuery::AcceleratedQuery(const Field &field, const Json &q)
    : fast_(field.program, H::SmoothTreeOptions{field.smooth->beta(), 0, true,
                                                true, true, false, true}),
      checked_(*field.smooth), regions_(fast_, options(q)),
      regional_(q.value("query_regional_pruning", true)),
      trusted_math_(field.trusted_query_arithmetic), options_(options(q)),
      value_offset_m_(field.value_offset_m) {
  if(q.value("query_spatial_bounds",false) && trusted_math_)
    bounds_=std::make_unique<SpatialBounds>(
        q.value("query_bound_cell_size_m",.02),field.smooth->lipschitzBound()*(1+1e-12),
        q.value("query_sphere_bound_roundoff_m",1e-8),
        q.value("query_bound_cache_bytes",std::size_t{16*1024*1024}));
}
std::unique_ptr<AcceleratedQuery::Workspace>
AcceleratedQuery::workspace() const {
  return std::make_unique<Workspace>(fast_, regions_);
}
void AcceleratedQuery::evaluate(const std::vector<H::Vec3> &points,
                                std::vector<double> &values,
                                Workspace &w) const {
  const auto started=Clock::now();
  for (const auto &p : points)
    if (!finite(p))
      throw std::invalid_argument("Nonfinite LSE query point");
  bool safe = trusted_math_ && fast_.checkedZeroKernelActive();
  for (const auto &p : points)
    safe =
        safe && std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)}) <= 1e6;
  if (!safe) {
    checked_.evaluateBatch(points, values, w.batch);
    w.totals.fallback_queries += points.size();
    w.totals.queries += points.size();
    w.totals.scalar_queries += points.size();
    w.totals.full_node_visits += points.size() * fast_.nodeCount();
    w.totals.node_visits += points.size() * fast_.nodeCount();
  } else if (regional_) {
    regions_.evaluateBatch(points, values, w.batch, w.regional);
    w.totals += w.regional.statistics;
  } else {
    fast_.evaluateTrustedBatch(points, values, w.batch);
    w.totals.queries += points.size();
    w.totals.scalar_queries += points.size();
    w.totals.full_node_visits += points.size() * fast_.nodeCount();
    w.totals.node_visits += points.size() * fast_.nodeCount();
  }
  for (double &value : values) {
    value += value_offset_m_;
    if (!std::isfinite(value))
      throw std::runtime_error("Nonfinite accelerated LSE value");
  }
  if(bounds_) bounds_->record(points,values);
  w.value_seconds+=seconds(started,Clock::now());
}
H::ValueGradient
AcceleratedQuery::gradient(const H::Vec3 &p,
                           std::vector<H::ValueGradient> &values,
                           Workspace &w) const {
  const auto started=Clock::now();
  if (!finite(p))
    throw std::invalid_argument("Nonfinite LSE gradient point");
  H::ValueGradient result;
  const bool safe =
      trusted_math_ && fast_.checkedZeroKernelActive() &&
      std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)}) <= 1e6;
  if (!safe) {
    result = checked_.evaluateWithGradient(p, values);
    ++w.totals.fallback_queries;
  } else if (regional_) {
    result = regions_.evaluateWithGradient(p, values, w.regional);
    w.totals += w.regional.statistics;
  } else
    result = fast_.evaluateWithGradient(p, values);
  result.value += value_offset_m_;
  if (!std::isfinite(result.value) || !finite(result.gradient))
    throw std::runtime_error("Nonfinite accelerated LSE spatial derivative");
  w.gradient_seconds+=seconds(started,Clock::now());
  return result;
}
AcceleratedQuery::RegionSession AcceleratedQuery::prepare_region(
    const H::Vec3& lo,const H::Vec3& hi,double budget,const RegionSession* parent,bool compile) const {
  return regions_.prepareRegion(lo,hi,budget,parent,compile);
}
void AcceleratedQuery::evaluate_region(const std::vector<H::Vec3>& points,
    std::vector<double>& values,Workspace& work,const RegionSession& region) const {
  const auto start=Clock::now();
  regions_.evaluateRegionBatch(points,values,work.batch,work.regional,region);
  work.totals+=work.regional.statistics;
  for(double& value:values) {
    value+=value_offset_m_;
    if(!std::isfinite(value)) throw std::runtime_error("Nonfinite streaming LSE value");
  }
  work.value_seconds+=seconds(start,Clock::now());
}
void AcceleratedQuery::lower_bounds(const std::vector<H::Vec3>& points, Workspace& w) const {
  const auto started=Clock::now();
  w.lower.clear();
  if(bounds_) {
    const auto s=bounds_->lower_bounds(points,w.lower);
    w.bound_statistics.points+=s.points;w.bound_statistics.hits+=s.hits;
    w.bound_statistics.samples+=s.samples;
  }
  w.bounds_seconds+=seconds(started,Clock::now());
}
Json AcceleratedQuery::profile(const Workspace& w) const {
  return {{"value_evaluation_including_plan_work",w.value_seconds},
      {"active_gradient_including_plan_work",w.gradient_seconds},
      {"spatial_bound_lookup",w.bounds_seconds},
      {"spatial_bound_points",w.bound_statistics.points},
      {"spatial_bound_hits",w.bound_statistics.hits},
      {"spatial_bound_sample_checks",w.bound_statistics.samples}};
}
Json AcceleratedQuery::cache_statistics() const {
  const auto c = regions_.cacheStatistics();
  const auto builders=regions_.builderStatistics();
  Json result={{"stream_builder_limit",builders[0]},{"stream_builder_peak_active",builders[1]},
          {"common_subexpressions",options_.stream_cse},{"cse_max_nodes",options_.stream_cse_max_nodes},
          {"coordinate_reuse",options_.stream_coordinate_reuse},
          {"cse_scratch_bytes",options_.stream_cse_scratch_bytes},
          {"tail_retained_error",options_.stream_retained_error},
          {"tail_shortcuts",options_.stream_tail_shortcuts},
          {"tail_budget_retries",options_.stream_tail_retries},
          {"bulk_points",options_.bulk_points},{"bulk_specialized_ops",options_.bulk_specialized},
          {"bulk_jit_enabled",options_.bulk_jit},{"bulk_jit_compiled",c.bulk_jit_compiled},
          {"bulk_jit_min_points",options_.bulk_jit_min_points},{"bulk_jit_max_nodes",options_.bulk_jit_max_nodes},
          {"bulk_jit_resident_bytes",c.bulk_jit_resident_bytes},{"bulk_jit_peak_bytes",c.bulk_jit_peak_bytes},
          {"bulk_jit_peak_active",c.bulk_jit_peak_active},{"bulk_jit_failures",c.bulk_jit_failures},
          {"bulk_jit_skipped",c.bulk_jit_skipped},{"bulk_jit_compile_seconds",c.bulk_jit_compile_seconds},
          {"stream_builder_scratch_bytes",builders[2]},
          {"shared_across_outer_workers", true},
          {"inner_workers_per_outer_worker", 1},
          {"cell_size_m", options_.cell_size},
          {"byte_budget", options_.cache_byte_budget},
          {"max_plan_bytes", options_.max_plan_bytes},
          {"trusted_arithmetic_eligible", trusted_math_},
          {"hierarchy_levels", options_.hierarchy_levels},
          {"builder_scratch_bytes", fast_.nodeCount() * 24},
          {"regional_metadata_bytes", fast_.nodeCount() * 20},
          {"resident_bytes", c.resident_bytes},
          {"peak_resident_bytes", c.peak_resident_bytes},
          {"entries", c.entries},
          {"deferred_entries", c.deferred_entries},
          {"minimum_region_queries", options_.min_region_queries},
          {"compact_plans", c.compact_plans},
          {"compact_node_count", c.compact_nodes},
          {"compact_value_slots", c.compact_slots},
          {"compact_resident_bytes",c.compact_resident_bytes},
          {"compact_byte_budget",options_.cache_byte_budget/4},
          {"simd_available", H::LocalTape::simd_available()},
          {"simd_groups", c.simd_groups},
          {"jit_kernels", c.jit_kernels},
          {"jit_calls", c.jit_calls},
          {"jit_bytes", c.jit_bytes},
          {"jit_failures", c.jit_failures},
          {"jit_compile_seconds", c.jit_compile_seconds},
          {"disk_hits",c.disk_hits},{"disk_misses",c.disk_misses},
          {"disk_writes",c.disk_writes},{"disk_rejections",c.disk_rejections},
          {"disk_io_worker_seconds_sum",c.disk_io_seconds},
          {"disk_initial_bytes",c.disk_initial_bytes},{"disk_initial_files",c.disk_initial_files},
          {"persistent_directory",options_.persistent_directory},
          {"persistent_identity",options_.persistent_identity},
          {"evictions", c.evictions},
          {"scope", "Capacity-accounted resident plan data and entry "
                    "allowance; active batch references, worker arrays and "
                    "single plan-builder scratch are separate"}};
  if(bounds_) {
    const auto s=bounds_->statistics();
    result["spatial_bound_cache"]={{"enabled",true},{"cells",s[0]},
        {"charged_bytes",s[1]},{"evictions",s[2]}};
  } else result["spatial_bound_cache"]={{"enabled",false}};
  return result;
}
Json AcceleratedQuery::statistics(const H::RegionPruningStatistics &s) {
  return {{"queries", s.queries},
          {"cse_saved_node_visits",s.cse_saved_node_visits},
          {"coordinate_reused_node_visits",s.coordinate_reused_node_visits},
          {"coordinate_reused_edge_visits",s.coordinate_reused_edge_visits},
          {"tail_selection_passes",s.tail_selection_passes},
          {"tail_exp_calls",s.tail_exp_calls},
          {"tail_exp_underflow_shortcuts",s.tail_exp_underflow_shortcuts},
          {"tail_log1p_calls",s.tail_log1p_calls},
          {"tail_log1p_identity_shortcuts",s.tail_log1p_identity_shortcuts},
          {"tail_zero_quotient_shortcuts",s.tail_zero_quotient_shortcuts},
          {"tail_retry_accepts",s.tail_retry_accepts},{"tail_retry_rejects",s.tail_retry_rejects},
          {"tail_candidates",s.tail_candidates},{"tail_interval_overlaps",s.tail_interval_overlaps},
          {"tail_initial_budget_rejects",s.tail_initial_budget_rejects},
          {"tail_selected_budget_rejects",s.tail_selected_budget_rejects},
          {"scalar_queries", s.scalar_queries},
          {"full_node_visits", s.full_node_visits},
          {"node_visits", s.node_visits},
          {"edge_visits", s.edge_visits},
          {"bounds_node_visits", s.bounds_node_visits},
          {"bounds_edge_visits", s.bounds_edge_visits},
          {"region_builds", s.region_builds},
          {"region_cache_hits", s.region_cache_hits},
          {"within_batch_plan_reuses", s.within_batch_plan_reuses},
          {"pruned_child_references", s.pruned_child_references},
          {"fallback_queries", s.fallback_queries},
          {"deferred_plan_queries", s.deferred_plan_queries},
          {"ancestor_plan_reuses",s.ancestor_plan_reuses},
          {"compact_queries", s.compact_queries},
          {"simd_groups",s.simd_groups},
          {"bulk_points",s.bulk_points},{"bulk_jit_points",s.bulk_jit_points},
          {"bulk_exp_vector_calls",s.exp_groups},{"bulk_log_vector_calls",s.log_groups},
          {"plan_build_worker_seconds_sum", s.plan_build_seconds},
          {"plan_reduction_worker_seconds_sum", s.plan_reduction_seconds},
          {"plan_compact_worker_seconds_sum", s.plan_compact_seconds},
          {"plan_wait_worker_seconds_sum", s.plan_build_wait_seconds}};
}

int acceleration_check(const Json &q) {
  const std::filesystem::path out = q.at("output_directory").get<std::string>(),
                              file = q.at("query_points_binary")
                                         .get<std::string>();
  const auto bytes = std::filesystem::file_size(file);
  if (bytes == 0 || bytes % 24 || bytes / 24 > 4096)
    throw std::runtime_error(
        "Acceleration check requires 1..4096 Float64 XYZ points");
  std::vector<H::Vec3> points(bytes / 24);
  {
    std::ifstream in(file, std::ios::binary);
    in.read(reinterpret_cast<char *>(points.data()), bytes);
    if (!in)
      throw std::runtime_error("Truncated point input");
  }
  for (const auto &p : points)
    if (!finite(p))
      throw std::runtime_error("Nonfinite check point");
  const auto t = Clock::now();
  Field field(
      std::filesystem::path(q.at("field_directory").get<std::string>()) /
      "field.json");
  AcceleratedQuery fast(field, q);
  std::vector<Field::Workspace> reference;
  std::vector<std::unique_ptr<AcceleratedQuery::Workspace>> work;
  for (int i = 0; i < 8; ++i) {
    reference.push_back(field.workspace());
    work.push_back(fast.workspace());
  }
  const auto init_seconds = seconds(t, Clock::now());
  std::vector<std::size_t> gradient_indices;
  for (std::size_t i = 0; i < std::min<std::size_t>(8, points.size()); ++i)
    gradient_indices.push_back(i);
  std::vector<double> expected(points.size()), actual(points.size());

  const auto baseline_scalar = parallel_eight([&](unsigned lane) {
    for (std::size_t i = lane; i < points.size(); i += 8)
      expected[i] = field.checked_value(points[i], reference[lane].value);
  });
  const auto accelerated_scalar = parallel_eight([&](unsigned lane) {
    std::vector<H::Vec3> input;
    for (std::size_t i = lane; i < points.size(); i += 8)
      input.push_back(points[i]);
    std::vector<double> output(input.size());
    fast.evaluate(input, output, *work[lane]);
    std::size_t j = 0;
    for (std::size_t i = lane; i < points.size(); i += 8)
      actual[i] = output[j++];
  });
  Json minimum_checks = Json::array();
  bool winner_ids_match = true;
  if (q.contains("query_point_sources")) {
    const auto sources =
        read_json(q.at("query_point_sources").get<std::string>());
    const auto &rows = sources.at("sources");
    if (sources.at("points").get<std::size_t>() != points.size() ||
        rows.size() != points.size())
      throw std::runtime_error("Point source count mismatch");
    struct Winner {
      double value{INFINITY};
      int64_t id{INT64_MAX};
      std::size_t index{0}, count{0};
    };
    std::map<std::size_t, std::pair<Winner, Winner>> minima;
    for (std::size_t i = 0; i < points.size(); ++i) {
      const auto state = rows[i].at("state_index").get<std::size_t>();
      const auto id = rows[i].at("sphere_id").get<int64_t>();
      const double radius = rows[i].at("radius_m").get<float>();
      if (!std::isfinite(radius) || radius <= 0)
        throw std::runtime_error("Invalid source radius");
      auto &pair = minima[state];
      for (auto item : {std::make_pair(&pair.first, expected[i] - radius),
                        std::make_pair(&pair.second, actual[i] - radius)}) {
        auto &w = *item.first;
        ++w.count;
        if (item.second < w.value || (item.second == w.value && id < w.id)) {
          w.value = item.second;
          w.id = id;
          w.index = i;
        }
      }
    }
    for (const auto &entry : minima) {
      const auto &pair = entry.second;
      winner_ids_match &= pair.first.id == pair.second.id;
      gradient_indices.push_back(pair.first.index);
      gradient_indices.push_back(pair.second.index);
      minimum_checks.push_back(
          {{"state_index", entry.first},
           {"sphere_points", pair.first.count},
           {"all_1037_environment_spheres", pair.first.count == 1037},
           {"reference_winning_sphere_id", pair.first.id},
           {"accelerated_winning_sphere_id", pair.second.id},
           {"reference_minimum_m", pair.first.value},
           {"accelerated_minimum_m", pair.second.value}});
    }
    std::sort(gradient_indices.begin(), gradient_indices.end());
    gradient_indices.erase(
        std::unique(gradient_indices.begin(), gradient_indices.end()),
        gradient_indices.end());
  }
  const auto gradients = gradient_indices.size();
  std::vector<H::ValueGradient> expected_g(gradients), actual_g(gradients);
  const auto baseline_gradient = parallel_eight([&](unsigned lane) {
    for (std::size_t i = lane; i < gradients; i += 8)
      expected_g[i] = field.checked_gradient(
          points[gradient_indices[i]], reference[lane].gradient);
  });
  const auto accelerated_gradient = parallel_eight([&](unsigned lane) {
    for (std::size_t i = lane; i < gradients; i += 8)
      actual_g[i] = fast.gradient(points[gradient_indices[i]],
                                  reference[lane].gradient, *work[lane]);
  });
  double value_error = 0, gradient_error = 0;
  for (std::size_t i = 0; i < points.size(); ++i)
    value_error = std::max(value_error, std::abs(expected[i] - actual[i]));
  for (std::size_t i = 0; i < gradients; ++i) {
    value_error = std::max(value_error,
                           std::abs(expected_g[i].value - actual_g[i].value));
    gradient_error =
        std::max({gradient_error,
                  std::abs(expected_g[i].gradient.x - actual_g[i].gradient.x),
                  std::abs(expected_g[i].gradient.y - actual_g[i].gradient.y),
                  std::abs(expected_g[i].gradient.z - actual_g[i].gradient.z)});
  }
  H::RegionPruningStatistics total;
  for (const auto &w : work)
    total += w->totals;
  const bool passed =
      winner_ids_match &&
      value_error <= q.value("function_validation_abs_tolerance", 1e-10) &&
      gradient_error <= q.value("gradient_validation_abs_tolerance", 5e-6);
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  Json report = {
      {"passed", passed},
      {"threads", 8},
      {"rounds_per_variant", 1},
      {"points", points.size()},
      {"gradient_points", gradients},
      {"gradient_point_indices", gradient_indices},
      {"active_sphere_checks", minimum_checks},
      {"active_sphere_ids_match", winner_ids_match},
      {"initialization_seconds", init_seconds},
      {"reference_scalar_wall_seconds", baseline_scalar},
      {"reference_gradient_wall_seconds", baseline_gradient},
      {"accelerated_scalar_wall_seconds_including_cold_plans",
       accelerated_scalar},
      {"accelerated_gradient_wall_seconds", accelerated_gradient},
      {"value_max_abs_error_m", value_error},
      {"gradient_max_abs_error", gradient_error},
      {"query_statistics", AcceleratedQuery::statistics(total)},
      {"cache", fast.cache_statistics()},
      {"peak_process_rss_bytes", usage.ru_maxrss * 1024ull},
      {"scope",
       "One eight-worker small point-kernel traversal per variant; scalar and "
       "selected-point gradient phases; cold plan construction is included; no "
       "state benchmark or geometric error acceptance"},
      {"distance_error_validation_pending", true},
      {"formal_trajectory_evaluation", false}};
  std::ofstream a(out / "reference_values.float64.bin", std::ios::binary),
      b(out / "accelerated_values.float64.bin", std::ios::binary);
  a.write(reinterpret_cast<const char *>(expected.data()), expected.size() * 8);
  b.write(reinterpret_cast<const char *>(actual.data()), actual.size() * 8);
  write_json(out / "acceleration_check.json", report);
  return passed ? 0 : 2;
}

int export_sphere_query_points(const Json &q) {
  const auto cache = std::filesystem::path(
                 q.at("field_directory").get<std::string>()),
             out = std::filesystem::path(
                 q.at("output_directory").get<std::string>());
  const auto model = read_json(cache / "model.json"),
             baseline = read_json(q.at("baseline_request").get<std::string>());
  const auto sm = compile(model, "self");
  method02::Context context(sm);
  std::vector<float> xyz(3192);
  std::vector<std::size_t> eligible;
  for (std::size_t i = 0; i < model.at("spheres").size(); ++i)
    if (model.at("spheres")[i].at("body") != 0)
      eligible.push_back(i);
  const auto indices =
      q.at("sample_state_indices").get<std::vector<std::size_t>>();
  const auto n = q.value("points_per_state", std::size_t{32});
  if (indices.empty() || indices.size() > 8 || n < 1 || n > 1037)
    throw std::runtime_error(
        "Bounded point export requires 1..8 states and 1..1037 points/state");
  std::ifstream states(baseline.at("states_binary").get<std::string>(),
                       std::ios::binary);
  states.exceptions(std::ios::badbit | std::ios::failbit);
  std::ofstream points(out / "points.float64.bin", std::ios::binary);
  points.exceptions(std::ios::badbit | std::ios::failbit);
  Json provenance = Json::array();
  for (auto index : indices) {
    if (index >= 963979)
      throw std::runtime_error("Wrong source state index");
    State state;
    states.seekg(index * 48);
    states.read(reinterpret_cast<char *>(state.data()), 48);
    context.centers(state, xyz);
    for (std::size_t j = 0; j < n; ++j) {
      const auto i = eligible[n == 1 ? 0 : j * (eligible.size() - 1) / (n - 1)];
      std::array<double, 3> p{xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
      points.write(reinterpret_cast<const char *>(p.data()), 24);
      provenance.push_back(
          {{"state_index", index},
           {"sphere_id", model.at("spheres")[i].at("id")},
           {"radius_m", model.at("spheres")[i].at("radius_m")}});
    }
  }
  write_json(out / "point_sources.json",
             {{"points", indices.size() * n},
              {"sources", provenance},
              {"scope", "Calibrated FK point export only; FP32 sphere centers "
                        "promoted to Float64; no scene distance evaluation"}});
  return 0;
}

int sphere_minimum_check(const Json &q) {
  const std::filesystem::path out = q.at("output_directory").get<std::string>(),
                              input = q.at("query_points_binary")
                                          .get<std::string>();
  const auto source = read_json(q.at("query_point_sources").get<std::string>());
  const auto &rows = source.at("sources");
  if (rows.size() != 1037 || std::filesystem::file_size(input) != 1037 * 24)
    throw std::runtime_error("Sphere check requires exactly 1037 eligible "
                             "spheres from one source state");
  std::vector<H::Vec3> points(1037);
  {
    std::ifstream f(input, std::ios::binary);
    f.read(reinterpret_cast<char *>(points.data()), 1037 * 24);
    if (!f)
      throw std::runtime_error("Truncated sphere points");
  }
  std::vector<double> reference(1037), radii;
  std::vector<int64_t> ids;
  const std::filesystem::path values =
      q.at("query_reference_values").get<std::string>();
  if (std::filesystem::file_size(values) != 1037 * 8)
    throw std::runtime_error("Reference value count mismatch");
  {
    std::ifstream f(values, std::ios::binary);
    f.read(reinterpret_cast<char *>(reference.data()), 1037 * 8);
    if (!f)
      throw std::runtime_error("Truncated reference values");
  }
  std::map<std::array<double, 3>, double> expected;
  std::set<int64_t> unique;
  for (std::size_t i = 0; i < 1037; ++i) {
    if (!finite(points[i]) || !std::isfinite(reference[i]))
      throw std::runtime_error("Nonfinite sphere fixture");
    radii.push_back(rows[i].at("radius_m").get<float>());
    ids.push_back(rows[i].at("sphere_id"));
    unique.insert(ids.back());
    expected[{points[i].x, points[i].y, points[i].z}] = reference[i];
    if (rows[i].at("state_index") != rows[0].at("state_index"))
      throw std::runtime_error("Mixed source states in sphere fixture");
  }
  if (unique.size() != 1037)
    throw std::runtime_error("Duplicate sphere IDs");
  std::size_t winner = 0;
  for (std::size_t i = 1; i < 1037; ++i)
    if (reference[i] - radii[i] < reference[winner] - radii[winner] ||
        (reference[i] - radii[i] == reference[winner] - radii[winner] &&
         ids[i] < ids[winner]))
      winner = i;
  const auto started = Clock::now();
  Field field(
      std::filesystem::path(q.at("field_directory").get<std::string>()) /
      "field.json");
  AcceleratedQuery accelerated(field, q);
  std::vector<std::unique_ptr<AcceleratedQuery::Workspace>> work;
  std::vector<SphereMinimum> search;
  std::vector<Field::Workspace> gradient_work;
  for (int lane = 0; lane < 8; ++lane) {
    work.push_back(accelerated.workspace());
    search.emplace_back(radii, ids,
                        field.smooth->lipschitzBound() * (1 + 1e-12),
                        q.value("query_sphere_bound_roundoff_m", 1e-8));
    gradient_work.push_back(field.workspace());
  }
  auto checked = field.workspace();
  const auto expected_gradient =
      field.checked_gradient(points[winner], checked.gradient);
  const auto init = seconds(started, Clock::now());
  std::array<SphereMinimum::Result, 8> results;
  std::array<double, 8> value_errors{}, gradient_errors{};
  const auto elapsed = parallel_eight([&](unsigned lane) {
    results[lane] = search[lane].query(
        points,
        [&](const auto &input, auto &output) {
          accelerated.evaluate(input, output, *work[lane]);
          for (std::size_t k = 0; k < input.size(); ++k)
            value_errors[lane] = std::max(
                value_errors[lane],
                std::abs(output[k] -
                         expected.at({input[k].x, input[k].y, input[k].z})));
        },
        [&](const auto &input, auto &output) {
          for (std::size_t i = 0; i < input.size(); ++i)
            output[i] =
                field.checked_value(input[i], gradient_work[lane].value);
        });
    const auto &hit = results[lane];
    const auto g = accelerated.gradient(
        points[hit.index], gradient_work[lane].gradient, *work[lane]);
    gradient_errors[lane] =
        std::max({std::abs(g.gradient.x - expected_gradient.gradient.x),
                  std::abs(g.gradient.y - expected_gradient.gradient.y),
                  std::abs(g.gradient.z - expected_gradient.gradient.z)});
  });
  bool passed = true;
  Json cases = Json::array();
  H::RegionPruningStatistics stats;
  for (int lane = 0; lane < 8; ++lane) {
    const auto &hit = results[lane];
    const double error =
        std::abs(hit.clearance - (reference[winner] - radii[winner]));
    passed &= ids[hit.index] == ids[winner] && error <= 1e-10 &&
              value_errors[lane] <= 1e-10 && gradient_errors[lane] <= 5e-6;
    cases.push_back({{"worker", lane},
                     {"evaluated_spheres", hit.queries},
                     {"pruned_spheres", hit.pruned},
                     {"checked_refinements", hit.refinements},
                     {"bvh_nodes", hit.node_visits},
                     {"winning_sphere_id", ids[hit.index]},
                     {"minimum_error_m", error},
                     {"sampled_field_value_error_m", value_errors[lane]},
                     {"active_gradient_error", gradient_errors[lane]}});
    stats += work[lane]->totals;
  }
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  Json report = {
      {"passed", passed},
      {"points", 1037},
      {"source_state_index", rows[0].at("state_index")},
      {"threads", 8},
      {"cases", cases},
      {"reference_winning_sphere_id", ids[winner]},
      {"reference_minimum_m", reference[winner] - radii[winner]},
      {"query_wall_seconds", elapsed},
      {"initialization_and_reference_gradient_seconds", init},
      {"cache", accelerated.cache_statistics()},
      {"query_statistics", AcceleratedQuery::statistics(stats)},
      {"peak_process_rss_bytes", usage.ru_maxrss * 1024ull},
      {"scope",
       "Eight concurrent independent copies of one actual sphere state, one "
       "cold search per worker; comparison uses previously saved exhaustive "
       "original-LSE values and a fresh checked active gradient. "
       "Concurrency/correctness test, not a trajectory timing benchmark."},
      {"formal_trajectory_evaluation", false},
      {"distance_error_validation_pending", true}};
  write_json(out / "sphere_minimum_check.json", report);
  return passed ? 0 : 2;
}
} // namespace method04
