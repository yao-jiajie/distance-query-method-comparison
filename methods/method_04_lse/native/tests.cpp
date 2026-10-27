#include "accelerated_query.h"
#include "lse.h"
#include "sphere_minimum.h"
#include <cmath>
#include <rokae_demo/query_interval_rounding.hpp>
#include <thread>
#include <atomic>
#include <fstream>
#include <unistd.h>
namespace method04 {
Json analytic_tests() {
  auto dir = std::filesystem::temp_directory_path() /
             ("lse-analytic-" + std::to_string(getpid()));
  std::filesystem::create_directory(dir);
  Json leaves = Json::array(), nodes = Json::array();
  std::vector<int> children;
  for (int a = 0; a < 3; ++a)
    for (int sign : {-1, 1}) {
      int i = leaves.size();
      std::array<double, 3> n{};
      n[a] = sign;
      leaves.push_back({{"id", i}, {"normal", n}, {"offset", -.01}});
      nodes.push_back(
          {{"id", i}, {"op", 0}, {"leaf_id", i}, {"children", Json::array()}});
      children.push_back(i);
    }
  nodes.push_back(
      {{"id", 6}, {"op", 1}, {"leaf_id", -1}, {"children", children}});
  write_json(dir / "program.json",
             {{"leaves", leaves}, {"nodes", nodes}, {"root_id", 6}});
  const double eps = .0005, beta = std::nextafter(std::log(6.) / eps, INFINITY);
  write_json(dir / "field.json", {{"complete", true},
                                  {"strict_sign_certified", true},
                                  {"program_file", "program.json"},
                                  {"beta_per_m", beta},
                                  {"lse_error_m", eps}});
  Json cases = Json::array();
  {
    Field field(dir / "field.json");
    auto work = field.workspace();
    for (std::array<float, 3> p :
         std::vector<std::array<float, 3>>{{0, 0, 0},
                                           {.03f, 0, 0},
                                           {.03f, .03f, 0},
                                           {.05f, .05f, .05f},
                                           {-.03f, 0, 0}}) {
      const double value = field.value(p.data(), work);
      auto g = field.gradient(p.data(), work);
      const double hard =
          std::max({std::abs(p[0]), std::abs(p[1]), std::abs(p[2])}) - .01;
      double sum = 0;
      for (int a = 0; a < 3; ++a)
        for (int sign : {-1, 1})
          sum += std::exp(-beta * (.01 + sign * double(p[a]) + hard));
      const double independent = hard + std::log(sum / 6) / beta;
      if (std::abs(independent - value) > 1e-12 ||
          std::abs(value - g.value) > 1e-12 || value > hard + 1e-12 ||
          hard - value > eps + 1e-12)
        throw std::runtime_error("LSE formula or scalar bound failed");
      if (std::hypot(g.gradient.x, g.gradient.y, g.gradient.z) > 1 + 1e-12)
        throw std::runtime_error("LSE gradient norm failed");
      for (int a = 0; a < 3; ++a) {
        H::Vec3 x{p[0], p[1], p[2]}, y = x;
        double *xa[] = {&x.x, &x.y, &x.z};
        double *ya[] = {&y.x, &y.y, &y.z};
        *xa[a] += 1e-7;
        *ya[a] -= 1e-7;
        const double finite = (field.smooth->evaluate(x, work.value) -
                               field.smooth->evaluate(y, work.value)) /
                              2e-7;
        const double gradient[] = {g.gradient.x, g.gradient.y, g.gradient.z};
        if (std::abs(finite - gradient[a]) > 1e-6)
          throw std::runtime_error("LSE gradient finite difference failed");
      }
      cases.push_back({{"point", p},
                       {"proxy_m", value},
                       {"hard_proxy_m", hard},
                       {"passed", true}});
    }
    float p[]{.03f, .03f, 0};
    const double exact = std::hypot(double(p[0]) - .01, double(p[1]) - .01);
    if (exact - field.value(p, work) < .008)
      throw std::runtime_error("Proxy was mistaken for Euclidean SDF");
    cases.push_back({{"name", "box_corner_proxy_differs_from_euclidean"},
                     {"passed", true}});
    float center[]{0, 0, 0};
    const auto flat = field.gradient(center, work);
    if (flat.gradient.x != 0 || flat.gradient.y != 0 || flat.gradient.z != 0 ||
        !std::isfinite(flat.value))
      throw std::runtime_error("Symmetric zero gradient is a valid derivative");
    cases.push_back(
        {{"name", "finite_zero_spatial_gradient_is_valid"}, {"passed", true}});
    float bad[]{NAN, 0, 0};
    bool rejected = false;
    try {
      field.value(bad, work);
    } catch (const std::exception &) {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("Nonfinite LSE input accepted");
    cases.push_back({{"name", "nonfinite_rejected"}, {"passed", true}});
  }
  // The sharp six-plane fixture exercises original MIN arity after pruning.
  write_json(dir / "field.json", {{"complete", true},
                                  {"strict_sign_certified", true},
                                  {"program_file", "program.json"},
                                  {"beta_per_m", 100000.},
                                  {"lse_error_m", eps}});
  {
    Field field(dir / "field.json");
    auto checked = field.workspace();
    Json cfg = {{"query_region_cell_size_m", .05},
                {"query_region_cache_bytes", 512},
                {"query_region_max_plan_bytes", 512},
                {"query_region_cache_entries", 512},
                {"query_region_hierarchy_levels", 0},
                {"query_region_min_queries", 1}};
    AcceleratedQuery accelerated(field, cfg);
    auto w = accelerated.workspace();
    for (int i = 0; i < 20; ++i) {
      H::Vec3 p{.21 + i * .06, .001, .001};
      std::vector<H::Vec3> points{p};
      std::vector<double> values(1);
      accelerated.evaluate(points, values, *w);
      const auto exact =
                     field.smooth->evaluateWithGradient(p, checked.gradient),
                 actual = accelerated.gradient(p, checked.gradient, *w);
      if (std::abs(values[0] - exact.value) > 1e-12 ||
          std::abs(actual.value - exact.value) > 1e-12 ||
          std::abs(actual.gradient.x - exact.gradient.x) > 1e-12 ||
          std::abs(actual.gradient.y - exact.gradient.y) > 1e-12 ||
          std::abs(actual.gradient.z - exact.gradient.z) > 1e-12)
        throw std::runtime_error("Regional arity or scalar/gradient mismatch");
    }
    auto cache = accelerated.cache_statistics();
    if (cache.at("peak_resident_bytes").get<std::size_t>() > 512 ||
        cache.at("evictions").get<std::size_t>() == 0)
      throw std::runtime_error("Byte-bounded LRU did not evict");
    cases.push_back(
        {{"name", "regional_value_gradient_original_arity_and_byte_eviction"},
         {"passed", true}});
    accelerated.clear_cache();
    if (accelerated.cache_statistics().at("resident_bytes") != 0)
      throw std::runtime_error("Region cache reset failed");
    cases.push_back({{"name", "cache_reset_does_not_hide_cold_plan_cost"},
                     {"passed", true}});
    cfg["query_region_max_plan_bytes"] = 1;
    AcceleratedQuery capped(field, cfg);
    auto cw = capped.workspace();
    std::vector<H::Vec3> point{{.21, .001, .001}};
    std::vector<double> value(1);
    capped.evaluate(point, value, *cw);
    if (std::abs(value[0] - field.smooth->evaluate(point[0], checked.value)) >
            1e-12 ||
        cw->totals.node_visits != field.program->nodeCount())
      throw std::runtime_error(
          "Oversized regional plan must use full evaluator");
    cases.push_back(
        {{"name", "oversized_plan_falls_back_without_changing_value"},
         {"passed", true}});
    cfg["query_region_cache_bytes"] = 4096;
    cfg["query_region_max_plan_bytes"] = 4096;
    AcceleratedQuery shared(field, cfg);
    std::vector<std::unique_ptr<AcceleratedQuery::Workspace>> workers;
    for (int i = 0; i < 8; ++i)
      workers.push_back(shared.workspace());
    std::vector<std::thread> threads;
    for (int lane = 0; lane < 8; ++lane)
      threads.emplace_back([&, lane] {
        std::vector<H::Vec3> p{{.211 + lane * 1e-6, .001, .001}};
        std::vector<double> v(1);
        shared.evaluate(p, v, *workers[lane]);
      });
    for (auto &t : threads)
      t.join();
    std::size_t builds = 0;
    for (const auto &worker : workers)
      builds += worker->totals.region_builds;
    if (builds != 1)
      throw std::runtime_error(
          "Concurrent same-region requests rebuilt their shared plan");
    cases.push_back(
        {{"name", "eight_workers_share_one_cold_plan"}, {"passed", true}});
    bool rejected = false;
    try {
      std::vector<H::Vec3> p{{NAN, 0, 0}};
      std::vector<double> v(1);
      shared.evaluate(p, v, *workers[0]);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("Fast input finite check missing");
    cases.push_back(
        {{"name", "accelerated_nonfinite_input_rejected"}, {"passed", true}});
    std::vector<H::Vec3> center{{0, 0, 0}};
    std::vector<double> cv(1);
    shared.evaluate(center, cv, *workers[0]);
    auto g = shared.gradient(center[0], checked.gradient, *workers[0]);
    if (g.gradient.x != 0 || g.gradient.y != 0 || g.gradient.z != 0)
      throw std::runtime_error("Accelerated symmetric zero gradient changed");
    cases.push_back({{"name", "accelerated_zero_spatial_gradient_is_valid"},
                     {"passed", true}});
    cfg["query_region_hierarchy_levels"] = 2;
    AcceleratedQuery hierarchy(field, cfg);
    auto hw = hierarchy.workspace();
    std::vector<H::Vec3> hp{{2.21, .001, .001}};
    std::vector<double> hv(1);
    hierarchy.evaluate(hp, hv, *hw);
    const auto hg = hierarchy.gradient(hp[0], checked.gradient, *hw),
               rg = field.smooth->evaluateWithGradient(hp[0], checked.gradient);
    if (std::abs(hv[0] - rg.value) > 1e-12 ||
        std::abs(hg.gradient.x - rg.gradient.x) > 1e-12 ||
        hw->totals.region_builds != 3 ||
        hw->totals.bounds_node_visits >= 3 * field.program->nodeCount())
      throw std::runtime_error(
          "Hierarchical regional refinement changed the function or scanned "
          "the full DAG at every level");
    cases.push_back(
        {{"name", "hierarchical_child_plan_refines_only_parent_subgraph"},
         {"passed", true}});
    cfg["query_region_min_queries"] = 4;
    cfg["query_region_hierarchy_levels"] = 0;
    AcceleratedQuery delayed(field, cfg);
    auto dw = delayed.workspace();
    std::vector<H::Vec3> dp{{.221, .001, .001}};
    std::vector<double> dv(1);
    for (int visit = 0; visit < 3; ++visit)
      delayed.evaluate(dp, dv, *dw);
    if (dw->totals.region_builds || dw->totals.deferred_plan_queries != 3)
      throw std::runtime_error(
          "Cold low-reuse regions should use the full fast evaluator");
    delayed.evaluate(dp, dv, *dw);
    if (dw->totals.region_builds != 1 ||
        delayed.cache_statistics().at("deferred_entries") != 0 ||
        std::abs(dv[0] - field.smooth->evaluate(dp[0], checked.value)) > 1e-12)
      throw std::runtime_error("Hot region did not upgrade its deferred plan");
    cases.push_back(
        {{"name",
          "low_reuse_defers_plan_and_hot_region_promotes_without_value_change"},
         {"passed", true}});
    delayed.clear_cache();
    auto bw = delayed.workspace();
    std::vector<H::Vec3> batch(4, dp[0]);
    std::vector<double> bv(4);
    delayed.evaluate(batch, bv, *bw);
    if (bw->totals.region_builds != 1 || bw->totals.deferred_plan_queries != 0)
      throw std::runtime_error(
          "Same-batch region demand was not counted before building");
    cases.push_back({{"name", "batch_region_demand_builds_once_at_threshold"},
                     {"passed", true}});
  }
  {
    Field field(dir/"field.json");auto checked=field.workspace();
    {
      Json options={{"query_region_min_queries",4},{"query_region_hierarchy_levels",2},
          {"query_region_cache_bytes",65536},{"query_region_max_plan_bytes",65536}};
      AcceleratedQuery parents(field,options);auto w=parents.workspace();
      std::vector<H::Vec3> hot(4,{.21,.001,.001});std::vector<double> v(4);
      parents.evaluate(hot,v,*w);std::vector<H::Vec3> sibling{{.31,.001,.001}};v.resize(1);
      parents.evaluate(sibling,v,*w);
      if(!w->totals.ancestor_plan_reuses ||
          std::abs(v[0]-field.checked_value(sibling[0],checked.value))>1e-12)
        throw std::runtime_error("Cold fine region did not reuse a valid ancestor");
      const auto g=parents.gradient(sibling[0],checked.gradient,*w);
      const auto expected=field.checked_gradient(sibling[0],checked.gradient);
      if(std::abs(g.gradient.x-expected.gradient.x)>1e-12 ||
         std::abs(g.gradient.y-expected.gradient.y)>1e-12 ||
         std::abs(g.gradient.z-expected.gradient.z)>1e-12)
        throw std::runtime_error("Ancestor plan changed raw gradient");
      cases.push_back({{"name","cold_fine_region_reuses_containing_ancestor_scalar_and_gradient"},{"passed",true}});
      options["query_region_hierarchy_levels"]=1;
      AcceleratedQuery siblings(field,options);auto sw=siblings.workspace();
      for(double x:{.21,.26,.31,.36}) {
        std::vector<H::Vec3> p{{x,.001,.001}};siblings.evaluate(p,v,*sw);
        if(std::abs(v[0]-field.checked_value(p[0],checked.value))>1e-12)
          throw std::runtime_error("Sibling-demand parent changed scalar");
      }
      if(sw->totals.region_builds!=1 || !sw->totals.ancestor_plan_reuses)
        throw std::runtime_error("Sibling demand failed to promote shared parent");
      cases.push_back({{"name","sibling_demand_promotes_parent_before_any_fine_cell_is_hot"},{"passed",true}});
      const auto simd_before=sw->totals.simd_groups;
      const std::vector<H::Vec3> shuffled{{.365,.001,.001},{.215,.001,.001},
                                       {.315,.001,.001},{.265,.001,.001}};
      v.resize(shuffled.size());siblings.evaluate(shuffled,v,*sw);
      if(siblings.cache_statistics().at("compact_plans")==0 || sw->totals.compact_queries<4 ||
          (H::LocalTape::simd_available() && sw->totals.simd_groups<=simd_before))
        throw std::runtime_error("Cold fine cells did not merge onto compact parent SIMD");
      for(std::size_t i=0;i<shuffled.size();++i)
        if(std::abs(v[i]-field.checked_value(shuffled[i],checked.value))>1e-12)
          throw std::runtime_error("Plan regrouping changed output order/value");
      cases.push_back({{"name","distinct_fine_cells_merge_on_compact_parent_with_original_output_order"},{"passed",true}});
    }
    Json cfg={{"query_region_cell_size_m",.05},{"query_region_min_queries",1},
      {"query_region_hierarchy_levels",0},{"query_region_cache_bytes",65536},
      {"query_region_max_plan_bytes",65536},
      {"query_plan_cache_directory",(dir/"plans").string()},
      {"query_plan_cache_identity",std::string(64,'a')}};
    const std::vector<H::Vec3> points{{.21,.001,.001}};std::vector<double> values(1);
    {
      AcceleratedQuery cold(field,cfg);auto w=cold.workspace();
      cold.persistence_enabled(false);cold.evaluate(points,values,*w);
      if(std::filesystem::exists(dir/"plans")) throw std::runtime_error("Warmup wrote persistent plans");
      cold.clear_cache();cold.persistence_enabled(true);cold.evaluate(points,values,*w);
      if(cold.cache_statistics().at("disk_writes")==0) throw std::runtime_error("Plan not persisted");
    }
    cfg["query_region_min_queries"]=32;
    {
      AcceleratedQuery restored(field,cfg);auto w=restored.workspace();
      restored.evaluate(points,values,*w);
      const auto expected=field.checked_gradient(points[0],checked.gradient);
      const auto actual=restored.gradient(points[0],checked.gradient,*w);
      if(w->totals.region_builds || restored.cache_statistics().at("disk_hits")==0 ||
         std::abs(values[0]-expected.value)>1e-12 ||
         std::abs(actual.gradient.x-expected.gradient.x)>1e-12 ||
         std::abs(actual.gradient.y-expected.gradient.y)>1e-12 ||
         std::abs(actual.gradient.z-expected.gradient.z)>1e-12)
        throw std::runtime_error("Restored plan changed scalar/gradient or deferred a disk hit");
    }
    cases.push_back({{"name","persistent_plan_restores_before_demand_threshold_without_warmup_leak"},{"passed",true}});
    for(const auto& entry:std::filesystem::directory_iterator(dir/"plans")) {
      std::fstream file(entry.path(),std::ios::binary|std::ios::in|std::ios::out);
      file.put('!');
    }
    cfg["query_region_min_queries"]=1;
    {
      AcceleratedQuery corrupt(field,cfg);auto w=corrupt.workspace();corrupt.evaluate(points,values,*w);
      if(corrupt.cache_statistics().at("disk_rejections")==0 || w->totals.region_builds!=1)
        throw std::runtime_error("Corrupt plan not rebuilt");
    }
    cfg["query_plan_cache_identity"]=std::string(64,'b');
    {
      AcceleratedQuery mismatch(field,cfg);auto w=mismatch.workspace();mismatch.evaluate(points,values,*w);
      if(mismatch.cache_statistics().at("disk_rejections")==0 || w->totals.region_builds!=1)
        throw std::runtime_error("Wrong field/implementation identity accepted");
    }
    cases.push_back({{"name","persistent_plan_digest_and_identity_failures_rebuild"},{"passed",true}});
  }
  std::filesystem::remove_all(dir);
  {
    SpatialBounds grid(.02,1.,1e-8,4096);
    std::vector<H::Vec3> points{{-.001,.001,.001},{.001,.001,.001},{.021,.001,.001}};
    std::vector<double> lower,values;for(auto p:points) values.push_back(p.x);
    if(grid.lower_bounds(points,lower).hits) throw std::runtime_error("Empty bound cache hit");
    grid.record(points,values);
    if(grid.lower_bounds(points,lower).hits!=points.size()) throw std::runtime_error("Missing grid sample");
    for(int i=-30;i<=40;++i) {
      std::vector<H::Vec3> moved{{i*.001,.003,-.001}};
      grid.lower_bounds(moved,lower);
      if(lower[0]>moved[0].x) throw std::runtime_error("Spatial bound exceeds plane");
    }
    for(int i=0;i<100;++i) grid.record({{double(i),0,0}},{double(i)});
    if(grid.statistics()[1]>4096 || !grid.statistics()[2]) throw std::runtime_error("Spatial cache budget/eviction failed");
    grid.clear();std::atomic<bool> failed{false};std::vector<std::thread> threads;
    for(int lane=0;lane<8;++lane) threads.emplace_back([&,lane] {
      for(int j=0;j<64;++j) {
        const std::vector<H::Vec3> p{{lane*.003+j*.00001,.001,.001}};
        grid.record(p,{p[0].x});std::vector<double> bound;grid.lower_bounds(p,bound);
        if(bound[0]>p[0].x) failed=true;
      }
    });
    for(auto& t:threads)t.join();
    if(failed) throw std::runtime_error("Shared spatial bound invalid");
    cases.push_back({{"name","spatial_bound_negative_cells_motion_budget_and_eight_thread_sharing"},{"passed",true}});
  }
  {
    std::vector<SphereMinimum::Point> points;
    std::vector<double> radii;
    std::vector<int64_t> ids;
    for (int i = 0; i < 128; ++i) {
      points.push_back({i * .01, 0, 0});
      radii.push_back(.005);
      ids.push_back(500 - i);
    }
    const auto plane = [](const auto &p, auto &v) {
      for (std::size_t i = 0; i < p.size(); ++i)
        v[i] = p[i].x;
    };
    SphereMinimum search(radii, ids, 1.);
    auto cold = search.query(points, plane);
    if (cold.index != 0 || cold.clearance != -.005 || cold.pruned == 0)
      throw std::runtime_error(
          "Sphere Lipschitz BVH changed the minimum or failed to prune");
    SpatialBounds grid(.02,1.,1e-8,1024*1024);std::vector<double> exact(points.size()),lower;
    plane(points,exact);grid.record(points,exact);grid.lower_bounds(points,lower);
    SphereMinimum bounded(radii,ids,1.);
    const auto hit=bounded.query(points,plane,{},lower);
    if(hit.index!=cold.index || hit.clearance!=cold.clearance || hit.queries>=cold.queries)
      throw std::runtime_error("Spatial screening changed minimum or did not reduce plane queries");
    std::fill(lower.begin(),lower.end(),-INFINITY);
    SphereMinimum missing(radii,ids,1.);
    if(missing.query(points,plane,{},lower).index!=cold.index) throw std::runtime_error("Grid misses not treated as unbounded");
    cases.push_back({{"name","spatial_screening_preserves_minimum_and_falls_back_on_misses"},{"passed",true}});
    SphereMinimum moving(radii, ids, 1.);
    for (int turn = 0; turn < 8; ++turn) {
      for (std::size_t i = 0; i < points.size(); ++i)
        points[i] = {std::sin(double(i) + turn * .3),
                     std::cos(double(i) * .7 + turn), .1 * turn};
      const auto field = [](const auto &p, auto &v) {
        for (std::size_t i = 0; i < p.size(); ++i)
          v[i] = std::max({p[i].x, p[i].y, p[i].z});
      };
      const auto actual = moving.query(points, field);
      std::size_t best = 0;
      for (std::size_t i = 1; i < points.size(); ++i) {
        double a = std::max({points[i].x, points[i].y, points[i].z}) - radii[i],
               b = std::max({points[best].x, points[best].y, points[best].z}) -
                   radii[best];
        if (a < b || (a == b && ids[i] < ids[best]))
          best = i;
      }
      if (actual.index != best)
        throw std::runtime_error(
            "Sphere history bound failed after a joint-space jump");
    }
    cases.push_back({{"name", "sphere_BVH_and_temporal_samples_match_"
                              "exhaustive_after_large_motion"},
                     {"passed", true}});
    points.assign(points.size(), {0, 0, 0});
    SphereMinimum tied(radii, ids, 1.);
    auto tie = tied.query(points, plane);
    if (ids[tie.index] != 373)
      throw std::runtime_error("Sphere tie ordering changed");
    cases.push_back({{"name", "sphere_pruning_preserves_lowest_ID_ties"},
                     {"passed", true}});
    std::vector<SphereMinimum::Point> close{{0, 0, 0}, {1e-10, 0, 0}};
    SphereMinimum precise({.005, .005}, {9, 10}, 1.);
    auto near = precise.query(
        close,
        [](const auto &p, auto &v) {
          for (std::size_t i = 0; i < p.size(); ++i)
            v[i] = p[i].x + (p[i].x == 0 ? 2e-9 : 0);
        },
        plane);
    if (near.index != 0 || near.refinements != 2 || near.clearance != -.005)
      throw std::runtime_error("Near-tie exact refinement failed");
    cases.push_back(
        {{"name", "near_tie_candidates_are_refined_by_original_FP64_evaluator"},
         {"passed", true}});
  }
  {
    H::LocalTape tape;
    tape.beta = 100000.;
    tape.jit_enabled = false;
    tape.slots = 3;
    tape.root_slot = 2;
    tape.leaves = {{{1, 0, 0, -.001}}, {{-1, 0, 0, -.002}}};
    tape.instructions = {{0, 0, 0, 0, 0, 0, 0},
                         {0, 1, 0, 0, 0, 1, 0},
                         {1, 2, 0, 2, 6, -1, std::log(6.) / tape.beta}};
    tape.children = {0, 1};
    H::LocalTape::Buffers scalar, batch;
    std::array<H::Vec3, 4> p{
        {{0, 0, 0}, {.01, 0, 0}, {-.01, 0, 0}, {.000001, 0, 0}}};
    std::array<double, 4> out;
    tape.four(p, out, batch);
    for (int i = 0; i < 4; ++i)
      if (std::abs(out[i] - tape.value(p[i], scalar)) > 1e-12)
        throw std::runtime_error("AVX2 compact LSE differs from scalar tape");
    cases.push_back(
        {{"name",
          "compact_SIMD_preserves_original_MIN_arity_and_scalar_values"},
         {"passed", true},
         {"avx2_available", H::LocalTape::simd_available()}});
    tape.jit_enabled = true;
    tape.jit_min_calls = 1;
    tape.jit_max_nodes = 16;
    tape.jit_budget = std::make_shared<H::LocalTape::JitBudget>();
    const double expected = out[1], actual = tape.value(p[1], scalar);
    if (std::abs(expected - actual) > 1e-12 || tape.jit_budget->kernels != 1 ||
        tape.jit_calls != 1)
      throw std::runtime_error(
          "FP64 hot tape JIT failed or changed scalar values");
    cases.push_back(
        {{"name", "hot_scalar_tape_JIT_matches_interpreter_in_FP64"},
         {"passed", true}});
  }
  std::uint64_t bits = 123456789;
  for (int i = 0; i < 4096; ++i) {
    bits = bits * 6364136223846793005ULL + 1442695040888963407ULL;
    double x;
    std::memcpy(&x, &bits, 8);
    for (bool upward : {false, true}) {
      double actual = H::query_detail::outward(x, upward),
             expected = std::nextafter(x, upward ? INFINITY : -INFINITY);
      if (std::isnan(expected)) {
        if (!std::isnan(actual))
          throw std::runtime_error("Outward rounding changed NaN");
      } else if (std::memcmp(&actual, &expected, 8))
        throw std::runtime_error(
            "Outward binary64 rounding differs from nextafter");
    }
  }
  for (double x : {0., -0., std::numeric_limits<double>::denorm_min(),
                   -std::numeric_limits<double>::denorm_min(), double(INFINITY),
                   double(-INFINITY)})
    for (bool upward : {false, true}) {
      double a = H::query_detail::outward(x, upward),
             b = std::nextafter(x, upward ? INFINITY : -INFINITY);
      if (std::memcmp(&a, &b, 8))
        throw std::runtime_error("Outward endpoint rounding mismatch");
    }
  cases.push_back({{"name", "outward_binary64_step_matches_nextafter_on_4096_"
                            "bit_patterns_and_endpoints"},
                   {"passed", true}});
  return {{"passed", true},
          {"cases", cases},
          {"scope", "Formula, scalar bias, analytic gradient, and explicit "
                    "non-SDF behavior; no geometric accuracy certificate"}};
}
} // namespace method04
