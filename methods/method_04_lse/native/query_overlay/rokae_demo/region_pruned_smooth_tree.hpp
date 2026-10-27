#pragma once

#include "local_tape.h"
#include <rokae_demo/halfspace_smooth_tree.hpp>
#include <filesystem>
#include <string>

namespace rokae_demo::halfspace {
struct RegionPruningOptions {
  double cell_size = 0.05; // meters, independent of the occupancy voxel size
  std::size_t cache_capacity = 4096;
  std::size_t cache_byte_budget = 256 * 1024 * 1024;
  std::size_t max_plan_bytes = 32 * 1024 * 1024;
  unsigned stream_builders = 2;       // bounded independent scratch for offline regions
  bool stream_retained_error = true;
  bool stream_tail_shortcuts = true;
  unsigned stream_tail_retries = 0; // extra selection passes, reusing region bounds
  bool stream_cse=false;
  bool stream_coordinate_reuse=false;
  std::size_t stream_cse_max_nodes=250000,stream_cse_scratch_bytes=32*1024*1024;
  unsigned hierarchy_levels = 2;       // each parent cell is four times wider
  std::size_t min_region_queries = 32; // amortize cold-plan construction
  bool compact = true, simd = true, jit = true;
  std::size_t jit_min_calls = 512, jit_max_nodes = 2048;
  unsigned bulk_points=32;
  bool bulk_specialized=true,bulk_jit=false;
  std::size_t bulk_jit_min_points=4096,bulk_jit_max_nodes=65536;
  std::string persistent_directory, persistent_identity;
  std::size_t persistent_byte_budget=256*1024*1024;
};

struct RegionPruningStatistics {
  std::size_t queries = 0;
  std::size_t full_node_visits = 0;
  std::size_t node_visits = 0;
  std::size_t edge_visits = 0;
  std::size_t cse_saved_node_visits=0;
  std::size_t coordinate_reused_node_visits=0,coordinate_reused_edge_visits=0;
  std::size_t pruned_child_references = 0;
  std::size_t region_cache_hits = 0;
  std::size_t region_builds = 0;
  std::size_t bounds_node_visits = 0;
  std::size_t bounds_edge_visits = 0;
  std::size_t fallback_queries = 0;
  std::size_t plan_lookups = 0, within_batch_plan_reuses = 0;
  std::size_t scalar_queries = 0, scalar_batches = 0, scalar_waves = 0;
  std::size_t deferred_plan_queries = 0;
  std::size_t ancestor_plan_reuses = 0;
  std::size_t compact_queries = 0;
  std::size_t simd_groups = 0;
  std::size_t bulk_points=0,bulk_jit_points=0,exp_groups=0,log_groups=0;
  std::size_t tail_selection_passes=0,tail_retry_accepts=0,tail_retry_rejects=0,
      tail_candidates=0,tail_interval_overlaps=0,tail_initial_budget_rejects=0,
      tail_selected_budget_rejects=0;
  std::size_t tail_exp_calls=0,tail_exp_underflow_shortcuts=0,
      tail_log1p_calls=0,tail_log1p_identity_shortcuts=0,tail_zero_quotient_shortcuts=0;
  double plan_build_seconds = 0, plan_build_wait_seconds = 0;
  double plan_reduction_seconds = 0, plan_compact_seconds = 0;
  RegionPruningStatistics &operator+=(const RegionPruningStatistics &other);
};

// Cached point APIs prune an immutable SmoothTree. A child reference is omitted
// only when bounds over the WHOLE closed query cell imply beta*gap > 750:
// the existing trusted binary64 kernel already rounds that exponential to zero.
// Original child order, multiplicity and MIN normalization are retained. This
// is not tolerance-based truncation and does not introduce a new distance
// field. Pinned offline sessions separately support a bounded tail budget.
// Signed-zero bits of gradients need not match the full evaluator.
class RegionPrunedSmoothTree {
  struct Plan;
  struct Cache;
  struct ScalarBatch;
  struct Scratch;
  struct Builders;
  const SmoothTree *field_;
  RegionPruningOptions options_;
  std::vector<double> maximum_corrections_;
  std::vector<double> subtree_corrections_;
  std::vector<std::uint32_t> subtree_depth_;
  bool gradient_arithmetic_safe_ = true;
  std::shared_ptr<Cache> shared_cache_;
  std::shared_ptr<const Plan> deferred_plan_;
  std::shared_ptr<Scratch> scratch_;
  std::shared_ptr<Builders> builders_;
  std::shared_ptr<LocalTape::JitBudget> jit_budget_;
  std::shared_ptr<LocalTape::BulkBudget> bulk_budget_;

  std::shared_ptr<Plan>
  buildPlan(const Vec3 &lower, const Vec3 &upper,
            const std::shared_ptr<const Plan> &parent, Scratch* scratch=nullptr,
            double tail_budget=0) const;
  ValueGradient evaluateImpl(const Vec3 &point,
                             std::vector<ValueGradient> &values, Cache &cache,
                             RegionPruningStatistics &stats,
                             LocalTape::Buffers &) const;

  std::shared_ptr<const Plan> getPlan(const std::array<std::int64_t, 4> &key,
                                      const Vec3 &lower, const Vec3 &upper,
                                      Cache &cache,
                                      RegionPruningStatistics &stats,
                                      std::size_t demand = 1) const;
  std::shared_ptr<const Plan> getPlanLocked(const std::array<std::int64_t, 4> &,
                                            const Vec3 &, const Vec3 &, Cache &,
                                            RegionPruningStatistics &) const;
  double evaluateScalarPlan(const Vec3 &point, std::vector<double> &values,
                            const Plan *plan, RegionPruningStatistics &stats,
                            LocalTape::Buffers &) const;
  void compactPlan(Plan &, Scratch* scratch=nullptr) const;
  std::shared_ptr<Plan> loadPlan(const std::array<std::int64_t,4>&) const;
  void savePlan(const std::array<std::int64_t,4>&, const Plan&) const;

public:
  struct CacheStatistics {
    std::size_t resident_bytes = 0, peak_resident_bytes = 0, entries = 0,
                evictions = 0, deferred_entries = 0, compact_plans = 0,
                compact_nodes = 0, compact_slots = 0, simd_groups = 0,
                jit_kernels = 0, jit_calls = 0, jit_bytes = 0, jit_failures = 0;
    double jit_compile_seconds = 0;
    std::size_t bulk_jit_compiled=0,bulk_jit_resident_bytes=0,bulk_jit_peak_bytes=0,
      bulk_jit_peak_active=0,bulk_jit_failures=0,bulk_jit_skipped=0;
    double bulk_jit_compile_seconds=0;
    std::size_t disk_hits=0,disk_misses=0,disk_writes=0,disk_rejections=0;
    std::size_t disk_initial_bytes=0,disk_initial_files=0;
    std::size_t compact_resident_bytes=0;
    double disk_io_seconds=0;
  };
  CacheStatistics cacheStatistics() const;
  void clearCache() const;
  void persistenceEnabled(bool) const;
  // Caller-owned counters/batch buffers. All workspaces from this adapter share
  // the same immutable-plan LRU; a workspace itself must not be used
  // concurrently.
  class Workspace {
    friend class RegionPrunedSmoothTree;
    std::shared_ptr<Cache> cache_;
    std::shared_ptr<ScalarBatch> scalar_batch_;
    std::vector<RegionPruningStatistics> point_statistics_;
    std::vector<LocalTape::Buffers> compact_workers_;

  public:
    RegionPruningStatistics statistics;
  };

  // Pinned offline region: no LRU/disk traffic, no shared cache build mutex.
  struct RegionSession {
  private:
    friend class RegionPrunedSmoothTree;
    std::shared_ptr<const Plan> plan;
    const SmoothTree* owner=nullptr;
    Vec3 lower{},upper{};
  public:
    RegionPruningStatistics construction;
    double tail_error_bound_m=0;
    double inherited_tail_error_bound_m=0;
    std::size_t bytes=0,retained_nodes=0,tail_pruned_references=0;
    std::size_t evaluation_nodes=0,evaluation_edges=0;
    LocalTape::CseStatistics cse;
    bool compact=false;
    std::array<std::size_t,5> arities{}; // leaves, unary, binary, ternary, larger
  };
  // The budget is TOTAL relative to the original field, including the parent.
  // A parent must belong to this adapter and contain the complete child box.
  RegionSession prepareRegion(const Vec3&,const Vec3&,double tail_budget=0,
                              const RegionSession* parent=nullptr,bool compile=true) const;
  // Copy the immutable plan before compiling; existing parent/child sessions
  // remain safe to share. Returns only the additional construction work.
  RegionPruningStatistics compileRegion(RegionSession&) const;
  void evaluateRegionBatch(const std::vector<Vec3>&,std::vector<double>&,
                           ValueBatchWorkspace&,Workspace&,const RegionSession&) const;
  std::array<std::size_t,3> builderStatistics() const; // limit, peak active, scratch bytes

  // field must outlive this adapter and all uses of its workspaces.
  explicit RegionPrunedSmoothTree(const SmoothTree &field,
                                  const RegionPruningOptions &options = {});
  Workspace makeWorkspace(std::size_t point_count = 0) const;
  ValueGradient evaluateWithGradient(const Vec3 &point,
                                     std::vector<ValueGradient> &values,
                                     Workspace &workspace) const;
  double evaluate(const Vec3 &point, std::vector<double> &values,
                  Workspace &workspace) const;
  // Stable output order; one lookup per distinct region, at most cache_capacity
  // active immutable plans, and scalar-only per-worker workspaces.
  void evaluateBatch(const std::vector<Vec3> &points,
                     std::vector<double> &values, ValueBatchWorkspace &batch,
                     Workspace &workspace) const;
  void evaluateWithGradientBatch(const std::vector<Vec3> &points,
                                 std::vector<ValueGradient> &values,
                                 GradientBatchWorkspace &batch,
                                 Workspace &workspace,
                                 bool dynamic_schedule = false) const;
};
} // namespace rokae_demo::halfspace
