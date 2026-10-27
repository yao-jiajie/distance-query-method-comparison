#pragma once

#include <rokae_demo/halfspace_smooth_tree.hpp>

namespace rokae_demo::halfspace
{
struct RegionPruningOptions
{
  double cell_size = 0.05; // meters, independent of the occupancy voxel size
  std::size_t cache_capacity = 128; // immutable regional plans per workspace
};

struct RegionPruningStatistics
{
  std::size_t queries = 0;
  std::size_t full_node_visits = 0;
  std::size_t node_visits = 0;
  std::size_t edge_visits = 0;
  std::size_t pruned_child_references = 0;
  std::size_t region_cache_hits = 0;
  std::size_t region_builds = 0;
  std::size_t bounds_node_visits = 0;
  std::size_t bounds_edge_visits = 0;
  std::size_t fallback_queries = 0;
  std::size_t plan_lookups = 0, within_batch_plan_reuses = 0;
  std::size_t scalar_queries = 0, scalar_batches = 0, scalar_waves = 0;
  RegionPruningStatistics& operator+=(const RegionPruningStatistics& other);
};

// Query-local pruning of an immutable SmoothTree. A child reference is omitted
// only when bounds over the WHOLE closed query cell imply beta*gap > 750:
// the existing trusted binary64 kernel already rounds that exponential to zero.
// Original child order, multiplicity and MIN normalization are retained. This
// is not tolerance-based truncation and does not introduce a new distance field.
// Signed-zero bits of gradients need not match the full evaluator.
class RegionPrunedSmoothTree
{
  struct Plan;
  struct Cache;
  struct ScalarBatch;
  const SmoothTree* field_;
  RegionPruningOptions options_;
  std::vector<double> maximum_corrections_;
  bool gradient_arithmetic_safe_ = true;

  std::shared_ptr<const Plan> buildPlan(const Vec3& lower, const Vec3& upper) const;
  ValueGradient evaluateImpl(const Vec3& point, std::vector<ValueGradient>& values,
                            Cache& cache, RegionPruningStatistics& stats) const;

  std::shared_ptr<const Plan> getPlan(const std::array<std::int64_t,3>& key,const Vec3& lower,const Vec3& upper,
                                    Cache& cache,RegionPruningStatistics& stats) const;
  double evaluateScalarPlan(const Vec3& point,std::vector<double>& values,const Plan* plan,
                            RegionPruningStatistics& stats) const;

public:
  // Caller-owned, sequentially reusable. The regional LRU is shared by workers
  // in one batch and protected by a mutex; separate sessions need workspaces.
  class Workspace
  {
    friend class RegionPrunedSmoothTree;
    std::shared_ptr<Cache> cache_;
    std::shared_ptr<ScalarBatch> scalar_batch_;
    std::vector<RegionPruningStatistics> point_statistics_;
  public:
    RegionPruningStatistics statistics;
  };

  // field must outlive this adapter and all uses of its workspaces.
  explicit RegionPrunedSmoothTree(const SmoothTree& field,
                                 const RegionPruningOptions& options = {});
  Workspace makeWorkspace(std::size_t point_count = 0) const;
  ValueGradient evaluateWithGradient(const Vec3& point,
                                    std::vector<ValueGradient>& values,
                                    Workspace& workspace) const;
  double evaluate(const Vec3& point,std::vector<double>& values,Workspace& workspace) const;
  // Stable output order; one lookup per distinct region, at most cache_capacity
  // active immutable plans, and scalar-only per-worker workspaces.
  void evaluateBatch(const std::vector<Vec3>& points,std::vector<double>& values,
                     ValueBatchWorkspace& batch,Workspace& workspace) const;
  void evaluateWithGradientBatch(const std::vector<Vec3>& points,
                                std::vector<ValueGradient>& values,
                                GradientBatchWorkspace& batch,
                                Workspace& workspace,
                                bool dynamic_schedule = false) const;
};
} // namespace rokae_demo::halfspace
