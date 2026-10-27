#pragma once

#include <rokae_demo/conservative_voxelization.hpp>
#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace rokae_demo
{
// One construction/coverage check, with the same rounded planes as voxelIndex.
// Empty complete snapshots are allowed; no surface/hierarchy metadata is built.
std::vector<VoxelIndex> buildDistanceVoxelKeys(const std::vector<VoxelPoint>&,double voxel_size);
enum class DistanceBSplineBuild { Auto, Sparse, EDT };
enum class DistanceBSplineCachePolicy { Rolling, Retain };
enum class DistanceFullRefresh { Full, Rows, Sliding };
enum class DistanceFullSIMDOrder { Contiguous, Compact, Density };
struct DistanceBSplineOptions
{
  double cap_m = 0.2;
  std::size_t max_blocks = 8192;
  std::size_t max_sources = 2000000;
  std::size_t max_candidate_block_visits = 2000000;
  std::size_t max_control_work = 16000000;
  DistanceBSplineBuild full_build = DistanceBSplineBuild::Auto;
  std::size_t max_dense_cells = 2000000;
  std::size_t max_conversion_lut_entries = 65536;
  bool query_only = false;
  std::size_t max_query_cache_controls = 65536;
  std::size_t max_read_directory_slots = 131072; // full read view; 0 forces sparse directory
  DistanceFullRefresh full_refresh = DistanceFullRefresh::Full;
  DistanceFullSIMDOrder full_simd_order = DistanceFullSIMDOrder::Compact;
  std::size_t full_stencil_history = 1; // includes current stencil; range 1..32
  // Retain holds controls until capacity pressure, and clears on geometry changes.
  DistanceBSplineCachePolicy query_cache_policy = DistanceBSplineCachePolicy::Rolling;
  std::size_t query_serial_threshold = 128; // small prepared-control batches; 0 uses the pool
  std::size_t workers = 1, nearest_leaf_size = 16;
  std::size_t max_index_delta_sources = 64;
  std::size_t cache_history_frames = 8, max_cache_delta_sources = 4096;
};

struct DistanceBSplineQueryPreparation
{
  std::size_t requested_controls = 0, distinct_controls = 0;
  std::size_t cache_hits = 0, distance_queries = 0, proven_cap_controls = 0;
  std::size_t cached_controls = 0;
  std::size_t evicted_controls = 0;
  std::size_t support_tiles = 0, control_directory_rehashes = 0;
  std::size_t retained_controls = 0, updated_controls = 0, owner_requeries = 0;
  std::size_t insertion_checks = 0, delta_frames = 0;
  std::size_t stencil_packed_queries = 0, stencil_reused_queries = 0, stencil_control_slots = 0;
  std::size_t serial_control_tasks = 0, parallel_control_tasks = 0;
  std::size_t full_read_blocks = 0, full_read_control_slots = 0, full_read_directory_slots = 0;
  std::size_t full_read_payload_bytes = 0, full_read_copied_controls = 0;
  std::size_t full_cap_queries = 0, full_active_control_slots = 0;
  std::size_t full_sliding_queries = 0, full_stencil_read_slots = 0, full_stencil_overlap_slots = 0;
  std::size_t full_history_hits = 0, full_history_entries = 0, full_stencil_payload_bytes = 0;
  std::size_t full_simd_order_rebuilds = 0;
  bool full_invalidation = false;
  double cache_update_ms = 0, support_ms = 0, nearest_ms = 0, publish_ms = 0, stencil_ms = 0;
};

// Caller-owned cache: preparation serializes with queries and geometry updates.
// Missing entries are never interpreted as cap; only exact or proved-cap values enter.
class DistanceBSplineQueryCache
{
public:
  DistanceBSplineQueryCache();
  ~DistanceBSplineQueryCache();
  DistanceBSplineQueryCache(DistanceBSplineQueryCache&&) noexcept;
  DistanceBSplineQueryCache& operator=(DistanceBSplineQueryCache&&) noexcept;
  DistanceBSplineQueryCache(const DistanceBSplineQueryCache&) = delete;
  DistanceBSplineQueryCache& operator=(const DistanceBSplineQueryCache&) = delete;
private:
  friend class DistanceBSpline;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Owned value-only snapshot and per-query stencils. No borrowed block pointers
// survive preparation. The field identity and generation are checked at query.
class DistanceBSplineFullQueryCache
{
public:
  DistanceBSplineFullQueryCache();
  ~DistanceBSplineFullQueryCache();
  DistanceBSplineFullQueryCache(DistanceBSplineFullQueryCache&&) noexcept;
  DistanceBSplineFullQueryCache& operator=(DistanceBSplineFullQueryCache&&) noexcept;
  DistanceBSplineFullQueryCache(const DistanceBSplineFullQueryCache&) = delete;
  DistanceBSplineFullQueryCache& operator=(const DistanceBSplineFullQueryCache&) = delete;
private:
  friend class DistanceBSpline;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct DistanceBSplineSample
{
  double value_m = 0;
  Eigen::Vector3d gradient = Eigen::Vector3d::Zero(); // m/m
  Eigen::Matrix3d hessian_per_m = Eigen::Matrix3d::Zero();
};

struct DistanceBSplineUpdate
{
  bool initial = false, unchanged = false;
  std::uint64_t generation = 0;
  std::size_t added_voxels = 0, removed_voxels = 0;
  std::size_t examined_controls = 0, distance_queries = 0, candidate_distance_checks = 0;
  std::size_t updated_coefficients = 0, changed_blocks = 0;
  const char* algorithm = "none";
  std::size_t candidate_blocks = 0, rejected_candidate_blocks = 0;
  std::size_t index_build_sources = 0, edt_cells = 0, edt_axis_work = 0;
  std::size_t conversion_lut_hits = 0, conversion_sqrt_calls = 0;
  double preparation_ms = 0, index_build_ms = 0, distance_transform_ms = 0;
  double control_update_ms = 0, commit_ms = 0;
  std::size_t index_pending_sources = 0;
  std::size_t source_blocks = 0, changed_source_blocks = 0;
  std::size_t candidate_source_blocks = 0, parallel_control_blocks = 0;
};

// One truncated metric lower-bound field, independent of robot sphere radii.
// Complete snapshots; updates are transactional and serialize with queries.
// In full storage, missing blocks represent proved cap controls. Query storage
// computes uncached controls exactly from the published source index.
class DistanceBSpline
{
public:
  static constexpr std::int64_t maximum_abs_index = std::int64_t{1} << 30;
  static constexpr double coordinate_guard = 1e-5;
  static constexpr std::size_t block_side = 8, controls_per_block = 512;

  explicit DistanceBSpline(double voxel_size, const DistanceBSplineOptions& = {});
  ~DistanceBSpline();
  DistanceBSpline(DistanceBSpline&&) noexcept;
  DistanceBSpline& operator=(DistanceBSpline&&) noexcept;
  DistanceBSpline(const DistanceBSpline&) = delete;
  DistanceBSpline& operator=(const DistanceBSpline&) = delete;

  DistanceBSplineUpdate update(const std::vector<VoxelIndex>& sorted_keys);
  DistanceBSplineUpdate rebuild(const std::vector<VoxelIndex>& sorted_keys);
  DistanceBSplineSample evaluate(const Eigen::Vector3d&, bool hessian = false,
                                const DistanceBSplineQueryCache* prepared = nullptr) const;
  DistanceBSplineQueryPreparation prepareQueries(const std::vector<Eigen::Vector3d>&,
                                               DistanceBSplineQueryCache&) const;
  // Index corresponds to the most recently prepared point batch. Within the
  // same spline cell its coefficients are reusable, while weights/derivatives
  // are recomputed. Large batches fall back to the regular prepared lookup.
  DistanceBSplineSample evaluatePrepared(const Eigen::Vector3d&, std::size_t query_index,
                                        const DistanceBSplineQueryCache&, bool hessian = false) const;
  // Empty points eagerly builds the read view, before accepting poses. A changed
  // generation replaces the view; preparation failures invalidate this cache.
  DistanceBSplineQueryPreparation prepareFullQueries(const std::vector<Eigen::Vector3d>&,
                                                    DistanceBSplineFullQueryCache&) const;
  DistanceBSplineSample evaluateFullPrepared(const Eigen::Vector3d&, std::size_t query_index,
      const DistanceBSplineFullQueryCache&, bool hessian = false) const;
  // Writes [begin,end) in caller-owned results, returning SIMD query count.
  std::size_t evaluateFullPreparedBatch(const std::vector<Eigen::Vector3d>&,
      const DistanceBSplineFullQueryCache&, std::size_t begin, std::size_t end,
      std::vector<DistanceBSplineSample>& results, bool hessian = false, bool simd = true) const;
  static bool fullSimdAvailable();
  double controlValue(const VoxelIndex&) const;
  double voxelSize() const;
  double capMeters() const;
  double cellCoverRadiusMeters() const;
  double interpolationCorrectionMeters() const;
  double numericalGuardMeters() const;
  double farFieldValueMeters() const;
  std::uint64_t generation() const;
  std::size_t blockCount() const;
  std::size_t coefficientCount() const;
  const std::vector<VoxelIndex>& occupiedKeys() const;
  const DistanceBSplineOptions& options() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace rokae_demo
