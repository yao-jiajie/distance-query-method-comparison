#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace method05 {
using Key = std::array<std::int64_t, 3>;
using Point = std::array<double, 3>;
struct Box { Key lower{}, upper{}; }; // half-open control/source integer keys
struct Region {
  Box box;
  std::int64_t mask = -1;
  std::uint64_t count = 0;
};
struct Policy {
  double h, cap, cover, guard, correction;
  std::uint32_t squared_limit, sentinel;
  std::int64_t halo;
  Policy(double spacing, double range, bool signed_distance_samples = false);
  double control(std::uint32_t squared_distance) const;
};
// Static compressed occupancy; no per-voxel coordinates, owners or update graph.
class Occupancy {
 public:
  Occupancy(std::vector<Region>, std::vector<std::array<std::uint64_t, 8>>);
  static Occupancy load(const std::filesystem::path&);
  std::uint64_t occupied_count() const;
  std::size_t storage_bytes() const;
  struct PaintStats { std::uint64_t visited_regions = 0, occupied_cells = 0; };
  PaintStats paint(const Box&, std::uint16_t*, std::size_t) const;
  PaintStats paint(const Box&, std::uint32_t*, std::size_t) const;
 private:
  struct Impl;
  std::shared_ptr<const Impl> impl_;
};
struct BuildOptions {
  unsigned workers = 8;
  std::size_t max_workspace_bytes = 1342177280; // distance slab, line scratch, row buffer
  std::size_t max_output_bytes = 2147483648;
};
struct BuildStats {
  std::uint64_t controls = 0, tiles = 0, edt_cells = 0, edt_axis_cells = 0;
  std::uint64_t empty_tiles = 0, solid_tiles = 0;
  std::size_t peak_workspace_bytes = 0, distance_bytes_per_cell = 0;
  std::uint64_t visited_regions = 0;
  double occupancy_paint_seconds = 0, distance_transform_seconds = 0;
  double coefficient_write_seconds = 0, total_seconds = 0;
};
// Tiles run serially; each EDT axis uses at most options.workers threads.
// Output is streamed, so the full control file is not resident beside the EDT.
BuildStats build(const Occupancy&, const Policy&, const Box& controls,
                 const std::filesystem::path& output, const BuildOptions& = {});
std::size_t cells(const Box&);
Box covering_controls(const Point& world_lower, const Point& world_upper, double h);

struct Sample { double value = 0; Point gradient{}; };
struct QueryStats {
  std::uint64_t refreshed_stencils = 0, reused_stencils = 0, coefficient_reads = 0;
  std::uint64_t cap_points = 0, simd_points = 0, gradient_queries = 0;
  std::uint64_t coarse_coefficient_reads = 0, evaluated_spheres = 0, pruned_spheres = 0;
  std::uint64_t coarse_simd_points = 0, coarse_scalar_points = 0, coarse_reference_fallbacks = 0;
  std::uint64_t coarse_rounding_fallbacks = 0, offset_preparations = 0;
  std::uint64_t coarse_support_keys = 0, candidate_key_recomputations = 0;
  std::uint64_t candidate_simd_scanned_points = 0;
  double bound_seconds = 0, support_seconds = 0, value_seconds = 0, gradient_seconds = 0;
  double seed_seconds = 0, candidate_filter_seconds = 0;
  double offset_preparation_seconds = 0;
};
struct Stencil { Key first{}; std::array<double, 64> deficits{}; std::uint64_t active = 0; };
struct QueryCache {
  std::vector<Stencil> stencils;
  std::vector<double> values;
  QueryStats statistics;
  std::uint64_t field_identity = 0;
  bool valid = false;
  std::size_t max_control_slots = 131072;
};
struct ControlBounds {
  Point adjacent_difference{};
  double coefficient_min = 0, coefficient_max = 0;
  double support_deviation = 0, arithmetic_guard = 0, preparation_seconds = 0;
  std::uint64_t controls_scanned = 0;
};
struct PrunedCache {
  std::vector<Key> keys;
  std::vector<double> lower;
  std::vector<std::size_t> candidates;
  QueryStats statistics;
  std::vector<double> radius_snapshot, offsets;
  std::uint64_t offset_field_identity = 0;
};
struct Minimum;
// One read-only mmap, shared by all workers. A worker owns only its query cache.
class Field {
 public:
  Field(const Policy&, const Box&, const std::filesystem::path& coefficients);
  Field(const Policy&, const Box&, std::vector<double> coefficients);
  ~Field();
  Field(const Field&) = delete;
  Field& operator=(const Field&) = delete;
  double value(const Point&) const;
  Sample sample(const Point&) const;
  void values(const std::vector<Point>&, std::vector<double>&, QueryCache&, bool simd = true) const;
  Sample prepared_sample(const Point&, std::size_t, QueryCache&) const;
  // Scan actual immutable coefficients once, before starting query workers.
  // The bound belongs to this Field; it cannot be supplied by another field.
  const ControlBounds& prepare_query_bounds(unsigned workers = 8);
  const ControlBounds& query_bounds() const;
  // Caller must verify the certificate's pinned hash and field/content identity.
  // Restoring does not rescan coefficients; structural/numeric bounds are checked.
  void restore_verified_bounds(const ControlBounds&);
  double prefault_controls() const;
  void prepare_sphere_cache(const std::vector<double>& radii, PrunedCache&) const;
  const Policy& policy() const { return policy_; }
  const Box& bounds() const { return bounds_; }
  static bool simd_available();
 private:
  Policy policy_;
  Box bounds_;
  std::size_t nx_, ny_, count_;
  bool compact_index_;
  std::uint64_t identity_;
  int fd_ = -1;
  const double* data_ = nullptr;
  std::vector<double> owned_;
  ControlBounds query_bounds_;
  bool bounds_ready_ = false;
  Key locate(const Point&, Key* nearest) const;
  Key first(const Point&) const;
  Stencil stencil(const Key&) const;
  Minimum finish_minimum(const std::vector<Point>&, const std::vector<double>&,
      const std::vector<std::int64_t>&, PrunedCache&, std::size_t seed, bool simd, bool compact = false) const;
  friend Minimum minimum_pruned(const Field&, const std::vector<Point>&,
      const std::vector<double>&, const std::vector<std::int64_t>&, PrunedCache&, bool);
  friend Minimum minimum_pruned_fast(const Field&, const std::vector<Point>&,
      const std::vector<double>&, const std::vector<std::int64_t>&, PrunedCache&, bool, bool, bool);
};
struct Minimum {
  double clearance = 0, field_value = 0;
  std::size_t index = 0;
  std::int64_t sphere_id = -1;
  Point gradient{};
  bool active_support_all_cap = false;
};
Minimum minimum(const Field&, const std::vector<Point>&, const std::vector<double>& radii,
                const std::vector<std::int64_t>& ids, QueryCache&, bool simd = true);
Minimum minimum_pruned(const Field&, const std::vector<Point>&, const std::vector<double>& radii,
                       const std::vector<std::int64_t>& ids, PrunedCache&, bool simd = true);
Minimum minimum_pruned_fast(const Field&, const std::vector<Point>&, const std::vector<double>& radii,
    const std::vector<std::int64_t>& ids, PrunedCache&, bool coarse_simd = true, bool value_simd = true,
    bool compact_selection = true);
} // namespace method05
