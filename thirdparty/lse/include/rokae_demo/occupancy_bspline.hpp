#pragma once

#include <rokae_demo/conservative_voxelization.hpp>
#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace rokae_demo
{
struct OccupancyBSplineOptions
{
  double threshold = 0.1;
  std::size_t max_coefficients = 2000000; // sum across radius layers
  std::size_t max_update_contributions = 50000000;
  std::size_t max_stencil_candidates = 2000000; // per radius layer
};

struct OccupancyBSplineSample
{
  double value = 0.0; // dimensionless, positive denotes conservative free space
  Eigen::Vector3d gradient = Eigen::Vector3d::Zero(); // 1/m
  Eigen::Matrix3d hessian = Eigen::Matrix3d::Zero(); // 1/m^2, if requested
};

struct OccupancyClearanceSample
{
  double barrier_m = 0.0; // signed C2 proxy; negative is not penetration depth
  std::optional<double> clearance_lower_bound_m; // only valid when raw F >= 0
  Eigen::Vector3d gradient = Eigen::Vector3d::Zero(); // m/m
  Eigen::Matrix3d hessian_per_m = Eigen::Matrix3d::Zero();
};

struct OccupancyBSplineUpdate
{
  bool unchanged = false;
  bool initial = false;
  std::uint64_t generation = 0;
  std::size_t added_voxels = 0, removed_voxels = 0;
  std::size_t contributions = 0;
  std::size_t changed_coefficients = 0; // binary 0 <-> 1 transitions
  std::size_t reference_count_changes = 0;
};

// Complete snapshot semantics. A coefficient is one exactly when at least one
// source voxel's dilation covers it; reference counts are NOT spline amplitudes.
// Update is transactional. Serialize updates and queries; batch queries may run
// concurrently with each other while the map is unchanged.
class OccupancyBSpline
{
public:
  static constexpr std::int64_t maximum_abs_index = std::int64_t{1} << 30;
  // Padding in voxel units covers rounded grid planes and normalized-coordinate
  // arithmetic within the supported index range. It also gives threshold slack.
  static constexpr double coordinate_guard = 1e-5;

  OccupancyBSpline(double voxel_size, std::vector<double> dilation_radii,
                   const OccupancyBSplineOptions& options = {});

  OccupancyBSplineUpdate update(const std::vector<VoxelIndex>& sorted_keys);
  OccupancyBSplineUpdate rebuild(const std::vector<VoxelIndex>& sorted_keys);
  OccupancyBSplineSample evaluate(const Eigen::Vector3d& point,
                                 std::size_t layer, bool hessian = false) const;
  OccupancyClearanceSample evaluateMetric(const Eigen::Vector3d& point,
                                         std::size_t layer, bool hessian = false) const;
  // Convert a sample from this field without a second 64-control lookup.
  OccupancyClearanceSample metricSample(const OccupancyBSplineSample&) const;

  double voxelSize() const { return h_; }
  double threshold() const { return options_.threshold; }
  double gradientNormBoundPerMeter() const { return gradient_bound_; }
  double clearanceScaleMeters() const { return clearance_scale_; }
  static double maximumThreshold();
  std::uint64_t generation() const { return generation_; }
  std::size_t layerCount() const { return layers_.size(); }
  double dilationRadius(std::size_t layer) const;
  std::size_t stencilSize(std::size_t layer) const;
  std::size_t coefficientCount(std::size_t layer) const;
  std::uint64_t referenceCount(std::size_t layer, const VoxelIndex& key) const;
  std::size_t layerForRadius(double radius) const;
  const std::vector<VoxelIndex>& occupiedKeys() const { return occupied_; }
  const OccupancyBSplineOptions& options() const { return options_; }

private:
  struct KeyHash
  {
    std::size_t operator()(const VoxelIndex& key) const noexcept;
  };
  struct Layer
  {
    double radius = 0;
    std::vector<VoxelIndex> stencil;
    std::unordered_map<VoxelIndex, std::uint64_t, KeyHash> counts;
  };
  double h_;
  double gradient_bound_ = 0, clearance_scale_ = 0;
  OccupancyBSplineOptions options_;
  std::vector<Layer> layers_;
  std::vector<VoxelIndex> occupied_;
  bool initialized_ = false;
  std::uint64_t generation_ = 0;
};
} // namespace rokae_demo
