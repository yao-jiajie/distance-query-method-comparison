#pragma once

#include <rokae_demo/occupancy_bspline.hpp>
#include <rokae_demo/distance_bspline.hpp>
#include <rokae_demo/spherical_robot_model.hpp>
#include <rokae_demo/halfspace_batch.hpp>

#include <memory>
#include <string>
#include <vector>

namespace rokae_demo
{
// Upward rounding, including when grouping radii into meter-sized buckets.
double conservativeSphereRadius(double radius, double margin, double step = 0);
enum class DistanceFullQueryMode { Direct, Cached, SIMD };

struct SphereBarrierOptions
{
  double margin = 0;
  double alpha = 0; // inverse field value unit; choose exactly one alpha/error
  double max_smoothing_error = 0.005; // dimensionless occupancy, meters distance
  std::size_t workers = 1;
  bool spatial_hessian = false;
  std::size_t serial_query_threshold = 64; // packed full; query mode only without Hessian
  DistanceFullQueryMode full_query_mode = DistanceFullQueryMode::Direct;
};

struct LinkBarrierResult
{
  std::string link_name, joint_name;
  int configuration_index = -1;
  std::vector<std::string> source_links;
  std::size_t sphere_count = 0, minimum_sphere = 0;
  double value = 0, hard_minimum = 0, smoothing_bound = 0;
  Eigen::VectorXd gradient_q;
};

struct BarrierPhaseTimes
{
  double kinematics_ms = 0, field_ms = 0, reduction_ms = 0;
  std::size_t serial_sphere_queries = 0;
  std::size_t simd_sphere_queries = 0;
};

class SphereBarrierEvaluator;
struct SphereBarrierWorkspace
{
  const SphereBarrierEvaluator* owner = nullptr;
  RobotKinematicsWorkspace robot;
  std::vector<OccupancyBSplineSample> samples;
  std::vector<double> environment_values_m; // distance backend, before radius deduction
  std::vector<LinkBarrierResult> links;
  std::shared_ptr<halfspace::detail::BatchWorkerPool> pool;
  std::uint64_t generation = 0;
  std::shared_ptr<DistanceBSplineQueryCache> distance_cache;
  std::shared_ptr<DistanceBSplineFullQueryCache> full_distance_cache;
  std::vector<DistanceBSplineSample> full_distance_samples;
  std::vector<std::size_t> full_simd_counts;
  std::vector<Eigen::Vector3d> distance_query_points;
  DistanceBSplineQueryPreparation query_preparation;
};

class SphereBarrierEvaluator
{
public:
  SphereBarrierEvaluator(const SphericalRobotModel&, const OccupancyBSpline&,
                         const SphereBarrierOptions& = {});
  SphereBarrierEvaluator(const SphericalRobotModel&, const DistanceBSpline&,
                         const SphereBarrierOptions& = {});
  SphereBarrierWorkspace makeWorkspace() const;
  // Workspace preparation and map updates are sequential; spatial querying is read-only.
  const std::vector<LinkBarrierResult>& evaluate(
      const Eigen::Ref<const Eigen::VectorXd>& q,
      const Eigen::Isometry3d& field_T_base, SphereBarrierWorkspace&,
      BarrierPhaseTimes* profile = nullptr) const;
  std::size_t sphereLayer(std::size_t sphere) const { return sphere_layers_.at(sphere); }
  double radiusDeduction(std::size_t sphere) const { return radius_deductions_.at(sphere); }
  std::size_t workerCount() const { return workers_; }
  double alpha() const { return alpha_; }
  double maximumSmoothingBound() const { return maximum_error_; }
  bool spatialHessian() const { return options_.spatial_hessian; }
private:
  SphereBarrierEvaluator(const SphericalRobotModel&, const OccupancyBSpline*,
                         const DistanceBSpline*, const SphereBarrierOptions&);
  struct Group
  {
    std::string link, joint;
    int configuration_index = -1;
    std::vector<std::string> source_links;
    std::vector<std::size_t> spheres;
  };
  const SphericalRobotModel* robot_;
  const OccupancyBSpline* field_;
  const DistanceBSpline* distance_field_;
  SphereBarrierOptions options_;
  std::size_t workers_;
  double alpha_, maximum_error_;
  std::vector<std::size_t> sphere_layers_;
  std::vector<double> radius_deductions_;
  std::vector<Group> groups_;
};
} // namespace rokae_demo
