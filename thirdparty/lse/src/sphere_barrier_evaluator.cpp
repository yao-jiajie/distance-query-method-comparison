#include <rokae_demo/sphere_barrier_evaluator.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rokae_demo
{
double conservativeSphereRadius(double radius,double margin,double step)
{
  if(!std::isfinite(radius) || !std::isfinite(margin) || !std::isfinite(step) ||
     radius < 0 || margin < 0 || step < 0)
    throw std::invalid_argument("Invalid sphere radius, margin or radius step");
  const long double exact = static_cast<long double>(radius)+margin;
  const long double rounded = step > 0 ? std::ceil(exact/step)*step : exact;
  double result = static_cast<double>(rounded);
  // A single upward ulp also covers long-double division/multiplication rounding.
  if(result > 0) result = std::nextafter(result,std::numeric_limits<double>::infinity());
  if(!std::isfinite(result) || result < exact)
    throw std::overflow_error("Unrepresentable sphere dilation radius");
  return result;
}

SphereBarrierEvaluator::SphereBarrierEvaluator(const SphericalRobotModel& robot,
    const OccupancyBSpline& field,const SphereBarrierOptions& options)
    : SphereBarrierEvaluator(robot,&field,nullptr,options) {}

SphereBarrierEvaluator::SphereBarrierEvaluator(const SphericalRobotModel& robot,
    const DistanceBSpline& field,const SphereBarrierOptions& options)
    : SphereBarrierEvaluator(robot,nullptr,&field,options) {}

SphereBarrierEvaluator::SphereBarrierEvaluator(const SphericalRobotModel& robot,
    const OccupancyBSpline* field,const DistanceBSpline* distance,const SphereBarrierOptions& options)
    : robot_(&robot),field_(field),distance_field_(distance),options_(options),
      workers_(std::min(options.workers,robot.spheres().size()))
{
  if(!workers_ || !std::isfinite(options.margin) || options.margin < 0 ||
     !std::isfinite(options.alpha) || options.alpha < 0 ||
     !std::isfinite(options.max_smoothing_error) || options.max_smoothing_error < 0 ||
     ((options.alpha > 0) == (options.max_smoothing_error > 0)))
    throw std::invalid_argument("Choose one positive barrier alpha/error and a nonnegative margin");
  if(options.full_query_mode!=DistanceFullQueryMode::Direct && options.full_query_mode!=DistanceFullQueryMode::Cached &&
     options.full_query_mode!=DistanceFullQueryMode::SIMD) throw std::invalid_argument("Invalid full distance query mode");
  std::vector<Group> groups(robot.dof());
  for(const auto& joint : robot.joints()) if(joint.configuration_index >= 0)
  {
    auto& group=groups[static_cast<std::size_t>(joint.configuration_index)];
    group.link=robot.links()[joint.child_link].name;
    group.joint=joint.name;
    group.configuration_index=joint.configuration_index;
  }
  for(std::size_t i=0; i<robot.spheres().size(); ++i)
  {
    const auto& sphere=robot.spheres()[i];
    const auto radius=conservativeSphereRadius(sphere.radius,options.margin);
    radius_deductions_.push_back(radius);
    sphere_layers_.push_back(field ? field->layerForRadius(radius) : 0);
    std::size_t link=sphere.link_index;
    int configuration=-1;
    while(link != robot.rootLink())
    {
      const int parent=robot.links()[link].parent_joint;
      if(parent < 0) throw std::logic_error("Broken robot ancestor chain");
      const auto& joint=robot.joints()[static_cast<std::size_t>(parent)];
      if(joint.configuration_index >= 0) { configuration=joint.configuration_index; break; }
      link=joint.parent_link;
    }
    if(configuration < 0) continue; // root spheres remain in diagnostics
    auto& group=groups[static_cast<std::size_t>(configuration)];
    group.spheres.push_back(i);
    if(std::find(group.source_links.begin(),group.source_links.end(),sphere.link_name)==group.source_links.end())
      group.source_links.push_back(sphere.link_name);
  }
  std::size_t maximum=0;
  for(auto& group : groups) if(!group.spheres.empty())
  { maximum=std::max(maximum,group.spheres.size()); groups_.push_back(std::move(group)); }
  if(groups_.empty()) throw std::invalid_argument("Robot has no movable sphere groups");
  const double weight=maximum > 1 ? std::log(static_cast<double>(maximum)) : 0;
  alpha_=options.alpha > 0 ? options.alpha :
      std::nextafter((weight > 0 ? weight : 1)/options.max_smoothing_error,
                     std::numeric_limits<double>::infinity());
  maximum_error_=weight > 0 ? std::nextafter(weight/alpha_,
                     std::numeric_limits<double>::infinity()) : 0;
  const double available=field ? field->threshold() : distance->farFieldValueMeters()-
      *std::max_element(radius_deductions_.begin(),radius_deductions_.end());
  if(!std::isfinite(alpha_) || !std::isfinite(maximum_error_) ||
     !(alpha_ > 0) || maximum_error_ >= available)
    throw std::invalid_argument(field ? "Barrier smoothing must leave positive values in empty space" :
        "distance-cap too small for sphere radius + margin + interpolation/smoothing corrections");
}

SphereBarrierWorkspace SphereBarrierEvaluator::makeWorkspace() const
{
  SphereBarrierWorkspace w;
  w.owner=this;
  w.robot=robot_->makeWorkspace();
  w.samples.resize(robot_->spheres().size());
  w.environment_values_m.resize(robot_->spheres().size());
  w.pool=std::make_shared<halfspace::detail::BatchWorkerPool>(workers_);
  if(distance_field_ && distance_field_->options().query_only)
  {
    w.distance_cache=std::make_shared<DistanceBSplineQueryCache>();
    w.distance_query_points.resize(robot_->spheres().size());
  }
  else if(distance_field_ && options_.full_query_mode!=DistanceFullQueryMode::Direct)
  {
    w.full_distance_cache=std::make_shared<DistanceBSplineFullQueryCache>();
    w.distance_query_points.resize(robot_->spheres().size());
    w.full_distance_samples.resize(robot_->spheres().size());
    w.full_simd_counts.resize(workers_);
  }
  for(const auto& group : groups_)
  {
    LinkBarrierResult result;
    result.link_name=group.link; result.joint_name=group.joint;
    result.configuration_index=group.configuration_index;
    result.source_links=group.source_links;
    result.sphere_count=group.spheres.size();
    result.gradient_q=Eigen::VectorXd::Zero(static_cast<Eigen::Index>(robot_->dof()));
    w.links.push_back(std::move(result));
  }
  return w;
}

const std::vector<LinkBarrierResult>& SphereBarrierEvaluator::evaluate(
    const Eigen::Ref<const Eigen::VectorXd>& q,const Eigen::Isometry3d& transform,
    SphereBarrierWorkspace& w,BarrierPhaseTimes* profile) const
{
  using Clock=std::chrono::steady_clock;
  auto start=profile ? Clock::now() : Clock::time_point{};
  if(w.owner != this || w.samples.size()!=robot_->spheres().size() || w.environment_values_m.size()!=w.samples.size() ||
     w.links.size()!=groups_.size() || !w.pool || w.pool->workerCount()!=workers_)
    throw std::invalid_argument("Wrong sphere barrier workspace");
  robot_->computeSphereKinematics(q,transform,w.robot);
  const auto measure=[&]() {
    const auto now=Clock::now();
    const double elapsed=std::chrono::duration<double,std::milli>(now-start).count();
    start=now; return elapsed;
  };
  if(profile) profile->kinematics_ms=measure();
  const auto generation=field_ ? field_->generation() : distance_field_->generation();
  if(distance_field_ && distance_field_->options().query_only)
  {
    if(!w.distance_cache || w.distance_query_points.size()!=w.robot.spheres.size())
      throw std::invalid_argument("Wrong distance query workspace");
    for(std::size_t i=0; i<w.robot.spheres.size(); ++i) w.distance_query_points[i]=w.robot.spheres[i].center_field;
    w.query_preparation=distance_field_->prepareQueries(w.distance_query_points,*w.distance_cache);
  }
  else if(w.full_distance_cache)
  {
    if(w.distance_query_points.size()!=w.robot.spheres.size() || w.full_distance_samples.size()!=w.robot.spheres.size() ||
       w.full_simd_counts.size()!=workers_)
      throw std::invalid_argument("Wrong full distance query workspace");
    for(std::size_t i=0; i<w.robot.spheres.size(); ++i) w.distance_query_points[i]=w.robot.spheres[i].center_field;
    w.query_preparation=distance_field_->prepareFullQueries(w.distance_query_points,*w.full_distance_cache);
  }
  auto& simd_counts=w.full_simd_counts;
  std::fill(simd_counts.begin(),simd_counts.end(),0);
  const auto sample_batch=[&](std::size_t worker,std::size_t begin,std::size_t end) {
        if(w.full_distance_cache)
          simd_counts[worker]=distance_field_->evaluateFullPreparedBatch(w.distance_query_points,*w.full_distance_cache,
              begin,end,w.full_distance_samples,options_.spatial_hessian,options_.full_query_mode==DistanceFullQueryMode::SIMD);
        for(std::size_t i=begin; i<end; ++i)
          if(field_)
            w.samples[i]=field_->evaluate(w.robot.spheres[i].center_field,
                                        sphere_layers_[i],options_.spatial_hessian);
          else
          {
            const auto sample=w.full_distance_cache ? w.full_distance_samples[i] : w.distance_cache ?
                distance_field_->evaluatePrepared(w.robot.spheres[i].center_field,i,*w.distance_cache,options_.spatial_hessian) :
                distance_field_->evaluate(w.robot.spheres[i].center_field,options_.spatial_hessian);
            w.environment_values_m[i]=sample.value_m;
            w.samples[i].value=sample.value_m-radius_deductions_[i];
            w.samples[i].gradient=sample.gradient; w.samples[i].hessian=sample.hessian_per_m;
          }
      };
  const bool serial=(w.full_distance_cache || (w.distance_cache && !options_.spatial_hessian)) &&
      w.samples.size()<=options_.serial_query_threshold && w.query_preparation.stencil_control_slots==w.samples.size()*64;
  if(serial) sample_batch(0,0,w.samples.size());
  else halfspace::detail::evaluatePointBatch(w.samples.size(),*w.pool,sample_batch);
  if(profile) profile->serial_sphere_queries=serial ? w.samples.size() : 0;
  if(profile)
  {
    profile->simd_sphere_queries=0;
    for(auto count : simd_counts) profile->simd_sphere_queries+=count;
  }
  if(profile) profile->field_ms=measure();
  for(std::size_t l=0; l<groups_.size(); ++l)
  {
    const auto& group=groups_[l]; auto& result=w.links[l];
    result.minimum_sphere=*std::min_element(group.spheres.begin(),group.spheres.end(),
        [&](std::size_t a,std::size_t b) { return w.samples[a].value < w.samples[b].value; });
    result.hard_minimum=w.samples[result.minimum_sphere].value;
    result.gradient_q.setZero();
    double total=0;
    for(const auto i : group.spheres)
    {
      const double weight=std::exp(-alpha_*(w.samples[i].value-result.hard_minimum));
      total+=weight;
      result.gradient_q.noalias()+=weight*w.robot.spheres[i].jacobian.transpose()*w.samples[i].gradient;
    }
    result.value=result.hard_minimum-std::log(total)/alpha_;
    result.gradient_q/=total;
    result.smoothing_bound=group.spheres.size()>1 ?
        std::nextafter(std::log(static_cast<double>(group.spheres.size()))/alpha_,
                       std::numeric_limits<double>::infinity()) : 0;
    if(!std::isfinite(result.value) || !result.gradient_q.allFinite() ||
       result.value > result.hard_minimum)
      throw std::overflow_error("Invalid link barrier result");
  }
  w.generation=generation;
  if(profile) profile->reduction_ms=measure();
  return w.links;
}
} // namespace rokae_demo
