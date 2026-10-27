#include <rokae_demo/occupancy_bspline.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rokae_demo
{
namespace
{
double beta(double t)
{
  t = std::abs(t);
  return t < 1 ? (4 - 6*t*t + 3*t*t*t)/6 :
         t < 2 ? (2-t)*(2-t)*(2-t)/6 : 0;
}

void validKey(const VoxelIndex& key)
{
  for(const auto value : key)
    if(value < -OccupancyBSpline::maximum_abs_index ||
       value > OccupancyBSpline::maximum_abs_index)
      throw std::out_of_range("B-spline voxel index exceeds supported grid range");
}

VoxelIndex translated(const VoxelIndex& key, const VoxelIndex& offset)
{
  VoxelIndex result{};
  for(unsigned a = 0; a < 3; ++a)
  {
    // Inputs have already been bounded to +/- 2^30, so addition fits int64.
    result[a] = key[a] + offset[a];
  }
  validKey(result);
  return result;
}

struct AxisWeights
{
  std::int64_t first;
  double w[4], d[4], dd[4];
};

AxisWeights weights(double coordinate, double h)
{
  const double normalized = coordinate/h - 0.5; // centers at (key+0.5)*h
  if(!std::isfinite(normalized) ||
     std::abs(normalized) > OccupancyBSpline::maximum_abs_index - 4)
    throw std::out_of_range("B-spline query exceeds supported grid range");
  const double cell = std::floor(normalized), t = normalized - cell;
  AxisWeights a{};
  a.first = static_cast<std::int64_t>(cell) - 1;
  a.w[0] = (1-t)*(1-t)*(1-t)/6;
  a.w[1] = (3*t*t*t-6*t*t+4)/6;
  a.w[2] = (-3*t*t*t+3*t*t+3*t+1)/6;
  a.w[3] = t*t*t/6;
  a.d[0] = -(1-t)*(1-t)/2;
  a.d[1] = 1.5*t*t-2*t;
  a.d[2] = -1.5*t*t+t+0.5;
  a.d[3] = t*t/2;
  a.dd[0] = 1-t;
  a.dd[1] = 3*t-2;
  a.dd[2] = 1-3*t;
  a.dd[3] = t;
  return a;
}
} // namespace

std::size_t OccupancyBSpline::KeyHash::operator()(const VoxelIndex& key) const noexcept
{
  std::uint64_t result = 0x9e3779b97f4a7c15ULL;
  for(const auto value : key)
  {
    auto x = static_cast<std::uint64_t>(value) + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27))*0x94d049bb133111ebULL;
    x ^= x >> 31;
    result ^= x + (result << 6) + (result >> 2);
  }
  return static_cast<std::size_t>(result);
}

double OccupancyBSpline::maximumThreshold()
{
  const double minimum = beta(0.5 + coordinate_guard);
  return std::nextafter(minimum*minimum*minimum - 1e-12, 0.0);
}

OccupancyBSpline::OccupancyBSpline(double h, std::vector<double> radii,
                                 const OccupancyBSplineOptions& options)
    : h_(h), options_(options)
{
  if(!std::isfinite(h) || h <= 0 || !std::isfinite(1/h) ||
     !std::isfinite(1/h/h) || !std::isfinite(h*maximum_abs_index) ||
     !std::isfinite(options.threshold) || options.threshold <= 0 ||
     options.threshold >= maximumThreshold() || !options.max_coefficients ||
     options.max_coefficients > std::numeric_limits<std::size_t>::max()/2 ||
     !options.max_update_contributions ||
     options.max_update_contributions > static_cast<std::size_t>(
         std::numeric_limits<std::int64_t>::max()) ||
     !options.max_stencil_candidates || radii.empty())
    throw std::invalid_argument("Invalid B-spline grid, threshold, radii or work limits");
  // Each cubic axis has positive derivative weights summing to
  // 1/2+t-t^2 <= 3/4. Binary controls and the other axes' nonnegative
  // partition of unity imply |dF/dx_a| <= 3/(4h).
  const double normalized_bound = std::nextafter(
      .75*std::sqrt(3.)*(1+16*std::numeric_limits<double>::epsilon()),
      std::numeric_limits<double>::infinity());
  gradient_bound_ = std::nextafter(normalized_bound/h_,
      std::numeric_limits<double>::infinity());
  clearance_scale_ = std::nextafter(1/gradient_bound_,0.);
  if(!std::isfinite(gradient_bound_) || !std::isfinite(clearance_scale_) ||
     gradient_bound_ <= 0 || clearance_scale_ <= 0)
    throw std::invalid_argument("Unrepresentable B-spline metric scale");
  for(double radius : radii)
    if(!std::isfinite(radius) || radius < 0)
      throw std::invalid_argument("B-spline dilation radii must be finite and nonnegative");
  std::sort(radii.begin(), radii.end());
  radii.erase(std::unique(radii.begin(), radii.end()), radii.end());
  for(const double radius : radii)
  {
    Layer layer;
    layer.radius = radius;
    if(radius == 0)
      layer.stencil.push_back({0,0,0});
    else
    {
      const long double normalized = static_cast<long double>(radius)/h + coordinate_guard;
      const long double extent = std::ceil(normalized) + 1;
      if(!std::isfinite(extent) || extent > maximum_abs_index ||
         extent*2+1 > options.max_stencil_candidates)
        throw std::length_error("B-spline dilation stencil exceeds candidate limit");
      const auto n = static_cast<std::int64_t>(extent);
      const auto side = static_cast<std::size_t>(2*n+1);
      if(side > options.max_stencil_candidates/side ||
         side*side > options.max_stencil_candidates/side)
        throw std::length_error("B-spline dilation stencil exceeds candidate limit");
      for(std::int64_t x=-n; x<=n; ++x)
        for(std::int64_t y=-n; y<=n; ++y)
          for(std::int64_t z=-n; z<=n; ++z)
          {
            const auto gap=[](std::int64_t v) {
              return static_cast<long double>(std::max(std::abs(v)-1, std::int64_t{0}));
            };
            // Minimum distance between two closed grid cells. Including every
            // intersecting target cell covers source_cell (+) Euclidean ball.
            if(std::hypot(gap(x),gap(y),gap(z)) <= normalized)
              layer.stencil.push_back({x,y,z});
          }
    }
    layers_.push_back(std::move(layer));
  }
}

OccupancyBSplineUpdate OccupancyBSpline::update(const std::vector<VoxelIndex>& keys)
{
  if(!std::is_sorted(keys.begin(),keys.end()) ||
     std::adjacent_find(keys.begin(),keys.end()) != keys.end())
    throw std::invalid_argument("B-spline snapshot keys must be sorted and unique");
  for(const auto& key : keys) validKey(key);
  OccupancyBSplineUpdate stats;
  stats.initial = !initialized_;
  stats.generation = generation_;
  if(initialized_ && keys == occupied_)
  { stats.unchanged = true; return stats; }
  if(generation_ == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("B-spline generation overflow");
  if(keys.empty())
  {
    // A complete empty snapshot has no remaining overlap dependencies. Clear
    // the live coefficients directly rather than visiting every source stencil.
    stats.removed_voxels=occupied_.size();
    for(auto& layer : layers_)
    {
      stats.changed_coefficients+=layer.counts.size();
      stats.reference_count_changes+=layer.counts.size();
      layer.counts.clear();
    }
    occupied_.clear(); initialized_=true;
    stats.generation=++generation_;
    return stats;
  }
  std::vector<VoxelIndex> added, removed;
  std::set_difference(keys.begin(),keys.end(),occupied_.begin(),occupied_.end(),
                      std::back_inserter(added));
  std::set_difference(occupied_.begin(),occupied_.end(),keys.begin(),keys.end(),
                      std::back_inserter(removed));
  stats.added_voxels = added.size(); stats.removed_voxels = removed.size();
  std::size_t stencil_sum = 0;
  for(const auto& layer : layers_)
  {
    if(layer.stencil.size() > options_.max_update_contributions - stencil_sum)
      throw std::length_error("B-spline update exceeds contribution limit");
    stencil_sum += layer.stencil.size();
  }
  if(added.size() > options_.max_update_contributions ||
     removed.size() > options_.max_update_contributions - added.size())
    throw std::length_error("B-spline update exceeds contribution limit");
  const auto changed = added.size() + removed.size();
  if(changed > options_.max_update_contributions/stencil_sum)
    throw std::length_error("B-spline update exceeds contribution limit");
  stats.contributions = changed*stencil_sum;
  using Journal = std::unordered_map<VoxelIndex,std::int64_t,KeyHash>;
  std::vector<Journal> journals(layers_.size());
  std::size_t journal_entries = 0;
  for(std::size_t l=0; l<layers_.size(); ++l)
  {
    const auto record = [&](const VoxelIndex& source, std::int64_t sign) {
      for(const auto& offset : layers_[l].stencil)
      {
        const auto key = translated(source,offset);
        auto [it,inserted] = journals[l].try_emplace(key,0);
        if(inserted && ++journal_entries > 2*options_.max_coefficients)
          throw std::length_error("B-spline update journal exceeds coefficient limit");
        it->second += sign;
      }
    };
    for(const auto& key : removed) record(key,-1);
    for(const auto& key : added) record(key,1);
  }
  std::size_t projected = 0, new_entries = 0;
  std::vector<std::size_t> additions(layers_.size());
  for(std::size_t l=0; l<layers_.size(); ++l)
  {
    std::size_t count = layers_[l].counts.size();
    for(const auto& [key,delta] : journals[l])
    {
      const auto found = layers_[l].counts.find(key);
      const std::uint64_t old = found == layers_[l].counts.end() ? 0 : found->second;
      if((delta < 0 && static_cast<std::uint64_t>(-delta) > old) ||
         (delta > 0 && static_cast<std::uint64_t>(delta) >
             std::numeric_limits<std::uint64_t>::max()-old))
        throw std::logic_error("Invalid B-spline dilation reference count");
      const auto next = delta < 0 ? old-static_cast<std::uint64_t>(-delta) :
                                    old+static_cast<std::uint64_t>(delta);
      if(delta) ++stats.reference_count_changes;
      if(!old && next) { ++count; ++additions[l]; ++new_entries; }
      if(old && !next) --count;
      if((old == 0) != (next == 0)) ++stats.changed_coefficients;
    }
    if(count > options_.max_coefficients - projected)
      throw std::length_error("B-spline map exceeds coefficient limit");
    projected += count;
  }
  // Allocate all resources before altering positive reference counts. New zero
  // entries are rolled back if allocation fails. Final commit cannot allocate.
  auto next_keys = keys;
  std::vector<std::pair<std::size_t,VoxelIndex>> inserted;
  inserted.reserve(new_entries);
  for(std::size_t l=0; l<layers_.size(); ++l)
    layers_[l].counts.reserve(layers_[l].counts.size()+additions[l]);
  try
  {
    for(std::size_t l=0; l<layers_.size(); ++l)
      for(const auto& [key,delta] : journals[l])
        if(delta > 0 && layers_[l].counts.find(key) == layers_[l].counts.end())
        {
          layers_[l].counts.emplace(key,0);
          inserted.emplace_back(l,key);
        }
  }
  catch(...)
  {
    for(const auto& entry : inserted) layers_[entry.first].counts.erase(entry.second);
    throw;
  }
  for(std::size_t l=0; l<layers_.size(); ++l)
    for(const auto& [key,delta] : journals[l])
      if(delta)
      {
        auto it = layers_[l].counts.find(key);
        it->second = delta < 0 ? it->second-static_cast<std::uint64_t>(-delta) :
                                it->second+static_cast<std::uint64_t>(delta);
        if(!it->second) layers_[l].counts.erase(it);
      }
  occupied_.swap(next_keys);
  initialized_ = true;
  stats.generation = ++generation_;
  return stats;
}

OccupancyBSplineUpdate OccupancyBSpline::rebuild(const std::vector<VoxelIndex>& keys)
{
  if(generation_ == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("B-spline generation overflow");
  std::vector<double> radii;
  for(const auto& layer : layers_) radii.push_back(layer.radius);
  OccupancyBSpline fresh(h_,std::move(radii),options_);
  auto stats=fresh.update(keys);
  layers_.swap(fresh.layers_);
  occupied_.swap(fresh.occupied_);
  initialized_=true;
  stats.generation=++generation_;
  return stats;
}

OccupancyBSplineSample OccupancyBSpline::evaluate(const Eigen::Vector3d& p,
                                                std::size_t layer,
                                                bool hessian) const
{
  if(!initialized_) throw std::logic_error("B-spline map has no published snapshot");
  if(!p.allFinite()) throw std::invalid_argument("Nonfinite B-spline query");
  const auto& counts = layers_.at(layer).counts;
  const AxisWeights a[3]{weights(p.x(),h_),weights(p.y(),h_),weights(p.z(),h_)};
  OccupancyBSplineSample result;
  result.value = options_.threshold;
  for(unsigned i=0; i<4; ++i) for(unsigned j=0; j<4; ++j) for(unsigned k=0; k<4; ++k)
  {
    const unsigned index[3]{i,j,k};
    const VoxelIndex key{a[0].first+i,a[1].first+j,a[2].first+k};
    if(counts.find(key) == counts.end()) continue;
    const double w[3]{a[0].w[i],a[1].w[j],a[2].w[k]};
    result.value -= w[0]*w[1]*w[2];
    for(unsigned axis=0; axis<3; ++axis)
    {
      const unsigned b=(axis+1)%3,c=(axis+2)%3;
      result.gradient[axis] -= a[axis].d[index[axis]]*w[b]*w[c]/h_;
      if(hessian)
        result.hessian(axis,axis) -= a[axis].dd[index[axis]]*w[b]*w[c]/h_/h_;
    }
    if(hessian)
      for(unsigned b=0; b<3; ++b) for(unsigned c=b+1; c<3; ++c)
      {
        const unsigned other=3-b-c;
        const double mixed = -a[b].d[index[b]]*a[c].d[index[c]]*w[other]/h_/h_;
        result.hessian(b,c) += mixed; result.hessian(c,b) += mixed;
      }
  }
  if(!std::isfinite(result.value) || !result.gradient.allFinite() ||
     !result.hessian.allFinite()) throw std::overflow_error("Nonfinite B-spline result");
  return result;
}

OccupancyClearanceSample OccupancyBSpline::metricSample(const OccupancyBSplineSample& raw) const
{
  OccupancyClearanceSample result;
  result.barrier_m=clearance_scale_*raw.value;
  result.gradient=clearance_scale_*raw.gradient;
  result.hessian_per_m=clearance_scale_*raw.hessian;
  if(!std::isfinite(result.barrier_m) || !result.gradient.allFinite() ||
     !result.hessian_per_m.allFinite())
    throw std::overflow_error("Nonfinite metric B-spline sample");
  if(raw.value >= 0) result.clearance_lower_bound_m=result.barrier_m;
  return result;
}

OccupancyClearanceSample OccupancyBSpline::evaluateMetric(const Eigen::Vector3d& point,
                                                         std::size_t layer,bool hessian) const
{ return metricSample(evaluate(point,layer,hessian)); }

double OccupancyBSpline::dilationRadius(std::size_t layer) const { return layers_.at(layer).radius; }
std::size_t OccupancyBSpline::stencilSize(std::size_t layer) const { return layers_.at(layer).stencil.size(); }
std::size_t OccupancyBSpline::coefficientCount(std::size_t layer) const { return layers_.at(layer).counts.size(); }
std::uint64_t OccupancyBSpline::referenceCount(std::size_t layer,const VoxelIndex& key) const
{
  const auto& counts=layers_.at(layer).counts;
  const auto found=counts.find(key);
  return found==counts.end() ? 0 : found->second;
}
std::size_t OccupancyBSpline::layerForRadius(double radius) const
{
  if(!std::isfinite(radius) || radius < 0) throw std::invalid_argument("Invalid sphere dilation radius");
  const auto found=std::lower_bound(layers_.begin(),layers_.end(),radius,
      [](const Layer& layer,double value) { return layer.radius < value; });
  if(found==layers_.end()) throw std::out_of_range("No B-spline layer covers sphere radius and margin");
  return static_cast<std::size_t>(found-layers_.begin());
}
} // namespace rokae_demo
