#include "spatial_bounds.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace method04 {
SpatialBounds::SpatialBounds(double cell, double l, double roundoff,
                             std::size_t bytes)
    : cell_size_(cell), lipschitz_(l), roundoff_(roundoff), capacity_(bytes/charge) {
  if (!(cell>0) || !std::isfinite(cell) || !(l>0) || !std::isfinite(l) ||
      roundoff<0 || !std::isfinite(roundoff) || !capacity_)
    throw std::invalid_argument("Invalid spatial LSE bound cache");
}
std::size_t SpatialBounds::Hash::operator()(const Key& k) const {
  std::size_t h=0;
  for(auto v:k) h^=std::hash<int64_t>{}(v)+std::size_t{0x9e3779b9}+(h<<6)+(h>>2);
  return h;
}
bool SpatialBounds::key(const Point& p, Key& k) const {
  const double xyz[]{p.x,p.y,p.z};
  for(int d=0;d<3;++d) {
    const long double v=std::floor(static_cast<long double>(xyz[d])/cell_size_);
    // Allow neighboring bins without signed overflow.
    if(!std::isfinite(v) || v<=std::numeric_limits<int64_t>::min()+2.L ||
       v>=std::numeric_limits<int64_t>::max()-2.L) return false;
    k[d]=static_cast<int64_t>(v);
  }
  return true;
}
SpatialBounds::Statistics SpatialBounds::lower_bounds(
    const std::vector<Point>& points, std::vector<double>& lower) const {
  lower.assign(points.size(),-INFINITY);
  Statistics stats;stats.points=points.size();
  std::shared_lock<std::shared_mutex> lock(mutex_);
  for(std::size_t i=0;i<points.size();++i) {
    Key k;if(!key(points[i],k)) continue;
    for(int x=-1;x<=1;++x) for(int y=-1;y<=1;++y) for(int z=-1;z<=1;++z) {
      const auto found=lookup_.find({k[0]+x,k[1]+y,k[2]+z});
      if(found==lookup_.end()) continue;
      const auto& cell=*found->second;
      for(unsigned j=0;j<8;++j) if(cell.mask&(1u<<j)) {
        const auto& s=cell.samples[j];
        const double radius=std::hypot(points[i].x-s.point.x,
                                     points[i].y-s.point.y,points[i].z-s.point.z);
        const double bound=std::nextafter(s.value-lipschitz_*radius-roundoff_,-INFINITY);
        lower[i]=std::max(lower[i],bound);++stats.samples;
      }
    }
    stats.hits+=std::isfinite(lower[i]);
  }
  return stats;
}
void SpatialBounds::record(const std::vector<Point>& points,
                           const std::vector<double>& values) {
  if(points.size()!=values.size()) throw std::invalid_argument("Spatial sample count");
  std::unique_lock<std::shared_mutex> lock(mutex_);
  for(std::size_t i=0;i<points.size();++i) {
    Key k;if(!key(points[i],k) || !std::isfinite(values[i])) continue;
    auto found=lookup_.find(k);
    if(found==lookup_.end()) {
      if(cells_.size()==capacity_) {
        lookup_.erase(cells_.back().key);cells_.pop_back();++evictions_;
      }
      cells_.push_front({k});lookup_.emplace(k,cells_.begin());
    } else cells_.splice(cells_.begin(),cells_,found->second);
    auto& c=cells_.front();
    const unsigned octant=(points[i].x>=(static_cast<long double>(k[0])+.5L)*cell_size_ ? 1u:0u)|
        (points[i].y>=(static_cast<long double>(k[1])+.5L)*cell_size_ ? 2u:0u)|
        (points[i].z>=(static_cast<long double>(k[2])+.5L)*cell_size_ ? 4u:0u);
    c.samples[octant]={points[i],values[i]};c.mask|=1u<<octant;
  }
}
void SpatialBounds::clear() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  cells_.clear();lookup_.clear();evictions_=0;
}
std::array<std::size_t,3> SpatialBounds::statistics() const {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  return {cells_.size(),cells_.size()*charge,evictions_};
}
}
