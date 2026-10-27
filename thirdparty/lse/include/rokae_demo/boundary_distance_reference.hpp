#pragma once
#include <rokae_demo/octree_boundary.hpp>
#include <rokae_demo/sparse_voxel_occupancy.hpp>
#include <numeric>

namespace rokae_demo
{
// Independent Euclidean distance to FINITE exposed rectangular patches.
// Validation/reference only, not used inside the smooth function or its gradient.
// Caller must certify boundary against the SAME occupancy snapshot first.
class BoundaryDistanceReference
{
  std::vector<OctreeBox> patches_;
  double h_;
  struct Node { OctreeBox box;std::size_t begin=0,end=0;int left=-1,right=-1; };
  std::vector<std::size_t> order_;
  std::vector<Node> nodes_;
  static double distance(const OctreeBox& b,const HS::Vec3& p)
  {
    const double x[]{p.x,p.y,p.z};double d[3]{};
    for(unsigned a=0;a<3;++a)d[a]=x[a]<b.lower[a] ? b.lower[a]-x[a] : x[a]>b.upper[a] ? x[a]-b.upper[a] : 0;
    return std::hypot(d[0],d[1],d[2]);
  }
  int build(std::size_t begin,std::size_t end)
  {
    Node n;n.begin=begin;n.end=end;n.box=patches_[order_[begin]];
    for(auto i=begin+1;i<end;++i)for(unsigned a=0;a<3;++a) {
      n.box.lower[a]=std::min(n.box.lower[a],patches_[order_[i]].lower[a]);
      n.box.upper[a]=std::max(n.box.upper[a],patches_[order_[i]].upper[a]);
    }
    const auto id=nodes_.size();nodes_.push_back(n);
    if(end-begin>8) {
      unsigned axis=0;for(unsigned a=1;a<3;++a)if(n.box.upper[a]-n.box.lower[a]>n.box.upper[axis]-n.box.lower[axis])axis=a;
      const auto middle=begin+(end-begin)/2;
      std::nth_element(order_.begin()+begin,order_.begin()+middle,order_.begin()+end,[&](auto i,auto j) {
        const auto a=patches_[i].lower[axis]+patches_[i].upper[axis],b=patches_[j].lower[axis]+patches_[j].upper[axis];
        return a==b ? i<j : a<b;
      });
      nodes_[id].left=build(begin,middle);nodes_[id].right=build(middle,end);
    }
    return static_cast<int>(id);
  }
public:
  BoundaryDistanceReference(double h,const OctreeBoundary& boundary): h_(h)
  {
    if(!std::isfinite(h) || h<=0 || boundary.patches.empty()) throw std::invalid_argument("Invalid boundary distance input");
    patches_.reserve(boundary.patches.size());
    for(const auto& p:boundary.patches)
    {
      if(p.axis>=3 || p.u0>=p.u1 || p.v0>=p.v1) throw std::invalid_argument("Invalid finite boundary patch");
      const auto corners=octreeBoundaryCorners(p); OctreeBox b;
      for(unsigned a=0;a<3;++a)
      {
        b.lower[a]=static_cast<double>(std::min(corners[0][a],corners[2][a]))*h;
        b.upper[a]=static_cast<double>(std::max(corners[0][a],corners[2][a]))*h;
        if(!std::isfinite(b.lower[a]) || !std::isfinite(b.upper[a])) throw std::invalid_argument("Nonfinite patch coordinates");
      }
      patches_.push_back(b);
    }
    order_.resize(patches_.size());std::iota(order_.begin(),order_.end(),0);nodes_.reserve(2*patches_.size());
    build(0,patches_.size());
  }
  std::size_t patchCount() const { return patches_.size(); }
  double unsignedDistanceLinear(const HS::Vec3& p) const
  {
    if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) throw std::invalid_argument("Nonfinite distance query");
    const double x[3]{p.x,p.y,p.z}; double result=INFINITY;
    for(const auto& b:patches_)
    {
      double d[3]{};
      for(unsigned a=0;a<3;++a) d[a]=x[a]<b.lower[a] ? b.lower[a]-x[a] : x[a]>b.upper[a] ? x[a]-b.upper[a] : 0;
      result=std::min(result,std::hypot(d[0],d[1],d[2]));
    }
    if(!std::isfinite(result)) throw std::overflow_error("Unrepresentable boundary distance");
    return result;
  }
  double unsignedDistance(const HS::Vec3& p) const
  {
    if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))throw std::invalid_argument("Nonfinite distance query");
    double best=INFINITY;
    const auto visit=[&](const auto& self,int id)->void {
      const auto& n=nodes_[id];const auto bound=distance(n.box,p);
      const auto margin=128*std::numeric_limits<double>::epsilon()*(1+std::abs(bound)+std::abs(best));
      if(std::isfinite(best) && bound>best+margin)return;
      if(n.left<0)for(auto i=n.begin;i<n.end;++i)best=std::min(best,distance(patches_[order_[i]],p));
      else {
        const auto a=distance(nodes_[n.left].box,p),b=distance(nodes_[n.right].box,p);
        if(a<=b) { self(self,n.left);self(self,n.right); }else { self(self,n.right);self(self,n.left); }
      }
    };
    visit(visit,0);
    if(!std::isfinite(best))throw std::overflow_error("Unrepresentable boundary distance");
    return best;
  }
  double signedDistance(const HS::Vec3& p,const SparseVoxelOccupancy& occupancy) const
  {
    if(occupancy.voxel_size!=h_) throw std::invalid_argument("Distance reference voxel size mismatch");
    const double distance=unsignedDistance(p);
    return distance==0 ? 0 : occupancy.contains(p) ? -distance : distance;
  }
};
} // namespace rokae_demo
