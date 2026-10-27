#pragma once
#include "boundary_interval.hpp"
#include <rokae_demo/distance_bspline.hpp>
#include <rokae_demo/sphere_barrier_evaluator.hpp>
#include <algorithm>
#include <map>

namespace rokae_demo::boundary
{
struct FieldBox { Interval value; std::array<Interval,3> gradient{}; bool coarse=false; std::size_t cells=0; };
inline FieldBox encloseField(const DistanceBSpline& field,const std::array<Interval,3>& p,
                             std::size_t max_cells=64)
{
  const Interval h(field.voxelSize()),cap(field.capMeters());
  const auto correction=Interval(field.interpolationCorrectionMeters());
  const double control_min=std::nextafter(-field.cellCoverRadiusMeters(),-INFINITY);
  FieldBox out; out.value=Interval(control_min,field.capMeters())-correction;
  const auto limit=Interval(.75)*(cap-Interval(control_min))/h;
  for(auto& g:out.gradient) g={-limit.hi,limit.hi};
  std::array<Interval,3> u;
  std::array<std::int64_t,3> first,last;
  std::size_t cells=1;
  for(int a=0;a<3;++a)
  {
    u[a]=p[a]/h-Interval(.5);
    if(!std::isfinite(u[a].lo) || !std::isfinite(u[a].hi) ||
       std::max(std::abs(u[a].lo),std::abs(u[a].hi))>DistanceBSpline::maximum_abs_index-4)
    { out.coarse=true; return out; }
    first[a]=static_cast<std::int64_t>(std::floor(u[a].lo));
    last[a]=static_cast<std::int64_t>(std::floor(u[a].hi));
    const auto count=static_cast<std::size_t>(last[a]-first[a]+1);
    if(count>max_cells || cells>max_cells/count) { out.coarse=true; return out; }
    cells*=count;
  }
  out.cells=cells;
  bool initial=true;
  for(auto x=first[0];x<=last[0];++x) for(auto y=first[1];y<=last[1];++y)
    for(auto z=first[2];z<=last[2];++z)
  {
    const std::int64_t cell[3]{x,y,z};
    Interval w[3][4],d[3][4];
    for(int a=0;a<3;++a)
    {
      const auto t=intersect(u[a]-Interval(static_cast<double>(cell[a])),Interval(0,1));
      const auto s=Interval(1)-t,t2=t*t,t3=t2*t;
      w[a][0]=s*s*s/Interval(6);
      w[a][1]=(Interval(3)*t3-Interval(6)*t2+Interval(4))/Interval(6);
      w[a][2]=(Interval(-3)*t3+Interval(3)*t2+Interval(3)*t+Interval(1))/Interval(6);
      w[a][3]=t3/Interval(6);
      for(auto& v:w[a]) v=intersect(v,Interval(0,1));
      d[a][0]=-(s*s)/Interval(2); d[a][1]=Interval(1.5)*t2-Interval(2)*t;
      d[a][2]=Interval(-1.5)*t2+t+Interval(.5); d[a][3]=t2/Interval(2);
    }
    FieldBox local; local.value=cap-correction;
    double smallest=field.capMeters(),largest=0;
    for(int i=0;i<4;++i) for(int j=0;j<4;++j) for(int k=0;k<4;++k)
    {
      const auto value=field.controlValue({x-1+i,y-1+j,z-1+k});
      smallest=std::min(smallest,value); largest=std::max(largest,value);
      const auto deficit=Interval(value)-cap;
      if(deficit.zero()) continue;
      const int index[3]{i,j,k};
      local.value=local.value+deficit*w[0][i]*w[1][j]*w[2][k];
      for(int a=0;a<3;++a)
        local.gradient[a]=local.gradient[a]+deficit*d[a][index[a]]*
            w[(a+1)%3][index[(a+1)%3]]*w[(a+2)%3][index[(a+2)%3]]/h;
    }
    // Nonnegative partition of unity gives an independent, often tighter bound.
    local.value=intersect(local.value,Interval(smallest,largest)-correction);
    for(auto& g:local.gradient) g=intersect(g,Interval(-limit.hi,limit.hi));
    if(initial) { out=local; initial=false; }
    else
    {
      out.value=hull(out.value,local.value);
      for(int a=0;a<3;++a) out.gradient[a]=hull(out.gradient[a],local.gradient[a]);
    }
  }
  out.cells=cells; return out;
}

struct Transform
{
  std::array<Jet,9> r{};
  std::array<Jet,3> p{};
};
inline Transform constant(const Eigen::Isometry3d& t)
{
  Transform r;
  for(int a=0;a<3;++a)
  {
    r.p[a]=Jet(t.translation()[a]);
    for(int b=0;b<3;++b) r.r[a*3+b]=Jet(t.linear()(a,b));
  }
  return r;
}
inline Transform multiply(const Transform& a,const Transform& b)
{
  Transform r;
  for(int i=0;i<3;++i)
  {
    r.p[i]=a.p[i];
    for(int k=0;k<3;++k) r.p[i]=r.p[i]+a.r[i*3+k]*b.p[k];
    for(int j=0;j<3;++j) for(int k=0;k<3;++k)
      r.r[i*3+j]=r.r[i*3+j]+a.r[i*3+k]*b.r[k*3+j];
  }
  return r;
}
inline Transform motion(const SphericalRobotJoint& joint,const Jet& q)
{
  Transform m=constant(Eigen::Isometry3d::Identity());
  if(joint.type==RobotJointType::PRISMATIC)
    for(int a=0;a<3;++a) m.p[a]=q*Jet(joint.axis_joint[a]);
  else if(joint.type!=RobotJointType::FIXED)
  {
    const auto c=cos(q),s=sin(q);
    for(int a=0;a<3;++a) for(int b=0;b<3;++b)
    {
      const auto aa=Jet(joint.axis_joint[a])*Jet(joint.axis_joint[b]);
      m.r[a*3+b]=(Jet(a==b ? 1 : 0)-aa)*c+aa;
    }
    m.r[1]=m.r[1]-s*Jet(joint.axis_joint[2]); m.r[2]=m.r[2]+s*Jet(joint.axis_joint[1]);
    m.r[3]=m.r[3]+s*Jet(joint.axis_joint[2]); m.r[5]=m.r[5]-s*Jet(joint.axis_joint[0]);
    m.r[6]=m.r[6]-s*Jet(joint.axis_joint[1]); m.r[7]=m.r[7]+s*Jet(joint.axis_joint[0]);
  }
  return m;
}
struct LinkBox
{
  Interval value;
  std::vector<Interval> gradient;
  std::size_t coarse_spheres=0,spatial_cells=0;
};
inline std::vector<std::vector<std::size_t>> sphereGroups(const SphericalRobotModel& robot,
                                                         const SphereBarrierWorkspace& w)
{
  std::vector<std::vector<std::size_t>> groups(w.links.size());
  for(std::size_t i=0;i<robot.spheres().size();++i)
  {
    auto link=robot.spheres()[i].link_index;
    while(link!=robot.rootLink())
    {
      const auto& joint=robot.joints().at(robot.links()[link].parent_joint);
      if(joint.configuration_index>=0)
      {
        for(std::size_t l=0;l<w.links.size();++l)
          if(w.links[l].configuration_index==joint.configuration_index) groups[l].push_back(i);
        break;
      }
      link=joint.parent_link;
    }
  }
  return groups;
}
inline std::vector<std::size_t> dependencies(const SphericalRobotModel& robot,
                                            const std::vector<std::size_t>& group)
{
  std::vector<std::size_t> result;
  for(auto i:group)
  {
    auto link=robot.spheres()[i].link_index;
    while(link!=robot.rootLink())
    {
      const auto& joint=robot.joints().at(robot.links()[link].parent_joint);
      if(joint.configuration_index>=0) result.push_back(joint.configuration_index);
      link=joint.parent_link;
    }
  }
  std::sort(result.begin(),result.end()); result.erase(std::unique(result.begin(),result.end()),result.end());
  return result;
}
inline LinkBox encloseLink(const SphericalRobotModel& robot,const DistanceBSpline& field,
                          const SphereBarrierEvaluator& evaluator,const Eigen::Isometry3d& base,
                          const std::vector<std::size_t>& group,const std::vector<Interval>& q)
{
  if(q.size()!=robot.dof() || q.size()>Jet::capacity) throw std::invalid_argument("Unsupported interval DOF");
  dimensions()=q.size();
  std::vector<Transform> transforms(robot.links().size()); std::vector<bool> ready(transforms.size());
  transforms[robot.rootLink()]=constant(base); ready[robot.rootLink()]=true;
  const auto visit=[&](auto&& self,std::size_t link)->const Transform& {
    if(!ready[link])
    {
      const auto& joint=robot.joints().at(robot.links()[link].parent_joint);
      Jet angle;
      if(joint.configuration_index>=0) { angle.v=q[joint.configuration_index]; angle.d[joint.configuration_index]=Interval(1); }
      transforms[link]=multiply(multiply(self(self,joint.parent_link),constant(joint.parent_T_joint)),motion(joint,angle));
      ready[link]=true;
    }
    return transforms[link];
  };
  LinkBox out; out.gradient.resize(q.size());
  std::vector<Interval> values;
  std::vector<std::vector<Interval>> gradients;
  double minimum_lo=INFINITY,minimum_hi=INFINITY;
  for(auto i:group)
  {
    const auto& sphere=robot.spheres()[i]; const auto& t=visit(visit,sphere.link_index);
    std::array<Jet,3> center=t.p; std::array<Interval,3> point;
    for(int a=0;a<3;++a)
    {
      for(int b=0;b<3;++b) center[a]=center[a]+t.r[a*3+b]*Jet(sphere.center_link[b]);
      point[a]=center[a].v;
    }
    const auto f=encloseField(field,point);
    out.coarse_spheres+=f.coarse; out.spatial_cells+=f.cells;
    const auto value=f.value-Interval(evaluator.radiusDeduction(i));
    minimum_lo=std::min(minimum_lo,value.lo); minimum_hi=std::min(minimum_hi,value.hi);
    values.push_back(value); std::vector<Interval> g(q.size());
    for(std::size_t j=0;j<q.size();++j) for(int a=0;a<3;++a) g[j]=g[j]+f.gradient[a]*center[a].d[j];
    gradients.push_back(std::move(g));
  }
  const Interval alpha(evaluator.alpha());
  out.value=Interval(minimum_lo,minimum_hi)-Interval(0,(log(Interval(static_cast<double>(group.size())))/alpha).hi);
  const Interval shift(minimum_lo); std::vector<Interval> exponentials; Interval sum;
  for(const auto v:values) { const auto e=exp(-(alpha*(v-shift))); exponentials.push_back(e); sum=sum+e; }
  if(sum.lo>0) out.value=intersect(out.value,shift-log(sum)/alpha);
  for(std::size_t j=0;j<q.size();++j)
  {
    Interval convex=gradients.front()[j],weighted;
    for(std::size_t i=0;i<group.size();++i)
    {
      convex=hull(convex,gradients[i][j]);
      const auto w=sum.lo>0 ? intersect(exponentials[i]/sum,Interval(0,1)) : Interval(0,1);
      weighted=weighted+w*gradients[i][j];
    }
    out.gradient[j]=intersect(convex,weighted);
  }
  return out;
}
} // namespace rokae_demo::boundary
