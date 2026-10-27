#pragma once

#include <rokae_demo/distance_bspline.hpp>
#include <array>
#include <cmath>
#include <stdexcept>

namespace rokae_demo::distance_detail
{
struct Weights { std::int64_t first; double w[4],d[4],dd[4]; };
inline VoxelIndex supportFirst(const Eigen::Vector3d& p,double h)
{
  if(!p.allFinite()) throw std::invalid_argument("Nonfinite full distance field query");
  VoxelIndex result{};
  for(int a=0; a<3; ++a)
  {
    const double normalized=p[a]/h-.5;
    if(!std::isfinite(normalized) || std::abs(normalized)>DistanceBSpline::maximum_abs_index-4)
      throw std::out_of_range("Full distance query exceeds supported grid range");
    result[a]=static_cast<std::int64_t>(std::floor(normalized))-1;
  }
  return result;
}
inline Weights weights(double coordinate,double h)
{
  const double normalized=coordinate/h-.5;
  if(!std::isfinite(normalized) || std::abs(normalized)>DistanceBSpline::maximum_abs_index-4)
    throw std::out_of_range("Distance B-spline query exceeds supported grid range");
  const double cell=std::floor(normalized),t=normalized-cell;
  Weights a{}; a.first=static_cast<std::int64_t>(cell)-1;
  a.w[0]=(1-t)*(1-t)*(1-t)/6; a.w[1]=(3*t*t*t-6*t*t+4)/6;
  a.w[2]=(-3*t*t*t+3*t*t+3*t+1)/6; a.w[3]=t*t*t/6;
  a.d[0]=-(1-t)*(1-t)/2; a.d[1]=1.5*t*t-2*t;
  a.d[2]=-1.5*t*t+t+.5; a.d[3]=t*t/2;
  a.dd[0]=1-t; a.dd[1]=3*t-2; a.dd[2]=1-3*t; a.dd[3]=t;
  return a;
}
struct FullStencil
{
  VoxelIndex first{};
  std::array<double,64> values{};
  std::uint64_t active=0;
};
// Four independent double lanes; no horizontal reduction or FMA. Returns zero
// on unsupported CPUs or when Hessian is requested (scalar fallback).
bool simdAvailable();
std::size_t sampleSIMD(const Eigen::Vector3d* points,const FullStencil* stencils,
    std::size_t count,double h,double cap,double correction,DistanceBSplineSample* results,bool hessian);
// Writes original sphere indices; independent calls may process disjoint ranges.
std::size_t sampleSIMDIndexed(const Eigen::Vector3d* points,const FullStencil* stencils,
    const std::size_t* order,std::size_t ordered_count,std::size_t begin,std::size_t end,
    double h,double cap,double correction,DistanceBSplineSample* results);
}
