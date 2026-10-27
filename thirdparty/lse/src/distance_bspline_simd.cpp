#include "distance_bspline_sample.hpp"

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ROKAE_AVX2_KERNEL 1
#endif

namespace rokae_demo::distance_detail
{
bool simdAvailable()
{
#ifdef ROKAE_AVX2_KERNEL
  static const bool available=__builtin_cpu_supports("avx2");
  return available;
#else
  return false;
#endif
}

#ifdef ROKAE_AVX2_KERNEL
__attribute__((target("avx2,no-fma")))
static void sampleFour(const Eigen::Vector3d* points,const FullStencil* stencils,
    const std::size_t (&indices)[4],unsigned lanes,
    double h,double cap,double correction,DistanceBSplineSample* results)
{
  const FullStencil* s[4]{&stencils[indices[0]],&stencils[indices[1]],&stencils[indices[2]],&stencils[indices[3]]};
  auto bits=s[0]->active|s[1]->active|s[2]->active|s[3]->active;
  if(!bits)
  {
    for(unsigned lane=0; lane<lanes; ++lane)
    {
      const auto index=indices[lane];
      if(supportFirst(points[index],h)!=s[lane]->first) throw std::logic_error("Point outside its full cap stencil");
      results[index]=DistanceBSplineSample{}; results[index].value_m=cap-correction;
    }
    return;
  }
  Weights a[4][3];
  for(unsigned lane=0; lane<4; ++lane)
  {
    const auto& point=points[indices[lane]];
    if(!point.allFinite()) throw std::invalid_argument("Nonfinite SIMD distance query");
    for(unsigned axis=0; axis<3; ++axis) a[lane][axis]=weights(point[axis],h);
    if(s[lane]->first!=VoxelIndex{a[lane][0].first,a[lane][1].first,a[lane][2].first})
      throw std::logic_error("Point outside its SIMD distance stencil");
  }
  auto value=_mm256_set1_pd(cap-correction);
  __m256d gradient[3]{_mm256_setzero_pd(),_mm256_setzero_pd(),_mm256_setzero_pd()};
  const auto scale=_mm256_set1_pd(h);
  __m256d W[3][4],D[3][4];
  for(unsigned axis=0; axis<3; ++axis) for(unsigned i=0; i<4; ++i)
  {
    W[axis][i]=_mm256_set_pd(a[3][axis].w[i],a[2][axis].w[i],a[1][axis].w[i],a[0][axis].w[i]);
    D[axis][i]=_mm256_set_pd(a[3][axis].d[i],a[2][axis].d[i],a[1][axis].d[i],a[0][axis].d[i]);
  }
  for(; bits; bits&=bits-1)
  {
    const auto slot=static_cast<unsigned>(__builtin_ctzll(bits));
    const unsigned index[3]{slot/16,(slot/4)%4,slot%4};
    const auto flag=std::uint64_t{1}<<slot;
    // Inactive coefficients contain exact cap. Blending preserves the original
    // result for an inactive lane rather than adding +/-zero.
    const auto active=_mm256_castsi256_pd(_mm256_set_epi64x(
        s[3]->active&flag ? -1LL : 0LL,s[2]->active&flag ? -1LL : 0LL,
        s[1]->active&flag ? -1LL : 0LL,s[0]->active&flag ? -1LL : 0LL));
    const auto values=_mm256_set_pd(s[3]->values[slot],s[2]->values[slot],s[1]->values[slot],s[0]->values[slot]);
    const auto deficit=_mm256_sub_pd(values,_mm256_set1_pd(cap));
    __m256d w[3];
    for(unsigned axis=0; axis<3; ++axis) w[axis]=W[axis][index[axis]];
    auto term=_mm256_mul_pd(deficit,w[0]); term=_mm256_mul_pd(term,w[1]); term=_mm256_mul_pd(term,w[2]);
    value=_mm256_blendv_pd(value,_mm256_add_pd(value,term),active);
    for(unsigned axis=0; axis<3; ++axis)
    {
      const unsigned b=(axis+1)%3,c=(axis+2)%3;
      const auto d=D[axis][index[axis]];
      auto g=_mm256_mul_pd(deficit,d); g=_mm256_mul_pd(g,w[b]); g=_mm256_mul_pd(g,w[c]);
      g=_mm256_div_pd(g,scale);
      gradient[axis]=_mm256_blendv_pd(gradient[axis],_mm256_add_pd(gradient[axis],g),active);
    }
  }
  double v[4],g[3][4]; _mm256_storeu_pd(v,value);
  for(unsigned axis=0; axis<3; ++axis) _mm256_storeu_pd(g[axis],gradient[axis]);
  for(unsigned lane=0; lane<lanes; ++lane)
  {
    const auto index=indices[lane];
    results[index]=DistanceBSplineSample{}; results[index].value_m=v[lane];
    for(unsigned axis=0; axis<3; ++axis) results[index].gradient[axis]=g[axis][lane];
    if(!std::isfinite(results[index].value_m) || !results[index].gradient.allFinite())
      throw std::overflow_error("Nonfinite SIMD distance result");
  }
}
#endif

std::size_t sampleSIMD(const Eigen::Vector3d* points,const FullStencil* stencils,
    std::size_t count,double h,double cap,double correction,DistanceBSplineSample* results,bool hessian)
{
#ifdef ROKAE_AVX2_KERNEL
  if(hessian || !simdAvailable()) return 0;
  const auto done=count/4*4;
  for(std::size_t i=0; i<done; i+=4)
  {
    const std::size_t indices[4]{i,i+1,i+2,i+3};
    sampleFour(points,stencils,indices,4,h,cap,correction,results);
  }
  return done;
#else
  (void)points; (void)stencils; (void)count; (void)h; (void)cap; (void)correction; (void)results; (void)hessian;
  return 0;
#endif
}

std::size_t sampleSIMDIndexed(const Eigen::Vector3d* points,const FullStencil* stencils,
    const std::size_t* order,std::size_t ordered_count,std::size_t begin,std::size_t end,
    double h,double cap,double correction,DistanceBSplineSample* results)
{
#ifdef ROKAE_AVX2_KERNEL
  // This entry is called only after the shared field/cache/range checks and an
  // AVX2 availability check. Cap queries still validate their exact input point.
  for(auto i=begin; i<end; ++i) if(!stencils[i].active)
  {
    if(supportFirst(points[i],h)!=stencils[i].first) throw std::logic_error("Point outside its full cap stencil");
    results[i]=DistanceBSplineSample{}; results[i].value_m=cap-correction;
  }
  std::size_t indices[4]{},count=0; unsigned lanes=0;
  for(std::size_t j=0; j<ordered_count; ++j)
  {
    const auto i=order[j]; if(i<begin || i>=end) continue;
    indices[lanes++]=i; ++count;
    if(lanes==4) { sampleFour(points,stencils,indices,4,h,cap,correction,results); lanes=0; }
  }
  if(lanes)
  {
    for(auto lane=lanes; lane<4; ++lane) indices[lane]=indices[lanes-1];
    sampleFour(points,stencils,indices,lanes,h,cap,correction,results);
  }
  return count;
#else
  (void)points; (void)stencils; (void)order; (void)ordered_count; (void)begin; (void)end;
  (void)h; (void)cap; (void)correction; (void)results;
  return 0;
#endif
}
}
