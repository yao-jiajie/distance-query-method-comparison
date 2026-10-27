#include "bspline.h"
#include "coarse_rounding.h"
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define METHOD05_AVX2 1
#endif

namespace method05 {
namespace {
std::atomic<std::uint64_t> next_identity{1};
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}
double upward(double x) {return std::nextafter(x,INFINITY);}
double downward(double x) {return std::nextafter(x,-INFINITY);}
double reference_lower(const Policy& p,const ControlBounds& b,double control,double radius) {
  auto lower=downward(control-p.correction);
  lower=downward(lower-b.support_deviation);lower=downward(lower-radius);
  const auto guard=upward(b.arithmetic_guard+16*std::numeric_limits<double>::epsilon()*radius);
  return downward(lower-guard);
}
bool ordinary_arithmetic() {
  if(std::fegetround()!=FE_TONEAREST)return false;
#ifdef METHOD05_AVX2
  if(_mm_getcsr()&0xe040)return false; // no FTZ, DAZ or directed SSE rounding
#endif
  return true;
}
// Candidate supports are packed directly into four independent SIMD lanes.
// slot order remains x*16+y*4+z, regardless of coefficient load order.
struct PackedStencil {
  alignas(32) double deficits[64][4]{};
  std::uint64_t active[4]{};
};
struct Weights { double w[4],d[4]; };
// Same polynomial expressions and operation order as the upstream sampler.
Weights weights(double coordinate,double h) {
  const double u=coordinate/h-.5,t=u-std::floor(u);Weights a;
  a.w[0]=(1-t)*(1-t)*(1-t)/6;a.w[1]=(3*t*t*t-6*t*t+4)/6;
  a.w[2]=(-3*t*t*t+3*t*t+3*t+1)/6;a.w[3]=t*t*t/6;
  a.d[0]=-(1-t)*(1-t)/2;a.d[1]=1.5*t*t-2*t;
  a.d[2]=-1.5*t*t+t+.5;a.d[3]=t*t/2;return a;
}
Sample evaluate(const Policy& p,const Point& point,const Stencil& s,bool gradient) {
  Sample result;result.value=p.cap-p.correction;if(!s.active)return result;
  const Weights a[3]{weights(point[0],p.h),weights(point[1],p.h),weights(point[2],p.h)};
  for(auto bits=s.active;bits;bits&=bits-1) {
    const auto slot=static_cast<unsigned>(__builtin_ctzll(bits));
    const unsigned index[3]{slot/16,(slot/4)%4,slot%4};
    const double d=s.deficits[slot],w[3]{a[0].w[index[0]],a[1].w[index[1]],a[2].w[index[2]]};
    result.value+=d*w[0]*w[1]*w[2];
    if(gradient)for(unsigned axis=0;axis<3;++axis)
      result.gradient[axis]+=d*a[axis].d[index[axis]]*w[(axis+1)%3]*w[(axis+2)%3]/p.h;
  }
  if(!std::isfinite(result.value) || !std::all_of(result.gradient.begin(),result.gradient.end(),[](double v){return std::isfinite(v);}))
    throw std::overflow_error("Nonfinite B-spline result");
  return result;
}
#ifdef METHOD05_AVX2
__attribute__((target("avx2,no-fma")))
void four_values(const Policy& p,const Point* points,const Stencil* stencils,double* out) {
  auto bits=stencils[0].active|stencils[1].active|stencils[2].active|stencils[3].active;
  if(!bits) {std::fill_n(out,4,p.cap-p.correction);return;}
  Weights a[4][3];for(int lane=0;lane<4;++lane)for(int axis=0;axis<3;++axis)a[lane][axis]=weights(points[lane][axis],p.h);
  __m256d w[3][4];
  for(int axis=0;axis<3;++axis)for(int i=0;i<4;++i)
    w[axis][i]=_mm256_set_pd(a[3][axis].w[i],a[2][axis].w[i],a[1][axis].w[i],a[0][axis].w[i]);
  auto value=_mm256_set1_pd(p.cap-p.correction);
  for(;bits;bits&=bits-1) {
    const auto slot=static_cast<unsigned>(__builtin_ctzll(bits));const auto flag=std::uint64_t{1}<<slot;
    const auto mask=_mm256_castsi256_pd(_mm256_set_epi64x(stencils[3].active&flag?-1LL:0LL,
        stencils[2].active&flag?-1LL:0LL,stencils[1].active&flag?-1LL:0LL,stencils[0].active&flag?-1LL:0LL));
    auto term=_mm256_set_pd(stencils[3].deficits[slot],stencils[2].deficits[slot],stencils[1].deficits[slot],stencils[0].deficits[slot]);
    term=_mm256_mul_pd(term,w[0][slot/16]);term=_mm256_mul_pd(term,w[1][slot/4%4]);term=_mm256_mul_pd(term,w[2][slot%4]);
    value=_mm256_blendv_pd(value,_mm256_add_pd(value,term),mask);
  }
  _mm256_storeu_pd(out,value);
}
__attribute__((target("avx2,no-fma")))
void packed_values(const Policy& p,const Point* points,const PackedStencil& s,double* out) {
  auto bits=s.active[0]|s.active[1]|s.active[2]|s.active[3];
  auto value=_mm256_set1_pd(p.cap-p.correction);
  if(bits) {
    Weights a[4][3];for(int lane=0;lane<4;++lane)for(int axis=0;axis<3;++axis)a[lane][axis]=weights(points[lane][axis],p.h);
    __m256d w[3][4];for(int axis=0;axis<3;++axis)for(int i=0;i<4;++i)
      w[axis][i]=_mm256_set_pd(a[3][axis].w[i],a[2][axis].w[i],a[1][axis].w[i],a[0][axis].w[i]);
    for(;bits;bits&=bits-1) {
      const auto slot=static_cast<unsigned>(__builtin_ctzll(bits));
      auto term=_mm256_load_pd(s.deficits[slot]);
      const auto mask=_mm256_cmp_pd(term,_mm256_setzero_pd(),_CMP_NEQ_OQ);
      term=_mm256_mul_pd(term,w[0][slot/16]);term=_mm256_mul_pd(term,w[1][slot/4%4]);term=_mm256_mul_pd(term,w[2][slot%4]);
      value=_mm256_blendv_pd(value,_mm256_add_pd(value,term),mask);
    }
  }
  _mm256_storeu_pd(out,value);
}
__attribute__((target("avx2,no-fma")))
void load_deficits(const double* row,double cap,double* out) {
  _mm256_storeu_pd(out,_mm256_sub_pd(_mm256_loadu_pd(row),_mm256_set1_pd(cap)));
}
__attribute__((target("avx2,no-fma")))
__m256d four_downward(__m256d value,std::uint64_t& fallbacks) {
  const auto bits=_mm256_castpd_si256(value);
  const auto magnitude=_mm256_and_si256(bits,_mm256_set1_epi64x(0x7fffffffffffffffLL));
  const auto normal=_mm256_and_si256(_mm256_cmpgt_epi64(magnitude,_mm256_set1_epi64x(0x0010000000000000LL)),
      _mm256_cmpgt_epi64(_mm256_set1_epi64x(0x7fefffffffffffffLL),magnitude));
  const auto negative=_mm256_cmpgt_epi64(_mm256_setzero_si256(),bits);
  const auto step=_mm256_blendv_epi8(_mm256_set1_epi64x(-1),_mm256_set1_epi64x(1),negative);
  auto result=_mm256_castsi256_pd(_mm256_add_epi64(bits,step));
  const auto mask=unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(normal)));
  if(mask!=15) {
    double original[4],out[4];_mm256_storeu_pd(original,value);_mm256_storeu_pd(out,result);
    for(unsigned lane=0;lane<4;++lane)if(!(mask&(1U<<lane)))out[lane]=detail::next_down(original[lane],&fallbacks);
    result=_mm256_loadu_pd(out);
  }
  return result;
}
__attribute__((target("avx2,no-fma")))
void four_bounds(const Point* points,const Policy& p,const ControlBounds& bound,const Box& box,
    std::size_t nx,std::size_t ny,bool compact,const double* data,const double* offsets,const double* radii,
    Key* keys,double* lower,QueryStats& statistics) {
  __m256d u[3],floor[3],first[3];
  auto range=_mm256_castsi256_pd(_mm256_set1_epi64x(-1));
  // Issue independent axis divisions before testing their combined mask.
  for(unsigned axis=0;axis<3;++axis) {
    const auto x=_mm256_set_pd(points[3][axis],points[2][axis],points[1][axis],points[0][axis]);
    u[axis]=_mm256_sub_pd(_mm256_div_pd(x,_mm256_set1_pd(p.h)),_mm256_set1_pd(.5));
  }
  for(unsigned axis=0;axis<3;++axis)range=_mm256_and_pd(range,_mm256_and_pd(
      _mm256_cmp_pd(u[axis],_mm256_set1_pd(-double(std::int64_t{1}<<30)+4),_CMP_GE_OQ),
      _mm256_cmp_pd(u[axis],_mm256_set1_pd(double(std::int64_t{1}<<30)-4),_CMP_LE_OQ)));
  if(_mm256_movemask_pd(range)!=15)throw std::out_of_range("Invalid B-spline query coordinates");
  auto covered=_mm256_castsi256_pd(_mm256_set1_epi64x(-1));
  for(unsigned axis=0;axis<3;++axis) {
    floor[axis]=_mm256_floor_pd(u[axis]);first[axis]=_mm256_sub_pd(floor[axis],_mm256_set1_pd(1));
    covered=_mm256_and_pd(covered,_mm256_and_pd(
        _mm256_cmp_pd(first[axis],_mm256_set1_pd(double(box.lower[axis])),_CMP_GE_OQ),
        _mm256_cmp_pd(_mm256_add_pd(first[axis],_mm256_set1_pd(3)),_mm256_set1_pd(double(box.upper[axis])),_CMP_LT_OQ)));
  }
  if(_mm256_movemask_pd(covered)!=15)throw std::out_of_range("B-spline query exceeds published controls");
  __m128i q[3];std::int32_t nearest[3][4];
  for(unsigned axis=0;axis<3;++axis) {
    const auto high=_mm256_cmp_pd(_mm256_sub_pd(u[axis],floor[axis]),_mm256_set1_pd(.5),_CMP_GE_OQ);
    q[axis]=_mm256_cvttpd_epi32(_mm256_add_pd(floor[axis],_mm256_and_pd(high,_mm256_set1_pd(1))));
    // Compact selection keeps only lower bounds; all supports are still checked above.
    if(keys) {
      std::int32_t first_keys[4];_mm_storeu_si128(reinterpret_cast<__m128i*>(first_keys),_mm256_cvttpd_epi32(first[axis]));
      for(unsigned lane=0;lane<4;++lane)keys[lane][axis]=first_keys[lane];
    }
  }
  // Independent scalar loads avoid relying on the machine's gather latency.
  // All four supports were validated above, before any address is dereferenced.
  double controls[4];
  if(compact) {
    for(unsigned axis=0;axis<3;++axis)q[axis]=_mm_sub_epi32(q[axis],_mm_set1_epi32(std::int32_t(box.lower[axis])));
    const auto yz=_mm_add_epi32(q[1],_mm_mullo_epi32(q[2],_mm_set1_epi32(std::int32_t(ny))));
    const auto linear=_mm_add_epi32(q[0],_mm_mullo_epi32(yz,_mm_set1_epi32(std::int32_t(nx))));
    std::int32_t index[4];_mm_storeu_si128(reinterpret_cast<__m128i*>(index),linear);
    for(unsigned lane=0;lane<4;++lane)controls[lane]=data[index[lane]];
  } else {
    for(unsigned axis=0;axis<3;++axis)_mm_storeu_si128(reinterpret_cast<__m128i*>(nearest[axis]),q[axis]);
    for(unsigned lane=0;lane<4;++lane) {
      const auto index=std::size_t(nearest[0][lane]-box.lower[0])+nx*(std::size_t(nearest[1][lane]-box.lower[1])+
          ny*std::size_t(nearest[2][lane]-box.lower[2]));controls[lane]=data[index];
    }
  }
  auto offset=_mm256_loadu_pd(offsets);
  const auto finite=_mm256_cmp_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.),offset),
      _mm256_set1_pd(std::numeric_limits<double>::max()),_CMP_LE_OQ);
  offset=_mm256_and_pd(offset,finite); // exceptional cached offsets use the original lower bound below
  const auto result=four_downward(_mm256_sub_pd(_mm256_loadu_pd(controls),offset),statistics.coarse_rounding_fallbacks);
  _mm256_storeu_pd(lower,result);
  const auto valid=unsigned(_mm256_movemask_pd(finite));
  if(valid!=15)for(unsigned lane=0;lane<4;++lane)if(!(valid&(1U<<lane))) {
    lower[lane]=reference_lower(p,bound,controls[lane],radii[lane]);++statistics.coarse_reference_fallbacks;
  }
}
__attribute__((target("avx2,no-fma")))
void vector_candidates(const std::vector<double>& lower,double upper,std::size_t seed,
    std::vector<std::size_t>& candidates,QueryStats& statistics) {
  const auto end=lower.size()-lower.size()%4;const auto target=_mm256_set1_pd(upper);
  for(std::size_t i=0;i<end;i+=4) {
    auto mask=unsigned(_mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(lower.data()+i),target,_CMP_LE_OQ)));
    if(seed>=i && seed<i+4)mask&=~(1U<<(seed-i));
    while(mask){candidates.push_back(i+unsigned(__builtin_ctz(mask)));mask&=mask-1;}
  }
  for(auto i=end;i<lower.size();++i)if(i!=seed && lower[i]<=upper)candidates.push_back(i);
  statistics.candidate_simd_scanned_points+=end;
}
#endif
void pack_supports(const double* data,const Box& bounds,std::size_t nx,std::size_t ny,
    double cap,const Key* keys,PackedStencil& s,bool simd) {
  for(unsigned lane=0;lane<4;++lane) {
    const auto& key=keys[lane];s.active[lane]=0;
    for(unsigned z=0;z<4;++z)for(unsigned y=0;y<4;++y) {
      const auto offset=std::size_t(key[0]-bounds.lower[0])+nx*(std::size_t(key[1]-bounds.lower[1])+y+
          ny*(std::size_t(key[2]-bounds.lower[2])+z));
      double row[4];
#ifdef METHOD05_AVX2
      if(simd)load_deficits(data+offset,cap,row);else
#else
      (void)simd;
#endif
      for(unsigned x=0;x<4;++x)row[x]=data[offset+x]-cap;
      for(unsigned x=0;x<4;++x) {
        const auto slot=x*16+y*4+z;s.deficits[slot][lane]=row[x];
        if(row[x]!=0)s.active[lane]|=std::uint64_t{1}<<slot;
      }
    }
  }
}
Stencil unpack(const PackedStencil& s,unsigned lane,const Key& key) {
  Stencil out;out.first=key;out.active=s.active[lane];
  for(unsigned slot=0;slot<64;++slot)out.deficits[slot]=s.deficits[slot][lane];
  return out;
}
} // namespace

Field::Field(const Policy& p,const Box& b,const std::filesystem::path& path)
    :policy_(p),bounds_(b),nx_(b.upper[0]-b.lower[0]),ny_(b.upper[1]-b.lower[1]),
     count_(cells(b)),compact_index_(count_<=std::size_t(std::numeric_limits<std::int32_t>::max()) &&
       std::all_of(b.lower.begin(),b.lower.end(),[](auto v){return v>=INT32_MIN && v<=INT32_MAX;})),identity_(next_identity++) {
  if(count_>std::numeric_limits<std::size_t>::max()/8 || std::filesystem::file_size(path)!=count_*8)
    throw std::invalid_argument("Control file byte count mismatch");
  fd_=open(path.c_str(),O_RDONLY);if(fd_<0)throw std::runtime_error("Cannot open coefficient file");
  auto* address=mmap(nullptr,count_*8,PROT_READ,MAP_SHARED,fd_,0);
  if(address==MAP_FAILED){close(fd_);fd_=-1;throw std::runtime_error("Cannot map coefficient file");}
  data_=static_cast<const double*>(address);
}
Field::Field(const Policy& p,const Box& b,std::vector<double> data)
    :policy_(p),bounds_(b),nx_(b.upper[0]-b.lower[0]),ny_(b.upper[1]-b.lower[1]),
     count_(cells(b)),compact_index_(count_<=std::size_t(std::numeric_limits<std::int32_t>::max()) &&
       std::all_of(b.lower.begin(),b.lower.end(),[](auto v){return v>=INT32_MIN && v<=INT32_MAX;})),identity_(next_identity++),owned_(std::move(data)) {
  if(owned_.size()!=count_)throw std::invalid_argument("Control vector size mismatch");
  data_=owned_.data();
}
Field::~Field(){if(fd_>=0){munmap(const_cast<double*>(data_),count_*8);close(fd_);}}
Key Field::locate(const Point& point,Key* nearest) const {
  Key key;
  for(int a=0;a<3;++a) {
    const auto u=point[a]/policy_.h-.5;
    if(!std::isfinite(point[a]) || !std::isfinite(u) || u<-(double(std::int64_t{1}<<30))+4 || u>double(std::int64_t{1}<<30)-4)
      throw std::out_of_range("Invalid B-spline query coordinates");
    key[a]=static_cast<std::int64_t>(std::floor(u))-1;
    if(key[a]<bounds_.lower[a] || key[a]+3>=bounds_.upper[a])throw std::out_of_range("B-spline query exceeds published controls");
    if(nearest)(*nearest)[a]=key[a]+1+(u-std::floor(u)>=.5);
  }
  return key;
}
Key Field::first(const Point& point) const {return locate(point,nullptr);}
Stencil Field::stencil(const Key& key) const {
  Stencil result;result.first=key;
  for(std::size_t k=0;k<4;++k)for(std::size_t j=0;j<4;++j)for(std::size_t i=0;i<4;++i) {
    const auto slot=i*16+j*4+k;
    const auto index=std::size_t(key[0]-bounds_.lower[0])+i+nx_*
        (std::size_t(key[1]-bounds_.lower[1])+j+ny_*(std::size_t(key[2]-bounds_.lower[2])+k));
    const auto value=data_[index];
    if(!std::isfinite(value) || value>policy_.cap)throw std::runtime_error("Invalid B-spline coefficient");
    result.deficits[slot]=value-policy_.cap;
    if(result.deficits[slot]!=0)result.active|=std::uint64_t{1}<<slot;
  }
  return result;
}
const ControlBounds& Field::query_bounds() const {
  if(!bounds_ready_)throw std::logic_error("B-spline pruning requires this field's coefficient scan");
  return query_bounds_;
}
void Field::restore_verified_bounds(const ControlBounds& b) {
  if(bounds_ready_)throw std::logic_error("B-spline bounds already prepared");
  if(!ordinary_arithmetic())throw std::runtime_error("B-spline pruning rounding mode changed");
  if(b.controls_scanned!=count_ || !std::isfinite(b.coefficient_min) || !std::isfinite(b.coefficient_max) ||
      b.coefficient_min>b.coefficient_max || b.coefficient_max>policy_.cap || !std::isfinite(b.coefficient_min-policy_.cap))
    throw std::invalid_argument("Cached coefficient extrema/count mismatch");
  long double sum=0;for(auto d:b.adjacent_difference) {
    if(!std::isfinite(d) || d<0)throw std::invalid_argument("Invalid cached adjacent difference");
    sum+=d;
  }
  const auto expected_error=upward(static_cast<double>(sum*13/24));
  const auto magnitude=std::max(std::abs(b.coefficient_min),std::abs(b.coefficient_max));
  const auto expected_guard=upward(std::max(1e-8,16384*std::numeric_limits<double>::epsilon()*
      (1+magnitude+std::abs(policy_.cap)+std::abs(policy_.correction))));
  if(!std::isfinite(b.support_deviation) || !std::isfinite(b.arithmetic_guard) ||
      b.support_deviation<expected_error || b.arithmetic_guard<expected_guard)
    throw std::invalid_argument("Cached arithmetic/support bound too small");
  query_bounds_=b;query_bounds_.preparation_seconds=0;bounds_ready_=true;
}
double Field::prefault_controls() const {
  const auto started=Clock::now();const auto page=sysconf(_SC_PAGESIZE);
  const auto stride=std::max(std::size_t(1),page>0?std::size_t(page)/sizeof(double):std::size_t(512));
  const volatile double* controls=data_;
  for(std::size_t i=0;i<count_;i+=stride)(void)controls[i];
  return elapsed(started);
}
void Field::prepare_sphere_cache(const std::vector<double>& radii,PrunedCache& cache) const {
  const auto& b=query_bounds();
  if(!ordinary_arithmetic())throw std::runtime_error("B-spline pruning rounding mode changed");
  if(radii.empty())throw std::invalid_argument("Invalid sphere arrays");
  if(cache.offset_field_identity==identity_ && cache.radius_snapshot.size()==radii.size() &&
      std::memcmp(cache.radius_snapshot.data(),radii.data(),radii.size()*sizeof(double))==0)return;
  const auto t=Clock::now();cache.offset_field_identity=0;
  for(auto radius:radii)if(!std::isfinite(radius) || radius<0)throw std::invalid_argument("Invalid sphere radius");
  cache.offsets.resize(radii.size());
  const auto magnitude=std::max(std::abs(b.coefficient_min),std::abs(b.coefficient_max));
  const auto epsilon=std::numeric_limits<double>::epsilon();
  for(std::size_t i=0;i<radii.size();++i) {
    const auto r=radii[i],guard=upward(b.arithmetic_guard+16*epsilon*r);
    // Each of the old four rounded subtractions plus nextdown deviates from
    // its exact subtraction by at most a few eps times the operand magnitudes.
    // This 64*eps envelope covers their sum, including subnormal absolute
    // error via the +1 term. Upward additions then make c-offset <= the old
    // protected lower bound. Only the filter changes, not returned values.
    auto scale=upward(1+magnitude);scale=upward(scale+std::abs(policy_.correction));
    scale=upward(scale+b.support_deviation);scale=upward(scale+r);scale=upward(scale+guard);
    const auto pad=upward(64*epsilon*scale);
    auto offset=upward(policy_.correction+b.support_deviation);
    offset=upward(offset+r);offset=upward(offset+guard);offset=upward(offset+pad);
    cache.offsets[i]=std::isfinite(offset)?offset:NAN; // overflow falls back to the original filter
  }
  cache.radius_snapshot=radii;cache.offset_field_identity=identity_;
  ++cache.statistics.offset_preparations;cache.statistics.offset_preparation_seconds+=elapsed(t);
}
const ControlBounds& Field::prepare_query_bounds(unsigned workers) {
  if(bounds_ready_)return query_bounds_;
  if(!workers || workers>8 || !ordinary_arithmetic())throw std::invalid_argument("Pruning scan requires 1..8 workers and ordinary FP64 rounding");
  const auto started=Clock::now();const auto rows=count_/nx_;
  struct Local {Point difference{};double lo=INFINITY,hi=-INFINITY;bool valid=true;};
  std::vector<Local> partial(workers);std::vector<std::thread> pool;
  auto scan=[&](unsigned lane) {
    auto& out=partial[lane];
    for(auto row=rows*lane/workers;row<rows*(lane+1)/workers;++row) {
      const auto y=row%ny_,z=row/ny_,offset=row*nx_;
      for(std::size_t x=0;x<nx_;++x) {
        const auto index=offset+x;const auto c=data_[index];
        if(!std::isfinite(c) || c>policy_.cap || !std::isfinite(c-policy_.cap)){out.valid=false;continue;}
        out.lo=std::min(out.lo,c);out.hi=std::max(out.hi,c);
        if(x+1<nx_)out.difference[0]=std::max(out.difference[0],std::abs(data_[index+1]-c));
        if(y+1<ny_)out.difference[1]=std::max(out.difference[1],std::abs(data_[index+nx_]-c));
        if(z+1<count_/(nx_*ny_))out.difference[2]=std::max(out.difference[2],std::abs(data_[index+nx_*ny_]-c));
      }
    }
  };
  try {for(unsigned lane=0;lane<workers;++lane)pool.emplace_back(scan,lane);}
  catch(...){for(auto& t:pool)t.join();throw;}
  for(auto& t:pool)t.join();
  ControlBounds result;result.coefficient_min=INFINITY;result.coefficient_max=-INFINITY;
  for(const auto& p:partial) {
    if(!p.valid)throw std::runtime_error("Invalid coefficient found in full B-spline pruning scan");
    result.coefficient_min=std::min(result.coefficient_min,p.lo);result.coefficient_max=std::max(result.coefficient_max,p.hi);
    for(unsigned a=0;a<3;++a)result.adjacent_difference[a]=std::max(result.adjacent_difference[a],p.difference[a]);
  }
  long double sum=0;for(auto& d:result.adjacent_difference){d=upward(d);sum+=d;}
  result.support_deviation=upward(static_cast<double>(sum*13/24));
  // In each lane, at most 64 terms with three weight multiplications and
  // ordered additions. 16384*epsilon*M dominates gamma_512*M, the cubic
  // polynomial errors, deficit and cap-correction rounding. The 10 nm floor
  // also covers subnormal absolute error. This guard only lowers pruning
  // bounds; the returned value/gradient still use the original arithmetic.
  const auto magnitude=std::max(std::abs(result.coefficient_min),std::abs(result.coefficient_max));
  result.arithmetic_guard=upward(std::max(1e-8,16384*std::numeric_limits<double>::epsilon()*
      (1+magnitude+std::abs(policy_.cap)+std::abs(policy_.correction))));
  if(!std::isfinite(result.support_deviation) || !std::isfinite(result.arithmetic_guard))throw std::overflow_error("Coefficient bounds exceed finite pruning arithmetic");
  result.controls_scanned=count_;result.preparation_seconds=elapsed(started);
  query_bounds_=result;bounds_ready_=true;return query_bounds_;
}
double Field::value(const Point& point) const {return evaluate(policy_,point,stencil(first(point)),false).value;}
Sample Field::sample(const Point& point) const {return evaluate(policy_,point,stencil(first(point)),true);}
bool Field::simd_available() {
#ifdef METHOD05_AVX2
  static const bool enabled=__builtin_cpu_supports("avx2");return enabled;
#else
  return false;
#endif
}
void Field::values(const std::vector<Point>& points,std::vector<double>& out,QueryCache& cache,bool simd) const {
  const bool previous=cache.valid && cache.field_identity==identity_;
  const auto old_size=cache.stencils.size();cache.valid=false;
  if(points.size()>cache.max_control_slots/64)throw std::length_error("B-spline support cache budget exceeded");
  cache.stencils.resize(points.size());out.resize(points.size());
  try {
    for(std::size_t i=0;i<points.size();++i) {
      const auto key=first(points[i]);
      if(previous && i<old_size && cache.stencils[i].first==key)++cache.statistics.reused_stencils;
      else {cache.stencils[i]=stencil(key);++cache.statistics.refreshed_stencils;cache.statistics.coefficient_reads+=64;}
      if(!cache.stencils[i].active)++cache.statistics.cap_points;
    }
    std::size_t i=0;
#ifdef METHOD05_AVX2
    if(simd && simd_available())for(;i+4<=points.size();i+=4) {
      four_values(policy_,points.data()+i,cache.stencils.data()+i,out.data()+i);cache.statistics.simd_points+=4;
    }
#else
    (void)simd;
#endif
    for(;i<points.size();++i)out[i]=evaluate(policy_,points[i],cache.stencils[i],false).value;
    for(auto value:out)if(!std::isfinite(value))throw std::overflow_error("Nonfinite B-spline batch value");
    cache.field_identity=identity_;cache.valid=true;
  } catch(...) {cache.valid=false;throw;}
}
Sample Field::prepared_sample(const Point& point,std::size_t i,QueryCache& cache) const {
  if(!cache.valid || cache.field_identity!=identity_ || i>=cache.stencils.size() || cache.stencils[i].first!=first(point))
    throw std::logic_error("Stale, foreign or mismatched B-spline query cache");
  ++cache.statistics.gradient_queries;return evaluate(policy_,point,cache.stencils[i],true);
}
Minimum minimum(const Field& field,const std::vector<Point>& points,const std::vector<double>& radii,
    const std::vector<std::int64_t>& ids,QueryCache& cache,bool simd) {
  if(points.empty() || points.size()!=radii.size() || points.size()!=ids.size())throw std::invalid_argument("Invalid sphere arrays");
  for(auto r:radii)if(!std::isfinite(r) || r<0)throw std::invalid_argument("Invalid sphere radius");
  auto& values=cache.values;field.values(points,values,cache,simd);
  std::size_t winner=0;double best=values[0]-radii[0];
  for(std::size_t i=1;i<points.size();++i) {
    const auto distance=values[i]-radii[i];
    if(distance<best || (distance==best && ids[i]<ids[winner])) {best=distance;winner=i;}
  }
  const auto sample=field.prepared_sample(points[winner],winner,cache);
  return {best,values[winner],winner,ids[winner],sample.gradient,cache.stencils[winner].active==0};
}
Minimum minimum_pruned(const Field& field,const std::vector<Point>& points,const std::vector<double>& radii,
    const std::vector<std::int64_t>& ids,PrunedCache& cache,bool simd) {
  const auto& bound=field.query_bounds();
  if(!ordinary_arithmetic())throw std::runtime_error("B-spline pruning rounding mode changed");
  if(points.empty() || points.size()!=radii.size() || points.size()!=ids.size())throw std::invalid_argument("Invalid sphere arrays");
  for(auto r:radii)if(!std::isfinite(r) || r<0)throw std::invalid_argument("Invalid sphere radius");
  auto t=Clock::now();cache.keys.resize(points.size());cache.lower.resize(points.size());cache.candidates.clear();
  std::size_t seed=0;
  for(std::size_t i=0;i<points.size();++i) {
    Key nearest;cache.keys[i]=field.locate(points[i],&nearest); // validate ALL supports before pruning
    const auto index=std::size_t(nearest[0]-field.bounds_.lower[0])+field.nx_*(std::size_t(nearest[1]-field.bounds_.lower[1])+
        field.ny_*std::size_t(nearest[2]-field.bounds_.lower[2]));
    auto lower=downward(field.data_[index]-field.policy_.correction);
    lower=downward(lower-bound.support_deviation);lower=downward(lower-radii[i]);
    const auto guard=upward(bound.arithmetic_guard+16*std::numeric_limits<double>::epsilon()*radii[i]);
    cache.lower[i]=downward(lower-guard);
    if(cache.lower[i]<cache.lower[seed] || (cache.lower[i]==cache.lower[seed] && ids[i]<ids[seed]))seed=i;
  }
  cache.statistics.coarse_coefficient_reads+=points.size();cache.statistics.bound_seconds+=elapsed(t);
  cache.statistics.coarse_support_keys+=points.size();
  return field.finish_minimum(points,radii,ids,cache,seed,simd);
}
Minimum minimum_pruned_fast(const Field& field,const std::vector<Point>& points,const std::vector<double>& radii,
    const std::vector<std::int64_t>& ids,PrunedCache& cache,bool coarse_simd,bool value_simd,bool compact_selection) {
  if(points.empty() || points.size()!=radii.size() || points.size()!=ids.size())throw std::invalid_argument("Invalid sphere arrays");
  auto t=Clock::now();field.prepare_sphere_cache(radii,cache);
  if(compact_selection)cache.keys.clear();else cache.keys.resize(points.size());
  cache.lower.resize(points.size());cache.candidates.clear();
  std::size_t i=0;
#ifdef METHOD05_AVX2
  if(coarse_simd && Field::simd_available())for(;i+4<=points.size();i+=4) {
    four_bounds(points.data()+i,field.policy_,field.query_bounds_,field.bounds_,field.nx_,field.ny_,field.compact_index_,field.data_,
        cache.offsets.data()+i,radii.data()+i,compact_selection?nullptr:cache.keys.data()+i,cache.lower.data()+i,cache.statistics);
    cache.statistics.coarse_simd_points+=4;
  }
#else
  (void)coarse_simd;
#endif
  for(;i<points.size();++i) {
    Key nearest;const auto key=field.locate(points[i],&nearest);
    if(!compact_selection)cache.keys[i]=key;
    const auto index=std::size_t(nearest[0]-field.bounds_.lower[0])+field.nx_*(std::size_t(nearest[1]-field.bounds_.lower[1])+
        field.ny_*std::size_t(nearest[2]-field.bounds_.lower[2]));
    if(std::isfinite(cache.offsets[i]))cache.lower[i]=detail::next_down(field.data_[index]-cache.offsets[i],&cache.statistics.coarse_rounding_fallbacks);
    else {cache.lower[i]=reference_lower(field.policy_,field.query_bounds_,field.data_[index],radii[i]);++cache.statistics.coarse_reference_fallbacks;}
    ++cache.statistics.coarse_scalar_points;
  }
  const auto seed_start=Clock::now();std::size_t seed=0;
  for(i=1;i<points.size();++i)
    if(cache.lower[i]<cache.lower[seed] || (cache.lower[i]==cache.lower[seed] && ids[i]<ids[seed]))seed=i;
  cache.statistics.seed_seconds+=elapsed(seed_start);
  if(!compact_selection)cache.statistics.coarse_support_keys+=points.size();
  cache.statistics.coarse_coefficient_reads+=points.size();cache.statistics.bound_seconds+=elapsed(t);
  return field.finish_minimum(points,radii,ids,cache,seed,value_simd,compact_selection);
}
Minimum Field::finish_minimum(const std::vector<Point>& points,const std::vector<double>& radii,
    const std::vector<std::int64_t>& ids,PrunedCache& cache,std::size_t seed,bool simd,bool compact) const {
  const auto& field=*this;
  auto key_for=[&](std::size_t i) {
    if(!compact)return cache.keys[i];
    ++cache.statistics.candidate_key_recomputations;return field.first(points[i]);
  };
  auto t=Clock::now();Stencil active=field.stencil(key_for(seed));
  cache.statistics.support_seconds+=elapsed(t);t=Clock::now();
  auto raw=evaluate(field.policy_,points[seed],active,false).value;auto best=raw-radii[seed];auto winner=seed;
  cache.statistics.value_seconds+=elapsed(t);std::size_t evaluated=1;
  // Only a real, fully evaluated sphere supplies U. Equality is retained.
  t=Clock::now();
#ifdef METHOD05_AVX2
  if(compact && simd && Field::simd_available())vector_candidates(cache.lower,best,seed,cache.candidates,cache.statistics);else
#endif
  for(std::size_t i=0;i<points.size();++i)if(i!=seed && cache.lower[i]<=best)cache.candidates.push_back(i);
  cache.statistics.candidate_filter_seconds+=elapsed(t);
  auto accept=[&](std::size_t i,double value) {
    if(!std::isfinite(value))throw std::overflow_error("Nonfinite B-spline candidate value");
    const auto distance=value-radii[i];
    if(distance<best || (distance==best && (ids[i]<ids[winner] || (ids[i]==ids[winner] && i<winner)))) {
      best=distance;raw=value;winner=i;return true;
    }
    return false;
  };
  std::size_t j=0;
#ifdef METHOD05_AVX2
  if(simd && Field::simd_available())for(;j+4<=cache.candidates.size();j+=4) {
    t=Clock::now();Key keys[4];Point p[4];for(unsigned lane=0;lane<4;++lane){const auto i=cache.candidates[j+lane];keys[lane]=key_for(i);p[lane]=points[i];}
    PackedStencil packed;pack_supports(field.data_,field.bounds_,field.nx_,field.ny_,field.policy_.cap,keys,packed,true);
    cache.statistics.support_seconds+=elapsed(t);t=Clock::now();double values[4];packed_values(field.policy_,p,packed,values);
    cache.statistics.value_seconds+=elapsed(t);
    for(unsigned lane=0;lane<4;++lane)if(accept(cache.candidates[j+lane],values[lane]))active=unpack(packed,lane,keys[lane]);
    cache.statistics.simd_points+=4;evaluated+=4;
  }
#else
  (void)simd;
#endif
  for(;j<cache.candidates.size();++j) {
    const auto i=cache.candidates[j];t=Clock::now();const auto s=field.stencil(key_for(i));
    cache.statistics.support_seconds+=elapsed(t);t=Clock::now();const auto value=evaluate(field.policy_,points[i],s,false).value;
    cache.statistics.value_seconds+=elapsed(t);if(accept(i,value))active=s;++evaluated;
  }
  cache.statistics.evaluated_spheres+=evaluated;cache.statistics.pruned_spheres+=points.size()-evaluated;
  cache.statistics.refreshed_stencils+=evaluated;cache.statistics.coefficient_reads+=64*evaluated;
  t=Clock::now();const auto sample=evaluate(field.policy_,points[winner],active,true);
  cache.statistics.gradient_seconds+=elapsed(t);++cache.statistics.gradient_queries;
  return {best,raw,winner,ids[winner],sample.gradient,active.active==0};
}
} // namespace method05
