#pragma once

// Diagnostic arithmetic only. Every endpoint operation and conversion uses
// MPFR directed rounding; the production query's rounding mode is untouched.
#include <mpfr.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace rokae_demo::boundary
{
struct Interval
{
  double lo=0, hi=0;
  Interval()=default;
  Interval(double x):lo(x),hi(x) {}
  Interval(double a,double b):lo(a),hi(b)
  {
    if(std::isnan(a) || std::isnan(b) || a>b) throw std::invalid_argument("Invalid interval");
  }
  bool zero() const { return lo==0 && hi==0; }
  bool containsZero() const { return lo<=0 && hi>=0; }
};
struct Scratch
{
  mpfr_t a,b,c;
  Scratch() { mpfr_inits2(128,a,b,c,(mpfr_ptr)nullptr); }
  ~Scratch() { mpfr_clears(a,b,c,(mpfr_ptr)nullptr); }
};
inline Scratch& scratch() { thread_local Scratch s; return s; }
using Binary=int (*)(mpfr_ptr,mpfr_srcptr,mpfr_srcptr,mpfr_rnd_t);
using Unary=int (*)(mpfr_ptr,mpfr_srcptr,mpfr_rnd_t);
inline double directed(double a,double b,Binary fn,mpfr_rnd_t round)
{
  auto& s=scratch(); mpfr_set_d(s.a,a,MPFR_RNDN); mpfr_set_d(s.b,b,MPFR_RNDN);
  fn(s.c,s.a,s.b,round); return mpfr_get_d(s.c,round);
}
inline double directed(double a,Unary fn,mpfr_rnd_t round)
{
  auto& s=scratch(); mpfr_set_d(s.a,a,MPFR_RNDN);
  fn(s.c,s.a,round); return mpfr_get_d(s.c,round);
}
inline Interval operator+(Interval a,Interval b)
{
  if(a.zero()) return b;
  if(b.zero()) return a;
  return {directed(a.lo,b.lo,mpfr_add,MPFR_RNDD),directed(a.hi,b.hi,mpfr_add,MPFR_RNDU)};
}
inline Interval operator-(Interval a) { return {-a.hi,-a.lo}; }
inline Interval operator-(Interval a,Interval b) { return a+(-b); }
inline Interval operator*(Interval a,Interval b)
{
  if(a.zero() || b.zero()) return {};
  double lo=INFINITY,hi=-INFINITY;
  for(double x : {a.lo,a.hi}) for(double y : {b.lo,b.hi})
  {
    // Infinite endpoints occur only in conservative exponential bounds.
    if(x==0 || y==0) { lo=std::min(lo,0.0); hi=std::max(hi,0.0); continue; }
    lo=std::min(lo,directed(x,y,mpfr_mul,MPFR_RNDD));
    hi=std::max(hi,directed(x,y,mpfr_mul,MPFR_RNDU));
  }
  return {lo,hi};
}
inline Interval operator/(Interval a,Interval b)
{
  if(b.containsZero()) throw std::domain_error("Interval division through zero");
  return a*Interval(directed(1,b.hi,mpfr_div,MPFR_RNDD),directed(1,b.lo,mpfr_div,MPFR_RNDU));
}
inline Interval hull(Interval a,Interval b) { return {std::min(a.lo,b.lo),std::max(a.hi,b.hi)}; }
inline Interval intersect(Interval a,Interval b)
{
  return {std::max(a.lo,b.lo),std::min(a.hi,b.hi)};
}
inline Interval exp(Interval a)
{ return {directed(a.lo,mpfr_exp,MPFR_RNDD),directed(a.hi,mpfr_exp,MPFR_RNDU)}; }
inline Interval log(Interval a)
{
  if(a.lo<=0) throw std::domain_error("Nonpositive interval logarithm");
  return {directed(a.lo,mpfr_log,MPFR_RNDD),directed(a.hi,mpfr_log,MPFR_RNDU)};
}
inline Interval pi()
{
  auto& s=scratch(); mpfr_const_pi(s.c,MPFR_RNDD); const double lo=mpfr_get_d(s.c,MPFR_RNDD);
  mpfr_const_pi(s.c,MPFR_RNDU); return {lo,mpfr_get_d(s.c,MPFR_RNDU)};
}
inline bool includesPeriodPoint(Interval x,Interval offset)
{
  const auto k=(x-offset)/(Interval(2)*pi());
  return std::ceil(k.lo)<=std::floor(k.hi);
}
inline Interval trig(Interval a,bool sine)
{
  if(!std::isfinite(a.lo) || !std::isfinite(a.hi)) return {-1,1};
  const auto f=sine ? mpfr_sin : mpfr_cos;
  Interval result(std::min(directed(a.lo,f,MPFR_RNDD),directed(a.hi,f,MPFR_RNDD)),
                  std::max(directed(a.lo,f,MPFR_RNDU),directed(a.hi,f,MPFR_RNDU)));
  if(includesPeriodPoint(a,sine ? pi()/Interval(2) : Interval(0))) result.hi=1;
  if(includesPeriodPoint(a,sine ? -pi()/Interval(2) : pi())) result.lo=-1;
  return result;
}
inline Interval sin(Interval a) { return trig(a,true); }
inline Interval cos(Interval a) { return trig(a,false); }
inline double normLower(const std::vector<Interval>& g,const std::vector<Interval>& scale)
{
  Interval sum;
  for(std::size_t j=0;j<g.size();++j)
  {
    const auto x=g[j]*scale[j];
    const double v=x.containsZero() ? 0 : std::min(std::abs(x.lo),std::abs(x.hi));
    sum=sum+Interval(v)*Interval(v);
  }
  return directed(sum.lo,mpfr_sqrt,MPFR_RNDD);
}

// Forward automatic differentiation of the real function defined by the
// published double constants. This includes FK derivatives; no sampled Hessian.
inline std::size_t& dimensions() { thread_local std::size_t n=0; return n; }
struct Jet
{
  static constexpr std::size_t capacity=16;
  Interval v;
  std::array<Interval,capacity> d{};
  Jet()=default;
  Jet(double x):v(x) {}
  Jet(Interval x):v(x) {}
};
inline Jet operator+(const Jet& a,const Jet& b)
{
  Jet r(a.v+b.v); for(std::size_t j=0;j<dimensions();++j) r.d[j]=a.d[j]+b.d[j]; return r;
}
inline Jet operator-(const Jet& a,const Jet& b)
{
  Jet r(a.v-b.v); for(std::size_t j=0;j<dimensions();++j) r.d[j]=a.d[j]-b.d[j]; return r;
}
inline Jet operator*(const Jet& a,const Jet& b)
{
  Jet r(a.v*b.v);
  for(std::size_t j=0;j<dimensions();++j) r.d[j]=a.d[j]*b.v+a.v*b.d[j];
  return r;
}
inline Jet sin(const Jet& a)
{
  Jet r(sin(a.v)); const auto c=cos(a.v);
  for(std::size_t j=0;j<dimensions();++j) r.d[j]=c*a.d[j];
  return r;
}
inline Jet cos(const Jet& a)
{
  Jet r(cos(a.v)); const auto s=-sin(a.v);
  for(std::size_t j=0;j<dimensions();++j) r.d[j]=s*a.d[j];
  return r;
}
} // namespace rokae_demo::boundary
