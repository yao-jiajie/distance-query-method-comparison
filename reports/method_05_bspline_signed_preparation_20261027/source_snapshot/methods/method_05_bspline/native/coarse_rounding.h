#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace method05::detail {
// Fast IEEE binary64 neighbor for normal finite values. Boundary, subnormal,
// zero, infinity and NaN cases retain libm's value and exception behavior.
inline double neighbor(double value, bool up, std::uint64_t* fallbacks = nullptr) {
  static_assert(sizeof(double)==sizeof(std::uint64_t));
  static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits==53 &&
      std::numeric_limits<double>::max_exponent==1024);
  std::uint64_t bits;std::memcpy(&bits,&value,sizeof(bits));
  const auto magnitude=bits&0x7fffffffffffffffULL;
  if(magnitude<=0x0010000000000000ULL || magnitude>=0x7fefffffffffffffULL) {
    if(fallbacks)++*fallbacks;
    return std::nextafter(value,up?INFINITY:-INFINITY);
  }
  if((bits>>63)==std::uint64_t(up))--bits;else ++bits;
  std::memcpy(&value,&bits,sizeof(value));return value;
}
inline double next_down(double x,std::uint64_t* fallbacks=nullptr) {return neighbor(x,false,fallbacks);}
inline double next_up(double x,std::uint64_t* fallbacks=nullptr) {return neighbor(x,true,fallbacks);}
} // namespace method05::detail
