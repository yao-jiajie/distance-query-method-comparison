#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace rokae_demo::halfspace::query_detail {
// Adjacent binary64 values, identical to nextafter toward the corresponding
// infinity. Exception-status flags are not part of the query API. Avoid a libm
// call for every finite internal-node interval endpoint.
inline double outward(double value, bool upward) {
  const double infinity = std::numeric_limits<double>::infinity();
  if constexpr (!std::numeric_limits<double>::is_iec559 || sizeof(double) != 8)
    return std::nextafter(value, upward ? infinity : -infinity);
  if (!std::isfinite(value))
    return std::nextafter(value, upward ? infinity : -infinity);
  if (value == 0)
    return upward ? std::numeric_limits<double>::denorm_min()
                  : -std::numeric_limits<double>::denorm_min();
  std::uint64_t bits;
  std::memcpy(&bits, &value, 8);
  if ((value > 0) == upward)
    ++bits;
  else
    --bits;
  std::memcpy(&value, &bits, 8);
  return value;
}
} // namespace rokae_demo::halfspace::query_detail
