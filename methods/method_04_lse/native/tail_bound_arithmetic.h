#pragma once

#include <rokae_demo/query_interval_rounding.hpp>
#include <algorithm>
#include <cfenv>
#include <cstddef>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace rokae_demo::halfspace::query_detail {
// Construction-only shortcuts for the existing outward-rounded tail formula.
// No polynomial approximation, changed cutoff or fast-math compiler flag.
class TailBoundArithmetic {
  double beta_, zero_quotient_mass_ = 0;
  bool shortcuts_ = false;

public:
  std::size_t exp_calls = 0, exp_underflow_shortcuts = 0;
  std::size_t log1p_calls = 0, log1p_identity_shortcuts = 0;
  std::size_t zero_quotient_shortcuts = 0;

  TailBoundArithmetic(double beta, bool enabled) : beta_(beta) {
#if defined(__SSE2__)
    // The proofs below assume round-to-nearest binary64 and gradual underflow.
    // FTZ / DAZ and other rounding modes retain the original libm path.
    shortcuts_ = enabled && std::numeric_limits<double>::is_iec559 &&
                 sizeof(double) == 8 && std::isfinite(beta) && beta > 0 &&
                 std::fegetround() == FE_TONEAREST &&
                 (_mm_getcsr() & (0x8000 | 0x0040)) == 0;
#else
    (void)enabled;
#endif
    if (shortcuts_) {
      // A deliberately strict threshold: mass <= beta*denorm_min/4 implies
      // round(mass/beta) == +0. Compute a lower bound once per region.
      zero_quotient_mass_ = std::max(0., outward(
          std::numeric_limits<double>::denorm_min() * (beta_ * .25), false));
    }
  }

  double weight(double scaled_gap_lower) {
    const double argument = outward(-scaled_gap_lower, true);
    double value;
    if (shortcuts_ && argument <= -750.) {
      // exp(-750) < denorm_min/2; the rounded exponential is already +0.
      value = 0;
      ++exp_underflow_shortcuts;
    } else {
      value = std::exp(argument);
      ++exp_calls;
    }
    return outward(value, true);
  }

  double error(double mass) {
    double logarithm;
    if (shortcuts_ && mass >= 0 && mass <= 0x1p-54) {
      // 0 <= x-log1p(x) < x*x/2 is below half a binary64 ulp here,
      // including subnormal x. The rounded logarithm equals x.
      ++log1p_identity_shortcuts;
      if (mass <= zero_quotient_mass_) {
        ++zero_quotient_shortcuts;
        return outward(0., true);
      }
      logarithm = mass;
    } else {
      logarithm = std::log1p(mass);
      ++log1p_calls;
    }
    return outward(logarithm / beta_, true);
  }
};
} // namespace rokae_demo::halfspace::query_detail
