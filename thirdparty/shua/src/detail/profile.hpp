#pragma once
#include "detail/common.hpp"
#ifdef SHUA_CORE_PROFILE
#include <chrono>
#define CORE_PROFILE_SCOPE(s, stage)                                           \
  ProfileScope profile_scope_##stage((s).profile, stage)
#define CORE_PROFILE_STATE(s) (++(s).profile[0])
#else
#define CORE_PROFILE_SCOPE(s, stage) ((void)0)
#define CORE_PROFILE_STATE(s) ((void)0)
#endif
#ifdef SHUA_CORE_PROFILE_COUNTERS
#define CORE_PROFILE_INC(s, counter) (++(s).profile[counter])
#define CORE_PROFILE_ADD(s, counter, count) ((s).profile[counter] += (count))
#define CORE_DIAG_ADD(s, counter, count) ((s).quant_diag[counter] += (count))
#else
#define CORE_PROFILE_INC(s, counter) ((void)0)
#define CORE_PROFILE_ADD(s, counter, count) ((void)0)
#define CORE_DIAG_ADD(s, counter, count) ((void)0)
#endif
#ifdef SHUA_CORE_PROFILE_FINE
#define CORE_PROFILE_REDUCTION(s) CORE_PROFILE_SCOPE(s, 6)
#else
#define CORE_PROFILE_REDUCTION(s) ((void)0)
#endif

namespace shua::detail {
#ifdef SHUA_CORE_PROFILE
using ProfileClock = std::chrono::steady_clock;
struct ProfileScope {
  std::array<uint64_t, 16> &data;
  int stage;
  ProfileClock::time_point start = ProfileClock::now();
  uint64_t nested;
  ProfileScope(std::array<uint64_t, 16> &p, int k)
      : data(p), stage(k), nested(p[6]) {}
  ~ProfileScope() {
    uint64_t elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           ProfileClock::now() - start)
                           .count();
    data[stage] +=
        elapsed - ((stage == 4 || stage == 5) ? data[6] - nested : 0);
  }
};
#endif
} // namespace shua::detail
