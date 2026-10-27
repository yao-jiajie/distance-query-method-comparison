#pragma once
#include "shua/core.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

namespace shua::detail {
using M = std::array<double, 16>;
inline constexpr double inf = std::numeric_limits<double>::infinity();
struct Unsupported : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};
inline void require(bool yes, const char *message) {
  if (!yes)
    throw std::invalid_argument(message);
}
template <class T> void array_ok(const T *p, uint64_t n) {
  require(!n || p, "null array");
  require(n <= INT32_MAX, "array too large");
}
} // namespace shua::detail
