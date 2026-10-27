#pragma once
#include "model/model.hpp"

namespace shua::detail {
struct Box {
  float lo[3], hi[3];
  double magnitude;
};
struct Visit {
  int a, b;
  double bound;
};
struct Scratch {
#ifdef SHUA_CORE_PROFILE_COUNTERS
  std::array<uint64_t, 24> quant_diag{};
#endif
#ifdef SHUA_CORE_PROFILE
  std::array<uint64_t, 16> profile{};
#endif
  std::vector<M> prefix, poses;
  std::vector<float> centers, x, y, z, r;
  std::vector<Box> boxes;
  std::vector<Visit> stack;
  int seed_pair = -1, seed_a = -1, seed_b = -1;
  bool seed_safe = true;
  bool quant_filter = false;
  bool nearest_filter = false;
  uint64_t nearest_total = 0, nearest_skipped = 0;
  uint64_t quant_groups = 0, quant_skipped = 0, quant_refined = 0;
  explicit Scratch(const Model &m);
};

} // namespace shua::detail
