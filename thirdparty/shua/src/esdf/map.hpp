#pragma once
#include "detail/common.hpp"

namespace shua::detail {
// Error bounds are constructed and consumed only in round-to-nearest mode
// without denormal flushing. A changed caller/worker environment uses FP32.
inline bool quant_rounding_ok() { return (_mm_getcsr() & 0xe040) == 0; }
inline double upward(double v) {
  // All callers pass a finite nonnegative bound. Inline nextafter to avoid
  // per-lane CRT calls in the filter; +0 becomes the smallest subnormal.
  uint64_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  ++bits;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}
struct QuantizedMap {
  std::vector<int32_t> words;
  float scale;
  double base_error;
};
struct Map {
  shua_map_v1 desc;
  float nearest_error = INFINITY;
  bool nearest_prepared = false;
  void prepare_nearest();
  std::vector<float> values;
  bool gather32;
  const int32_t *direct_words = nullptr;
  uint64_t direct_word_count = 0;
  float direct_step = .0001f;
  std::unique_ptr<QuantizedMap> quantized;
  void prepare_quantized(float max_radius);
  static shua_map_v1 compressed_metadata(const shua_map_int16_v1 &d);
  explicit Map(const shua_map_v1 &d);
  explicit Map(const shua_map_int16_v1 &d);
  static shua_map_v1 compressed_metadata(const shua_map_int16_step_v1 &d);
  explicit Map(const shua_map_int16_step_v1 &d);
  Map(const shua_map_v1 &d, const int32_t *words, uint64_t word_count,
      float step = .0001f);
};

} // namespace shua::detail
