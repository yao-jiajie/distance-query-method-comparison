#include "esdf/map.hpp"

namespace shua::detail {
void Map::prepare_nearest() {
  if (nearest_prepared)
    return;
  if (!quant_rounding_ok())
    return;
  nearest_prepared = true;
  if (direct_words || !gather32 || desc.nx > (1 << 23) || desc.ny > (1 << 23) ||
      desc.nz > (1 << 23))
    return;
  const auto &g = desc;
  double edges[3] = {}, maximum = 0;
  const size_t sy = g.nx, sz = size_t(g.nx) * g.ny;
  for (int z = 0; z < g.nz; ++z)
    for (int y = 0; y < g.ny; ++y)
      for (int x = 0; x < g.nx; ++x) {
        const size_t i = size_t(z) * sz + size_t(y) * sy + x;
        const double v = g.values[i];
        if (!std::isfinite(v))
          return;
        maximum = std::max(maximum, std::abs(v));
        if (x + 1 < g.nx)
          edges[0] = std::max(edges[0], std::abs(v - double(g.values[i + 1])));
        if (y + 1 < g.ny)
          edges[1] = std::max(edges[1], std::abs(v - double(g.values[i + sy])));
        if (z + 1 < g.nz)
          edges[2] = std::max(edges[2], std::abs(v - double(g.values[i + sz])));
      }
  if (maximum > double(std::numeric_limits<float>::max()) / 32)
    return;
  // Exact arithmetic: |interpolant - nearest corner| <= sum(edge_max)/2.
  // Add ample FP32 interpolation/subtraction rounding allowance. Radius is
  // accounted for separately in the per-lane certificate below.
  double bound = .5 * (edges[0] + edges[1] + edges[2]) +
                 128. * std::numeric_limits<float>::epsilon() * (maximum + 1.);
  nearest_error = std::nextafter(float(upward(bound)), INFINITY);
}
void Map::prepare_quantized(float max_radius) {
  if (direct_words || quantized || !gather32 || !quant_rounding_ok() ||
      !(max_radius <= std::numeric_limits<float>::max() / 16) ||
      desc.nx > (1 << 23) || desc.ny > (1 << 23) || desc.nz > (1 << 23))
    return;
  double maximum = 0;
  for (uint64_t i = 0; i < desc.value_count; ++i) {
    float value = desc.values[i];
    if (!std::isfinite(value))
      return;
    maximum = std::max(maximum, std::abs(double(value)));
  }
  if (!(maximum <= double(std::numeric_limits<float>::max()) / 16))
    return;
  float scale = float(maximum / 32760.);
  if (!(std::isfinite(scale) && scale >= std::numeric_limits<float>::min()))
    return;
  auto data = std::make_unique<QuantizedMap>();
  data->scale = scale;
  data->words.resize(size_t((desc.value_count + 1) / 2), 0);
  double error = 0;
  for (uint64_t i = 0; i < desc.value_count; ++i) {
    int code = int(std::round(double(desc.values[i]) / double(scale)));
    code = std::clamp(code, -32767, 32767);
    uint32_t bits;
    auto &word = data->words[size_t(i / 2)];
    std::memcpy(&bits, &word, sizeof(bits));
    bits |= uint32_t(uint16_t(int16_t(code))) << ((i & 1) * 16);
    std::memcpy(&word, &bits, sizeof(bits));
    float decoded = float(code) * scale;
    error = std::max(
        error, upward(std::abs(double(decoded) - double(desc.values[i]))));
    maximum = std::max(maximum, std::abs(double(decoded)));
  }
  if (!(maximum <= double(std::numeric_limits<float>::max()) / 16))
    return;
  // 64 eps (M+1) bounds both three-level interpolations, the two final
  // radius subtractions, and subnormal errors; radius gets its own term.
  data->base_error =
      upward(error + upward(64. * std::numeric_limits<float>::epsilon() *
                            upward(maximum + 1.)));
  data->base_error = upward(
      data->base_error +
      upward(64. * std::numeric_limits<float>::epsilon() * double(max_radius)));
  quantized = std::move(data);
}
shua_map_v1 Map::compressed_metadata(const shua_map_int16_v1 &d) {
  require(d.abi_version == 1 && d.struct_size == sizeof(d),
          "INT16 map ABI mismatch");
  require(d.words, "null INT16 words");
  shua_map_v1 result{};
  result.id = d.id;
  result.nx = d.nx;
  result.ny = d.ny;
  result.nz = d.nz;
  if (d.nx >= 2 && d.ny >= 2 && d.nz >= 2) {
    require(uint64_t(d.nx) <=
                SIZE_MAX / uint64_t(d.ny) / uint64_t(d.nz) / sizeof(float),
            "map size overflow");
    result.value_count = uint64_t(d.nx) * d.ny * d.nz;
  }
  std::copy(d.origin, d.origin + 3, result.origin);
  result.resolution = d.resolution;
  result.max_error = d.max_error;
  result.rms_error = d.rms_error;
  return result;
}
Map::Map(const shua_map_v1 &d) : Map(d, nullptr, 0) {}
Map::Map(const shua_map_int16_v1 &d)
    : Map(compressed_metadata(d), d.words, d.word_count) {}
shua_map_v1 Map::compressed_metadata(const shua_map_int16_step_v1 &d) {
  require(d.abi_version == 1 && d.struct_size == sizeof(d),
          "Stepped INT16 map ABI mismatch");
  shua_map_int16_v1 fixed{};
  fixed.abi_version = 1;
  fixed.struct_size = sizeof(fixed);
  fixed.id = d.id;
  fixed.words = d.words;
  fixed.word_count = d.word_count;
  fixed.nx = d.nx;
  fixed.ny = d.ny;
  fixed.nz = d.nz;
  std::copy(d.origin, d.origin + 3, fixed.origin);
  fixed.resolution = d.resolution;
  fixed.max_error = d.max_error;
  fixed.rms_error = d.rms_error;
  return compressed_metadata(fixed);
}
Map::Map(const shua_map_int16_step_v1 &d)
    : Map(compressed_metadata(d), d.words, d.word_count, d.step_m) {}
Map::Map(const shua_map_v1 &d, const int32_t *words, uint64_t word_count,
         float step)
    : desc(d), direct_words(words), direct_word_count(word_count),
      direct_step(step) {
  require(d.nx >= 2 && d.ny >= 2 && d.nz >= 2, "map dimensions must be >=2");
  require(d.id >= 0, "map ID must be nonnegative");
  require(uint64_t(d.nx) <=
              SIZE_MAX / uint64_t(d.ny) / uint64_t(d.nz) / sizeof(float),
          "map size overflow");
  uint64_t count = uint64_t(d.nx) * d.ny * d.nz;
  gather32 = count <= INT32_MAX;
  require(count <= SIZE_MAX / sizeof(float) && (d.values || words) &&
              d.value_count == count,
          "map storage mismatch");
  if (words)
    require(word_count == (count + 1) / 2, "INT16 word storage mismatch");
  if (words)
    require(std::isfinite(step) && step > 0,
            "INT16 step must be finite and positive");
  require(std::isfinite(d.resolution) && d.resolution > 0,
          "invalid map resolution");
  for (float v : d.origin)
    require(std::isfinite(v), "invalid map origin");
  const int dims[] = {d.nx, d.ny, d.nz};
  for (int axis = 0; axis < 3; ++axis)
    require(
        std::isfinite(d.origin[axis] + float(dims[axis] - 1) * d.resolution),
        "map coordinate extent overflows FP32");
  require(std::isfinite(d.max_error) && d.max_error >= 0 &&
              std::isfinite(d.rms_error) && d.rms_error >= 0,
          "invalid map error metadata"); /* Borrow immutable map storage;
                                            owner retains lifetime. */
}
} // namespace shua::detail
