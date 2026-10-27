#pragma once
#include "detail/profile.hpp"
#include "esdf/map.hpp"
#include "geometry/scratch.hpp"

namespace shua::detail {
inline float mix(float a, float b, float t) { return std::fma(t, b - a, a); }
inline bool sample(const Map &map, const float *p, float radius,
                   float &distance, double *gradient) {
  auto &g = map.desc;
  float u[3];
  int xyz[3], dims[] = {g.nx, g.ny, g.nz};
  for (int d = 0; d < 3; ++d) {
    float max = g.origin[d] + float(dims[d] - 1) * g.resolution;
    if (!(p[d] >= g.origin[d] && p[d] <= max))
      return false;
    float v = std::clamp((p[d] - g.origin[d]) / g.resolution, 0.f,
                         float(dims[d] - 1));
    xyz[d] = std::min(int(v), dims[d] - 2);
    u[d] = v - xyz[d];
  }
  size_t sy = g.nx, sz = size_t(g.nx) * g.ny,
         base = size_t(xyz[2]) * sz + size_t(xyz[1]) * sy + xyz[0];
  auto val = [&](int x, int y, int z) {
    size_t index = base + x + y * sy + z * sz;
    if (!map.direct_words)
      return g.values[index];
    uint32_t word;
    std::memcpy(&word, map.direct_words + index / 2, sizeof(word));
    unsigned code = (word >> ((index & 1) * 16)) & 65535u;
    if (code == 32768u)
      return float(NAN);
    return float(code >= 32768u ? int(code) - 65536 : int(code)) *
           map.direct_step;
  };
  float a = val(0, 0, 0), b = val(1, 0, 0), c = val(0, 1, 0), d = val(1, 1, 0),
        e = val(0, 0, 1), f = val(1, 0, 1), h = val(0, 1, 1), j = val(1, 1, 1);
  float ab = mix(a, b, u[0]), cd = mix(c, d, u[0]), ef = mix(e, f, u[0]),
        hj = mix(h, j, u[0]), low = mix(ab, cd, u[1]), high = mix(ef, hj, u[1]);
  distance = mix(low, high, u[2]) - radius;
  if (!std::isfinite(distance))
    return false;
  if (gradient) {
    gradient[0] = mix(mix(b - a, d - c, u[1]), mix(f - e, j - h, u[1]), u[2]) /
                  g.resolution;
    gradient[1] = mix(cd - ab, hj - ef, u[2]) / g.resolution;
    gradient[2] = (high - low) / g.resolution;
  }
  return true;
}
// The same FP32 division, clamping and seven FMA interpolations as sample().
// Invalid lanes address cell zero and are returned as NaN, never as a distance.
template <bool Filter = false, bool Direct = false>
int sample8(const Map &map, const float *x, const float *y, const float *z,
            const float *r, float *out, Scratch *scratch = nullptr,
            float cutoff = INFINITY, float nearest_cutoff = INFINITY) {
  const auto &g = map.desc;
  const float *axes[] = {x, y, z};
  const int dims[] = {g.nx, g.ny, g.nz};
  auto valid = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
  __m256 u[3];
  __m256i index[3];
  for (int d = 0; d < 3; ++d) {
    auto p = _mm256_loadu_ps(axes[d]);
    auto origin = _mm256_set1_ps(g.origin[d]);
    auto maximum =
        _mm256_set1_ps(g.origin[d] + float(dims[d] - 1) * g.resolution);
    valid = _mm256_and_ps(valid,
                          _mm256_and_ps(_mm256_cmp_ps(p, origin, _CMP_GE_OQ),
                                        _mm256_cmp_ps(p, maximum, _CMP_LE_OQ)));
    auto v =
        _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(_mm256_sub_ps(p, origin),
                                                  _mm256_set1_ps(g.resolution)),
                                    _mm256_setzero_ps()),
                      _mm256_set1_ps(float(dims[d] - 1)));
    index[d] = _mm256_min_epi32(_mm256_cvttps_epi32(v),
                                _mm256_set1_epi32(dims[d] - 2));
    u[d] = _mm256_sub_ps(v, _mm256_cvtepi32_ps(index[d]));
  }
  auto base = _mm256_and_si256(
      _mm256_castps_si256(valid),
      _mm256_add_epi32(
          index[0],
          _mm256_add_epi32(
              _mm256_mullo_epi32(index[1], _mm256_set1_epi32(g.nx)),
              _mm256_mullo_epi32(index[2], _mm256_set1_epi32(g.nx * g.ny)))));
  auto lerp = [](__m256 a, __m256 b, __m256 t) {
    return _mm256_fmadd_ps(t, _mm256_sub_ps(b, a), a);
  };
  int refine = 255;
  if constexpr (Filter) {
    if (scratch && scratch->quant_filter && map.quantized &&
        std::isfinite(cutoff)) {
      const auto &q = *map.quantized;
      auto quant_row = [&](int offset) {
        // Packed int32 storage also permits unaligned adjacent signed16 reads.
        auto words = _mm256_i32gather_epi32(
            q.words.data(), _mm256_add_epi32(base, _mm256_set1_epi32(offset)),
            2);
        auto left = _mm256_srai_epi32(_mm256_slli_epi32(words, 16), 16);
        auto right = _mm256_srai_epi32(words, 16);
        return _mm256_min_epi32(left, right);
      };
      auto code_min =
          _mm256_min_epi32(_mm256_min_epi32(quant_row(0), quant_row(g.nx)),
                           _mm256_min_epi32(quant_row(g.nx * g.ny),
                                            quant_row(g.nx * g.ny + g.nx)));
      // A convex interpolation is never below its smallest corner. Decode only
      // that integer minimum; no approximate trilinear interpolation is needed.
      auto approx = _mm256_sub_ps(
          _mm256_mul_ps(_mm256_cvtepi32_ps(code_min), _mm256_set1_ps(q.scale)),
          _mm256_loadu_ps(r));
      auto weights_valid = valid;
      for (int axis = 0; axis < 3; ++axis)
        weights_valid = _mm256_and_ps(
            weights_valid,
            _mm256_and_ps(
                _mm256_cmp_ps(u[axis], _mm256_setzero_ps(), _CMP_GE_OQ),
                _mm256_cmp_ps(u[axis], _mm256_set1_ps(1), _CMP_LE_OQ)));
      auto finite = _mm256_cmp_ps(
          _mm256_andnot_ps(_mm256_set1_ps(-0.f), approx),
          _mm256_set1_ps(std::numeric_limits<float>::max()), _CMP_LE_OQ);
      auto reject = _mm256_and_ps(
          _mm256_and_ps(weights_valid, finite),
          _mm256_cmp_ps(approx, _mm256_set1_ps(cutoff), _CMP_GT_OQ));
      refine &= ~_mm256_movemask_ps(reject);
      CORE_DIAG_ADD(*scratch, 3, 8);
      CORE_DIAG_ADD(*scratch, 4,
                    8 - unsigned(_mm_popcnt_u32(unsigned(refine))));
      CORE_DIAG_ADD(*scratch, 5, unsigned(_mm_popcnt_u32(unsigned(refine))));
      CORE_DIAG_ADD(*scratch, 11,
                    unsigned(_mm_popcnt_u32(
                        unsigned(~_mm256_movemask_ps(weights_valid)) & 255)));
      CORE_DIAG_ADD(
          *scratch, 12,
          unsigned(_mm_popcnt_u32(unsigned(_mm256_movemask_ps(weights_valid) &
                                           ~_mm256_movemask_ps(finite)) &
                                  255)));
      CORE_DIAG_ADD(
          *scratch, 13,
          _mm_popcnt_u32(unsigned(_mm256_movemask_ps(weights_valid) &
                                  _mm256_movemask_ps(finite) & refine)));
      ++scratch->quant_groups;
      scratch->quant_refined += unsigned(_mm_popcnt_u32(unsigned(refine)));
      scratch->quant_skipped += 8 - unsigned(_mm_popcnt_u32(unsigned(refine)));
      if (!refine)
        return 0;
    }
  }
  if constexpr (!Direct) {
    if (scratch && scratch->nearest_filter && std::isfinite(nearest_cutoff)) {
      auto weights_valid = valid;
      __m256i nearest[3];
      for (int axis = 0; axis < 3; ++axis) {
        weights_valid = _mm256_and_ps(
            weights_valid,
            _mm256_and_ps(
                _mm256_cmp_ps(u[axis], _mm256_setzero_ps(), _CMP_GE_OQ),
                _mm256_cmp_ps(u[axis], _mm256_set1_ps(1), _CMP_LE_OQ)));
        auto high = _mm256_castps_si256(
            _mm256_cmp_ps(u[axis], _mm256_set1_ps(.5f), _CMP_GE_OQ));
        nearest[axis] = _mm256_add_epi32(
            index[axis], _mm256_and_si256(high, _mm256_set1_epi32(1)));
      }
      auto address = _mm256_add_epi32(
          nearest[0],
          _mm256_add_epi32(
              _mm256_mullo_epi32(nearest[1], _mm256_set1_epi32(g.nx)),
              _mm256_mullo_epi32(nearest[2], _mm256_set1_epi32(g.nx * g.ny))));
      address = _mm256_and_si256(address, _mm256_castps_si256(valid));
      auto radius = _mm256_loadu_ps(r);
      auto approx =
          _mm256_sub_ps(_mm256_i32gather_ps(g.values, address, 4), radius);
      // Bound the two FP32 radius subtractions as well. Round outward by an
      // extra factor two; all eligible maps have bounded finite node
      // magnitudes.
      auto tolerance = _mm256_mul_ps(
          _mm256_andnot_ps(_mm256_set1_ps(-0.f), radius),
          _mm256_set1_ps(128 * std::numeric_limits<float>::epsilon()));
      auto limit = _mm256_add_ps(_mm256_set1_ps(nearest_cutoff), tolerance);
      auto finite = _mm256_cmp_ps(
          _mm256_andnot_ps(_mm256_set1_ps(-0.f), approx),
          _mm256_set1_ps(std::numeric_limits<float>::max() / 16), _CMP_LE_OQ);
      auto reject = _mm256_and_ps(_mm256_and_ps(weights_valid, finite),
                                  _mm256_cmp_ps(approx, limit, _CMP_GT_OQ));
      int skipped = _mm256_movemask_ps(reject) & refine;
      refine &= ~skipped;
      scratch->nearest_total += 8;
      scratch->nearest_skipped += unsigned(_mm_popcnt_u32(unsigned(skipped)));
      if (!refine)
        return 0;
    }
  }
  auto row = [&](int offset, __m256 &left, __m256 &right) {
    if constexpr (Direct) {
      // Cell x+1 is in range, so an unaligned packed pair is always readable.
      auto words = _mm256_i32gather_epi32(
          map.direct_words, _mm256_add_epi32(base, _mm256_set1_epi32(offset)),
          2);
      auto a = _mm256_srai_epi32(_mm256_slli_epi32(words, 16), 16);
      auto b = _mm256_srai_epi32(words, 16);
      auto decode = [&](__m256i code) {
        auto invalid = _mm256_castsi256_ps(
            _mm256_cmpeq_epi32(code, _mm256_set1_epi32(-32768)));
        auto value = _mm256_mul_ps(_mm256_cvtepi32_ps(code),
                                   _mm256_set1_ps(map.direct_step));
        return _mm256_blendv_ps(value, _mm256_set1_ps(NAN), invalid);
      };
      left = decode(a);
      right = decode(b);
      return;
    }
    // Each cell's two x corners are adjacent FP32 values. Fetch their raw
    // bits together using four-lane 64-bit gathers, then separate the lanes.
    // No conversion or arithmetic touches these values before interpolation.
    // Cell coordinates are at most dimension-2; the second value of the last
    // pair is therefore inside the map. Invalid lanes use the valid cell zero.
    const auto *values = reinterpret_cast<const double *>(g.values + offset);
    __m256 lo, hi;
    if (refine == 255) {
      lo = _mm256_castpd_ps(
          _mm256_i32gather_pd(values, _mm256_castsi256_si128(base), 4));
      hi = _mm256_castpd_ps(
          _mm256_i32gather_pd(values, _mm256_extracti128_si256(base, 1), 4));
    } else {
      auto mask_lo = _mm256_castsi256_pd(_mm256_setr_epi64x(
          -(int64_t(refine & 1) != 0), -(int64_t(refine & 2) != 0),
          -(int64_t(refine & 4) != 0), -(int64_t(refine & 8) != 0)));
      auto mask_hi = _mm256_castsi256_pd(_mm256_setr_epi64x(
          -(int64_t(refine & 16) != 0), -(int64_t(refine & 32) != 0),
          -(int64_t(refine & 64) != 0), -(int64_t(refine & 128) != 0)));
      lo = _mm256_castpd_ps(
          _mm256_mask_i32gather_pd(_mm256_setzero_pd(), values,
                                   _mm256_castsi256_si128(base), mask_lo, 4));
      hi = _mm256_castpd_ps(_mm256_mask_i32gather_pd(
          _mm256_setzero_pd(), values, _mm256_extracti128_si256(base, 1),
          mask_hi, 4));
    }
    left = _mm256_castpd_ps(_mm256_permute4x64_pd(
        _mm256_castps_pd(_mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0))),
        _MM_SHUFFLE(3, 1, 2, 0)));
    right = _mm256_castpd_ps(_mm256_permute4x64_pd(
        _mm256_castps_pd(_mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1))),
        _MM_SHUFFLE(3, 1, 2, 0)));
  };
  int plane = g.nx * g.ny;
  __m256 a, b, c, d, e, f, h, j;
  row(0, a, b);
  row(g.nx, c, d);
  row(plane, e, f);
  row(plane + g.nx, h, j);
  auto low = lerp(lerp(a, b, u[0]), lerp(c, d, u[0]), u[1]),
       high = lerp(lerp(e, f, u[0]), lerp(h, j, u[0]), u[1]);
  auto distance = _mm256_sub_ps(lerp(low, high, u[2]), _mm256_loadu_ps(r));
  _mm256_storeu_ps(out, _mm256_blendv_ps(_mm256_set1_ps(NAN), distance, valid));
  return refine;
}

} // namespace shua::detail
