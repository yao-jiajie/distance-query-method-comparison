#include "geometry/geometry.hpp"
#include "detail/profile.hpp"

namespace shua::detail {
Scratch::Scratch(const Model &m)
    : prefix(m.joints.size()), poses(m.joints.size()),
      centers(m.spheres.size() * 3), x(m.spheres.size() + 8),
      y(m.spheres.size() + 8), z(m.spheres.size() + 8), r(m.spheres.size() + 8),
      boxes(m.nodes.size()) {
  stack.reserve(m.nodes.size() * 2 + 1);
  for (size_t k = 0; k < m.order.size(); ++k)
    r[k] = m.spheres[m.order[k]].radius;
}
void centers(const Model &m, Scratch &s) {
  CORE_PROFILE_SCOPE(s, 2);
  for (size_t b = 0; b < m.bodies.size(); ++b) {
    auto &body = m.bodies[b];
    M t = body.node < 0
              ? mul(m.base, m.sphere_frames[b])
              : mul(mul(m.base, s.prefix[body.node]), m.sphere_frames[b]);
    int root = m.roots[b];
    if (root < 0)
      continue;
    for (int k = m.nodes[root].begin; k < m.nodes[root].end; ++k) {
      int id = m.order[k];
      auto &p = m.spheres[id].center;
      for (int d = 0; d < 3; ++d)
        s.centers[std::size_t(id) * 3 + d] =
            float(t[4 * d] * p[0] + t[4 * d + 1] * p[1] + t[4 * d + 2] * p[2] +
                  t[4 * d + 3]);
    }
  }
}
void refit_scalar(const Model &m, Scratch &s) {
  CORE_PROFILE_SCOPE(s, 3);
  s.seed_safe = true;
  for (size_t k = 0; k < m.order.size(); ++k) {
    int id = m.order[k];
    s.x[k] = s.centers[std::size_t(id) * 3];
    s.y[k] = s.centers[std::size_t(id) * 3 + 1];
    s.z[k] = s.centers[std::size_t(id) * 3 + 2];
  }
  for (int i = int(m.nodes.size()) - 1; i >= 0; --i) {
    auto &n = m.nodes[i];
    auto &b = s.boxes[i];
    for (int d = 0; d < 3; ++d) {
      b.lo[d] = INFINITY;
      b.hi[d] = -INFINITY;
    }
    if (n.left >= 0) {
      for (int d = 0; d < 3; ++d) {
        b.lo[d] = std::min(s.boxes[n.left].lo[d], s.boxes[n.right].lo[d]);
        b.hi[d] = std::max(s.boxes[n.left].hi[d], s.boxes[n.right].hi[d]);
      }
    } else
      for (int k = n.begin; k < n.end; ++k) {
        float v[3] = {s.x[k], s.y[k], s.z[k]};
        for (int d = 0; d < 3; ++d) {
          float low = v[d] - s.r[k], high = v[d] + s.r[k];
          // Within this range, three squared center differences sum to less
          // than FLT_MAX. Otherwise hints must not hide a numeric Unknown that
          // the normal discovery order would encounter before a finite bound.
          constexpr float safe_coordinate = 4.6e18f;
          if (!(std::abs(v[d]) <= safe_coordinate && s.r[k] <= safe_coordinate))
            s.seed_safe = false;
          if (!std::isfinite(low) || !std::isfinite(high)) {
            // Unrepresentable geometry must reach the narrow phase and become
            // Unknown; an empty/NaN box must never prove this pair safe.
            b.lo[d] = -INFINITY;
            b.hi[d] = INFINITY;
          } else {
            b.lo[d] = std::min(b.lo[d], low);
            b.hi[d] = std::max(b.hi[d], high);
          }
        }
      }
    // These properties depend only on the current refit, not on the opposite
    // node or the current nearest-distance bound. Cache them once per node.
    b.magnitude = 1;
    for (int d = 0; d < 3; ++d) {
      if (!std::isfinite(b.lo[d]) || !std::isfinite(b.hi[d])) {
        b.magnitude = inf;
        break;
      }
      b.magnitude = std::max(
          {b.magnitude, std::abs(double(b.lo[d])), std::abs(double(b.hi[d]))});
    }
  }
}
float horizontal_min8(__m256 value) {
  auto half = _mm_min_ps(_mm256_castps256_ps128(value),
                         _mm256_extractf128_ps(value, 1));
  half = _mm_min_ps(half, _mm_movehl_ps(half, half));
  return _mm_cvtss_f32(_mm_min_ss(half, _mm_shuffle_ps(half, half, 1)));
}
float horizontal_max8(__m256 value) {
  auto half = _mm_max_ps(_mm256_castps256_ps128(value),
                         _mm256_extractf128_ps(value, 1));
  half = _mm_max_ps(half, _mm_movehl_ps(half, half));
  return _mm_cvtss_f32(_mm_max_ss(half, _mm_shuffle_ps(half, half, 1)));
}
void refit(const Model &m, Scratch &s) {
  if (!m.gather32) {
    refit_scalar(m, s);
    return;
  }
  CORE_PROFILE_SCOPE(s, 3);
  s.seed_safe = m.seed_radius_safe;
  const auto sign = _mm256_set1_ps(-0.f);
  const auto safe = _mm256_set1_ps(4.6e18f);
  const auto largest = _mm256_set1_ps(std::numeric_limits<float>::max());
  const auto lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  for (size_t k = 0; k < m.order.size(); k += 8) {
    auto indices = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(m.gather_indices.data() + k));
    auto x = _mm256_i32gather_ps(s.centers.data(), indices, 4),
         y = _mm256_i32gather_ps(s.centers.data() + 1, indices, 4),
         z = _mm256_i32gather_ps(s.centers.data() + 2, indices, 4);
    _mm256_storeu_ps(s.x.data() + k, x);
    _mm256_storeu_ps(s.y.data() + k, y);
    _mm256_storeu_ps(s.z.data() + k, z);
    auto valid = _mm256_and_ps(
        _mm256_cmp_ps(_mm256_andnot_ps(sign, x), safe, _CMP_LE_OQ),
        _mm256_and_ps(
            _mm256_cmp_ps(_mm256_andnot_ps(sign, y), safe, _CMP_LE_OQ),
            _mm256_cmp_ps(_mm256_andnot_ps(sign, z), safe, _CMP_LE_OQ)));
    int count = int(std::min<size_t>(8, m.order.size() - k));
    int active = (1 << count) - 1;
    s.seed_safe =
        s.seed_safe && ((_mm256_movemask_ps(valid) & active) == active);
  }
  const float *axes[] = {s.x.data(), s.y.data(), s.z.data()};
  for (int i = int(m.nodes.size()) - 1; i >= 0; --i) {
    const auto &node = m.nodes[i];
    auto &box = s.boxes[i];
    if (node.left >= 0) {
      for (int d = 0; d < 3; ++d) {
        box.lo[d] =
            std::min(s.boxes[node.left].lo[d], s.boxes[node.right].lo[d]);
        box.hi[d] =
            std::max(s.boxes[node.left].hi[d], s.boxes[node.right].hi[d]);
      }
      // The largest absolute child face is one of the parent's outer faces;
      // max() is exact, including the unbounded-axis +inf sentinel.
      box.magnitude =
          std::max(s.boxes[node.left].magnitude, s.boxes[node.right].magnitude);
      continue;
    } else {
      int count = node.end - node.begin;
      int active = (1 << count) - 1;
      auto mask = _mm256_castsi256_ps(
          _mm256_cmpgt_epi32(_mm256_set1_epi32(count), lanes));
      auto radius = _mm256_loadu_ps(s.r.data() + node.begin);
      for (int d = 0; d < 3; ++d) {
        auto coordinate = _mm256_loadu_ps(axes[d] + node.begin);
        auto low = _mm256_sub_ps(coordinate, radius),
             high = _mm256_add_ps(coordinate, radius);
        auto finite = _mm256_and_ps(
            _mm256_cmp_ps(_mm256_andnot_ps(sign, low), largest, _CMP_LE_OQ),
            _mm256_cmp_ps(_mm256_andnot_ps(sign, high), largest, _CMP_LE_OQ));
        if ((_mm256_movemask_ps(finite) & active) != active) {
          // Match the scalar rule: one invalid active sphere makes the entire
          // axis unbounded. Inactive lanes never affect bounds or diagnostics.
          box.lo[d] = -INFINITY;
          box.hi[d] = INFINITY;
        } else {
          box.lo[d] = horizontal_min8(
              _mm256_blendv_ps(_mm256_set1_ps(INFINITY), low, mask));
          box.hi[d] = horizontal_max8(
              _mm256_blendv_ps(_mm256_set1_ps(-INFINITY), high, mask));
        }
      }
    }
    box.magnitude = 1;
    for (int d = 0; d < 3; ++d) {
      if (!std::isfinite(box.lo[d]) || !std::isfinite(box.hi[d])) {
        box.magnitude = inf;
        break;
      }
      box.magnitude = std::max({box.magnitude, std::abs(double(box.lo[d])),
                                std::abs(double(box.hi[d]))});
    }
  }
}
double lower(const Box &a, const Box &b) {
  double hi = -inf, sum = 0, mag = std::max(a.magnitude, b.magnitude);
  if (!std::isfinite(mag))
    return -inf;
  for (int d = 0; d < 3; ++d) {
    double gap = std::max(double(a.lo[d]) - b.hi[d], double(b.lo[d]) - a.hi[d]);
    hi = std::max(hi, gap);
    if (gap > 0)
      sum += gap * gap;
  }
  return (hi > 0 ? std::sqrt(sum) : hi) -
         64 * std::numeric_limits<float>::epsilon() * mag - 1e-7;
}

} // namespace shua::detail
