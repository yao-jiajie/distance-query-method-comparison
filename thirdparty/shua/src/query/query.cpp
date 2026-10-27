#include "esdf/sample.hpp"
#include "execution/context.hpp"
#include "geometry/geometry.hpp"

namespace shua::detail {
shua_witness_v1 empty_witness() { return {-1, -1, -1, -1, -1, -1}; }
double clearance_bound(double clearance, double threshold) {
  // Preserve stable-ID ties when subtraction rounds distinct distances to the
  // same clearance, including thresholds much larger than geometric distances.
  return std::nextafter(std::nextafter(clearance, inf) + threshold, inf);
}
bool before(const shua_witness_v1 &a, const shua_witness_v1 &b) {
  if (b.pair_id < 0)
    return true;
  const int64_t av[] = {a.pair_id, a.sphere_a, a.sphere_b},
                bv[] = {b.pair_id, b.sphere_a, b.sphere_b};
  return std::lexicographical_compare(av, av + 3, bv, bv + 3);
}

void Context::initialize(shua_result_v1 &r) {
  r = {};
  r.model_id = model->id;
  r.revision = model->revision;
  r.status = 3;
  r.contacts_complete = 1;
  r.minimum_distance = r.minimum_clearance =
      std::numeric_limits<double>::quiet_NaN();
  r.distance_witness = r.clearance_witness = empty_witness();
}
void Context::geometry(Scratch &s, const shua_config_v1 &c, shua_result_v1 &r,
                       shua_contact_v1 *out) {
  initialize(r);
  r.checked = 1;
  if (!c.calculate_collision)
    return;
  r.status = 0;
  r.coverage_complete = 1;
  r.distance_computed = c.calculate_distance;
  r.distance_complete = c.calculate_distance;
  if (c.calculate_distance)
    r.minimum_distance = r.minimum_clearance = inf;
  refit(*model, s);
  s.quant_filter = int16_filter && quant_rounding_ok() &&
                   c.calculate_distance && !c.compute_distance_early_exit &&
                   !c.calculate_contacts;
  s.nearest_filter = nearest_filter && !int16_filter && quant_rounding_ok() &&
                     !c.calculate_contacts;
  bool violation = false, unknown = false, early = false;
  const bool use_seed = c.calculate_distance &&
                        !c.compute_distance_early_exit &&
                        !c.calculate_contacts && s.seed_safe;
  float hint_distance = INFINITY;
  int hint_pair = -1, hint_a = -1, hint_b = -1;
  auto consume = [&](const shua_pair_v1 &p, int ia, int ib, float d,
                     const Map *map, bool counted = false) {
    CORE_PROFILE_INC(s, 12);
    if (!counted)
      ++r.checks;
    if (!std::isfinite(d)) {
      unknown = true;
      r.reason |= 8;
      return false;
    }
    double threshold =
        c.calculate_distance
            ? (p.category ? c.self_distance_threshold : c.distance_threshold)
            : 0;
    double clear = double(d) - threshold;
    if (use_seed && !p.kind && d < hint_distance) {
      hint_distance = d;
      hint_pair = int(&p - model->pairs.data());
      hint_a = ia;
      hint_b = ib;
    }
    // Construct stable IDs and contact details only for candidates that can
    // improve a reduction or contribute a requested contact record.
    if (c.calculate_distance) {
      if (d > r.minimum_distance && clear > r.minimum_clearance &&
          !(c.calculate_contacts && clear <= 0))
        return false;
    } else if (clear > 0)
      return false;
    CORE_PROFILE_REDUCTION(s);
    shua_witness_v1 w = {p.id,
                         model->bodies[p.body_a].id,
                         p.kind ? -1 : model->bodies[p.body_b].id,
                         model->spheres[ia].id,
                         ib < 0 ? -1 : model->spheres[ib].id,
                         p.kind ? p.map_id : -1};
    if (c.calculate_distance) {
      if (d < r.minimum_distance ||
          (d == r.minimum_distance && before(w, r.distance_witness))) {
        r.minimum_distance = d;
        r.distance_witness = w;
      }
      if (clear < r.minimum_clearance ||
          (clear == r.minimum_clearance && before(w, r.clearance_witness))) {
        r.minimum_clearance = clear;
        r.clearance_witness = w;
      }
    }
    if (clear <= 0) {
      violation = true;
      if (c.calculate_contacts) {
        if (r.contact_count < c.num_max_contacts) {
          auto &ct = out[r.contact_count++];
          ct = {};
          ct.witness = w;
          ct.distance = d;
          ct.threshold = threshold;
          ct.source = p.kind;
          const float *a = &s.centers[std::size_t(ia) * 3];
          double n[3] = {};
          if (ib >= 0) {
            const float *b = &s.centers[std::size_t(ib) * 3];
            double norm = 0;
            for (int k = 0; k < 3; ++k) {
              n[k] = double(a[k]) - b[k];
              norm += n[k] * n[k];
            }
            norm = std::sqrt(norm);
            ct.direction_valid = norm > 0;
            for (int k = 0; k < 3; ++k) {
              if (norm > 0)
                n[k] /= norm;
              ct.direction[k] = n[k];
              ct.point_a[k] = a[k] - model->spheres[ia].radius * n[k];
              ct.point_b[k] = b[k] + model->spheres[ib].radius * n[k];
            }
          } else {
            float unused;
            sample(*map, a, model->spheres[ia].radius, unused, n);
            double norm = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            ct.direction_valid = std::isfinite(norm) && norm > 0;
            for (int k = 0; k < 3; ++k) {
              n[k] = ct.direction_valid ? n[k] / norm : 0;
              ct.direction[k] = n[k];
              ct.point_a[k] = a[k] - model->spheres[ia].radius * n[k];
              ct.point_b[k] =
                  a[k] - (double(d) + model->spheres[ia].radius) * n[k];
            }
          }
        } else
          r.contacts_complete = 0;
      }
      if (!c.calculate_distance || c.compute_distance_early_exit) {
        early = true;
        return true;
      }
    }
    return false;
  };
  // A previous witness is only a search hint: recompute its distance at the
  // current state, and never carry a previous state's numeric bound forward.
  // Full queries without contacts have stable-ID reductions, so this extra
  // candidate cannot change observable discovery order or early-exit output.
  if (use_seed && s.seed_pair >= 0) {
    CORE_PROFILE_SCOPE(s, 5);
    const auto &p = model->pairs[s.seed_pair];
    if (!p.category || c.calculate_self_collision) {
      const float *a = s.centers.data() + std::size_t(s.seed_a) * 3,
                  *b = s.centers.data() + std::size_t(s.seed_b) * 3;
      auto dx = _mm_sub_ss(_mm_set_ss(a[0]), _mm_set_ss(b[0])),
           dy = _mm_sub_ss(_mm_set_ss(a[1]), _mm_set_ss(b[1])),
           dz = _mm_sub_ss(_mm_set_ss(a[2]), _mm_set_ss(b[2]));
      auto ds = _mm_add_ss(_mm_add_ss(_mm_mul_ss(dx, dx), _mm_mul_ss(dy, dy)),
                           _mm_mul_ss(dz, dz));
      float d = _mm_cvtss_f32(
          _mm_sub_ss(_mm_sub_ss(_mm_sqrt_ss(ds),
                                _mm_set_ss(model->spheres[s.seed_a].radius)),
                     _mm_set_ss(model->spheres[s.seed_b].radius)));
      ++r.checks;
      if (std::isfinite(d))
        consume(p, s.seed_a, s.seed_b, d, nullptr, true);
    }
  }
  for (size_t pi = 0; pi < model->pairs.size() && !early; ++pi) {
    auto &p = model->pairs[pi];
    if (p.category && !c.calculate_self_collision)
      continue;
    int ra = model->roots[p.body_a];
    if (ra < 0)
      continue;
    double threshold =
        c.calculate_distance
            ? (p.category ? c.self_distance_threshold : c.distance_threshold)
            : 0;
    double limit = c.calculate_contacts ? threshold : 0;
    float cutoff = std::nextafter(float(limit), INFINITY);
    double previous_distance = std::numeric_limits<double>::quiet_NaN(),
           previous_clearance = std::numeric_limits<double>::quiet_NaN();
    // A bound only changes when a reduction changes. In particular, do not
    // call the outward-rounding CRT functions again for rejected rows.
    auto refresh_limit = [&] {
      if (c.calculate_distance && (r.minimum_distance != previous_distance ||
                                   r.minimum_clearance != previous_clearance)) {
        previous_distance = r.minimum_distance;
        previous_clearance = r.minimum_clearance;
        limit = std::max(r.minimum_distance,
                         clearance_bound(r.minimum_clearance, threshold));
        if (c.calculate_contacts)
          limit = std::max(limit, threshold);
        cutoff = std::nextafter(float(limit), INFINITY);
      }
    };
    if (p.kind) {
      CORE_PROFILE_SCOPE(s, 4);
      auto &map = maps[pair_maps[pi]];
      auto &a = model->nodes[ra];
      int k = a.begin;
      float quant_cutoff = INFINITY, quant_previous = NAN;
      float nearest_cutoff = INFINITY, nearest_previous = NAN;
      if (!c.calculate_contacts && map.gather32) {
        for (; k + 8 <= a.end && !early; k += 8) {
          float values[8];
          CORE_DIAG_ADD(s, 0, 8);
          CORE_DIAG_ADD(s, 1, 8);
          if (s.quant_filter) {
            refresh_limit();
            if (map.quantized && cutoff != quant_previous) {
              quant_previous = cutoff;
              // The comparison threshold is >= cutoff + conservative error.
              // Strictly greater values cannot improve either reduction.
              quant_cutoff = std::nextafter(
                  float(std::nextafter(
                      double(cutoff) + map.quantized->base_error, inf)),
                  INFINITY);
            }
          }
#ifdef SHUA_CORE_PROFILE_COUNTERS
          if (!int16_filter)
            CORE_DIAG_ADD(s, 6, 8);
          else if (!c.calculate_distance || c.compute_distance_early_exit ||
                   c.calculate_contacts)
            CORE_DIAG_ADD(s, 7, 8);
          else if (!quant_rounding_ok())
            CORE_DIAG_ADD(s, 8, 8);
          else if (!map.quantized)
            CORE_DIAG_ADD(s, 9, 8);
          else if (!std::isfinite(quant_cutoff))
            CORE_DIAG_ADD(s, 10, 8);
#endif
          if (s.nearest_filter) {
            refresh_limit();
            if (cutoff != nearest_previous) {
              nearest_previous = cutoff;
              nearest_cutoff = std::nextafter(
                  float(std::nextafter(
                      double(cutoff) + double(map.nearest_error), inf)),
                  INFINITY);
            }
          }
          int refined =
              map.direct_words
                  ? sample8<false, true>(map, s.x.data() + k, s.y.data() + k,
                                         s.z.data() + k, s.r.data() + k, values)
              : s.quant_filter
                  ? sample8<true>(map, s.x.data() + k, s.y.data() + k,
                                  s.z.data() + k, s.r.data() + k, values, &s,
                                  quant_cutoff)
                  : sample8<false>(map, s.x.data() + k, s.y.data() + k,
                                   s.z.data() + k, s.r.data() + k, values, &s,
                                   INFINITY, nearest_cutoff);
          r.checks += 8;
          CORE_PROFILE_ADD(s, 8, 8);
          if (!refined)
            continue;
          int bits = 255;
          if (c.calculate_distance && !c.compute_distance_early_exit) {
            refresh_limit();
            auto distances = _mm256_loadu_ps(values);
            auto candidate =
                _mm256_cmp_ps(distances, _mm256_set1_ps(cutoff), _CMP_LE_OQ);
            auto nonfinite = _mm256_cmp_ps(
                _mm256_andnot_ps(_mm256_set1_ps(-0.f), distances),
                _mm256_set1_ps(std::numeric_limits<float>::max()), _CMP_NLE_UQ);
            bits = _mm256_movemask_ps(_mm256_or_ps(candidate, nonfinite));
          }
          bits &= refined;
          // Early/predicate queries consume only the original discovery
          // prefix. Unknown lanes after the first violation are not observed.
          for (int lane = 0; lane < 8 && !early; ++lane) {
            if (!(bits & (1 << lane)))
              continue;
            int ia = model->order[k + lane];
            float d = values[lane];
            if (!std::isfinite(d)) {
              unknown = true;
              const float *center = &s.centers[std::size_t(ia) * 3];
              r.reason |= std::isfinite(center[0]) &&
                                  std::isfinite(center[1]) &&
                                  std::isfinite(center[2])
                              ? 1
                              : 8;
            } else
              consume(p, ia, -1, d, &map, true);
          }
        }
      }
      for (; k < a.end && !early; ++k) {
        CORE_DIAG_ADD(s, 0, 1);
        CORE_DIAG_ADD(s, 2, 1);
#ifdef SHUA_CORE_PROFILE_COUNTERS
        if (c.calculate_contacts)
          CORE_DIAG_ADD(s, 14, 1);
        else if (!map.gather32)
          CORE_DIAG_ADD(s, 15, 1);
        else
          CORE_DIAG_ADD(s, 16, 1);
#endif
        CORE_PROFILE_INC(s, 8);
        int ia = model->order[k];
        float d;
        if (!sample(map, &s.centers[std::size_t(ia) * 3],
                    model->spheres[ia].radius, d, nullptr)) {
          unknown = true;
          const float *center = &s.centers[std::size_t(ia) * 3];
          r.reason |= std::isfinite(center[0]) && std::isfinite(center[1]) &&
                              std::isfinite(center[2])
                          ? 1
                          : 8;
          ++r.checks;
          continue;
        }
        if (consume(p, ia, -1, d, &map))
          break;
      }
    } else {
      CORE_PROFILE_SCOPE(s, 5);
      int rb = model->roots[p.body_b];
      if (rb < 0)
        continue;
      s.stack.clear();
      CORE_PROFILE_INC(s, 10);
      s.stack.push_back({ra, rb, lower(s.boxes[ra], s.boxes[rb])});
      while (!s.stack.empty() && !early) {
        CORE_PROFILE_INC(s, 9);
        auto visit = s.stack.back();
        s.stack.pop_back();
        refresh_limit();
        if (visit.bound > limit)
          continue;
        auto &A = model->nodes[visit.a];
        auto &B = model->nodes[visit.b];
        if (A.left < 0 && B.left < 0) {
          CORE_PROFILE_INC(s, 11);
          int count = B.end - B.begin;
          auto mask =
              _mm256_cmpgt_epi32(_mm256_set1_epi32(count),
                                 _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
          auto bx = _mm256_maskload_ps(s.x.data() + B.begin, mask),
               by = _mm256_maskload_ps(s.y.data() + B.begin, mask),
               bz = _mm256_maskload_ps(s.z.data() + B.begin, mask),
               br = _mm256_maskload_ps(s.r.data() + B.begin, mask);
          for (int i = A.begin; i < A.end && !early; ++i) {
            auto dx = _mm256_sub_ps(_mm256_set1_ps(s.x[i]), bx),
                 dy = _mm256_sub_ps(_mm256_set1_ps(s.y[i]), by),
                 dz = _mm256_sub_ps(_mm256_set1_ps(s.z[i]), bz);
            auto ds = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                _mm256_mul_ps(dz, dz));
            auto dist = _mm256_sub_ps(
                _mm256_sub_ps(_mm256_sqrt_ps(ds), _mm256_set1_ps(s.r[i])), br);
            r.checks += count;
            refresh_limit();
            // Round outward: extra candidates are fine; ties and threshold
            // neighbors must survive this SIMD filter.
            auto candidates =
                _mm256_cmp_ps(dist, _mm256_set1_ps(cutoff), _CMP_LE_OQ);
            auto nonfinite = _mm256_cmp_ps(
                _mm256_andnot_ps(_mm256_set1_ps(-0.f), dist),
                _mm256_set1_ps(std::numeric_limits<float>::max()), _CMP_NLE_UQ);
            int bits = _mm256_movemask_ps(_mm256_or_ps(candidates, nonfinite)) &
                       ((1 << count) - 1);
            if (!bits)
              continue;
            float values[8];
            _mm256_storeu_ps(values, dist);
            for (int j = 0; j < count; ++j)
              if ((bits & (1 << j)) &&
                  consume(p, model->order[i], model->order[B.begin + j],
                          values[j], nullptr, true))
                break;
          }
        } else {
          bool split =
              A.left >= 0 && (B.left < 0 || A.end - A.begin >= B.end - B.begin);
          Visit a = {split ? A.left : visit.a, split ? visit.b : B.left, 0},
                b = {split ? A.right : visit.a, split ? visit.b : B.right, 0};
          double da = lower(s.boxes[a.a], s.boxes[a.b]),
                 db = lower(s.boxes[b.a], s.boxes[b.b]);
          a.bound = da;
          b.bound = db;
          CORE_PROFILE_INC(s, 10);
          CORE_PROFILE_INC(s, 10);
          if (da < db) {
            if (db <= limit)
              s.stack.push_back(b);
            if (da <= limit)
              s.stack.push_back(a);
          } else {
            if (da <= limit)
              s.stack.push_back(a);
            if (db <= limit)
              s.stack.push_back(b);
          }
        }
      }
    }
  }
  CORE_PROFILE_SCOPE(s, 7);
  if (use_seed) {
    s.seed_pair = hint_pair;
    s.seed_a = hint_a;
    s.seed_b = hint_b;
  }
  if (early) {
    r.reason |= 2;
    r.coverage_complete = 0;
    r.distance_complete = 0;
    if (c.calculate_contacts)
      r.contacts_complete = 0;
  }
  if (unknown) {
    r.coverage_complete = 0;
    r.distance_complete = 0;
    if (c.calculate_contacts)
      r.contacts_complete = 0;
  }
  r.status = violation ? 1 : unknown ? 2 : 0;
}
} // namespace shua::detail
