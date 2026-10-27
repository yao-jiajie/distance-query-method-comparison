#include "detail/profile.hpp"
#include "execution/context.hpp"
#include "geometry/geometry.hpp"
#include "kinematics/kinematics.hpp"

namespace {
using namespace shua::detail;
thread_local std::array<char, 1024> error{};
void set_error(const char *message) noexcept {
  std::snprintf(error.data(), error.size(), "%s", message);
}
void config_ok(const shua_config_v1 *c) {
  require(c && c->abi_version == 1 && c->struct_size == sizeof(*c),
          "config ABI mismatch");
  require(std::isfinite(c->distance_threshold) && c->distance_threshold >= 0 &&
              std::isfinite(c->self_distance_threshold) &&
              c->self_distance_threshold >= 0,
          "invalid thresholds");
  require(!c->calculate_contacts || c->num_max_contacts > 0,
          "contacts capacity must be positive");
  require(c->num_max_contacts <= SIZE_MAX / sizeof(shua_contact_v1),
          "contacts capacity overflow");
}
struct Guard {
  Context &c;
  explicit Guard(Context &v) : c(v) {
    if (c.busy.test_and_set())
      throw std::logic_error("context busy");
  }
  ~Guard() { c.busy.clear(); }
};
template <class F> int protect(F fn) {
  try {
    error[0] = 0;
    fn();
    return 0;
  } catch (const Unsupported &e) {
    set_error(e.what());
    return 2;
  } catch (const std::invalid_argument &e) {
    set_error(e.what());
    return 1;
  } catch (const std::logic_error &e) {
    set_error(e.what());
    return 3;
  } catch (const std::exception &e) {
    set_error(e.what());
    return 4;
  } catch (...) {
    set_error("unknown native error");
    return 4;
  }
}
Context &context(void *p) {
  require(p, "null context");
  return *static_cast<Context *>(p);
}
struct Range {
  uintptr_t begin, end;
};
Range range(const void *p, uint64_t bytes) {
  if (!bytes)
    return {0, 0};
  require(p, "null buffer");
  auto start = reinterpret_cast<uintptr_t>(p);
  require(bytes <= UINTPTR_MAX - start, "buffer range overflow");
  return {start, start + uintptr_t(bytes)};
}
bool overlap(Range a, Range b) { return a.begin < b.end && b.begin < a.end; }
void disjoint(Range a, Range b) {
  require(!overlap(a, b), "input/output buffers overlap");
}
void output_ok(const Context &c, Range input, Range output, Range contacts,
               Range config, Range options = {0, 0}) {
  disjoint(input, output);
  disjoint(input, contacts);
  disjoint(output, contacts);
  disjoint(config, output);
  disjoint(config, contacts);
  disjoint(options, output);
  disjoint(options, contacts);
  for (auto &m : c.maps) {
    Range data =
        m.direct_words
            ? range(m.direct_words, m.direct_word_count * sizeof(int32_t))
            : range(m.desc.values, m.desc.value_count * sizeof(float));
    disjoint(data, output);
    disjoint(data, contacts);
  }
}
void q_ok(const Model &m, const double *q, uint64_t states, uint64_t dof,
          uint64_t stride) {
  require(dof == m.dof, "DOF mismatch");
  require(stride >= dof, "row stride too small");
  require(!states || !dof || q, "null q");
  require(!states || stride <= SIZE_MAX / states / sizeof(double),
          "q size overflow");
  for (uint64_t i = 0; i < states; ++i)
    for (uint64_t j = 0; j < dof; ++j)
      require(std::isfinite(q[i * stride + j]), "nonfinite q");
}
} // namespace
using namespace shua::detail;
extern "C" {
const char *shua_v1_error() { return error.data(); }
int shua_v1_compile(const shua_model_desc_v1 *d, void **out) {
  return protect([&] {
    require(d && out, "null compile argument");
    *out = nullptr;
    auto m = std::make_shared<Model>(*d);
    *out = new std::shared_ptr<Model>(std::move(m));
  });
}
void shua_v1_model_destroy(void *p) {
  try {
    delete static_cast<std::shared_ptr<Model> *>(p);
  } catch (...) {
  }
}
int shua_v1_context_create(void *m, const shua_map_v1 *maps, uint64_t count,
                           uint32_t workers, void **out) {
  return protect([&] {
    require(m && out, "null context argument");
    *out = nullptr;
    *out = new Context(*static_cast<std::shared_ptr<Model> *>(m), maps, count,
                       workers);
  });
}
int shua_v1_context_create_mixed(void *m, const shua_map_v1 *maps,
                                 uint64_t count,
                                 const shua_map_int16_v1 *compressed,
                                 uint64_t compressed_count, uint32_t workers,
                                 void **out) {
  return protect([&] {
    require(m && out, "null context argument");
    *out = nullptr;
    *out = new Context(*static_cast<std::shared_ptr<Model> *>(m), maps, count,
                       workers, compressed, compressed_count);
  });
}
int shua_v1_context_create_mixed_step(void *m, const shua_map_v1 *maps,
                                      uint64_t count,
                                      const shua_map_int16_step_v1 *compressed,
                                      uint64_t compressed_count,
                                      uint32_t workers, void **out) {
  return protect([&] {
    require(m && out, "null context argument");
    *out = nullptr;
    *out = new Context(*static_cast<std::shared_ptr<Model> *>(m), maps, count,
                       workers, nullptr, 0, compressed, compressed_count);
  });
}
void shua_v1_context_destroy(void *p) {
  try {
    delete static_cast<Context *>(p);
  } catch (...) {
  }
}
int shua_v1_context_set_nearest_filter(void *p, int32_t enabled) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    require(enabled == 0 || enabled == 1, "nearest filter flag must be 0 or 1");
    if (enabled) {
      auto start = std::chrono::steady_clock::now();
      for (auto &map : c.maps)
        map.prepare_nearest();
      c.nearest_preprocess_ns +=
          uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count());
    }
    c.nearest_filter = enabled != 0;
  });
}
int shua_v1_context_nearest_info(void *p, uint64_t *out, uint64_t count) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    require(out && count == 6, "nearest info requires six uint64 values");
    std::fill(out, out + count, 0);
    out[0] = c.nearest_filter;
    out[1] = c.maps.size();
    for (auto &map : c.maps)
      if (std::isfinite(map.nearest_error))
        ++out[2];
    out[3] = c.nearest_preprocess_ns;
    for (auto &s : c.scratch) {
      out[4] += s.nearest_total;
      out[5] += s.nearest_skipped;
    }
  });
}
int shua_v1_context_set_batch_size(void *p, uint64_t size) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    require(size <= INT32_MAX, "batch size must be <= INT32_MAX");
    c.batch_size = size;
  });
}
int shua_v1_context_set_int16_filter(void *p, int32_t enabled) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    require(enabled == 0 || enabled == 1, "int16 filter flag must be 0 or 1");
    if (enabled) {
      auto start = std::chrono::steady_clock::now();
      for (auto &map : c.maps)
        map.prepare_quantized(c.model->max_radius);
      c.quant_preprocess_ns +=
          uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count());
    }
    c.int16_filter = enabled != 0;
  });
}
int shua_v1_context_int16_info(void *p, uint64_t *out, uint64_t count) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    require(out && count == 10, "int16 info requires ten uint64 values");
    std::fill(out, out + count, 0);
    out[0] = c.int16_filter;
    out[5] = c.quant_preprocess_ns;
    out[9] = c.maps.size();
    for (auto &map : c.maps) {
      if (!map.direct_words)
        out[1] += map.desc.value_count * sizeof(float);
      if (map.quantized) {
        out[2] += map.quantized->words.capacity() * sizeof(int32_t);
        out[3] += sizeof(QuantizedMap);
        ++out[4];
      }
    }
    for (auto &scratch : c.scratch) {
      out[6] += scratch.quant_groups;
      out[7] += scratch.quant_skipped;
      out[8] += scratch.quant_refined;
    }
  });
}
int shua_v1_reserve(void *p, uint64_t states, uint64_t contacts) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    require(states <= SIZE_MAX / sizeof(shua_result_v1) &&
                contacts <= SIZE_MAX / sizeof(shua_contact_v1),
            "reserve overflow"); /* Worker scratch is sized at construction;
                                    Into output is caller-owned. */
  });
}
int shua_v1_query_batch(void *p, const double *q, uint64_t n, uint64_t dof,
                        uint64_t stride, const shua_config_v1 *cfg,
                        const shua_batch_options_v1 *opt, shua_result_v1 *out,
                        shua_contact_v1 *contacts, uint64_t contact_stride) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    CORE_PROFILE_SCOPE(c, 13);
    {
      CORE_PROFILE_SCOPE(c, 14);
      config_ok(cfg);
      require(opt && opt->abi_version == 1 && opt->struct_size == sizeof(*opt),
              "batch ABI mismatch");
      require(opt->strategy >= 0 && opt->strategy <= 2 && opt->budget >= 0,
              "invalid execution options");
      require(n <= SIZE_MAX / sizeof(shua_result_v1), "result size overflow");
      q_ok(*c.model, q, n, dof, stride);
      require(!n || out, "null result output");
      require(!cfg->calculate_contacts || !n ||
                  (contacts && contact_stride >= cfg->num_max_contacts),
              "contact output capacity too small");
      require(!n || contact_stride <= SIZE_MAX / n / sizeof(shua_contact_v1),
              "contact output overflow");
      output_ok(c, range(q, n * stride * sizeof(double)),
                range(out, n * sizeof(*out)),
                range(contacts, cfg->calculate_contacts
                                    ? n * contact_stride * sizeof(*contacts)
                                    : 0),
                range(cfg, sizeof(*cfg)), range(opt, sizeof(*opt)));
      for (uint64_t i = 0; i < n; ++i)
        c.initialize(out[i]);
    }
    c.dispatch(q, n, stride, cfg, opt, out, contacts, contact_stride);
  });
}
int shua_v1_link_poses(void *p, const double *q, uint64_t dof, double *out,
                       uint64_t count) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    q_ok(*c.model, q, 1, dof, dof);
    require(count == c.model->joints.size() && (!count || out),
            "pose output mismatch");
    output_ok(c, range(q, dof * sizeof(double)),
              range(out, count * 16 * sizeof(double)), {0, 0}, {0, 0});
    fk(*c.model, q, c.scratch[0]);
    for (uint64_t i = 0; i < count; ++i)
      std::copy(c.scratch[0].poses[i].begin(), c.scratch[0].poses[i].end(),
                out + 16 * i);
  });
}
int shua_v1_sphere_centers(void *p, const double *q, uint64_t dof, float *out,
                           uint64_t count) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    q_ok(*c.model, q, 1, dof, dof);
    require(count == c.model->spheres.size() && (!count || out),
            "center output mismatch");
    output_ok(c, range(q, dof * sizeof(double)),
              range(out, count * 3 * sizeof(float)), {0, 0}, {0, 0});
    fk(*c.model, q, c.scratch[0]);
    centers(*c.model, c.scratch[0]);
    std::copy(c.scratch[0].centers.begin(), c.scratch[0].centers.end(), out);
  });
}
int shua_v1_query_centers(void *p, const float *xyz, uint64_t count,
                          const shua_config_v1 *cfg, shua_result_v1 *out,
                          shua_contact_v1 *contacts, uint64_t capacity) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    config_ok(cfg);
    require(count == c.model->spheres.size() && (!count || xyz) && out,
            "center input mismatch");
    require(!cfg->calculate_contacts ||
                (contacts && capacity >= cfg->num_max_contacts),
            "contact capacity too small");
    output_ok(c, range(xyz, count * 3 * sizeof(float)),
              range(out, sizeof(*out)),
              range(contacts, cfg->calculate_contacts
                                  ? cfg->num_max_contacts * sizeof(*contacts)
                                  : 0),
              range(cfg, sizeof(*cfg)));
    for (uint64_t i = 0; i < 3 * count; ++i)
      require(std::isfinite(xyz[i]), "nonfinite center");
    if (count)
      std::copy(xyz, xyz + 3 * count, c.scratch[0].centers.begin());
    c.geometry(c.scratch[0], *cfg, *out, contacts);
  });
}
#ifdef SHUA_CORE_PROFILE
// Private diagnostic ABI: absent from normal builds and public headers.
SHUA_CORE_API int shua_quant_map_diag(void *p, uint64_t index, double *out,
                                      uint64_t count) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    require(out && count == 6 && index < c.maps.size(),
            "invalid quant map diagnostic output");
    const auto &map = c.maps[size_t(index)];
    out[0] = double(map.desc.id);
    out[1] = double(map.desc.value_count);
    out[2] = map.quantized ? map.quantized->scale : NAN;
    out[3] = map.quantized ? map.quantized->base_error : NAN;
    out[4] = c.model->max_radius;
    out[5] = map.quantized ? 1 : 0;
  });
}
SHUA_CORE_API int shua_profile_reset(void *p) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    c.profile.fill(0);
    for (auto &s : c.scratch)
      s.profile.fill(0);
#ifdef SHUA_CORE_PROFILE_COUNTERS
    for (auto &s : c.scratch)
      s.quant_diag.fill(0);
#endif
  });
}
SHUA_CORE_API int shua_profile_read(void *p, uint64_t *values, uint64_t count) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    require(values && count == 16, "profile output must contain 16 counters");
    std::copy(c.profile.begin(), c.profile.end(), values);
    for (auto &s : c.scratch)
      for (size_t i = 0; i < 16; ++i)
        values[i] += s.profile[i];
  });
}
#ifdef SHUA_CORE_PROFILE_COUNTERS
SHUA_CORE_API int shua_quant_diag_read(void *p, uint64_t *values,
                                       uint64_t count) {
  return protect([&] {
    auto &c = context(p);
    Guard guard(c);
    require(values && count == 24, "quant diagnostics require 24 counters");
    std::fill(values, values + count, 0);
    for (auto &s : c.scratch)
      for (size_t i = 0; i < 24; ++i)
        values[i] += s.quant_diag[i];
  });
}
#endif
#endif
}
