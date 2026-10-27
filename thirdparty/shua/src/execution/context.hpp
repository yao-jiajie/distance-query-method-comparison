#pragma once
#include "esdf/map.hpp"
#include "geometry/scratch.hpp"

namespace shua::detail {
struct Context {
  bool nearest_filter = false;
  uint64_t nearest_preprocess_ns = 0, batch_size = 0;
  bool int16_filter = false;
  uint64_t quant_preprocess_ns = 0;
  std::shared_ptr<Model> model;
  std::vector<Map> maps;
  std::vector<int> pair_maps;
  std::vector<Scratch> scratch;
  std::vector<std::thread> workers;
  std::mutex mutex;
  std::condition_variable wake, done;
  bool stopping = false;
  uint64_t generation = 0;
  unsigned pending = 0, active = 1;
  std::atomic_flag busy = ATOMIC_FLAG_INIT;
  std::atomic<uint64_t> next{0};
  std::atomic<bool> cancel{false};
  const double *batch_q = nullptr;
  uint64_t states = 0, stride = 0, contact_stride = 0;
  const shua_config_v1 *cfg = nullptr;
  const shua_batch_options_v1 *opt = nullptr;
  shua_result_v1 *output = nullptr;
  shua_contact_v1 *contacts = nullptr;
#ifdef SHUA_CORE_PROFILE
  std::array<uint64_t, 16> profile{};
#endif
  Context(std::shared_ptr<Model> m, const shua_map_v1 *data, uint64_t count,
          unsigned n, const shua_map_int16_v1 *compressed = nullptr,
          uint64_t compressed_count = 0,
          const shua_map_int16_step_v1 *stepped = nullptr,
          uint64_t stepped_count = 0);
  void shutdown();
  ~Context();
  void initialize(shua_result_v1 &r);
  void geometry(Scratch &s, const shua_config_v1 &c, shua_result_v1 &r,
                shua_contact_v1 *out);
  void run(unsigned worker);
  void dispatch(const double *q, uint64_t n, uint64_t stride,
                const shua_config_v1 *cfg, const shua_batch_options_v1 *opt,
                shua_result_v1 *out, shua_contact_v1 *contacts,
                uint64_t contact_stride);
};

} // namespace shua::detail
