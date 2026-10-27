#include "detail/profile.hpp"
#include "execution/context.hpp"
#include "geometry/geometry.hpp"
#include "kinematics/kinematics.hpp"

namespace shua::detail {
Context::Context(std::shared_ptr<Model> m, const shua_map_v1 *data,
                 uint64_t count, unsigned n,
                 const shua_map_int16_v1 *compressed, uint64_t compressed_count,
                 const shua_map_int16_step_v1 *stepped, uint64_t stepped_count)
    : model(std::move(m)) {
  array_ok(data, count);
  array_ok(compressed, compressed_count);
  array_ok(stepped, stepped_count);
  require(count <= INT32_MAX - compressed_count, "too many maps");
  require(stepped_count <= INT32_MAX - count - compressed_count,
          "too many maps");
  require(n <= 256, "worker budget exceeds 256");
  if (n == 0)
    n = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  maps.reserve(count + compressed_count + stepped_count);
  std::unordered_set<int64_t> ids;
  for (uint64_t i = 0; i < count; ++i) {
    require(ids.insert(data[i].id).second, "duplicate map ID");
    maps.emplace_back(data[i]);
  }
  for (uint64_t i = 0; i < compressed_count; ++i) {
    require(ids.insert(compressed[i].id).second, "duplicate map ID");
    maps.emplace_back(compressed[i]);
  }
  for (uint64_t i = 0; i < stepped_count; ++i) {
    require(stepped[i].abi_version == 1 &&
                stepped[i].struct_size == sizeof(shua_map_int16_step_v1),
            "Stepped INT16 map ABI mismatch");
    require(ids.insert(stepped[i].id).second, "duplicate map ID");
    maps.emplace_back(stepped[i]);
  }
  for (auto &p : model->pairs) {
    int idx = -1;
    if (p.kind) {
      for (size_t i = 0; i < maps.size(); ++i)
        if (maps[i].desc.id == p.map_id)
          idx = int(i);
      require(idx >= 0, "required map is unbound");
    }
    pair_maps.push_back(idx);
  }
  scratch.reserve(n);
  for (unsigned i = 0; i < n; ++i)
    scratch.emplace_back(*model);
  try {
    for (unsigned i = 1; i < n; ++i)
      workers.emplace_back([this, i] {
        uint64_t seen = 0;
        for (;;) {
          std::unique_lock<std::mutex> l(mutex);
          wake.wait(l, [&] { return stopping || generation != seen; });
          if (stopping)
            return;
          seen = generation;
          bool participate = i < active;
          l.unlock();
          if (participate)
            run(i);
          l.lock();
          if (--pending == 0)
            done.notify_one();
        }
      });
  } catch (...) {
    shutdown();
    throw;
  }
}
void Context::shutdown() {
  {
    std::lock_guard<std::mutex> l(mutex);
    stopping = true;
  }
  wake.notify_all();
  for (auto &t : workers)
    if (t.joinable())
      t.join();
}
Context::~Context() { shutdown(); }
void Context::run(unsigned worker) {
  auto &s = scratch[worker];
  for (;;) {
    if (cancel.load(std::memory_order_relaxed))
      return;
    uint64_t i = next.fetch_add(1, std::memory_order_relaxed);
    if (i >= states)
      return;
    CORE_PROFILE_STATE(s);
    fk(*model, batch_q ? batch_q + i * stride : nullptr, s);
    centers(*model, s);
    geometry(s, *cfg, output[i],
             contacts ? contacts + i * contact_stride : nullptr);
    if (opt->stop_batch_on_invalid &&
        (output[i].status == 1 || output[i].status == 2))
      cancel.store(true, std::memory_order_relaxed);
  }
}
void Context::dispatch(const double *q, uint64_t n, uint64_t stride,
                       const shua_config_v1 *cfg,
                       const shua_batch_options_v1 *opt, shua_result_v1 *out,
                       shua_contact_v1 *contacts, uint64_t contact_stride) {
  auto &c = *this;
  if (!n)
    return;
  c.batch_q = q;
  c.states = n;
  c.stride = stride;
  c.contact_stride = contact_stride;
  c.cfg = cfg;
  c.opt = opt;
  c.output = out;
  c.contacts = contacts;
  c.next = 0;
  c.cancel = false;
  unsigned budget =
      opt->budget ? unsigned(opt->budget) : unsigned(c.scratch.size());
  // Validate and initialize the entire request before dispatching any chunk.
  // Indices remain absolute, preserving output/contact order and
  // cancellation.
  for (uint64_t begin = 0; begin < n && !c.cancel.load();) {
    uint64_t count = c.batch_size ? std::min(c.batch_size, n - begin) : n;
    c.states = begin + count;
    c.next = begin;
    c.active = opt->strategy == 1
                   ? std::min({budget, unsigned(c.scratch.size()),
                               unsigned(std::min<uint64_t>(count, UINT32_MAX))})
                   : 1;
    if (c.active <= 1)
      c.run(0);
    else {
      {
        std::lock_guard<std::mutex> l(c.mutex);
        c.pending = unsigned(c.workers.size());
        ++c.generation;
      }
      c.wake.notify_all();
      c.run(0);
      std::unique_lock<std::mutex> l(c.mutex);
      c.done.wait(l, [&] { return c.pending == 0; });
    }
    begin += count;
  }
  for (uint64_t i = 0; i < n; ++i)
    if (!out[i].checked)
      out[i].reason |= 4;
}
} // namespace shua::detail
