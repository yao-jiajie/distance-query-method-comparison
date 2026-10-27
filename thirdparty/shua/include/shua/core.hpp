#pragma once
#include "shua/core.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace shua::core {
using Pose = std::array<double, 16>;
inline Pose Identity() {
  Pose p{};
  p[0] = p[5] = p[10] = p[15] = 1;
  return p;
}
inline void Check(int code) {
  if (code)
    throw std::runtime_error(shua_v1_error());
}
struct KinematicsDescription {
  uint64_t dof = 0;
  Pose base = Identity();
  std::vector<shua_node_v1> nodes;
  std::vector<double> flexibility;
};
struct CollisionDescription {
  uint64_t model_id = 1, revision = 1;
  std::vector<shua_body_v1> bodies;
  std::vector<shua_sphere_v1> spheres;
  std::vector<shua_pair_v1> pairs;
};
struct DhRow {
  double a = 0, alpha = 0, d = 0, theta = 0;
  int kind = 0, q_index = -1;
  double direction = 1;
  int64_t id = 0;
};
struct StandardDhCalibration {
  uint64_t dof = 0;
  Pose base = Identity();
  std::vector<DhRow> nominal, effective;
  /* Fixed nominal anchors, one root-space collision-link home per DH row. */
  std::vector<Pose> reference_homes;
  bool mora_fixed_first_row = false;
  std::vector<double> flexibility;
};
inline Pose Compose(const Pose &a, const Pose &b) {
  Pose c = Identity();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      c[4 * i + j] = 0;
      for (int k = 0; k < 3; ++k)
        c[4 * i + j] += a[4 * i + k] * b[4 * k + j];
    }
    c[4 * i + 3] = a[4 * i + 3];
    for (int k = 0; k < 3; ++k)
      c[4 * i + 3] += a[4 * i + k] * b[4 * k + 3];
  }
  return c;
}
inline Pose InverseRigid(const Pose &a) {
  Pose r = Identity();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j)
      r[4 * i + j] = a[4 * j + i];
    for (int j = 0; j < 3; ++j)
      r[4 * i + 3] -= r[4 * i + j] * a[4 * j + 3];
  }
  return r;
}
inline Pose DhTransform(const DhRow &r, bool zero_theta) {
  double t = zero_theta ? 0 : r.theta, ct = std::cos(t), st = std::sin(t),
         ca = std::cos(r.alpha), sa = std::sin(r.alpha);
  return {ct, -st * ca, st * sa, r.a * ct, st, ct * ca, -ct * sa, r.a * st,
          0,  sa,       ca,      r.d,      0,  0,       0,        1};
}
inline KinematicsDescription
CompileDhKinematics(const StandardDhCalibration &d) {
  if (d.nominal.size() != d.effective.size() ||
      d.reference_homes.size() != d.nominal.size())
    throw std::invalid_argument("DH requires effective, nominal and reference "
                                "anchors with equal lengths");
  if (d.mora_fixed_first_row && !d.effective.empty() &&
      d.effective[0].kind != 0)
    throw std::invalid_argument("MORA first DH row must be fixed");
  KinematicsDescription k;
  k.dof = d.dof;
  k.base = d.base;
  k.flexibility = d.flexibility;
  Pose nominal = Identity(), effective = Identity();
  for (size_t i = 0; i < d.effective.size(); ++i) {
    auto &r = d.effective[i];
    auto &n = d.nominal[i];
    if (r.kind != n.kind || r.q_index != n.q_index)
      throw std::invalid_argument("nominal/effective DH joint layout differs");
    for (double v : {r.a, r.alpha, r.d, r.theta, n.a, n.alpha, n.d, n.theta})
      if (!std::isfinite(v))
        throw std::invalid_argument("nonfinite DH parameter");
    if (r.direction != 1 && r.direction != -1)
      throw std::invalid_argument("DH direction must be +/-1");
    shua_node_v1 node{};
    node.id = r.id;
    node.parent = int(i) - 1;
    node.q_index = r.q_index;
    node.kind = r.kind;
    double axis[3] = {effective[2] * r.direction, effective[6] * r.direction,
                      effective[10] * r.direction};
    if (r.kind == 1) {
      for (int j = 0; j < 3; ++j)
        node.twist[j] = axis[j];
      node.twist[3] = axis[2] * effective[7] - axis[1] * effective[11];
      node.twist[4] = axis[0] * effective[11] - axis[2] * effective[3];
      node.twist[5] = axis[1] * effective[3] - axis[0] * effective[7];
    } else if (r.kind == 2)
      for (int j = 0; j < 3; ++j)
        node.twist[3 + j] = axis[j];
    bool zero = d.mora_fixed_first_row && i == 0;
    nominal = Compose(nominal, DhTransform(n, zero));
    effective = Compose(effective, DhTransform(r, zero));
    Pose home = Compose(effective,
                        Compose(InverseRigid(nominal), d.reference_homes[i]));
    std::copy(home.begin(), home.end(), node.home);
    k.nodes.push_back(node);
  }
  return k;
}
class CompiledModel {
  std::shared_ptr<void> handle_;

public:
  uint64_t dof = 0, node_count = 0, sphere_count = 0;
  CompiledModel() = default;
  CompiledModel(const KinematicsDescription &k, const CollisionDescription &c) {
    shua_model_desc_v1 d{};
    d.abi_version = 1;
    d.struct_size = sizeof(d);
    d.model_id = c.model_id;
    d.revision = c.revision;
    d.dof = k.dof;
    std::copy(k.base.begin(), k.base.end(), d.base);
    d.nodes = k.nodes.data();
    d.node_count = k.nodes.size();
    d.bodies = c.bodies.data();
    d.body_count = c.bodies.size();
    d.spheres = c.spheres.data();
    d.sphere_count = c.spheres.size();
    d.pairs = c.pairs.data();
    d.pair_count = c.pairs.size();
    d.flexibility = k.flexibility.data();
    d.flexibility_count = k.flexibility.size();
    void *p = nullptr;
    Check(shua_v1_compile(&d, &p));
    handle_ = {p, shua_v1_model_destroy};
    dof = k.dof;
    node_count = k.nodes.size();
    sphere_count = c.spheres.size();
  }
  void *NativeHandle() const { return handle_.get(); }
};
inline CompiledModel CompileModel(const KinematicsDescription &k,
                                  const CollisionDescription &c) {
  return {k, c};
}
inline CompiledModel CompileModel(const StandardDhCalibration &k,
                                  const CollisionDescription &c) {
  return {CompileDhKinematics(k), c};
}
struct CollisionConfig : shua_config_v1 {
  CollisionConfig() {
    *static_cast<shua_config_v1 *>(this) = {
        1, sizeof(shua_config_v1), 1, 1, 0, 0, 1, .001, .001, 1, 0};
  }
};
enum class ExecutionStrategy { Serial = 0, Parallel = 1, Auto = 2 };
struct ExecutionOptions {
  uint32_t workers = 0;
  uint64_t batch_size = 0;
  bool nearest_filter = true;
};
struct BatchOptions : shua_batch_options_v1 {
  BatchOptions() {
    *static_cast<shua_batch_options_v1 *>(this) = {
        1, sizeof(shua_batch_options_v1), 0, 0, 0, 0};
  }
};
struct BatchJointView {
  const double *data;
  uint64_t states, dof, row_stride;
};
struct BatchOutputView {
  shua_result_v1 *results;
  shua_contact_v1 *contacts;
  uint64_t contact_stride;
};
struct BatchResult {
  std::vector<shua_result_v1> results;
  std::vector<shua_contact_v1> contacts;
  uint64_t contact_stride = 0;
};
struct CollisionResult {
  shua_result_v1 result;
  std::vector<shua_contact_v1> contacts;
};
/* Map buffers are immutable borrowed resources and must outlive this context.
 */
class QueryContext {
  CompiledModel model_;
  std::unique_ptr<void, void (*)(void *)> handle_{nullptr,
                                                  shua_v1_context_destroy};

public:
  QueryContext(CompiledModel model, const std::vector<shua_map_v1> &maps = {},
               ExecutionOptions options = {})
      : model_(std::move(model)) {
    void *p = nullptr;
    Check(shua_v1_context_create(model_.NativeHandle(), maps.data(),
                                 maps.size(), options.workers, &p));
    handle_.reset(p);
    SetNearestFilter(options.nearest_filter);
    SetBatchSize(options.batch_size);
  }
  QueryContext(CompiledModel model, const std::vector<shua_map_v1> &fp32_maps,
               const std::vector<shua_map_int16_v1> &int16_maps, ExecutionOptions options)
      : model_(std::move(model)) {
    void *p = nullptr;
    Check(shua_v1_context_create_mixed(model_.NativeHandle(), fp32_maps.data(), fp32_maps.size(),
        int16_maps.data(), int16_maps.size(), options.workers, &p));
    handle_.reset(p);
    SetNearestFilter(options.nearest_filter);
    SetBatchSize(options.batch_size);
  }
  static QueryContext WithInt16Maps(CompiledModel model,
      const std::vector<shua_map_int16_v1> &maps, ExecutionOptions options = {}) {
    return QueryContext(std::move(model), {}, maps, options);
  }
  QueryContext(CompiledModel model, const std::vector<shua_map_v1> &fp32_maps,
               const std::vector<shua_map_int16_step_v1> &int16_maps, ExecutionOptions options)
      : model_(std::move(model)) {
    void *p = nullptr;
    Check(shua_v1_context_create_mixed_step(model_.NativeHandle(), fp32_maps.data(), fp32_maps.size(),
        int16_maps.data(), int16_maps.size(), options.workers, &p));
    handle_.reset(p);
    SetNearestFilter(options.nearest_filter);
    SetBatchSize(options.batch_size);
  }
  static QueryContext WithInt16StepMaps(CompiledModel model,
      const std::vector<shua_map_int16_step_v1> &maps, ExecutionOptions options = {}) {
    return QueryContext(std::move(model), {}, maps, options);
  }
  void Reserve(uint64_t states, uint64_t contacts) {
    Check(shua_v1_reserve(handle_.get(), states, contacts));
  }
  void SetInt16Filter(bool enabled = true) {
    Check(shua_v1_context_set_int16_filter(handle_.get(), enabled ? 1 : 0));
  }
  void SetNearestFilter(bool enabled = true) {
    Check(shua_v1_context_set_nearest_filter(handle_.get(), enabled ? 1 : 0));
  }
  void SetBatchSize(uint64_t states = 0) {
    Check(shua_v1_context_set_batch_size(handle_.get(), states));
  }
  void QueryBatchInto(BatchJointView q, const CollisionConfig &c,
                      BatchOptions options, BatchOutputView out) {
    Check(shua_v1_query_batch(handle_.get(), q.data, q.states, q.dof,
                              q.row_stride, &c, &options, out.results,
                              out.contacts, out.contact_stride));
  }
  BatchResult QueryBatch(BatchJointView q, const CollisionConfig &c,
                         BatchOptions options = {}) {
    BatchResult r;
    r.results.resize(q.states);
    r.contact_stride = c.calculate_contacts ? c.num_max_contacts : 0;
    r.contacts.resize(q.states * r.contact_stride);
    QueryBatchInto(q, c, options,
                   {r.results.data(), r.contacts.data(), r.contact_stride});
    return r;
  }
  CollisionResult Query(const std::vector<double> &q,
                        const CollisionConfig &c) {
    auto b = QueryBatch({q.data(), 1, q.size(), q.size()}, c);
    CollisionResult r{b.results[0], std::move(b.contacts)};
    r.contacts.resize(r.result.contact_count);
    return r;
  }
  std::vector<Pose> ComputeLinkPoses(const std::vector<double> &q) {
    std::vector<Pose> p(model_.node_count);
    Check(shua_v1_link_poses(handle_.get(), q.data(), q.size(),
                             p.empty() ? nullptr : p[0].data(), p.size()));
    return p;
  }
  std::vector<float> ComputeSphereCenters(const std::vector<double> &q) {
    std::vector<float> p(model_.sphere_count * 3);
    Check(shua_v1_sphere_centers(handle_.get(), q.data(), q.size(), p.data(),
                                 model_.sphere_count));
    return p;
  }
  CollisionResult QueryCenters(const std::vector<float> &xyz,
                               const CollisionConfig &c) {
    if (xyz.size() != 3 * model_.sphere_count)
      throw std::invalid_argument("center input size mismatch");
    CollisionResult r;
    r.contacts.resize(c.calculate_contacts ? c.num_max_contacts : 0);
    Check(shua_v1_query_centers(handle_.get(), xyz.data(), model_.sphere_count,
                                &c, &r.result, r.contacts.data(),
                                r.contacts.size()));
    r.contacts.resize(r.result.contact_count);
    return r;
  }
};
} // namespace shua::core
