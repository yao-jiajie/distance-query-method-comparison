#include "model/model.hpp"

namespace shua::detail {
int Model::build(int begin, int end) {
  int n = int(nodes.size());
  nodes.push_back({begin, end});
  if (end - begin > 8) {
    double lo[3] = {inf, inf, inf}, hi[3] = {-inf, -inf, -inf};
    for (int k = begin; k < end; ++k)
      for (int d = 0; d < 3; ++d) {
        double v = spheres[order[k]].center[d];
        lo[d] = std::min(lo[d], v);
        hi[d] = std::max(hi[d], v);
      }
    int axis = 0;
    for (int d = 1; d < 3; ++d)
      if (hi[d] - lo[d] > hi[axis] - lo[axis])
        axis = d;
    int mid = begin + ((end - begin - 1) / 16 + 1) * 8;
    std::nth_element(order.begin() + begin, order.begin() + mid,
                     order.begin() + end, [&](int a, int b) {
                       return spheres[a].center[axis] < spheres[b].center[axis];
                     });
    int l = build(begin, mid), r = build(mid, end);
    nodes[n].left = l;
    nodes[n].right = r;
  }
  return n;
}
Model::Model(const shua_model_desc_v1 &d)
    : id(d.model_id), revision(d.revision), dof(d.dof), base(matrix(d.base)) {
  require(d.abi_version == 1 && d.struct_size == sizeof(d),
          "model ABI mismatch");
  require(dof <= INT32_MAX, "too many joints");
  rigid(d.base);
  array_ok(d.nodes, d.node_count);
  array_ok(d.bodies, d.body_count);
  array_ok(d.spheres, d.sphere_count);
  array_ok(d.pairs, d.pair_count);
  array_ok(d.flexibility, d.flexibility_count);
  for (uint64_t i = 0; i < d.flexibility_count; ++i) {
    require(std::isfinite(d.flexibility[i]), "invalid flexibility");
    if (d.flexibility[i] != 0)
      throw Unsupported("UnsupportedCalibration: nonzero flexibility");
  }
  if (d.node_count)
    joints.assign(d.nodes, d.nodes + d.node_count);
  if (d.body_count)
    bodies.assign(d.bodies, d.bodies + d.body_count);
  if (d.sphere_count)
    spheres.assign(d.spheres, d.spheres + d.sphere_count);
  if (d.pair_count)
    pairs.assign(d.pairs, d.pairs + d.pair_count);
  std::unordered_set<int64_t> ids;
  std::unordered_set<int> qindices;
  for (size_t i = 0; i < joints.size(); ++i) {
    auto &n = joints[i];
    require(ids.insert(n.id).second, "duplicate node ID");
    require(n.parent >= -1 && n.parent < int(i),
            "nodes must be topologically ordered");
    require(n.kind >= 0 && n.kind <= 2, "invalid joint kind");
    require((n.kind == 0 && n.q_index == -1) ||
                (n.kind != 0 && n.q_index >= 0 && uint64_t(n.q_index) < dof),
            "invalid q index");
    if (n.kind)
      require(qindices.insert(n.q_index).second, "q index used twice");
    rigid(n.home);
    for (double x : n.twist)
      require(std::isfinite(x), "invalid twist");
    double w = 0, v = 0, dot = 0;
    for (int k = 0; k < 3; ++k) {
      w += n.twist[k] * n.twist[k];
      v += n.twist[k + 3] * n.twist[k + 3];
      dot += n.twist[k] * n.twist[k + 3];
    }
    if (n.kind == 1)
      require(std::abs(w - 1) < 1e-9 && std::abs(dot) < 1e-9,
              "revolute twist must be normalized rigid axis");
    if (n.kind == 2)
      require(w < 1e-18 && std::abs(v - 1) < 1e-9,
              "prismatic twist must be normalized");
  }
  require(qindices.size() == dof, "all q coordinates must be mapped");
  ids.clear();
  for (auto &b : bodies) {
    require(b.id >= 0 && b.robot_id >= 0 && b.link_id >= 0,
            "body IDs must be nonnegative");
    require(ids.insert(b.id).second, "duplicate body ID");
    require(b.node >= -1 && b.node < int(joints.size()), "invalid body node");
    rigid(b.transform);
    sphere_frames.push_back(
        b.node < 0 ? matrix(b.transform)
                   : mul(matrix(joints[b.node].home), matrix(b.transform)));
  }
  ids.clear();
  for (auto &s : spheres) {
    require(s.id >= 0, "sphere ID must be nonnegative");
    require(ids.insert(s.id).second, "duplicate sphere ID");
    require(s.body >= 0 && s.body < int(bodies.size()), "invalid sphere body");
    require(std::isfinite(s.radius) && s.radius >= 0, "invalid sphere radius");
    seed_radius_safe = seed_radius_safe && s.radius <= 4.6e18f;
    max_radius = std::max(max_radius, s.radius);
    for (double x : s.center)
      require(std::isfinite(x), "nonfinite sphere center");
  }
  ids.clear();
  for (auto &p : pairs) {
    require(p.id >= 0, "pair ID must be nonnegative");
    require(ids.insert(p.id).second, "duplicate pair ID");
    require(p.kind == 0 || p.kind == 1, "invalid pair kind");
    require(p.category == 0 || p.category == 1, "invalid pair category");
    require(p.body_a >= 0 && p.body_a < int(bodies.size()),
            "invalid pair body A");
    if (!p.kind)
      require(p.body_b >= 0 && p.body_b < int(bodies.size()) &&
                  p.body_a != p.body_b,
              "invalid pair body B");
  }
  roots.resize(bodies.size(), -1);
  for (size_t b = 0; b < bodies.size(); ++b) {
    int begin = int(order.size());
    for (size_t s = 0; s < spheres.size(); ++s)
      if (spheres[s].body == int(b))
        order.push_back(int(s));
    int end = int(order.size());
    if (begin != end)
      roots[b] = build(begin, end);
  }
  // AVX2 gather offsets are signed 32-bit element indices. Keep the scalar
  // path for model sizes outside that representable range.
  gather32 = spheres.size() <= size_t(INT32_MAX / 3);
  if (gather32) {
    gather_indices.resize(order.size() + 8, 0);
    for (size_t k = 0; k < order.size(); ++k)
      gather_indices[k] = 3 * order[k];
  }
}
} // namespace shua::detail
