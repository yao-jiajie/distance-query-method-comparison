#pragma once
#include "kinematics/transform.hpp"

namespace shua::detail {
struct Node {
  int begin, end, left = -1, right = -1;
};
struct Model {
  uint64_t id, revision, dof;
  M base;
  std::vector<shua_node_v1> joints;
  std::vector<shua_body_v1> bodies;
  std::vector<shua_sphere_v1> spheres;
  std::vector<shua_pair_v1> pairs;
  std::vector<M> sphere_frames;
  std::vector<int> order, roots;
  std::vector<int> gather_indices;
  bool gather32 = false, seed_radius_safe = true;
  float max_radius = 0;
  std::vector<Node> nodes;
  int build(int begin, int end);
  explicit Model(const shua_model_desc_v1 &d);
};

} // namespace shua::detail
