#pragma once
#include <cstdint>
#include <functional>
#include <rokae_demo/halfspace_smooth_tree.hpp>
#include <vector>

namespace method04 {
class SphereMinimum {
public:
  using Point = rokae_demo::halfspace::Vec3;
  using Evaluator =
      std::function<void(const std::vector<Point> &, std::vector<double> &)>;
  struct Result {
    std::size_t index = 0, queries = 0, pruned = 0, node_visits = 0,
                refinements = 0;
    double raw = 0, clearance = 0;
  };
  SphereMinimum(std::vector<double> radii, std::vector<int64_t> ids,
                double lipschitz, double roundoff = 1e-8);
  Result query(const std::vector<Point> &, const Evaluator &,
               const Evaluator &refine = {},
               const std::vector<double> &raw_lower_bounds = {});
  void reset_history();

private:
  struct Node {
    std::size_t begin = 0, end = 0;
    int left = -1, right = -1;
    Point lo{}, hi{};
    double radius = 0, temporal = -INFINITY;
  };
  std::vector<double> radii_, history_values_;
  std::vector<int64_t> ids_;
  std::vector<Point> history_points_;
  std::vector<std::size_t> order_;
  std::vector<Node> nodes_;
  double lipschitz_, roundoff_;
  std::size_t previous_winner_ = 0;
  int build(std::size_t, std::size_t, const std::vector<Point> &);
};
} // namespace method04
