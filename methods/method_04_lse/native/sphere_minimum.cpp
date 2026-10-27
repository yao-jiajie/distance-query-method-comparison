#include "sphere_minimum.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>

namespace method04 {
namespace {
double distance(const SphereMinimum::Point &a, const SphereMinimum::Point &b) {
  return std::hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}
double coordinate(const SphereMinimum::Point &p, int a) {
  return a == 0 ? p.x : a == 1 ? p.y : p.z;
}
} // namespace
SphereMinimum::SphereMinimum(std::vector<double> radii,
                             std::vector<int64_t> ids, double l, double eps)
    : radii_(std::move(radii)), history_values_(radii_.size(), NAN),
      ids_(std::move(ids)), history_points_(radii_.size()),
      order_(radii_.size()), lipschitz_(l), roundoff_(eps) {
  if (radii_.empty() || radii_.size() != ids_.size() || !std::isfinite(l) ||
      l <= 0 || !std::isfinite(eps) || eps < 0)
    throw std::invalid_argument("Invalid sphere minimum configuration");
  for (double r : radii_)
    if (!std::isfinite(r) || r <= 0)
      throw std::invalid_argument("Invalid sphere radius");
  std::iota(order_.begin(), order_.end(), 0);
}
void SphereMinimum::reset_history() {
  std::fill(history_values_.begin(), history_values_.end(), NAN);
  previous_winner_ = 0;
}
int SphereMinimum::build(std::size_t begin, std::size_t end,
                         const std::vector<Point> &points) {
  const int index = nodes_.size();
  nodes_.push_back({});
  nodes_[index].begin = begin;
  nodes_[index].end = end;
  if (end - begin <= 8)
    return index;
  Point lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
  for (auto j = begin; j < end; ++j) {
    auto p = points[order_[j]];
    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
  }
  int axis = 0;
  for (int a = 1; a < 3; ++a)
    if (coordinate(hi, a) - coordinate(lo, a) >
        coordinate(hi, axis) - coordinate(lo, axis))
      axis = a;
  const auto mid = (begin + end) / 2;
  std::nth_element(order_.begin() + begin, order_.begin() + mid,
                   order_.begin() + end, [&](auto a, auto b) {
                     auto x = coordinate(points[a], axis),
                          y = coordinate(points[b], axis);
                     return x < y || (x == y && ids_[a] < ids_[b]);
                   });
  const int left = build(begin, mid, points), right = build(mid, end, points);
  nodes_[index].left = left;
  nodes_[index].right = right;
  return index;
}
SphereMinimum::Result SphereMinimum::query(const std::vector<Point> &points,
                                           const Evaluator &evaluate,
                                           const Evaluator &refine,
                                           const std::vector<double> &raw_lower_bounds) {
  if (points.size() != radii_.size())
    throw std::invalid_argument("Sphere center count changed");
  for (auto p : points)
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
      throw std::invalid_argument("Nonfinite sphere center");
  if (nodes_.empty())
    build(0, points.size(), points);
  std::vector<double> lower(points.size(), -INFINITY);
  std::vector<bool> sampled(points.size(), false);
  if (!raw_lower_bounds.empty() && raw_lower_bounds.size()!=points.size())
    throw std::invalid_argument("Wrong spatial lower-bound count");
  if (!raw_lower_bounds.empty())
    for (std::size_t i=0;i<points.size();++i) {
      if (std::isnan(raw_lower_bounds[i]) || raw_lower_bounds[i]==INFINITY)
        throw std::invalid_argument("Invalid spatial lower bound");
      lower[i]=raw_lower_bounds[i]-radii_[i]-roundoff_;
    }
  // Every stored sample remains usable after an arbitrary joint jump: use the
  // actual world displacement, never a velocity estimate or adjacent-row claim.
  for (std::size_t i = 0; i < points.size(); ++i)
    if (std::isfinite(history_values_[i]))
      lower[i] = std::max(lower[i], history_values_[i] -
                 lipschitz_ * distance(points[i], history_points_[i]) -
                 radii_[i] - roundoff_);
  for (std::size_t k = nodes_.size(); k-- > 0;) {
    auto &n = nodes_[k];
    n.lo = {INFINITY, INFINITY, INFINITY};
    n.hi = {-INFINITY, -INFINITY, -INFINITY};
    n.temporal = INFINITY;
    n.radius = 0;
    if (n.left >= 0) {
      const auto &a = nodes_[n.left];
      const auto &b = nodes_[n.right];
      n.lo = {std::min(a.lo.x, b.lo.x), std::min(a.lo.y, b.lo.y),
              std::min(a.lo.z, b.lo.z)};
      n.hi = {std::max(a.hi.x, b.hi.x), std::max(a.hi.y, b.hi.y),
              std::max(a.hi.z, b.hi.z)};
      n.temporal = std::min(a.temporal, b.temporal);
      n.radius = std::max(a.radius, b.radius);
    } else
      for (auto j = n.begin; j < n.end; ++j) {
        auto i = order_[j];
        auto p = points[i];
        n.lo = {std::min(n.lo.x, p.x), std::min(n.lo.y, p.y),
                std::min(n.lo.z, p.z)};
        n.hi = {std::max(n.hi.x, p.x), std::max(n.hi.y, p.y),
                std::max(n.hi.z, p.z)};
        n.temporal = std::min(n.temporal, lower[i]);
        n.radius = std::max(n.radius, radii_[i]);
      }
  }
  Result result;
  result.clearance = INFINITY;
  std::vector<std::pair<Point, double>> anchors;
  const auto query = [&](const std::vector<std::size_t> &indices) {
    std::vector<Point> input;
    for (auto i : indices)
      input.push_back(points[i]);
    std::vector<double> values(indices.size());
    evaluate(input, values);
    for (std::size_t k = 0; k < indices.size(); ++k) {
      auto i = indices[k];
      double raw = values[k], d = raw - radii_[i];
      if (!std::isfinite(raw))
        throw std::runtime_error("Nonfinite sphere field value");
      sampled[i] = true;
      ++result.queries;
      history_values_[i] = raw;
      history_points_[i] = points[i];
      if (d < result.clearance ||
          (d == result.clearance && ids_[i] < ids_[result.index])) {
        result.index = i;
        result.raw = raw;
        result.clearance = d;
      }
      if (anchors.size() < 16)
        anchors.emplace_back(points[i], raw);
      else
        anchors.back() = {points[result.index], result.raw};
    }
  };
  // A few spatially spread real spheres seed an upper bound. No artificial
  // point or safety-threshold shortcut is substituted for the requested min.
  std::vector<std::size_t> seeds{previous_winner_};
  const bool covered=!raw_lower_bounds.empty() &&
      std::all_of(raw_lower_bounds.begin(),raw_lower_bounds.end(),[](double v){return std::isfinite(v);});
  if(covered) {
    std::size_t best=0;
    for(std::size_t i=1;i<lower.size();++i)
      if(lower[i]<lower[best] || (lower[i]==lower[best] && ids_[i]<ids_[best])) best=i;
    if(best!=previous_winner_) seeds.push_back(best);
  }
  for (std::size_t j = 0; !covered && j < std::min<std::size_t>(8, points.size()); ++j) {
    auto i = order_[j * (points.size() - 1) /
                    std::max<std::size_t>(
                        1, std::min<std::size_t>(8, points.size()) - 1)];
    if (std::find(seeds.begin(), seeds.end(), i) == seeds.end())
      seeds.push_back(i);
  }
  query(seeds);
  const auto node_bound = [&](const Node &n) {
    double bound = n.temporal;
    for (const auto &a : anchors) {
      const double x = std::max(std::abs(n.lo.x - a.first.x),
                                std::abs(n.hi.x - a.first.x)),
                   y = std::max(std::abs(n.lo.y - a.first.y),
                                std::abs(n.hi.y - a.first.y)),
                   z = std::max(std::abs(n.lo.z - a.first.z),
                                std::abs(n.hi.z - a.first.z));
      bound = std::max(bound, a.second - lipschitz_ * std::hypot(x, y, z) -
                                  n.radius - roundoff_);
    }
    return bound;
  };
  using Entry = std::pair<double, int>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
  queue.emplace(node_bound(nodes_[0]), 0);
  while (!queue.empty()) {
    auto entry = queue.top();
    queue.pop();
    const auto &n = nodes_[entry.second];
    ++result.node_visits;
    if (node_bound(n) > result.clearance)
      continue;
    if (n.left >= 0) {
      queue.emplace(node_bound(nodes_[n.left]), n.left);
      queue.emplace(node_bound(nodes_[n.right]), n.right);
      continue;
    }
    std::vector<std::size_t> candidates;
    for (auto j = n.begin; j < n.end; ++j) {
      auto i = order_[j];
      if (sampled[i])
        continue;
      double bound = lower[i];
      for (const auto &a : anchors)
        bound = std::max(bound, a.second -
                                    lipschitz_ * distance(points[i], a.first) -
                                    radii_[i] - roundoff_);
      if (bound <= result.clearance)
        candidates.push_back(i);
    }
    if (!candidates.empty())
      query(candidates);
  }
  if (refine) {
    std::vector<Point> input;
    std::vector<std::size_t> candidates;
    for (std::size_t i = 0; i < points.size(); ++i)
      if (sampled[i] &&
          history_values_[i] - radii_[i] <= result.clearance + roundoff_) {
        input.push_back(points[i]);
        candidates.push_back(i);
      }
    std::vector<double> values(input.size());
    refine(input, values);
    result.refinements = values.size();
    result.clearance = INFINITY;
    for (std::size_t k = 0; k < values.size(); ++k) {
      const auto i = candidates[k];
      const double raw = values[k], d = raw - radii_[i];
      if (!std::isfinite(raw))
        throw std::runtime_error("Nonfinite exact active-sphere refinement");
      history_values_[i] = raw;
      if (d < result.clearance ||
          (d == result.clearance && ids_[i] < ids_[result.index])) {
        result.clearance = d;
        result.index = i;
        result.raw = raw;
      }
    }
  }
  result.pruned = points.size() - result.queries;
  previous_winner_ = result.index;
  return result;
}
} // namespace method04
