#pragma once
#include <array>
#include <cstdint>
#include <list>
#include <shared_mutex>
#include <unordered_map>
#include <rokae_demo/halfspace_smooth_tree.hpp>

namespace method04 {
// Spatial bins contain actual evaluated points, not interpolated field values.
// Each sample supplies f(p)-L*|x-p|-roundoff, a lower bound at any query x.
class SpatialBounds {
public:
  using Point = rokae_demo::halfspace::Vec3;
  struct Statistics { std::size_t points=0, hits=0, samples=0; };
  SpatialBounds(double cell_size, double lipschitz, double roundoff,
                std::size_t byte_budget);
  Statistics lower_bounds(const std::vector<Point>&,
                          std::vector<double>&) const;
  void record(const std::vector<Point>&, const std::vector<double>&);
  void clear();
  std::array<std::size_t, 3> statistics() const;
private:
  using Key = std::array<int64_t, 3>;
  struct Hash { std::size_t operator()(const Key&) const; };
  struct Sample { Point point{}; double value=0; };
  struct Cell { Key key; std::array<Sample,8> samples{}; unsigned mask=0; };
  bool key(const Point&, Key&) const;
  double cell_size_, lipschitz_, roundoff_;
  std::size_t capacity_, evictions_=0;
  mutable std::shared_mutex mutex_;
  std::list<Cell> cells_;
  std::unordered_map<Key, std::list<Cell>::iterator, Hash> lookup_;
  // Includes list/hash links and an allowance for allocator/bucket overhead.
  static constexpr std::size_t charge = sizeof(Cell)+256;
};
}
