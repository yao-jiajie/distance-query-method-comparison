#include "lse.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <tuple>
#include <unordered_map>

namespace method04 {
namespace {
using V = std::array<double, 3>;
using K = std::array<int64_t, 3>;
V sub(V a, V b) {
  for (int i = 0; i < 3; ++i)
    a[i] -= b[i];
  return a;
}
double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V cross(V a, V b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
V along(V a, V b, double t) {
  for (int i = 0; i < 3; ++i)
    a[i] += b[i] * t;
  return a;
}
double triangle_distance2(V p, V a, V b, V c) {
  const auto ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const double d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0)
    return dot(ap, ap);
  const auto bp = sub(p, b);
  const double d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3)
    return dot(bp, bp);
  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    auto d = sub(p, along(a, ab, d1 / (d1 - d3)));
    return dot(d, d);
  }
  const auto cp = sub(p, c);
  const double d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6)
    return dot(cp, cp);
  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    auto d = sub(p, along(a, ac, d2 / (d2 - d6)));
    return dot(d, d);
  }
  const double va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    auto d = sub(p, along(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    return dot(d, d);
  }
  const double inv = 1 / (va + vb + vc);
  auto d = sub(p, along(along(a, ab, vb * inv), ac, vc * inv));
  return dot(d, d);
}
struct Triangle {
  V a, b, c, lo, hi, center;
};
struct Bvh {
  V lo, hi;
  int begin, end, left{-1}, right{-1};
};
struct Part {
  V lo, hi;
  std::vector<std::array<double, 4>> planes;
  std::vector<Triangle> triangles;
  std::vector<Bvh> bvh;
  int build(int begin, int end) {
    Bvh n;
    n.begin = begin;
    n.end = end;
    n.lo = {INFINITY, INFINITY, INFINITY};
    n.hi = {-INFINITY, -INFINITY, -INFINITY};
    for (int j = begin; j < end; ++j)
      for (int a = 0; a < 3; ++a) {
        n.lo[a] = std::min(n.lo[a], triangles[j].lo[a]);
        n.hi[a] = std::max(n.hi[a], triangles[j].hi[a]);
      }
    const int id = bvh.size();
    bvh.push_back(n);
    if (end - begin <= 8)
      return id;
    int a = 0;
    for (int k = 1; k < 3; ++k)
      if (n.hi[k] - n.lo[k] > n.hi[a] - n.lo[a])
        a = k;
    const int mid = (begin + end) / 2;
    std::nth_element(triangles.begin() + begin, triangles.begin() + mid,
                     triangles.begin() + end,
                     [a](const auto &x, const auto &y) {
                       return x.center[a] < y.center[a];
                     });
    const int l = build(begin, mid), r = build(mid, end);
    bvh[id].left = l;
    bvh[id].right = r;
    return id;
  }
  bool near(V p, double threshold2, int id = 0) const {
    const auto &n = bvh[id];
    double d = 0;
    for (int a = 0; a < 3; ++a) {
      double x = std::max({n.lo[a] - p[a], 0., p[a] - n.hi[a]});
      d += x * x;
    }
    if (d > threshold2)
      return false;
    if (n.left >= 0)
      return near(p, threshold2, n.left) || near(p, threshold2, n.right);
    for (int j = n.begin; j < n.end; ++j) {
      const auto &t = triangles[j];
      if (triangle_distance2(p, t.a, t.b, t.c) <= threshold2)
        return true;
    }
    return false;
  }
  bool occupied(V p, double threshold) const {
    bool inside = true;
    for (const auto &plane : planes)
      if (plane[0] * p[0] + plane[1] * p[1] + plane[2] * p[2] + plane[3] >
          1e-12) {
        inside = false;
        break;
      }
    return inside || near(p, threshold * threshold);
  }
};
Part part_from_json(const Json &row) {
  Part p;
  p.lo = {INFINITY, INFINITY, INFINITY};
  p.hi = {-INFINITY, -INFINITY, -INFINITY};
  auto vertices = row.at("vertices_world_m").get<std::vector<V>>();
  for (auto v : vertices)
    for (int a = 0; a < 3; ++a) {
      if (!std::isfinite(v[a]))
        throw std::runtime_error("Nonfinite convex vertex");
      p.lo[a] = std::min(p.lo[a], v[a]);
      p.hi[a] = std::max(p.hi[a], v[a]);
    }
  p.planes = row.at("support_planes").get<std::vector<std::array<double, 4>>>();
  if (p.planes.empty())
    throw std::runtime_error("Missing convex hull support planes");
  for (auto plane : p.planes) {
    if (std::abs(std::hypot(plane[0], plane[1], plane[2]) - 1) > 1e-10)
      throw std::runtime_error("Non-unit support plane");
    for (auto v : vertices)
      if (plane[0] * v[0] + plane[1] * v[1] + plane[2] * v[2] + plane[3] > 1e-9)
        throw std::runtime_error("Invalid convex hull support plane");
  }
  for (const auto &indices : row.at("triangles")) {
    Triangle t;
    t.a = vertices.at(indices[0]);
    t.b = vertices.at(indices[1]);
    t.c = vertices.at(indices[2]);
    auto n = cross(sub(t.b, t.a), sub(t.c, t.a));
    double norm = std::sqrt(dot(n, n));
    if (!(norm > 1e-18))
      throw std::runtime_error("Degenerate source triangle");
    for (int a = 0; a < 3; ++a) {
      t.lo[a] = std::min({t.a[a], t.b[a], t.c[a]});
      t.hi[a] = std::max({t.a[a], t.b[a], t.c[a]});
      t.center[a] = (t.a[a] + t.b[a] + t.c[a]) / 3;
    }
    p.triangles.push_back(t);
  }
  p.build(0, p.triangles.size());
  return p;
}
uint64_t volume(K lo, K hi) {
  uint64_t v = 1;
  for (int a = 0; a < 3; ++a)
    v *= hi[a] - lo[a];
  return v;
}
struct Region {
  K lo, hi;
  int kind{0}, axis{-1}, left{-1}, right{-1};
  uint64_t count{0};
  std::array<uint64_t, 8> bits{};
};
class Occupancy {
public:
  double h, threshold;
  std::vector<Part> parts;
  std::vector<Region> regions;
  uint64_t sampled{0}, covered{0}, visits{0};
  std::filesystem::path directory;
  Clock::time_point start, last;
  explicit Occupancy(const Json &geometry, const Json &q)
      : h(q.at("resolution_m")),
        threshold(std::sqrt(3.) * h / 2 + q.at("roundoff_m").get<double>()),
        directory(q.at("field_directory").get<std::string>()),
        start(Clock::now()), last(start) {
    for (const auto &row : geometry.at("parts"))
      parts.push_back(part_from_json(row));
  }
  void progress(const char *phase) {
    const auto now = Clock::now();
    if (seconds(last, now) < 2)
      return;
    last = now;
    Json p = {{"complete", false},
              {"phase", phase},
              {"partition_nodes", regions.size()},
              {"sampled_boundary_centers", sampled},
              {"resolved_fine_cells", covered},
              {"elapsed_seconds", seconds(start, now)}};
    write_json(directory / "progress.json", p);
    std::cout << p.dump() << std::endl;
  }
  int build(K lo, K hi, const std::vector<int> &candidates) {
    if (++visits > 10000000)
      throw std::runtime_error("Compressed partition node guard");
    if (regions.size() >= 3000000)
      throw std::runtime_error("Compressed occupancy storage guard");
    const int id = regions.size();
    regions.push_back(Region{});
    regions[id].lo = lo;
    regions[id].hi = hi;
    V mid{}, radius{};
    for (int a = 0; a < 3; ++a) {
      mid[a] = (double(lo[a]) + double(hi[a])) * h / 2;
      radius[a] = (hi[a] - lo[a] - 1) * h / 2;
    }
    std::vector<int> possible;
    bool full = false;
    for (int i : candidates) {
      const auto &p = parts[i];
      bool outside = false, inside = true;
      for (int a = 0; a < 3; ++a)
        if (mid[a] + radius[a] < p.lo[a] - threshold - 1e-12 ||
            mid[a] - radius[a] > p.hi[a] + threshold + 1e-12)
          outside = true;
      if (outside)
        continue;
      for (const auto &plane : p.planes) {
        const double d = plane[0] * mid[0] + plane[1] * mid[1] +
                         plane[2] * mid[2] + plane[3];
        const double extent = std::abs(plane[0]) * radius[0] +
                              std::abs(plane[1]) * radius[1] +
                              std::abs(plane[2]) * radius[2];
        if (d - extent > threshold + 1e-12) {
          outside = true;
          break;
        }
        if (d + extent > 1e-12)
          inside = false;
      }
      if (outside)
        continue;
      if (inside) {
        full = true;
        break;
      }
      possible.push_back(i);
    }
    const auto cells = volume(lo, hi);
    if (full || possible.empty()) {
      regions[id].kind = full ? 1 : 0;
      regions[id].count = full ? cells : 0;
      covered += cells;
      progress("mesh_to_compressed_occupancy");
      return id;
    }
    if (cells <= 512) {
      uint64_t index = 0, count = 0;
      std::array<uint64_t, 8> bits{};
      for (auto x = lo[0]; x < hi[0]; ++x)
        for (auto y = lo[1]; y < hi[1]; ++y)
          for (auto z = lo[2]; z < hi[2]; ++z, ++index) {
            V point{(x + .5) * h, (y + .5) * h, (z + .5) * h};
            bool yes = false;
            for (int i : possible)
              if (parts[i].occupied(point, threshold)) {
                yes = true;
                break;
              }
            if (yes) {
              bits[index / 64] |= uint64_t{1} << (index % 64);
              ++count;
            }
          }
      sampled += cells;
      covered += cells;
      regions[id].kind = count == cells ? 1 : count == 0 ? 0 : 2;
      regions[id].count = count;
      regions[id].bits = bits;
      progress("mesh_to_compressed_occupancy");
      return id;
    }
    int axis = 0;
    for (int a = 1; a < 3; ++a)
      if (hi[a] - lo[a] > hi[axis] - lo[axis])
        axis = a;
    auto left_hi = hi, right_lo = lo;
    left_hi[axis] = right_lo[axis] = lo[axis] + (hi[axis] - lo[axis]) / 2;
    const int l = build(lo, left_hi, possible),
              r = build(right_lo, hi, possible);
    regions[id].kind = 3;
    regions[id].axis = axis;
    regions[id].left = l;
    regions[id].right = r;
    regions[id].count = regions[l].count + regions[r].count;
    return id;
  }
  uint64_t certify(int id) {
    const auto &n = regions.at(id);
    const auto cells = volume(n.lo, n.hi);
    if (!cells)
      throw std::runtime_error("Empty partition region");
    if (n.kind < 3) {
      uint64_t count = 0;
      if (n.kind == 1)
        count = cells;
      else if (n.kind == 2) {
        if (cells > 512)
          throw std::runtime_error("Invalid mixed tile");
        for (uint64_t i = 0; i < 512; ++i) {
          bool bit = (n.bits[i / 64] >> (i % 64)) & 1;
          if (i >= cells && bit)
            throw std::runtime_error("Nonzero tile padding");
          if (bit)
            ++count;
        }
      }
      if (count != n.count)
        throw std::runtime_error("Occupancy count mismatch");
      return count;
    }
    const auto &l = regions.at(n.left);
    const auto &r = regions.at(n.right);
    auto lh = n.hi, rl = n.lo;
    lh[n.axis] = l.hi[n.axis];
    rl[n.axis] = r.lo[n.axis];
    if (l.lo != n.lo || r.hi != n.hi || l.hi != lh || r.lo != rl ||
        lh[n.axis] != rl[n.axis] || lh[n.axis] <= n.lo[n.axis] ||
        lh[n.axis] >= n.hi[n.axis])
      throw std::runtime_error("Invalid disjoint partition split");
    const auto count = certify(n.left) + certify(n.right);
    if (count != n.count)
      throw std::runtime_error("Partition count mismatch");
    return count;
  }
  int restore(K lo, K hi, const std::vector<Region> &rows,
              const std::vector<int> &indices) {
    const int id = regions.size();
    regions.push_back(Region{});
    regions[id].lo = lo;
    regions[id].hi = hi;
    if (indices.empty())
      return id;
    if (indices.size() == 1) {
      const auto &row = rows[indices[0]];
      if (row.lo == lo && row.hi == hi) {
        regions[id] = row;
        return id;
      }
    }
    int axis = 0;
    for (int a = 1; a < 3; ++a)
      if (hi[a] - lo[a] > hi[axis] - lo[axis])
        axis = a;
    const auto cut = lo[axis] + (hi[axis] - lo[axis]) / 2;
    if (cut <= lo[axis] || cut >= hi[axis])
      throw std::runtime_error("Invalid cached partition");
    std::vector<int> left, right;
    for (int i : indices) {
      if (rows[i].hi[axis] <= cut)
        left.push_back(i);
      else if (rows[i].lo[axis] >= cut)
        right.push_back(i);
      else
        throw std::runtime_error("Cached region crosses deterministic split");
    }
    auto lh = hi, rl = lo;
    lh[axis] = rl[axis] = cut;
    const int l = restore(lo, lh, rows, left), r = restore(rl, hi, rows, right);
    regions[id].kind = 3;
    regions[id].axis = axis;
    regions[id].left = l;
    regions[id].right = r;
    regions[id].count = regions[l].count + regions[r].count;
    return id;
  }
  Json load_saved() {
    auto meta = read_json(directory / "occupancy.json");
    std::ifstream boxes(directory / "occupancy_regions.int64.bin",
                        std::ios::binary),
        masks(directory / "occupancy_masks.uint64.bin", std::ios::binary);
    boxes.exceptions(std::ios::badbit | std::ios::failbit);
    masks.exceptions(std::ios::badbit | std::ios::failbit);
    const auto count =
        meta.at("compressed_occupied_regions").get<std::size_t>();
    if (count > 3000000 ||
        std::filesystem::file_size(directory / "occupancy_regions.int64.bin") !=
            count * 64)
      throw std::runtime_error("Invalid cached compressed region count");
    std::vector<Region> rows;
    rows.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      std::array<int64_t, 8> record;
      boxes.read(reinterpret_cast<char *>(record.data()), 64);
      Region n;
      for (int a = 0; a < 3; ++a) {
        n.lo[a] = record[a];
        n.hi[a] = record[a + 3];
      }
      n.count = record[7];
      n.kind = record[6] < 0 ? 1 : 2;
      if (n.kind == 2) {
        masks.seekg(record[6] * 64);
        masks.read(reinterpret_cast<char *>(n.bits.data()), 64);
      }
      rows.push_back(n);
    }
    std::vector<int> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    restore(meta.at("bounds_lower").get<K>(),
            meta.at("bounds_upper_exclusive").get<K>(), rows, indices);
    certify(0);
    if (regions[0].count != meta.at("occupied_count").get<uint64_t>())
      throw std::runtime_error("Cached occupancy total changed");
    return meta;
  }
  Json save() {
    std::ofstream boxes(directory / "occupancy_regions.int64.bin",
                        std::ios::binary),
        masks(directory / "occupancy_masks.uint64.bin", std::ios::binary);
    boxes.exceptions(std::ios::badbit | std::ios::failbit);
    masks.exceptions(std::ios::badbit | std::ios::failbit);
    uint64_t rows = 0, tiles = 0;
    for (const auto &n : regions)
      if (n.kind < 3 && n.count) {
        std::array<int64_t, 8> record{};
        for (int a = 0; a < 3; ++a) {
          record[a] = n.lo[a];
          record[a + 3] = n.hi[a];
        }
        record[6] = n.kind == 1 ? -1 : int64_t(tiles++);
        record[7] = n.count;
        boxes.write(reinterpret_cast<const char *>(record.data()), 64);
        if (n.kind == 2)
          masks.write(reinterpret_cast<const char *>(n.bits.data()), 64);
        ++rows;
      }
    boxes.close();
    masks.close();
    return {{"occupied_count", regions[0].count},
            {"compressed_occupied_regions", rows},
            {"mixed_tiles", tiles},
            {"partition_nodes", regions.size()},
            {"sampled_candidates", sampled},
            {"resolved_fine_cells", covered},
            {"storage_bytes", (rows + tiles) * 64},
            {"format", "occupied regions: little-endian int64 "
                       "[lower3,upper_exclusive3,mask_index_or_minus1,count]; "
                       "masks:8 uint64, lexicographic XYZ, low bit first"}};
  }
};
struct NodeKey {
  int op;
  std::array<int, 3> c;
  bool operator==(const NodeKey &o) const { return op == o.op && c == o.c; }
};
struct NodeHash {
  size_t operator()(const NodeKey &k) const {
    size_t h = k.op;
    for (auto c : k.c)
      h ^= size_t(c) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};
class Program {
public:
  const Occupancy &occupancy;
  H::SerializedTree tree;
  std::vector<H::HalfspaceLeaf> leaves;
  std::unordered_map<NodeKey, int, NodeHash> intern;
  std::map<std::tuple<int, int64_t, int>, int> planes;
  uint64_t max_nodes, max_edges, edges{0};
  explicit Program(const Occupancy &o, const Json &q)
      : occupancy(o), max_nodes(q.at("max_dag_nodes")),
        max_edges(q.at("max_dag_edges")) {}
  // Negative IDs denote homogeneous FREE (-1) and OCCUPIED (-2) regions.
  int node(int op, std::initializer_list<int> children) {
    NodeKey key{op, {-1, -1, -1}};
    int j = 0;
    for (auto c : children)
      key.c[j++] = c;
    auto found = intern.find(key);
    if (found != intern.end())
      return found->second;
    if (tree.nodes.size() >= max_nodes || edges + children.size() > max_edges)
      throw std::runtime_error("Compressed LSE DAG storage guard");
    H::SerializedNode n;
    n.id = tree.nodes.size();
    n.op = H::TreeOperator(op);
    n.children = children;
    edges += children.size();
    tree.nodes.push_back(n);
    intern.emplace(key, n.id);
    return n.id;
  }
  int plane(int axis, int64_t cut, int sign) {
    auto key = std::make_tuple(axis, cut, sign);
    auto f = planes.find(key);
    if (f != planes.end())
      return f->second;
    if (tree.nodes.size() >= max_nodes)
      throw std::runtime_error("Compressed LSE plane guard");
    H::HalfspaceLeaf l;
    l.id = leaves.size();
    double *a[] = {&l.normal.x, &l.normal.y, &l.normal.z};
    *a[axis] = sign;
    l.offset = sign * cut * occupancy.h;
    leaves.push_back(l);
    H::SerializedNode n;
    n.id = tree.nodes.size();
    n.op = H::TreeOperator::LEAF;
    n.leaf_id = l.id;
    tree.nodes.push_back(n);
    planes.emplace(key, n.id);
    return n.id;
  }
  int phi(int axis, int64_t cut, int a, int b) {
    if (a == b)
      return a;
    if (a == -1 && b == -2)
      return plane(axis, cut, 1);
    if (a == -2 && b == -1)
      return plane(axis, cut, -1);
    if (a == -1)
      return node(1, {plane(axis, cut, 1), b});
    if (a == -2)
      return node(2, {b, plane(axis, cut, -1)});
    if (b == -1)
      return node(1, {a, plane(axis, cut, -1)});
    if (b == -2)
      return node(2, {a, plane(axis, cut, 1)});
    const auto s = plane(axis, cut, 1), ns = plane(axis, cut, -1);
    return node(2, {node(1, {a, b}), node(1, {a, ns}), node(1, {s, b})});
  }
  int tile(const Region &n, K lo, K hi) {
    uint64_t count = 0;
    const int64_t ny = n.hi[1] - n.lo[1], nz = n.hi[2] - n.lo[2];
    for (auto x = lo[0]; x < hi[0]; ++x)
      for (auto y = lo[1]; y < hi[1]; ++y)
        for (auto z = lo[2]; z < hi[2]; ++z) {
          auto i = ((x - n.lo[0]) * ny + y - n.lo[1]) * nz + z - n.lo[2];
          count += (n.bits[i / 64] >> (i % 64)) & 1;
        }
    if (!count)
      return -1;
    if (count == volume(lo, hi))
      return -2;
    int axis = 0;
    for (int a = 1; a < 3; ++a)
      if (hi[a] - lo[a] > hi[axis] - lo[axis])
        axis = a;
    auto lh = hi, rl = lo;
    lh[axis] = rl[axis] = lo[axis] + (hi[axis] - lo[axis]) / 2;
    const int a = tile(n, lo, lh), b = tile(n, rl, hi);
    return phi(axis, lh[axis], a, b);
  }
  int build(int id) {
    const auto &n = occupancy.regions[id];
    if (n.kind == 0)
      return -1;
    if (n.kind == 1)
      return -2;
    if (n.kind == 2)
      return tile(n, n.lo, n.hi);
    const int a = build(n.left), b = build(n.right);
    return phi(n.axis, occupancy.regions[n.left].hi[n.axis], a, b);
  }
  void finish(int root) {
    const auto &bounds = occupancy.regions[0];
    for (int a = 0; a < 3; ++a) {
      int lower = plane(a, bounds.lo[a], 1), upper = plane(a, bounds.hi[a], -1);
      root = node(1, {root, lower, upper});
    }
    auto emitted = std::move(tree.nodes);
    std::vector<int> remap(emitted.size(), -1);
    tree.nodes.clear();
    const auto visit = [&](const auto &self, int i) -> int {
      if (remap.at(i) >= 0)
        return remap[i];
      auto n = emitted[i];
      for (auto &c : n.children)
        c = self(self, c);
      n.id = tree.nodes.size();
      remap[i] = n.id;
      tree.nodes.push_back(std::move(n));
      return remap[i];
    };
    tree.root_id = visit(visit, root);
  }
  void save(const std::filesystem::path &path) const {
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    const std::array<char, 8> magic{'L', 'S', 'E', 'B', 'I', 'N', '1', 0};
    const std::array<uint64_t, 3> header{leaves.size(), tree.nodes.size(),
                                         uint64_t(tree.root_id)};
    stream.write(magic.data(), 8);
    stream.write(reinterpret_cast<const char *>(header.data()), 24);
    for (const auto &l : leaves) {
      std::array<double, 4> row{l.normal.x, l.normal.y, l.normal.z, l.offset};
      stream.write(reinterpret_cast<const char *>(row.data()), 32);
    }
    for (const auto &n : tree.nodes) {
      std::array<int32_t, 6> row{
          int32_t(n.op), n.leaf_id, int32_t(n.children.size()), -1, -1, -1};
      for (std::size_t i = 0; i < n.children.size(); ++i)
        row[i + 3] = n.children[i];
      stream.write(reinterpret_cast<const char *>(row.data()), 24);
    }
  }
};
} // namespace

int construct_compressed(const Json &request) {
  const auto started = Clock::now();
  const std::filesystem::path out =
      request.at("field_directory").get<std::string>();
  const auto geometry = read_json(out / "voxelization_geometry.json");
  Occupancy occupancy(geometry, request);
  K lo{}, hi{};
  for (int a = 0; a < 3; ++a) {
    double low = INFINITY, high = -INFINITY;
    for (const auto &p : occupancy.parts) {
      low = std::min(low, p.lo[a]);
      high = std::max(high, p.hi[a]);
    }
    lo[a] = int64_t(std::floor(low / occupancy.h)) - 1;
    hi[a] = int64_t(std::floor(high / occupancy.h)) + 2;
  }
  std::vector<int> candidates(occupancy.parts.size());
  std::iota(candidates.begin(), candidates.end(), 0);
  const bool reused = request.value("reuse_compressed_occupancy", false);
  Json occ;
  if (reused)
    occ = occupancy.load_saved();
  else
    occupancy.build(lo, hi, candidates);
  const auto checked = Clock::now();
  occupancy.certify(0);
  if (!reused)
    occ = occupancy.save();
  const auto occupancy_done = Clock::now();
  occ.update(
      {{"complete", true},
       {"classification", "Same center-in-convex OR finite triangle distance "
                          "<= sqrt(3)*h/2+roundoff; adaptive homogeneous "
                          "blocks, exact boundary-center tests"},
       {"resolution_m", occupancy.h},
       {"ideal_outward_bound_m",
        std::sqrt(3.) * occupancy.h + request.at("roundoff_m").get<double>()},
       {"roundoff_m", request.at("roundoff_m")},
       {"mesh_to_occupancy_seconds",
        reused ? occ.at("mesh_to_occupancy_seconds").get<double>()
               : seconds(started, occupancy_done)},
       {"occupancy_cache_reused", reused},
       {"occupancy_reload_seconds",
        reused ? seconds(started, occupancy_done) : 0.},
       {"occupancy_structural_check_seconds", seconds(checked, occupancy_done)},
       {"bounds_lower", lo},
       {"bounds_upper_exclusive", hi}});
  write_json(out / "occupancy.json", occ);
  write_json(out / "progress.json",
             {{"complete", false},
              {"phase", "compressed_occupancy_to_lse"},
              {"occupied_count", occ["occupied_count"]},
              {"partition_nodes", occupancy.regions.size()}});
  std::cout << Json({{"phase", "compressed_occupancy_complete"},
                     {"occupancy", occ}})
                   .dump()
            << std::endl;
  Program program(occupancy, request);
  const int root = program.build(0);
  if (root < 0)
    throw std::runtime_error("Empty or unbounded compressed scene");
  program.finish(root);
  const auto built = Clock::now();
  // The Phi stencil is inherited from boundary_direct_tree.cpp. This profile
  // changes the partition, so it is a separately versioned function. Its closed
  // occupied-set proof is constructive; no all-strata strict-sign claim is
  // made.
  write_json(
      out / "certificate.json",
      {{"applied", true},
       {"strict_sign_certified", false},
       {"closed_occupancy_set_certified", true},
       {"kind", "disjoint_integer_partition_and_phi_closed_set_induction_v1"},
       {"partition_nodes_checked", occupancy.regions.size()},
       {"occupied_count", occ["occupied_count"]},
       {"scope", "Integer partition/count/packed-mask invariants plus the "
                 "fixed Phi construction; floating voxel classification is not "
                 "interval certified; not an Euclidean error certificate"}});
  auto compiled = std::make_shared<const H::CompiledTree>(program.tree,
                                                          program.leaves, true);
  H::SmoothTree smooth(compiled, {0, request.at("lse_error_m").get<double>(),
                                  true, true, true, false});
  auto vw = smooth.makeValueWorkspace(), hw = compiled->makeWorkspace();
  auto gw = smooth.makeGradientWorkspace();
  double gap = 0;
  std::size_t probes = 0;
  for (const auto &region : occupancy.regions)
    if (request.value("error_validation_enabled",true) && region.count && region.kind < 3) {
      H::Vec3 x{(region.lo[0] + .5) * occupancy.h,
                (region.lo[1] + .5) * occupancy.h,
                (region.lo[2] + .5) * occupancy.h};
      const double hard = -compiled->evaluate(x, hw),
                   value = smooth.evaluate(x, vw);
      const auto grad = smooth.evaluateWithGradient(x, gw);
      if (!std::isfinite(value) || !std::isfinite(grad.gradient.x) ||
          !std::isfinite(grad.gradient.y) || !std::isfinite(grad.gradient.z) ||
          value > hard + 1e-11 || hard - value > smooth.errorBound() + 1e-11 ||
          std::abs(grad.value - value) > 1e-11)
        throw std::runtime_error("Compressed LSE scalar/gradient probe failed");
      gap = std::max(gap, hard - value);
      if (++probes == 8)
        break;
    }
  const auto compiled_at = Clock::now();
  program.save(out / "program.bin");
  const auto done = Clock::now();
  Json meta = {{"complete", true},
               {"strict_sign_certified", false},
               {"closed_occupancy_set_certified", true},
               {"construction_profile", "compressed_binary_partition_phi_v1"},
               {"value_kind", "smooth_clearance_proxy_not_euclidean_sdf"},
               {"program_file", "program.bin"},
               {"program_format", "postorder_fixed3_le_f64_i32_v1"},
               {"resolution_m", occupancy.h},
               {"lse_error_m", request.at("lse_error_m")},
               {"beta_per_m", smooth.beta()},
               {"scalar_error_bound_m", smooth.errorBound()},
               {"lipschitz_bound", smooth.lipschitzBound()},
               {"nodes", compiled->nodeCount()},
               {"edges", compiled->edgeCount()},
               {"program_bytes", smooth.programBytes()},
               {"occupied_count", occ["occupied_count"]},
               {"field_cache_key", request.at("field_cache_key")},
               {"mesh_to_occupancy_seconds", occ["mesh_to_occupancy_seconds"]},
               {"occupancy_cache_reused", reused},
               {"occupancy_reload_seconds",
                reused ? seconds(started, occupancy_done) : 0.},
               {"dag_construction_seconds", seconds(occupancy_done, built)},
               {"compile_and_probe_seconds", seconds(built, compiled_at)},
               {"program_output_seconds", seconds(compiled_at, done)},
               {"native_construction_elapsed_seconds", seconds(started, done)},
               {"probe_count", probes},
               {"max_smoothing_difference_m", probes ? Json(gap) : Json(nullptr)},
               {"error_probes_performed", probes>0},
               {"source_part_ids", request.at("source_part_ids")},
               {"whole_scene_geometry", request.at("whole_scene_geometry")},
               {"max_dag_nodes", request.at("max_dag_nodes")},
               {"max_dag_edges", request.at("max_dag_edges")},
               {"distance_error_validation_pending", true},
               {"distance_underestimate_target_m", {0., .006}},
               {"occupancy", occ}};
  write_json(out / "field.unsealed.json", meta);
  write_json(out / "progress.json",
             {{"complete", true},
              {"phase", "construction_complete_distance_validation_pending"},
              {"nodes", meta["nodes"]},
              {"occupied_count", meta["occupied_count"]}});
  return 0;
}
} // namespace method04
