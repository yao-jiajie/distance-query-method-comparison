#include "lse.h"
#include <algorithm>
#include <fstream>
#include <stdexcept>
namespace method04 {
namespace {
void require(bool v, const char *why) {
  if (!v)
    throw std::runtime_error(why);
}
Json serialize(const rokae_demo::BoundaryDirectResult &d) {
  Json leaves = Json::array(), nodes = Json::array();
  for (const auto &l : d.tree.leaves)
    leaves.push_back({{"id", l.id},
                      {"normal", {l.normal.x, l.normal.y, l.normal.z}},
                      {"offset", l.offset}});
  for (const auto &n : d.serialized.nodes)
    nodes.push_back({{"id", n.id},
                     {"op", int(n.op)},
                     {"leaf_id", n.leaf_id},
                     {"children", n.children}});
  return {
      {"leaves", leaves}, {"nodes", nodes}, {"root_id", d.serialized.root_id}};
}
} // namespace
Field::Field(const std::filesystem::path &path) : metadata(read_json(path)) {
  value_offset_m=metadata.value("field_value_offset_m",0.);
  require(std::isfinite(value_offset_m),"Nonfinite field calibration offset");
  const bool compressed =
      metadata.value("construction_profile", std::string{}) ==
      "compressed_binary_partition_phi_v1";
  require(metadata.at("complete") &&
              (metadata.at("strict_sign_certified").get<bool>() ||
               (compressed &&
                metadata.value("closed_occupancy_set_certified", false))),
          "Incomplete or uncertified LSE field");
  H::SerializedTree tree;
  std::vector<H::HalfspaceLeaf> leaves;
  const auto node_limit =
      compressed ? std::min<std::size_t>(
                       8000000, metadata.at("max_dag_nodes").get<std::size_t>())
                 : 65536;
  const auto edge_limit =
      compressed
          ? std::min<std::size_t>(
                24000000, metadata.at("max_dag_edges").get<std::size_t>())
          : 262144;
  if (metadata.value("program_format", std::string{}) ==
      "postorder_fixed3_le_f64_i32_v1") {
    const auto file =
        path.parent_path() / metadata.at("program_file").get<std::string>();
    std::ifstream stream(file, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    std::array<char, 8> magic;
    std::array<uint64_t, 3> header;
    stream.read(magic.data(), 8);
    stream.read(reinterpret_cast<char *>(header.data()), 24);
    require(magic == std::array<char, 8>{'L', 'S', 'E', 'B', 'I', 'N', '1', 0},
            "Invalid LSE binary magic");
    require(header[0] <= node_limit && header[1] > 0 &&
                header[1] <= node_limit && header[2] == header[1] - 1,
            "Invalid binary LSE counts");
    require(std::filesystem::file_size(file) ==
                32 + header[0] * 32 + header[1] * 24,
            "Invalid binary LSE length");
    leaves.reserve(header[0]);
    tree.nodes.reserve(header[1]);
    tree.root_id = header[2];
    for (uint64_t i = 0; i < header[0]; ++i) {
      std::array<double, 4> row;
      stream.read(reinterpret_cast<char *>(row.data()), 32);
      H::HalfspaceLeaf l;
      l.id = i;
      l.normal = {row[0], row[1], row[2]};
      l.offset = row[3];
      leaves.push_back(l);
    }
    std::size_t edges = 0;
    for (uint64_t i = 0; i < header[1]; ++i) {
      std::array<int32_t, 6> row;
      stream.read(reinterpret_cast<char *>(row.data()), 24);
      require(row[2] >= 0 && row[2] <= 3, "Invalid binary LSE arity");
      edges += row[2];
      require(edges <= edge_limit, "Binary LSE edge limit");
      H::SerializedNode n;
      n.id = i;
      n.op = H::TreeOperator(row[0]);
      n.leaf_id = row[1];
      n.children.assign(row.begin() + 3, row.begin() + 3 + row[2]);
      tree.nodes.push_back(std::move(n));
    }
  } else {
    const auto data = read_json(path.parent_path() /
                                metadata.at("program_file").get<std::string>());
    tree.root_id = data.at("root_id");
    require(data.at("leaves").size() <= node_limit &&
                data.at("nodes").size() <= node_limit,
            "LSE file node limit");
    for (const auto &row : data.at("leaves")) {
      H::HalfspaceLeaf l;
      l.id = row.at("id");
      auto n = row.at("normal").get<std::array<double, 3>>();
      l.normal = {n[0], n[1], n[2]};
      l.offset = row.at("offset");
      leaves.push_back(l);
    }
    std::size_t edges = 0;
    for (const auto &row : data.at("nodes")) {
      H::SerializedNode n;
      n.id = row.at("id");
      n.op = H::TreeOperator(row.at("op").get<int>());
      n.leaf_id = row.at("leaf_id");
      n.children = row.at("children").get<std::vector<int>>();
      edges += n.children.size();
      require(edges <= edge_limit, "LSE edge limit");
      tree.nodes.push_back(n);
    }
  }
  program = std::make_shared<const H::CompiledTree>(tree, leaves, true);
  smooth = std::make_unique<H::SmoothTree>(
      program, H::SmoothTreeOptions{metadata.at("beta_per_m").get<double>(), 0,
                                    true, true, true, false});
  require(smooth->errorBound() <=
              metadata.at("lse_error_m").get<double>() + 1e-15,
          "LSE smoothing budget changed");
  require(smooth->lipschitzBound() <= 1 + 1e-12, "Expected unit axis normals");
  trusted_query_arithmetic =
      smooth->errorBound() <= 1 && smooth->beta() <= 1e8 &&
      std::all_of(leaves.begin(), leaves.end(), [](const auto &p) {
        return std::abs(p.offset) <= 1e6 && std::abs(p.normal.x) <= 1 + 1e-12 &&
               std::abs(p.normal.y) <= 1 + 1e-12 &&
               std::abs(p.normal.z) <= 1 + 1e-12;
      });
}
double Field::value(const float *p, Workspace &work) const {
  return checked_value({p[0], p[1], p[2]}, work.value);
}
H::ValueGradient Field::gradient(const float *p, Workspace &work) const {
  return checked_gradient({p[0], p[1], p[2]}, work.gradient);
}
int query_points(const Json &request) {
  const std::filesystem::path directory =
      request.at("output_directory").get<std::string>();
  Field field(
      std::filesystem::path(request.at("field_directory").get<std::string>()) /
      "field.json");
  const std::filesystem::path input =
      request.at("query_points_binary").get<std::string>();
  const auto bytes = std::filesystem::file_size(input);
  require(bytes > 0 && bytes % 24 == 0 && bytes / 24 <= 2000000,
          "Expected 1..2000000 Float64 XYZ points");
  std::ifstream points(input, std::ios::binary);
  std::ofstream output(directory / "function_values_gradients.float64.bin",
                       std::ios::binary);
  points.exceptions(std::ios::badbit | std::ios::failbit);
  output.exceptions(std::ios::badbit | std::ios::failbit);
  auto workspace = field.workspace();
  const auto started = Clock::now();
  std::size_t zero = 0;
  std::ofstream hard_output;
  if (request.value("include_hard_values", false)) {
    hard_output.open(directory / "hard_values.float64.bin", std::ios::binary);
    hard_output.exceptions(std::ios::badbit | std::ios::failbit);
  }
  for (std::size_t first = 0; first < bytes / 24; first += 8192) {
    const auto count = std::min<std::size_t>(8192, bytes / 24 - first);
    std::vector<std::array<double, 3>> buffer(count);
    std::vector<std::array<double, 4>> values(count);
    points.read(reinterpret_cast<char *>(buffer.data()), count * 24);
    for (std::size_t i = 0; i < count; ++i) {
      const auto &p = buffer[i];
      const auto value = field.checked_gradient({p[0], p[1], p[2]},
                                                            workspace.gradient);
      values[i] = {value.value, value.gradient.x, value.gradient.y,
                   value.gradient.z};
      require(std::all_of(values[i].begin(), values[i].end(),
                          [](double x) { return std::isfinite(x); }),
              "Nonfinite function or spatial gradient");
      zero += value.gradient.x == 0 && value.gradient.y == 0 &&
              value.gradient.z == 0;
      if (hard_output.is_open()) {
        double hard =
            -field.program->evaluate({p[0], p[1], p[2]}, workspace.value);
        hard_output.write(reinterpret_cast<const char *>(&hard), 8);
      }
    }
    output.write(reinterpret_cast<const char *>(values.data()), count * 32);
  }
  output.close();
  write_json(
      directory / "point_query.json",
      {{"complete", true},
       {"points", bytes / 24},
       {"columns", {"f", "df_dx", "df_dy", "df_dz"}},
       {"dtype", "float64"},
       {"layout", "point-major; contiguous4 doubles per input point"},
       {"gradient_frame", "world"},
       {"gradient_normalized", false},
       {"zero_gradient_points", zero},
       {"sphere_radius_or_margin_subtracted", false},
       {"query_and_stream_output_seconds", seconds(started, Clock::now())}});
  return 0;
}
int construct(const Json &request) {
  using namespace rokae_demo;
  const std::filesystem::path out =
      request.at("field_directory").get<std::string>();
  const auto count = request.at("occupied_count").get<std::size_t>();
  require(count > 0 && count <= request.at("max_occupied").get<std::size_t>(),
          "Occupied input cap");
  const auto file = out / "occupied.int64.bin";
  require(std::filesystem::file_size(file) == count * 24,
          "Invalid occupied key file size");
  std::vector<VoxelIndex> keys(count);
  {
    std::ifstream in(file, std::ios::binary);
    in.read(reinterpret_cast<char *>(keys.data()), count * 24);
    require(bool(in), "Incomplete occupied keys");
  }
  require(std::is_sorted(keys.begin(), keys.end()) &&
              std::adjacent_find(keys.begin(), keys.end()) == keys.end(),
          "Expected sorted unique occupied keys");
  const double h = request.at("resolution_m");
  std::vector<VoxelPoint> points;
  points.reserve(count);
  for (const auto &k : keys)
    points.emplace_back((double(k[0]) + .5) * h, (double(k[1]) + .5) * h,
                        (double(k[2]) + .5) * h);
  const auto t = Clock::now();
  auto occupancy = buildSparseVoxelOccupancy(points, h);
  validateSparseVoxelOccupancy(occupancy, points);
  require(occupancy.occupied_voxels == keys,
          "Native occupied keys differ from mesh adapter");
  const double import_seconds = seconds(t, Clock::now());
  points.clear();
  points.shrink_to_fit();
  BoundaryDirectOptions opts;
  opts.intern_subexpressions = true;
  opts.materialize_expression = false;
  opts.retain_partition_diagnostics = false;
  opts.enforce_expanded_limit = false;
  opts.max_canonical_cells = request.at("max_canonical_cells");
  opts.max_nodes = opts.max_dag_nodes = request.at("max_dag_nodes");
  opts.max_dag_edges = request.at("max_dag_edges");
  opts.max_split_checks = request.at("max_split_checks");
  opts.max_depth = request.at("max_depth");
  opts.signs.max_strata = request.at("max_sign_strata");
  opts.signs.max_sign_operations = request.at("max_sign_operations");
  opts.signs.packed_work_budget = true;
  const auto built = Clock::now();
  auto direct = buildBoundaryDirectTree(occupancy, opts);
  const auto build_seconds = seconds(built, Clock::now());
  const auto checked = Clock::now();
  auto certificate = diagnoseBoundaryPlaneSigns(
      occupancy.occupied_voxels, h, direct.registry, direct.leaf_sources,
      direct.tree.leaves, direct.serialized, nullptr, opts.signs);
  write_json(out / "certificate.json",
             {{"applied", certificate.applied},
              {"strict_sign_certified", certificate.strict_sign_certified},
              {"closure_set_certified", certificate.closure_set_certified},
              {"reason", certificate.reason},
              {"strata", certificate.strata_count}});
  require(certificate.applied && certificate.strict_sign_certified,
          "LSE hard DAG sign certificate failed/skipped");
  const auto certify_seconds = seconds(checked, Clock::now());
  const auto compiled = Clock::now();
  auto program = std::make_shared<const H::CompiledTree>(
      direct.serialized, direct.tree.leaves, true);
  H::SmoothTree smooth(program, {0, request.at("lse_error_m").get<double>(),
                                 true, true, true, false});
  auto vw = smooth.makeValueWorkspace();
  auto gw = smooth.makeGradientWorkspace();
  auto hw = program->makeWorkspace();
  double error = 0, gradient_norm = 0;
  const auto probes = request.value("error_validation_enabled",true) ? std::min<std::size_t>(64, count) : 0;
  for (std::size_t i = 0; i < probes; ++i) {
    const auto &k =
        keys[i * (count - 1) / std::max<std::size_t>(1, probes - 1)];
    H::Vec3 x{(k[0] + .5) * h, (k[1] + .5) * h, (k[2] + .5) * h};
    const auto a = smooth.evaluate(x, vw);
    const auto g = smooth.evaluateWithGradient(x, gw);
    const auto hard = -program->evaluate(x, hw);
    require(std::isfinite(a) && a <= hard + 1e-12 &&
                hard - a <= smooth.errorBound() + 1e-12,
            "LSE ordered scalar bound failed");
    require(std::abs(g.value - a) < 1e-12, "LSE scalar/gradient mismatch");
    error = std::max(error, hard - a);
    gradient_norm = std::max(
        gradient_norm, std::hypot(g.gradient.x, g.gradient.y, g.gradient.z));
  }
  require(gradient_norm <= 1 + 1e-12, "LSE gradient bound failed");
  write_json(out / "program.json", serialize(direct));
  Json meta = {
      {"complete", true},
      {"strict_sign_certified", true},
      {"value_kind", "smooth_clearance_proxy_not_euclidean_sdf"},
      {"program_file", "program.json"},
      {"resolution_m", h},
      {"lse_error_m", request.at("lse_error_m")},
      {"beta_per_m", smooth.beta()},
      {"scalar_error_bound_m", smooth.errorBound()},
      {"lipschitz_bound", smooth.lipschitzBound()},
      {"nodes", program->nodeCount()},
      {"edges", program->edgeCount()},
      {"program_bytes", smooth.programBytes()},
      {"occupied_count", count},
      {"canonical_shape", direct.dimensions},
      {"canonical_cells", direct.occupied.size()},
      {"field_cache_key", request.at("field_cache_key")},
      {"native_occupancy_import_seconds", import_seconds},
      {"dag_construction_seconds", build_seconds},
      {"sign_certificate_seconds", certify_seconds},
      {"compile_and_probe_seconds", seconds(compiled, Clock::now())},
      {"probe_count", probes},
      {"max_smoothing_difference_m", error},
      {"native_construction_elapsed_seconds", seconds(t, Clock::now())},
      {"source_part_ids", request.at("source_part_ids")},
      {"whole_scene_geometry", request.at("whole_scene_geometry")}};
  write_json(out / "field.unsealed.json", meta);
  return 0;
}
} // namespace method04
