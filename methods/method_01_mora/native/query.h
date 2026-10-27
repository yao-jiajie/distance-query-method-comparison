#pragma once

#include <mora/env_objects/objects_base.h>
#include <mora/planner/plan_environment.h>
#include <mora/robot/robot.h>
#include <mora/robot/tool.h>
#include <nlohmann/json.hpp>
#include <array>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace method01 {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using State = std::array<double, 6>;

struct Piece {
  std::string id;
  std::string group;
  mora::ObjectsBaseSharedPtr object;
  mora::collision::CollisionObject* fcl{nullptr};
  bool moving{false};
};

struct Hit {
  double distance{std::numeric_limits<double>::infinity()};
  int a{-1}, b{-1};
  mora::Vector3 point_a{mora::Vector3::Zero()}, point_b{mora::Vector3::Zero()};
  bool witness_valid{false};
};

struct Result {
  Hit environment, self;
  bool safe{false};
  std::uint64_t environment_checks{0}, self_checks{0};
  double update_seconds{0}, environment_seconds{0}, self_seconds{0};
};

// MORA owns geometry. Separate FCL trees supply uncensored distances.
class DistanceQuery {
 public:
  explicit DistanceQuery(std::vector<Piece>& pieces);
  void update();
  Hit query(bool self, std::uint64_t* checks);
  Hit exhaustive(bool self, std::uint64_t* checks);
  double analytic_sphere_self() const;
  Json inventory() const;
  const std::vector<Piece>& pieces() const { return pieces_; }

 private:
  struct Context {
    DistanceQuery* query;
    bool self;
    Hit best;
    std::uint64_t checks{0};
  };
  static bool callback(mora::collision::CollisionObject* a,
                       mora::collision::CollisionObject* b, void* data, double& bound);
  void evaluate(int a, int b, Context& context);
  bool enabled(int a, int b, bool self) const;
  std::vector<Piece>& pieces_;
  std::unordered_map<const mora::collision::CollisionObject*, int> indices_;
  std::vector<unsigned char> masks_;
  std::vector<mora::collision::CollisionObject*> moving_, fixed_;
  mora::collision::CollisionManager moving_manager_, fixed_manager_;
};

class Scene {
 public:
  explicit Scene(const Json& request);
  Result query(const State& q, bool profile = true);
  Result exhaustive(const State& q);
  bool native_safe(const State& q);
  Json inspect(const State& q);
  Json inventory() const;
  bool uses_spheres() const { return spheres_; }
  double analytic_sphere_self() const { return query_->analytic_sphere_self(); }
  const DistanceQuery& engine() const { return *query_; }

 private:
  void set_state(const State& q);
  void use_spheres(const Json& request);
  struct SphereBinding {
    mora::ObjectsBaseSharedPtr object;
    std::size_t body;
    mora::Vector3 center;
  };
  std::shared_ptr<mora::PlanEnvironment> environment_;
  std::shared_ptr<mora::Robot> robot_;
  std::shared_ptr<mora::Tool> tool_;
  std::vector<Piece> pieces_;
  std::unique_ptr<DistanceQuery> query_;
  mora::CollisionConfig native_config_;
  bool spheres_{false};
  std::vector<SphereBinding> sphere_bindings_;
  mora::VectorOfSE3 sphere_frame_offsets_;
  Json convex_filter_reference_;
  double environment_margin_{.012}, self_margin_{.001};
};

double seconds(Clock::time_point start, Clock::time_point stop);
Json matrix_json(const mora::SE3& transform);
Json hit_json(const Hit& hit, const std::vector<Piece>& pieces);
Json result_json(const Result& result, const std::vector<Piece>& pieces,
                 double environment_margin, double self_margin);
Json self_test();
}  // namespace method01
