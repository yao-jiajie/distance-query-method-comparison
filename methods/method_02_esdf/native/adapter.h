#pragma once
#include "query.h"
#include <shua/core.hpp>
#include <esdf/map.hpp>
#include <array>
#include <filesystem>
#include <fstream>
#include <vector>

namespace method02 {
using method01::Json;
using method01::State;
using method01::Clock;
using method01::seconds;
using namespace shua::core;
Json read_json(const std::filesystem::path& path);
void write_json(const std::filesystem::path& path,const Json& value);
Pose pose(const Json& data);
CompiledModel compile(const Json& model,const std::string& channel);
shua_config_v1 collision_config(double environment_margin,double self_margin);
std::vector<State> load_states(const std::filesystem::path& path,std::size_t count);

class Field {
 public:
  explicit Field(const std::filesystem::path& metadata);
  ~Field();
  Field(const Field&)=delete;
  Field& operator=(const Field&)=delete;
  shua_map_v1 description{};
  Json metadata;
  bool sample(const float* center,float radius,float& distance,double* gradient=nullptr) const;
 private:
  int fd_{-1};
  void* mapping_{nullptr};
  std::size_t bytes_{0};
  std::unique_ptr<shua::detail::Map> sampler_;
};
struct Context {
  void* native{nullptr};
  explicit Context(const CompiledModel& model,const Field* field=nullptr,bool nearest=false);
  ~Context();
  Context(const Context&)=delete;
  void centers(const State& q,std::vector<float>& out);
  shua_result_v1 query(const std::vector<float>& centers,const shua_config_v1& config);
};
int prepare(const Json& request);
int benchmark(const Json& request);
int verify(const Json& request);
Json analytic_tests();
} // namespace method02
