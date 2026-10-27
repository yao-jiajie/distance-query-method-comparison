#pragma once
#include "adapter.h"

namespace method03 {
using method02::Json;
using method02::State;
using method02::Clock;
using method02::seconds;
using method02::read_json;
using method02::write_json;
using method02::compile;
using method02::collision_config;
using method02::load_states;
using shua::core::CompiledModel;
using shua::core::Check;

// The file stores normalized values. SHUA receives one shared metric decode.
class Field {
 public:
  explicit Field(const std::filesystem::path& metadata);
  ~Field();
  Field(const Field&)=delete;
  Field& operator=(const Field&)=delete;
  shua_map_v1 description{};
  Json metadata;
  bool sample(const float* p,float radius,float& distance,double* gradient=nullptr) const;
  // 1 outside, 2 touches positive saturation, 4 touches negative saturation.
  unsigned cell_flags(const float* p) const;
  bool negative_clipping_present() const {return negative_nodes_!=0;}
  double decode_seconds{0};
  std::size_t decoded_bytes()const{return decoded_.size()*sizeof(float);}
 private:
  int fd_{-1};void* mapping_{nullptr};std::size_t bytes_{0};
  std::uint64_t negative_nodes_{0};
  std::vector<float> decoded_;
  std::unique_ptr<shua::detail::Map> sampler_;
};
struct EnvironmentContext {
  void* native{nullptr};
  EnvironmentContext(const CompiledModel&,const Field&,bool nearest);
  ~EnvironmentContext();
  EnvironmentContext(const EnvironmentContext&)=delete;
  shua_result_v1 query(const std::vector<float>& centers,const shua_config_v1& config);
};
// Positive clipping only lowers candidates: an unclipped winning cell retains
// the untruncated grid minimum. Negative clipping can raise a hidden candidate,
// so every eligible center is inspected if the field has negative saturation.
unsigned band_flags(const Field&,const std::vector<float>& centers,
                    const std::vector<std::size_t>& eligible,std::size_t winner);
int benchmark(const Json&);
int verify(const Json&);
Json analytic_tests();
} // namespace method03
