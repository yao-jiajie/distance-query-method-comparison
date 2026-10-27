#pragma once
#include "adapter.h"
#include <rokae_demo/boundary_direct_tree.hpp>
#include <rokae_demo/halfspace_smooth_tree.hpp>
namespace method04 {
namespace H=rokae_demo::halfspace;
using method02::Json;using method02::State;using method02::Clock;using method02::seconds;
using method02::read_json;using method02::write_json;using method02::compile;
using method02::collision_config;using method02::load_states;using shua::core::CompiledModel;
class Field {
 public:
  explicit Field(const std::filesystem::path&);
  Json metadata;std::shared_ptr<const H::CompiledTree> program;std::unique_ptr<H::SmoothTree> smooth;
  bool trusted_query_arithmetic=false;
  double value_offset_m=0;
  struct Workspace {std::vector<double> value;std::vector<H::ValueGradient> gradient;};
  Workspace workspace()const{return {smooth->makeValueWorkspace(),smooth->makeGradientWorkspace()};}
  double value(const float*,Workspace&)const;
  H::ValueGradient gradient(const float*,Workspace&)const;
  double checked_value(const H::Vec3& p,std::vector<double>& work)const {
    return smooth->evaluate(p,work)+value_offset_m;
  }
  H::ValueGradient checked_gradient(const H::Vec3& p,std::vector<H::ValueGradient>& work)const {
    auto result=smooth->evaluateWithGradient(p,work);
    result.value+=value_offset_m;return result;
  }
};
int construct(const Json&);
int construct_compressed(const Json&);
Json analytic_tests();
int benchmark(const Json&);
int verify(const Json&);
int query_points(const Json&);
int calibrate(const Json&);
}
