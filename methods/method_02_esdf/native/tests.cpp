#include "adapter.h"
#include <cmath>
#include <thread>
#include <mutex>
#include <unistd.h>

namespace method02 {
namespace {
void near(double actual,double expected,double tolerance) {
  if(!std::isfinite(actual) || std::abs(actual-expected)>tolerance)throw std::runtime_error("SHUA analytic distance mismatch");
}
CompiledModel test_model(bool environment) {
  KinematicsDescription kin;CollisionDescription col;
  const int bodies=environment ? 1 : 2;
  for(int i=0;i<bodies;++i) {
    shua_body_v1 b{};b.id=i;b.link_id=i;b.node=-1;const auto identity=Identity();std::copy(identity.begin(),identity.end(),b.transform);col.bodies.push_back(b);
  }
  for(int i=0;i<(environment?9:2);++i) {
    shua_sphere_v1 s{};s.id=i;s.body=environment ? 0 : i;s.radius=environment ? .01f : (i==0 ? .03f : .05f);col.spheres.push_back(s);
  }
  shua_pair_v1 p{};p.id=0;p.map_id=environment ? 0 : -1;p.body_a=0;p.body_b=environment ? -1 : 1;p.kind=environment ? 1 : 0;p.category=environment ? 0 : 1;col.pairs.push_back(p);
  return CompileModel(kin,col);
}
}
Json analytic_tests() {
  const auto directory=std::filesystem::temp_directory_path()/("distance-query-esdf-test-"+std::to_string(getpid()));
  std::filesystem::create_directory(directory);
  std::vector<float> plane(64);
  for(int z=0;z<4;++z)for(int y=0;y<4;++y)for(int x=0;x<4;++x)plane[z*16+y*4+x]=float(x-1);
  {std::ofstream data(directory/"field.bin",std::ios::binary);data.write(reinterpret_cast<const char*>(plane.data()),plane.size()*sizeof(float));}
  write_json(directory/"field.json",{{"complete",true},{"dtype","float32"},{"axis_order","z,y,x; x contiguous"},{"data_file","field.bin"},{"field_bytes",256},
    {"dims_xyz",{4,4,4}},{"origin_m",{-1.,-1.,-1.}},{"resolution_m",1.}});
  Json cases=Json::array();
  {
    Field field(directory/"field.json");auto env=test_model(true);Context direct(env,&field,false),nearest(env,&field,true);
    auto cfg=collision_config(.012,.001);std::vector<float> xyz(27,0.f);
    for(double x:{.2,.02201,.02199,.01,-.2}) {
      for(int i=0;i<9;++i)xyz[3*i]=float(x+.03*i);
      const auto a=direct.query(xyz,cfg),b=nearest.query(xyz,cfg);
      near(a.minimum_distance,double(float(x))-.01,2e-7);
      if(a.minimum_distance!=b.minimum_distance || a.distance_witness.sphere_a!=b.distance_witness.sphere_a)throw std::runtime_error("Nearest filter changed exact SHUA result");
      double gradient[3];float value;if(!field.sample(xyz.data(),.01f,value,gradient))throw std::runtime_error("Valid field sample rejected");
      near(gradient[0],1.,1e-7);near(gradient[1],0.,1e-7);near(gradient[2],0.,1e-7);
      cases.push_back({{"name","FP32_plane_trilinear_AVX2_nearest_filter"},{"x",x},{"distance_m",a.minimum_distance}});
    }
    for(int i=0;i<9;++i)xyz[3*i]=.2f+.03f*i;
    xyz[0]=-2.;const auto outside=direct.query(xyz,cfg);
    if(outside.status!=2 || outside.coverage_complete)throw std::runtime_error("Out-of-domain map lookup must be Unknown");
    cases.push_back({{"name","outside_map_is_unknown"},{"passed",true}});
    std::vector<std::thread> workers;std::mutex mutex;std::exception_ptr failure;
    for(int lane=0;lane<8;++lane)workers.emplace_back([&,lane]{try {
      Context context(env,&field,lane%2);std::vector<float> points(27,0.f);for(int i=0;i<9;++i)points[3*i]=.2f+.03f*i;
      for(int i=0;i<16;++i)near(context.query(points,cfg).minimum_distance,.19,2e-7);
    }catch(...){std::lock_guard<std::mutex> lock(mutex);if(!failure)failure=std::current_exception();}});
    for(auto& t:workers)t.join();
    if(failure)std::rethrow_exception(failure);
    cases.push_back({{"name","eight_contexts_share_immutable_model_and_map"},{"passed",true}});
  }
  {
    auto model=test_model(false);Context self(model);auto cfg=collision_config(.012,.001);
    for(float x:{.2f,.08101f,.08099f,.08f,.04f,.001f,0.f}) {
      std::vector<float> xyz{0.f,0.f,0.f,x,0.f,0.f};const auto r=self.query(xyz,cfg);
      near(r.minimum_distance,double(x)-.08,2e-7);cases.push_back({{"name","sphere_self_positive_contact_overlap_concentric"},{"x",x},{"distance_m",r.minimum_distance}});
    }
    std::vector<float> xyz{0.f,0.f,0.f,.1f,.04f,.03f};
    near(self.query(xyz,cfg).minimum_distance,std::sqrt(.1*.1+.04*.04+.03*.03)-.08,2e-7);
    cases.push_back({{"name","nonaxis_sphere_self_analytic"},{"passed",true}});
  }
  std::filesystem::remove_all(directory);
  return {{"passed",true},{"cases",cases},{"scope","Linux GCC port analytic kernels, filters, Unknown propagation and shared-map concurrency; no timed single-thread benchmark"}};
}
} // namespace method02
