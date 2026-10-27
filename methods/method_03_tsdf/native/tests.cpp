#include "tsdf.h"
#include <algorithm>
#include <cmath>
#include <unistd.h>

namespace method03 {
namespace {
void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
void near(double a,double b,double tol){require(std::isfinite(a)&&std::abs(a-b)<=tol,"TSDF analytic numerical mismatch");}
CompiledModel model(){
  shua::core::KinematicsDescription kin;shua::core::CollisionDescription col;
  shua_body_v1 b{};b.id=0;b.node=-1;auto identity=shua::core::Identity();std::copy(identity.begin(),identity.end(),b.transform);col.bodies.push_back(b);
  for(int i=0;i<9;++i){shua_sphere_v1 s{};s.id=i;s.body=0;s.radius=.003f;col.spheres.push_back(s);}
  shua_pair_v1 p{};p.id=0;p.kind=1;p.body_a=0;p.body_b=-1;p.map_id=0;col.pairs.push_back(p);
  return shua::core::CompileModel(kin,col);
}
}
Json analytic_tests(){
  const auto directory=std::filesystem::temp_directory_path()/("distance-tsdf-test-"+std::to_string(getpid()));
  std::filesystem::create_directory(directory);Json cases=Json::array();
  const float mu=.02f,h=.01f;std::vector<float> values(13*3*3);std::uint64_t positive=0,negative=0;
  for(int z=0;z<3;++z)for(int y=0;y<3;++y)for(int x=0;x<13;++x){auto v=std::clamp((float(x)*h-.06f)/mu,-1.f,1.f);values[(z*3+y)*13+x]=v;positive+=v>=1;negative+=v<=-1;}
  {std::ofstream f(directory/"field.bin",std::ios::binary);f.write(reinterpret_cast<const char*>(values.data()),values.size()*4);}
  write_json(directory/"field.json",{{"complete",true},{"dtype","float32"},{"value_units","normalized_tsdf"},{"axis_order","z,y,x; x contiguous"},
    {"data_file","field.bin"},{"field_bytes",values.size()*4},{"dims_xyz",{13,3,3}},{"origin_m",{-.06,-.01,-.01}},{"resolution_m",h},
    {"truncation_m",mu},{"positive_saturated_nodes",positive},{"negative_saturated_nodes",negative}});
  {
    Field field(directory/"field.json");std::vector<float> xyz(27,0.f);std::vector<std::size_t> eligible{0,1,2,3,4,5,6,7,8};
    auto compiled=model();EnvironmentContext direct(compiled,field,false),nearest(compiled,field,true);auto cfg=collision_config(.012,.001);
    for(float x:{.0151f,.0149f,.005f,-.005f}){
      for(int i=0;i<9;++i)xyz[3*i]=x;
      const auto a=direct.query(xyz,cfg),b=nearest.query(xyz,cfg);near(a.minimum_distance,double(x)-.003,2e-8);
      require(a.minimum_distance==b.minimum_distance,"Nearest filter changed TSDF distance");
      double gradient[3];float d;require(field.sample(xyz.data(),.003f,d,gradient),"Valid sample rejected");near(gradient[0],1.,2e-6);
      // Threshold-side distances are valid numerically; cells touching the band
      // endpoint are conservatively rejected by the completeness check.
      cases.push_back({{"name","normalized_metre_decode_and_threshold"},{"x",x},{"distance_m",a.minimum_distance}});
    }
    std::fill(xyz.begin(),xyz.end(),0.f);for(int i=0;i<9;++i)xyz[3*i]=.005f;
    require(band_flags(field,xyz,eligible,0)==0,"In-band centers rejected");
    xyz[0]=.04f;require(band_flags(field,xyz,eligible,0)&2,"Positive saturation not detected");
    xyz[0]=.005f;xyz[3]=-.04f;require(band_flags(field,xyz,eligible,0)&4,"Hidden negative saturation not detected");
    xyz[3]=.04f;require(band_flags(field,xyz,eligible,0)==0,"Positive clipped loser invalidated unclipped winner");
    xyz[0]=1.f;require(band_flags(field,xyz,eligible,0)&1,"Outside map not rejected");
    for(const char* name:{"positive_saturation_is_incomplete","negative_clipped_loser_scanned","positive_clipped_loser_is_lower_bound","out_of_map_unknown"})cases.push_back({{"name",name},{"passed",true}});
  }
  std::filesystem::remove_all(directory);
  return {{"passed",true},{"cases",cases},{"scope","TSDF normalization units, threshold sides, nearest filter, clipping completeness and map coverage; no performance claim"}};
}
} // namespace method03
