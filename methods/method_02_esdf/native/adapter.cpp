#include "adapter.h"
#include <esdf/sample.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace method02 {
Json read_json(const std::filesystem::path& path) {
  std::ifstream stream(path);if(!stream)throw std::runtime_error("Cannot read "+path.string());
  return Json::parse(stream);
}
void write_json(const std::filesystem::path& path,const Json& value) {
  auto temp=path;temp+=".tmp";
  std::ofstream out(temp);out.exceptions(std::ios::failbit|std::ios::badbit);
  out<<value.dump(2)<<'\n';out.close();std::filesystem::rename(temp,path);
}
Pose pose(const Json& data) {
  Pose out{};for(int i=0;i<4;++i)for(int j=0;j<4;++j)out[4*i+j]=data.at(i).at(j);
  return out;
}
CompiledModel compile(const Json& model,const std::string& channel) {
  KinematicsDescription kin;kin.dof=6;kin.base=pose(model.at("base"));
  for(const auto& row:model.at("nodes")) {
    shua_node_v1 n{};n.id=row.at("id");n.parent=row.at("parent");n.kind=row.at("kind");n.q_index=row.at("q_index");
    auto home=pose(row.at("home"));std::copy(home.begin(),home.end(),n.home);
    for(int i=0;i<6;++i)n.twist[i]=row.at("twist").at(i);
    kin.nodes.push_back(n);
  }
  CollisionDescription col;
  for(const auto& row:model.at("bodies")) {
    shua_body_v1 b{};b.id=row.at("id");b.robot_id=0;b.link_id=b.id;b.node=row.at("node");
    auto frame=pose(row.at("transform"));std::copy(frame.begin(),frame.end(),b.transform);
    col.bodies.push_back(b);
  }
  for(const auto& row:model.at("spheres")) {
    shua_sphere_v1 s{};s.id=row.at("id");s.body=row.at("body");s.radius=row.at("radius_m").get<float>();
    for(int i=0;i<3;++i)s.center[i]=row.at("center_m").at(i);
    col.spheres.push_back(s);
  }
  for(const auto& row:model.at("pairs")) {
    if(channel=="none" || (channel=="environment" && row.at("kind")==0) || (channel=="self" && row.at("kind")==1))continue;
    shua_pair_v1 p{};p.id=row.at("id");p.map_id=row.at("map_id");p.body_a=row.at("body_a");p.body_b=row.at("body_b");p.kind=row.at("kind");p.category=row.at("category");
    col.pairs.push_back(p);
  }
  return CompileModel(kin,col);
}
shua_config_v1 collision_config(double em,double sm) {
  shua_config_v1 c{};c.abi_version=1;c.struct_size=sizeof(c);
  c.calculate_collision=1;c.calculate_self_collision=1;c.calculate_distance=1;
  c.calculate_contacts=0;c.num_max_contacts=0;c.distance_threshold=em;c.self_distance_threshold=sm;
  c.compute_distance_early_exit=0;return c;
}
std::vector<State> load_states(const std::filesystem::path& path,std::size_t count) {
  if(count==0 || count>963979 || std::filesystem::file_size(path)!=count*sizeof(State))throw std::runtime_error("Wrong joint-state binary size");
  std::vector<State> out(count);std::ifstream in(path,std::ios::binary);in.exceptions(std::ios::failbit|std::ios::badbit);
  in.read(reinterpret_cast<char*>(out.data()),out.size()*sizeof(State));
  for(const auto& q:out)for(double x:q)if(!std::isfinite(x))throw std::runtime_error("Nonfinite joint input");
  return out;
}
Field::Field(const std::filesystem::path& path):metadata(read_json(path)) {
  if(!metadata.at("complete").get<bool>() || metadata.at("dtype")!="float32" || metadata.at("axis_order")!="z,y,x; x contiguous")throw std::runtime_error("Unsupported or incomplete map");
  auto file=path.parent_path()/metadata.at("data_file").get<std::string>();
  bytes_=metadata.at("field_bytes");
  if(std::filesystem::file_size(file)!=bytes_)throw std::runtime_error("Wrong map file size");
  fd_=open(file.c_str(),O_RDONLY);if(fd_<0)throw std::runtime_error("Cannot open map");
  mapping_=mmap(nullptr,bytes_,PROT_READ,MAP_SHARED,fd_,0);
  if(mapping_==MAP_FAILED){close(fd_);throw std::runtime_error("Cannot mmap field");}
  description.id=0;description.values=static_cast<const float*>(mapping_);description.value_count=bytes_/sizeof(float);
  description.nx=metadata.at("dims_xyz")[0];description.ny=metadata.at("dims_xyz")[1];description.nz=metadata.at("dims_xyz")[2];
  for(int i=0;i<3;++i)description.origin[i]=metadata.at("origin_m")[i].get<float>();
  description.resolution=metadata.at("resolution_m").get<float>();
  if(uint64_t(description.nx)*description.ny*description.nz!=description.value_count)throw std::runtime_error("Map dimension mismatch");
  sampler_=std::make_unique<shua::detail::Map>(description);
}
Field::~Field(){sampler_.reset();if(mapping_ && mapping_!=MAP_FAILED)munmap(mapping_,bytes_);if(fd_>=0)close(fd_);}
bool Field::sample(const float* center,float radius,float& distance,double* gradient)const {
  return shua::detail::sample(*sampler_,center,radius,distance,gradient);
}
Context::Context(const CompiledModel& model,const Field* field,bool nearest) {
  Check(shua_v1_context_create(model.NativeHandle(),field ? &field->description : nullptr,field ? 1 : 0,1,&native));
  try{Check(shua_v1_context_set_nearest_filter(native,nearest ? 1 : 0));}catch(...){shua_v1_context_destroy(native);native=nullptr;throw;}
}
Context::~Context(){if(native)shua_v1_context_destroy(native);}
void Context::centers(const State& q,std::vector<float>& out){Check(shua_v1_sphere_centers(native,q.data(),6,out.data(),out.size()/3));}
shua_result_v1 Context::query(const std::vector<float>& centers,const shua_config_v1& config) {
  shua_result_v1 r{};Check(shua_v1_query_centers(native,centers.data(),centers.size()/3,&config,&r,nullptr,0));return r;
}
} // namespace method02
