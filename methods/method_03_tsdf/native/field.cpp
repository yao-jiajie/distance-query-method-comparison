#include "tsdf.h"
#include <esdf/sample.hpp>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace method03 {
Field::Field(const std::filesystem::path& path):metadata(read_json(path)) {
  if(!metadata.at("complete").get<bool>() || metadata.at("dtype")!="float32" ||
     metadata.at("axis_order")!="z,y,x; x contiguous" || metadata.at("value_units")!="normalized_tsdf")
    throw std::runtime_error("Expected completed normalized TSDF");
  const float mu=metadata.at("truncation_m").get<float>();
  if(!std::isfinite(mu)||mu<=0)throw std::runtime_error("Invalid TSDF truncation");
  const auto dims=metadata.at("dims_xyz").get<std::array<std::uint64_t,3>>();
  std::uint64_t nodes=1;
  for(auto size:dims){if(size<2 || size>INT32_MAX || nodes>uint64_t(INT32_MAX)/size)throw std::runtime_error("Unsupported grid dimensions");nodes*=size;}
  bytes_=metadata.at("field_bytes");
  if(nodes*sizeof(float)!=bytes_)throw std::runtime_error("TSDF shape/byte mismatch");
  const auto file=path.parent_path()/metadata.at("data_file").get<std::string>();
  if(std::filesystem::file_size(file)!=bytes_)throw std::runtime_error("TSDF byte count changed");
  // Allocate before opening the map so an allocation exception leaks no FD.
  const auto begin=Clock::now();decoded_.resize(nodes);
  fd_=open(file.c_str(),O_RDONLY);if(fd_<0)throw std::runtime_error("Cannot open TSDF");
  mapping_=mmap(nullptr,bytes_,PROT_READ,MAP_SHARED,fd_,0);
  if(mapping_==MAP_FAILED){close(fd_);fd_=-1;throw std::runtime_error("Cannot mmap TSDF");}
  try {
    const auto* raw=static_cast<const float*>(mapping_);std::uint64_t positive=0;
    for(std::size_t i=0;i<nodes;++i){
      if(!std::isfinite(raw[i])||std::abs(raw[i])>1.f)throw std::runtime_error("Invalid normalized TSDF value");
      decoded_[i]=raw[i]*mu;negative_nodes_+=raw[i]<=-1.f;positive+=raw[i]>=1.f;
    }
    if(positive!=metadata.at("positive_saturated_nodes").get<std::uint64_t>() ||
       negative_nodes_!=metadata.at("negative_saturated_nodes").get<std::uint64_t>())throw std::runtime_error("TSDF saturation inventory changed");
    description.id=0;description.values=decoded_.data();description.value_count=nodes;
    description.nx=dims[0];description.ny=dims[1];description.nz=dims[2];
    for(int i=0;i<3;++i){description.origin[i]=metadata.at("origin_m")[i].get<float>();if(!std::isfinite(description.origin[i]))throw std::runtime_error("Invalid origin");}
    description.resolution=metadata.at("resolution_m").get<float>();
    if(!std::isfinite(description.resolution)||description.resolution<=0)throw std::runtime_error("Invalid grid spacing");
    sampler_=std::make_unique<shua::detail::Map>(description);
    decode_seconds=seconds(begin,Clock::now());
  }catch(...){munmap(mapping_,bytes_);mapping_=nullptr;close(fd_);fd_=-1;throw;}
}
Field::~Field(){sampler_.reset();if(mapping_ && mapping_!=MAP_FAILED)munmap(mapping_,bytes_);if(fd_>=0)close(fd_);}
bool Field::sample(const float* p,float radius,float& distance,double* gradient)const {
  return shua::detail::sample(*sampler_,p,radius,distance,gradient);
}
unsigned Field::cell_flags(const float* p)const {
  const int dims[]={description.nx,description.ny,description.nz};int xyz[3];
  for(int d=0;d<3;++d){
    const float max=description.origin[d]+float(dims[d]-1)*description.resolution;
    if(!(p[d]>=description.origin[d] && p[d]<=max))return 1;
    const float v=std::clamp((p[d]-description.origin[d])/description.resolution,0.f,float(dims[d]-1));
    xyz[d]=std::min(int(v),dims[d]-2);
  }
  const std::size_t sy=description.nx,sz=sy*description.ny,base=xyz[2]*sz+xyz[1]*sy+xyz[0];
  const auto* raw=static_cast<const float*>(mapping_);unsigned flags=0;
  for(int z=0;z<2;++z)for(int y=0;y<2;++y)for(int x=0;x<2;++x){
    const auto v=raw[base+x+y*sy+z*sz];if(v>=1.f)flags|=2;if(v<=-1.f)flags|=4;
  }
  return flags;
}
EnvironmentContext::EnvironmentContext(const CompiledModel& model,const Field& field,bool nearest){
  Check(shua_v1_context_create(model.NativeHandle(),&field.description,1,1,&native));
  try{Check(shua_v1_context_set_nearest_filter(native,nearest));}catch(...){shua_v1_context_destroy(native);native=nullptr;throw;}
}
EnvironmentContext::~EnvironmentContext(){if(native)shua_v1_context_destroy(native);}
shua_result_v1 EnvironmentContext::query(const std::vector<float>& centers,const shua_config_v1& config){
  shua_result_v1 r{};Check(shua_v1_query_centers(native,centers.data(),centers.size()/3,&config,&r,nullptr,0));return r;
}
unsigned band_flags(const Field& field,const std::vector<float>& centers,const std::vector<std::size_t>& eligible,std::size_t winner){
  unsigned flags=field.cell_flags(centers.data()+3*winner);
  if(field.negative_clipping_present())for(auto i:eligible)flags|=field.cell_flags(centers.data()+3*i)&5u;
  return flags;
}
} // namespace method03
