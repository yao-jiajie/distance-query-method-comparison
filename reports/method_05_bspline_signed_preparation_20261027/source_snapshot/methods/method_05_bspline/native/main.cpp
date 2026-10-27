#include "bspline.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>
#include <thread>
#include <mutex>

using Json=nlohmann::json;
using namespace method05;
namespace {
Json read(const std::filesystem::path& p){std::ifstream f(p);Json j;if(!f || !(f>>j))throw std::runtime_error("Cannot read request/metadata");return j;}
void save(const std::filesystem::path& p,const Json& j){std::ofstream f(p);f.exceptions(std::ios::badbit|std::ios::failbit);f<<j.dump(2)<<'\n';}
double since(std::chrono::steady_clock::time_point t){return std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();}
Json policy_json(const Policy& p){return {{"resolution_m",p.h},{"cap_m",p.cap},{"cover_radius_m",p.cover},
  {"interpolation_correction_m",p.correction},{"numerical_guard_m",p.guard},{"squared_limit",p.squared_limit},{"source_halo_cells",p.halo}};}
}
int main(int argc,char** argv) {
 try {
  if(argc!=3)throw std::invalid_argument("Usage: bspline_tool build|query request.json");
  const auto q=read(argv[2]);const std::filesystem::path out=q.at("output_directory").get<std::string>();
  const std::string mode=argv[1];const auto started=std::chrono::steady_clock::now();
  if(mode=="build") {
    Policy p(q.at("resolution_m"),q.at("cap_m"));Box b{q.at("control_lower").get<Key>(),q.at("control_upper_exclusive").get<Key>()};
    // Only the explicit complete-domain entry may exceed the profile size.
    const bool profile=q.value("build_profile",false);
    const bool full=q.value("whole_dataset_field",false);
    if(full && profile)throw std::invalid_argument("Full field and bounded profile are exclusive");
    const auto max_output=q.value("max_output_bytes",std::size_t{2147483648});
    if(cells(b)>(full?max_output/sizeof(double):(profile?67108864u:65536u)))
      throw std::invalid_argument("Control count exceeds requested build scope/output budget");
    const auto source_start=std::chrono::steady_clock::now();auto occupied=Occupancy::load(q.at("occupancy_directory").get<std::string>());
    const auto loading=since(source_start);BuildOptions o;o.workers=q.value("threads",8u);
    o.max_workspace_bytes=q.value("max_workspace_bytes",std::size_t{1342177280});
    o.max_output_bytes=q.value("max_output_bytes",std::size_t{2147483648});
    auto stats=build(occupied,p,b,out/"controls.float64.partial",o);
    std::filesystem::rename(out/"controls.float64.partial",out/"controls.float64.bin");
    auto meta=policy_json(p);meta.update({{"complete",true},{"field_kind","static_distance_bspline_lower_bound"},
      {"dtype","float64"},{"axis_order","z,y,x; x contiguous"},{"data_file","controls.float64.bin"},
      {"control_lower",b.lower},{"control_upper_exclusive",b.upper},{"control_count",stats.controls},
      {"field_bytes",stats.controls*8},{"threads",o.workers},{"whole_dataset_field",full},
      {"construction_scope",full?"whole_dataset_controls":profile?"bounded_build_profile":"bounded_smoke"},
      {"source_occupied_count",occupied.occupied_count()},{"compressed_occupancy_storage_bytes",occupied.storage_bytes()},
      {"source_loading_seconds",loading},{"mesh_to_occupancy_seconds_this_run",0},
      {"tiles",stats.tiles},{"empty_tiles",stats.empty_tiles},{"solid_tiles",stats.solid_tiles},
      {"distance_bytes_per_cell",stats.distance_bytes_per_cell},
      {"peak_workspace_payload_bytes",stats.peak_workspace_bytes},{"edt_cells",stats.edt_cells},
      {"edt_axis_cells",stats.edt_axis_cells},{"visited_regions",stats.visited_regions},
      {"occupancy_paint_seconds",stats.occupancy_paint_seconds},{"distance_transform_seconds",stats.distance_transform_seconds},
      {"coefficient_write_seconds",stats.coefficient_write_seconds},{"control_build_seconds",stats.total_seconds},
      {"preparation_seconds_native",since(started)},{"error_validation_performed",false},
      {"numeric_scope","Original center-distance controls, cap and constant corrections; no prefilter, no nearest-source labels"},
      {"bound_scope","Ideal lower bound relative to closed occupied voxel union; not signed Euclidean penetration depth or a mesh error certificate"}});
    save(out/"field.unsealed.json",meta);std::cout<<Json({{"phase",full?"complete_domain_controls_complete":"bounded_controls_complete"},{"controls",stats.controls}}).dump()<<std::endl;
  } else if(mode=="query") {
    const std::filesystem::path field=q.at("field_metadata").get<std::string>();const auto m=read(field);
    const bool signed_samples=m.at("field_kind")=="static_signed_distance_bspline";
    if((!signed_samples && m.at("field_kind")!="static_distance_bspline_lower_bound") || !m.at("complete").get<bool>() || m.at("dtype")!="float64" ||
       m.at("axis_order")!="z,y,x; x contiguous" || m.at("data_file")!="controls.float64.bin")
      throw std::invalid_argument("Wrong coefficient field kind");
    if(signed_samples && (m.at("cover_radius_m")!=0 || m.at("interpolation_correction_m")!=0 || m.at("negative_distance_truncated")!=false))
      throw std::invalid_argument("Signed distance samples must have zero occupancy corrections and untruncated negative distances");
    Policy p(m.at("resolution_m"),m.at("cap_m"),signed_samples);Box b{m.at("control_lower").get<Key>(),m.at("control_upper_exclusive").get<Key>()};
    Field f(p,b,field.parent_path()/m.at("data_file").get<std::string>());
    const std::filesystem::path input=q.at("query_points_binary").get<std::string>();const auto bytes=std::filesystem::file_size(input);
    if(!bytes || bytes%24 || bytes/24>65536)throw std::invalid_argument("Bounded point input must contain 1..65536 FP64 xyz rows");
    std::vector<Point> points(bytes/24);std::ifstream stream(input,std::ios::binary);
    if(bytes && !stream.read(reinterpret_cast<char*>(points.data()),bytes))throw std::runtime_error("Cannot read points");
    std::vector<std::array<double,4>> result(points.size());std::exception_ptr error;std::mutex mutex;
    const auto t=std::chrono::steady_clock::now();std::vector<std::thread> workers;
    if(q.value("threads",8)!=8)throw std::invalid_argument("Optimization point interface uses eight outer workers");
    try {for(unsigned lane=0;lane<8;++lane)workers.emplace_back([&,lane] {
      try {
        QueryCache cache;std::vector<Point> batch;std::vector<double> values;
        const auto begin=points.size()*lane/8,end=points.size()*(lane+1)/8;
        for(auto first=begin;first<end;first+=1024) {
          const auto stop=std::min(end,first+1024);batch.assign(points.begin()+first,points.begin()+stop);
          f.values(batch,values,cache,true);
          for(std::size_t i=0;i<batch.size();++i) {
            const auto s=f.prepared_sample(batch[i],i,cache);result[first+i]={values[i],s.gradient[0],s.gradient[1],s.gradient[2]};
          }
        }
      }catch(...){std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();}
    });}catch(...){for(auto& w:workers)w.join();throw;}
    for(auto& w:workers)w.join();
    if(error)std::rethrow_exception(error);
    const auto query=since(t);
    std::ofstream data(out/"function_values_gradients.float64.bin",std::ios::binary);data.exceptions(std::ios::badbit|std::ios::failbit);
    data.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(result[0]));data.close();
    save(out/"point_query.json",{{"complete",true},{"points",points.size()},{"threads",8},{"query_wall_seconds",query},
      {"gradient_scope","Raw analytic derivative of the same cubic B-spline field"},{"unknown",0},{"whole_dataset_evaluation",false}});
  } else throw std::invalid_argument("Unknown method05 mode");
  return 0;
 }catch(const std::exception& e){std::cerr<<"Method05: "<<e.what()<<'\n';return 1;}
}
