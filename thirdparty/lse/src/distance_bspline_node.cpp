#include <rokae_demo/distance_bspline_cli.hpp>
#include "distance_bspline_cli_common.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace rokae_demo::distance_cli
{
namespace fs=std::filesystem;
double ms(Clock::time_point start)
{ return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }
double number(const std::string& s)
{
  std::size_t parsed=0; const double result=std::stod(s,&parsed);
  if(parsed!=s.size() || !std::isfinite(result)) throw std::invalid_argument("Expected a finite number: "+s);
  return result;
}
std::size_t count(const std::string& s)
{
  if(s.empty() || s.find_first_not_of("0123456789")!=std::string::npos) throw std::invalid_argument("Invalid positive count");
  std::size_t parsed=0; const auto result=std::stoull(s,&parsed);
  if(parsed!=s.size() || !result || result>std::numeric_limits<std::size_t>::max()) throw std::invalid_argument("Invalid positive count");
  return static_cast<std::size_t>(result);
}
bool boolean(const std::string& s)
{
  if(s!="true" && s!="false") throw std::invalid_argument("Expected true or false");
  return s=="true";
}
std::vector<double> list(const std::string& text)
{
  std::vector<double> result; std::istringstream input(text); std::string item;
  while(std::getline(input,item,',')) result.push_back(number(item));
  if(result.empty() || text.back()==',') throw std::invalid_argument("Invalid comma-separated list");
  return result;
}
Eigen::VectorXd configuration(const std::vector<double>& q,std::size_t dof)
{
  if(q.size()!=dof) throw std::invalid_argument("Joint configuration has wrong dimension");
  return Eigen::Map<const Eigen::VectorXd>(q.data(),static_cast<Eigen::Index>(q.size()));
}
void usage(const char* name,bool static_scene)
{
  std::cerr<<"Usage: "<<name<<" robot.urdf environment.xyz output.json --q q1,q2,... [options]\n"
      <<"  --voxel-size METERS (default 0.01)\n"
      <<"  --distance-cap METERS (default 0.2; one environment field for all spheres)\n"
      <<"  --margin METERS (default 0; subtracted after field query)\n"
      <<"  --link-clearance-error METERS (default 0.001)\n"
      <<"  --link-clearance-alpha 1/M (alternative to error)\n"
      <<"  --query-workers COUNT (default min(6, hardware concurrency))\n"
      <<"  --spatial-hessian true|false (default false)\n"
      <<"  --field-from-base x,y,z,roll,pitch,yaw\n"
      <<"  --profile-query true|false (default false)\n"
      <<(static_scene ? "  --stream true|false (fixed cloud, output -; stdin q<TAB>output; --q optional)\n"
                     : "  --stream true|false (cloud/output must be -; stdin cloud<TAB>output[<TAB>q])\n")
      <<(static_scene ? "  Scene is built once at startup; only joint configurations change.\n"
                     : "  --reuse-environment true|false (default true; false rebuilds every stream frame)\n")
      <<"  --max-distance-blocks COUNT (default 8192)\n"
      <<"  --max-distance-sources COUNT (default 2000000)\n"
      <<"  --max-distance-control-work COUNT (default 16000000)\n"
      <<"  --max-distance-block-visits COUNT (default 2000000)\n"
      <<"  --distance-full-build auto|sparse|edt (default auto; exact FH when compact)\n"
      <<"  --max-distance-dense-cells COUNT (default 2000000)\n"
      <<"  --distance-storage full|query (default full; query computes needed controls)\n"
      <<"  --distance-full-query direct|cached|simd (static default simd; snapshot default direct)\n"
      <<"  --max-distance-read-directory-slots COUNT (default 131072; 0 forces sparse)\n"
      <<"  --distance-full-refresh full|rows|sliding (default full)\n"
      <<"  --distance-full-simd-order contiguous|compact|density (default compact)\n"
      <<"  --distance-full-history COUNT (default 1, includes current stencil; range 1..32)\n"
      <<"  --distance-query-cache rolling|retain (default "<<(static_scene ? "retain" : "rolling")<<")\n"
      <<"  --distance-query-serial-threshold COUNT (default 128; 0 always uses the pool)\n"
      <<"  --distance-sphere-serial-threshold COUNT (default 64; 0 always uses the pool)\n"
      <<"  --max-distance-query-cache-controls COUNT (default 65536)\n"
      <<"  --distance-workers COUNT (default query-workers; maximum 64)\n"
      <<"  --distance-leaf-size COUNT (default 16; range 4..256)\n"
      <<"  --field-backend distance (optional, for occupancy_bspline_node dispatch)\n";
}
Options parse(int argc,char** argv,bool static_scene)
{
  if(argc<4) throw std::invalid_argument("Expected URDF, XYZ cloud and JSON output");
  Options o; o.urdf=argv[1]; o.cloud=argv[2]; o.output=argv[3];
  if(static_scene) o.field.query_cache_policy=DistanceBSplineCachePolicy::Retain;
  if(static_scene) o.barrier.full_query_mode=DistanceFullQueryMode::SIMD;
  o.barrier.max_smoothing_error=.001;
  o.barrier.workers=std::min(6u,std::max(1u,std::thread::hardware_concurrency()));
  std::set<std::string> seen;
  for(int i=4; i<argc; i+=2)
  {
    if(i+1==argc) throw std::invalid_argument("Missing option value");
    const std::string flag=argv[i],value=argv[i+1];
    if(!seen.insert(flag).second) throw std::invalid_argument("Repeated option: "+flag);
    if(flag=="--q") o.q=list(value);
    else if(flag=="--voxel-size") o.h=number(value);
    else if(flag=="--distance-cap") o.field.cap_m=number(value);
    else if(flag=="--margin") o.barrier.margin=number(value);
    else if(flag=="--link-clearance-error") o.barrier.max_smoothing_error=number(value);
    else if(flag=="--link-clearance-alpha") o.barrier.alpha=number(value);
    else if(flag=="--query-workers") o.barrier.workers=count(value);
    else if(flag=="--spatial-hessian") o.barrier.spatial_hessian=boolean(value);
    else if(flag=="--profile-query") o.profile=boolean(value);
    else if(flag=="--stream") o.stream=boolean(value);
    else if(flag=="--reuse-environment") o.reuse=boolean(value);
    else if(flag=="--max-distance-blocks") o.field.max_blocks=count(value);
    else if(flag=="--max-distance-sources") o.field.max_sources=count(value);
    else if(flag=="--max-distance-control-work") o.field.max_control_work=count(value);
    else if(flag=="--max-distance-block-visits") o.field.max_candidate_block_visits=count(value);
    else if(flag=="--max-distance-dense-cells") o.field.max_dense_cells=count(value);
    else if(flag=="--max-distance-query-cache-controls") o.field.max_query_cache_controls=count(value);
    else if(flag=="--max-distance-read-directory-slots") o.field.max_read_directory_slots=value=="0" ? 0 : count(value);
    else if(flag=="--distance-full-history") o.field.full_stencil_history=count(value);
    else if(flag=="--distance-full-refresh")
    {
      if(value=="full") o.field.full_refresh=DistanceFullRefresh::Full;
      else if(value=="rows") o.field.full_refresh=DistanceFullRefresh::Rows;
      else if(value=="sliding") o.field.full_refresh=DistanceFullRefresh::Sliding;
      else throw std::invalid_argument("Expected distance-full-refresh full, rows or sliding");
    }
    else if(flag=="--distance-full-simd-order")
    {
      if(value=="contiguous") o.field.full_simd_order=DistanceFullSIMDOrder::Contiguous;
      else if(value=="compact") o.field.full_simd_order=DistanceFullSIMDOrder::Compact;
      else if(value=="density") o.field.full_simd_order=DistanceFullSIMDOrder::Density;
      else throw std::invalid_argument("Expected distance-full-simd-order contiguous, compact or density");
    }
    else if(flag=="--distance-full-query")
    {
      if(value=="direct") o.barrier.full_query_mode=DistanceFullQueryMode::Direct;
      else if(value=="cached") o.barrier.full_query_mode=DistanceFullQueryMode::Cached;
      else if(value=="simd") o.barrier.full_query_mode=DistanceFullQueryMode::SIMD;
      else throw std::invalid_argument("Expected distance-full-query direct, cached or simd");
    }
    else if(flag=="--distance-query-serial-threshold") o.field.query_serial_threshold=value=="0" ? 0 : count(value);
    else if(flag=="--distance-sphere-serial-threshold") o.barrier.serial_query_threshold=value=="0" ? 0 : count(value);
    else if(flag=="--distance-workers") o.field.workers=count(value);
    else if(flag=="--distance-leaf-size") o.field.nearest_leaf_size=count(value);
    else if(flag=="--distance-storage")
    {
      if(value!="full" && value!="query") throw std::invalid_argument("Expected distance-storage full or query");
      o.field.query_only=value=="query";
    }
    else if(flag=="--distance-query-cache")
    {
      if(value=="rolling") o.field.query_cache_policy=rokae_demo::DistanceBSplineCachePolicy::Rolling;
      else if(value=="retain") o.field.query_cache_policy=rokae_demo::DistanceBSplineCachePolicy::Retain;
      else throw std::invalid_argument("Expected distance-query-cache rolling or retain");
    }
    else if(flag=="--distance-full-build")
    {
      if(value=="auto") o.field.full_build=rokae_demo::DistanceBSplineBuild::Auto;
      else if(value=="sparse") o.field.full_build=rokae_demo::DistanceBSplineBuild::Sparse;
      else if(value=="edt") o.field.full_build=rokae_demo::DistanceBSplineBuild::EDT;
      else throw std::invalid_argument("Expected distance-full-build auto, sparse or edt");
    }
    else if(flag=="--field-backend") { if(value!="distance") throw std::invalid_argument("Expected distance backend"); }
    else if(flag=="--value-unit") { if(value!="m") throw std::invalid_argument("Distance backend only supports meters"); }
    else if(flag=="--field-from-base")
    {
      const auto t=list(value); if(t.size()!=6) throw std::invalid_argument("field-from-base requires six values");
      o.transform.translation()=Eigen::Vector3d(t[0],t[1],t[2]);
      o.transform.linear()=(Eigen::AngleAxisd(t[5],Eigen::Vector3d::UnitZ())*
          Eigen::AngleAxisd(t[4],Eigen::Vector3d::UnitY())*Eigen::AngleAxisd(t[3],Eigen::Vector3d::UnitX())).toRotationMatrix();
    }
    else throw std::invalid_argument("Unknown distance backend option: "+flag);
  }
  if(seen.count("--link-clearance-alpha"))
  {
    if(seen.count("--link-clearance-error") || o.barrier.alpha<=0) throw std::invalid_argument("Choose one positive alpha/error");
    o.barrier.max_smoothing_error=0;
  }
  if(!seen.count("--distance-workers")) o.field.workers=o.barrier.workers;
  if((o.q.empty() && !(static_scene && o.stream)) || o.h<=0 || o.barrier.margin<0 || (!o.barrier.alpha && o.barrier.max_smoothing_error<=0))
    throw std::invalid_argument("Invalid q, size, margin or smoothing");
  if(static_scene)
  {
    if(o.cloud=="-" || (o.stream && o.output!="-") || (!o.stream && o.output=="-"))
      throw std::invalid_argument("Static scene requires a fixed XYZ path and output - only in stream mode");
    if(seen.count("--reuse-environment")) throw std::invalid_argument("Static scene has no reuse-environment option");
  }
  else
  {
    if(o.stream && (o.cloud!="-" || o.output!="-")) throw std::invalid_argument("Stream requires cloud/output -");
    if(!o.stream && !o.reuse) throw std::invalid_argument("reuse-environment false requires stream mode");
  }
  return o;
}
std::vector<rokae_demo::VoxelPoint> readCloud(const fs::path& path)
{
  std::ifstream input(path); if(!input) throw std::runtime_error("Cannot read XYZ cloud: "+path.string());
  std::vector<rokae_demo::VoxelPoint> points; std::string line;
  while(std::getline(input,line))
  {
    const auto comment=line.find('#'); if(comment!=std::string::npos) line.resize(comment);
    std::istringstream row(line); row>>std::ws; if(row.eof()) continue;
    double x=0,y=0,z=0;
    if(!(row>>x>>y>>z) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) throw std::invalid_argument("Invalid XYZ row");
    row>>std::ws; if(!row.eof()) throw std::invalid_argument("XYZ requires exactly three columns");
    points.emplace_back(x,y,z);
  }
  if(input.bad()) throw std::runtime_error("Failed reading XYZ cloud");
  return points;
}
struct ValidatedSnapshot
{
  // Grid size and field limits are fixed for this node's lifetime. Match every
  // parsed coordinate, not a path, timestamp or hash, before reusing coverage.
  std::vector<rokae_demo::VoxelPoint> points;
  std::vector<rokae_demo::VoxelIndex> keys;
  int rounding=0;
  bool valid=false;
  bool matches(const std::vector<rokae_demo::VoxelPoint>& next,int mode) const
  {
    return valid && mode>=0 && rounding==mode && points.size()==next.size() &&
        std::equal(points.begin(),points.end(),next.begin(),[](const auto& a,const auto& b) {
          return a.x()==b.x() && a.y()==b.y() && a.z()==b.z();
        });
  }
};
std::string json(const std::string& text)
{
  std::ostringstream out; out<<'"';
  for(unsigned char c : text)
    if(c=='"') out<<"\\\""; else if(c=='\\') out<<"\\\\";
    else if(c<32) out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<static_cast<unsigned>(c)<<std::dec;
    else out<<static_cast<char>(c);
  out<<'"'; return out.str();
}
template<class Derived> void vector(std::ostream& out,const Eigen::MatrixBase<Derived>& value)
{
  out<<'['; for(Eigen::Index i=0; i<value.size(); ++i) out<<(i ? "," : "")<<value[i]; out<<']';
}
void updateJson(std::ostream& out,const rokae_demo::DistanceBSplineUpdate& s,bool reuse,const char* mode)
{
  out<<"{\"mode\":"<<json(mode ? mode : !reuse || s.initial ? "full" : s.unchanged ? "unchanged" : "incremental")
      <<",\"generation\":"<<s.generation<<",\"added_voxels\":"<<s.added_voxels<<",\"removed_voxels\":"<<s.removed_voxels
      <<",\"examined_controls\":"<<s.examined_controls<<",\"distance_queries\":"<<s.distance_queries
      <<",\"candidate_distance_checks\":"<<s.candidate_distance_checks
      <<",\"updated_coefficients\":"<<s.updated_coefficients<<",\"changed_blocks\":"<<s.changed_blocks
      <<",\"algorithm\":"<<json(s.algorithm)<<",\"candidate_blocks\":"<<s.candidate_blocks
      <<",\"rejected_candidate_blocks\":"<<s.rejected_candidate_blocks<<",\"index_build_sources\":"<<s.index_build_sources
      <<",\"edt_cells\":"<<s.edt_cells<<",\"edt_axis_work\":"<<s.edt_axis_work
      <<",\"conversion_lut_hits\":"<<s.conversion_lut_hits<<",\"conversion_sqrt_calls\":"<<s.conversion_sqrt_calls
      <<",\"index_pending_sources\":"<<s.index_pending_sources
      <<",\"source_blocks\":"<<s.source_blocks<<",\"changed_source_blocks\":"<<s.changed_source_blocks
      <<",\"candidate_source_blocks\":"<<s.candidate_source_blocks<<",\"parallel_control_blocks\":"<<s.parallel_control_blocks
      <<",\"phase_ms\":{\"preparation\":"<<s.preparation_ms<<",\"index_build\":"<<s.index_build_ms
      <<",\"distance_transform\":"<<s.distance_transform_ms<<",\"controls\":"<<s.control_update_ms<<",\"commit\":"<<s.commit_ms<<"}}";
}
void initializationJson(std::ostream& out,const StaticSceneInitialization& scene)
{
  out<<"{\"scene_build_count\":1,\"point_count\":"<<scene.point_count
      <<",\"timing_ms\":{\"process_setup\":"<<scene.setup_ms<<",\"cloud_read\":"<<scene.cloud_read_ms
      <<",\"occupancy\":"<<scene.occupancy_ms<<",\"map_build\":"<<scene.map_build_ms
      <<",\"read_view\":"<<scene.read_view_ms<<",\"total\":"<<scene.total_ms<<"},\"environment_build\":";
  updateJson(out,scene.update,false); out<<",\"full_read_view\":"; preparationJson(out,scene.read_view); out<<'}';
}
void preparationJson(std::ostream& out,const rokae_demo::DistanceBSplineQueryPreparation& p)
{
  out<<"{\"requested_controls\":"<<p.requested_controls<<",\"distinct_controls\":"<<p.distinct_controls
      <<",\"cache_hits\":"<<p.cache_hits<<",\"distance_queries\":"<<p.distance_queries
      <<",\"proven_cap_controls\":"<<p.proven_cap_controls<<",\"cached_controls\":"<<p.cached_controls
      <<",\"evicted_controls\":"<<p.evicted_controls
      <<",\"support_tiles\":"<<p.support_tiles<<",\"control_directory_rehashes\":"<<p.control_directory_rehashes
      <<",\"retained_controls\":"<<p.retained_controls<<",\"updated_controls\":"<<p.updated_controls
      <<",\"owner_requeries\":"<<p.owner_requeries<<",\"insertion_checks\":"<<p.insertion_checks
      <<",\"delta_frames\":"<<p.delta_frames<<",\"full_invalidation\":"<<(p.full_invalidation ? "true" : "false")
      <<",\"stencil_packed_queries\":"<<p.stencil_packed_queries<<",\"stencil_reused_queries\":"<<p.stencil_reused_queries
      <<",\"stencil_control_slots\":"<<p.stencil_control_slots
      <<",\"serial_control_tasks\":"<<p.serial_control_tasks<<",\"parallel_control_tasks\":"<<p.parallel_control_tasks
      <<",\"full_read_blocks\":"<<p.full_read_blocks<<",\"full_read_control_slots\":"<<p.full_read_control_slots
      <<",\"full_read_directory_slots\":"<<p.full_read_directory_slots<<",\"full_read_payload_bytes\":"<<p.full_read_payload_bytes
      <<",\"full_read_copied_controls\":"<<p.full_read_copied_controls<<",\"full_cap_queries\":"<<p.full_cap_queries
      <<",\"full_active_control_slots\":"<<p.full_active_control_slots
      <<",\"full_sliding_queries\":"<<p.full_sliding_queries<<",\"full_stencil_read_slots\":"<<p.full_stencil_read_slots
      <<",\"full_stencil_overlap_slots\":"<<p.full_stencil_overlap_slots<<",\"full_history_hits\":"<<p.full_history_hits
      <<",\"full_history_entries\":"<<p.full_history_entries<<",\"full_stencil_payload_bytes\":"<<p.full_stencil_payload_bytes
      <<",\"full_simd_order_rebuilds\":"<<p.full_simd_order_rebuilds
      <<",\"phase_ms\":{\"cache_update\":"<<p.cache_update_ms<<",\"support\":"<<p.support_ms
      <<",\"nearest\":"<<p.nearest_ms<<",\"publish\":"<<p.publish_ms<<",\"stencil_pack\":"<<p.stencil_ms<<"}}";
}
void writeOutput(const Options& o,const rokae_demo::SphericalRobotModel& robot,
    const rokae_demo::DistanceBSpline& field,const rokae_demo::SphereBarrierEvaluator& evaluator,
    const rokae_demo::SphereBarrierWorkspace& w,const Eigen::VectorXd& q,
    const rokae_demo::DistanceBSplineUpdate& update,std::size_t points,std::size_t frame,
    const Times& times,bool input_reused,const rokae_demo::BarrierPhaseTimes* profile,
    const StaticSceneInitialization* scene)
{
  for(const auto& link : w.links)
    if(!std::isfinite(link.value) || !std::isfinite(link.hard_minimum) || !std::isfinite(link.smoothing_bound) || !link.gradient_q.allFinite())
      throw std::overflow_error("Unrepresentable output link value or derivatives");
  for(std::size_t i=0; i<w.samples.size(); ++i)
  {
    const auto& sample=w.samples[i];
    const Eigen::VectorXd dq=w.robot.spheres[i].jacobian.transpose()*sample.gradient;
    if(!std::isfinite(sample.value) || !sample.gradient.allFinite() || !sample.hessian.allFinite() || !dq.allFinite())
      throw std::overflow_error("Unrepresentable output sphere value or derivatives");
  }
  if(fs::weakly_canonical(o.output)==fs::weakly_canonical(o.cloud) || fs::weakly_canonical(o.output)==fs::weakly_canonical(o.urdf))
    throw std::invalid_argument("Output must differ from cloud and URDF inputs");
  if(!o.output.parent_path().empty()) fs::create_directories(o.output.parent_path());
  std::ofstream out(o.output); if(!out) throw std::runtime_error("Cannot write output: "+o.output.string());
  out<<std::setprecision(17)<<"{\n  \"schema\":3,\n  \"value_kind\":\"truncated_voxel_distance_bspline_lower_bound_m\",\n"
      <<"  \"value_unit\":\"m\",\n  \"length_unit\":\"m\",\n  \"field_backend\":\"distance\",\n"
      <<"  \"input_validation\":"<<json(scene ? "closed_cells_at_initialization" : "closed_cells_during_voxelization")<<",\n"
      <<"  \"input_snapshot_reused\":"<<(input_reused ? "true" : "false")<<",\n"
      <<"  \"distance_storage\":"<<json(o.field.query_only ? "query" : "full")<<",\n"
      <<"  \"distance_full_query\":"<<json(o.barrier.full_query_mode==DistanceFullQueryMode::Direct ? "direct" :
                                           o.barrier.full_query_mode==DistanceFullQueryMode::Cached ? "cached" : "simd")<<",\n"
      <<"  \"distance_full_refresh\":"<<json(o.field.full_refresh==DistanceFullRefresh::Full ? "full" :
                                             o.field.full_refresh==DistanceFullRefresh::Rows ? "rows" : "sliding")<<",\n"
      <<"  \"distance_full_simd_order\":"<<json(o.field.full_simd_order==DistanceFullSIMDOrder::Contiguous ? "contiguous" :
                                                o.field.full_simd_order==DistanceFullSIMDOrder::Compact ? "compact" : "density")<<",\n"
      <<"  \"distance_full_history\":"<<o.field.full_stencil_history<<",\n"
      <<"  \"distance_full_simd_available\":"<<(DistanceBSpline::fullSimdAvailable() ? "true" : "false")<<",\n"
      <<"  \"distance_query_cache\":"<<json(o.field.query_cache_policy==rokae_demo::DistanceBSplineCachePolicy::Rolling ? "rolling" : "retain")<<",\n"
      <<"  \"distance_query_serial_threshold\":"<<o.field.query_serial_threshold<<",\n"
      <<"  \"distance_sphere_serial_threshold\":"<<o.barrier.serial_query_threshold<<",\n"
      <<"  \"safety_reference\":\"complete_snapshot_occupied_voxel_union\",\n"
      <<"  \"certificate_kind\":\"constructive_distance_lower_bound_not_cbf_certificate\",\n"
      <<"  \"spatial_smoothness\":"<<json(scene ? "C2_static_field" : "C2_each_snapshot")
      <<",\n  \"time_model\":"<<json(scene ? "static_environment_changing_robot_pose" : "discrete_snapshots")<<",\n"
      <<"  \"negative_value_meaning\":\"conservative_model_violation_not_penetration_depth\",\n"
      <<"  \"clearance_bound_domain\":\"nonnegative_barrier_values\",\n"
      <<"  \"robot\":"<<json(robot.name())<<",\n  \"urdf\":"<<json(o.urdf.string())<<",\n  \"cloud\":"<<json(o.cloud.string())
      <<",\n  \"frame\":"<<frame<<",\n  \"point_count\":"<<points<<",\n  \"occupied_voxels\":"<<field.occupiedKeys().size()
      <<",\n  \"voxel_size_m\":"<<field.voxelSize()<<",\n  \"distance_cap_m\":"<<field.capMeters()
      <<",\n  \"cell_cover_radius_m\":"<<field.cellCoverRadiusMeters()
      <<",\n  \"interpolation_correction_m\":"<<field.interpolationCorrectionMeters()
      <<",\n  \"numerical_guard_m\":"<<field.numericalGuardMeters()
      <<",\n  \"far_field_barrier_m\":"<<field.farFieldValueMeters()
      <<",\n  \"coordinate_guard_voxels\":"<<field.coordinate_guard<<",\n  \"maximum_abs_grid_index\":"<<field.maximum_abs_index
      <<",\n  \"global_margin_m\":"<<o.barrier.margin<<",\n  \"radius_application\":\"subtract_after_environment_query\""
      <<",\n  \"link_alpha_per_m\":"<<evaluator.alpha()<<",\n  \"maximum_link_smoothing_bound_m\":"<<evaluator.maximumSmoothingBound()
      <<",\n  \"query_workers\":"<<evaluator.workerCount()<<",\n  \"controls_per_sphere_query\":64,\n  \"gradient_order\":\"joint_order\""
      <<",\n  \"distance_workers\":"<<o.field.workers<<",\n  \"distance_leaf_size\":"<<o.field.nearest_leaf_size
      <<",\n  \"geometry_generation\":"<<w.generation<<",\n  \"block_side\":8,\n  \"stored_blocks\":"<<field.blockCount()
      <<",\n  \"stored_control_slots\":"<<field.blockCount()*512<<",\n  \"active_coefficients\":"<<field.coefficientCount()
      <<",\n  \"environment_update\":";
  updateJson(out,update,o.reuse,scene ? "static" : nullptr);
  if(scene)
  {
    out<<",\n  \"scene_mode\":\"static\",\n  \"scene_build_count\":1,\n  \"static_scene_initialization\":";
    initializationJson(out,*scene);
    out<<",\n  \"core_definition\":\"FK_query_preparation_field_link_reduction_joint_gradients\"";
  }
  out<<",\n  \"query_preparation\":"; preparationJson(out,w.query_preparation);
  out<<",\n  \"timing_ms\":{\"process_setup\":"<<times.setup<<",\"occupancy\":"<<times.occupancy
      <<",\"raw_validation\":"<<times.validation<<",\"map_update\":"<<times.update<<",\"query\":"<<times.query<<",\"core\":"<<times.core<<'}';
  if(profile) out<<",\n  \"query_phase_ms\":{\"kinematics\":"<<profile->kinematics_ms<<",\"field\":"<<profile->field_ms<<",\"reduction\":"<<profile->reduction_ms
      <<",\"serial_sphere_queries\":"<<profile->serial_sphere_queries<<",\"simd_sphere_queries\":"<<profile->simd_sphere_queries<<'}';
  out<<",\n  \"work_limits\":{\"max_blocks\":"<<o.field.max_blocks<<",\"max_sources\":"<<o.field.max_sources
      <<",\"max_control_work\":"<<o.field.max_control_work<<",\"max_candidate_block_visits\":"<<o.field.max_candidate_block_visits
      <<",\"max_dense_cells\":"<<o.field.max_dense_cells<<",\"max_query_cache_controls\":"<<o.field.max_query_cache_controls
      <<",\"max_read_directory_slots\":"<<o.field.max_read_directory_slots<<'}'
      <<",\n  \"layers\":[{\"id\":0,\"kind\":\"metric_distance_lower_bound\",\"active_coefficients\":"<<field.coefficientCount()<<"}]"
      <<",\n  \"joint_order\":[";
  for(std::size_t i=0; i<robot.jointNames().size(); ++i) out<<(i ? "," : "")<<json(robot.jointNames()[i]);
  out<<"],\n  \"configuration\":"; vector(out,q); out<<",\n  \"field_from_base\":[";
  for(int r=0; r<4; ++r) for(int c=0; c<4; ++c) out<<((r || c) ? "," : "")<<o.transform.matrix()(r,c);
  out<<"],\n  \"links\":[\n";
  std::map<std::string,const rokae_demo::LinkBarrierResult*> group_by_link;
  for(std::size_t i=0; i<w.links.size(); ++i)
  {
    const auto& link=w.links[i]; for(const auto& source : link.source_links) group_by_link.emplace(source,&link);
    out<<(i ? ",\n" : "")<<"    {\"name\":"<<json(link.link_name)<<",\"joint\":"<<json(link.joint_name)
        <<",\"joint_configuration_index\":"<<link.configuration_index<<",\"source_links\":[";
    for(std::size_t s=0; s<link.source_links.size(); ++s) out<<(s ? "," : "")<<json(link.source_links[s]);
    out<<"],\"sphere_count\":"<<link.sphere_count<<",\"barrier_value_m\":"<<link.value<<",\"hard_min_barrier_m\":"<<link.hard_minimum
        <<",\"minimum_sphere\":"<<link.minimum_sphere<<",\"smoothing_bound_m\":"<<link.smoothing_bound<<",\"clearance_lower_bound_m\":";
    if(link.value>=0) out<<link.value; else out<<"null";
    out<<",\"gradient_dq\":"; vector(out,link.gradient_q); out<<'}';
  }
  out<<"\n  ],\n  \"spheres\":[\n";
  for(std::size_t i=0; i<robot.spheres().size(); ++i)
  {
    const auto& sphere=robot.spheres()[i]; const auto& k=w.robot.spheres[i]; const auto& sample=w.samples[i];
    out<<(i ? ",\n" : "")<<"    {\"id\":"<<i<<",\"link\":"<<json(sphere.link_name)<<",\"radius_m\":"<<sphere.radius
        <<",\"layer\":0,\"radius_deduction_m\":"<<evaluator.radiusDeduction(i)
        <<",\"environment_distance_lower_bound_m\":"<<w.environment_values_m[i]<<",\"center_urdf_link_m\":";
    vector(out,sphere.center_link); out<<",\"center_field_m\":"; vector(out,k.center_field);
    const auto group=group_by_link.find(sphere.link_name);
    if(group==group_by_link.end()) out<<",\"joint_group\":null,\"group_link\":null,\"joint_configuration_index\":null,\"center_group_link_m\":null";
    else
    {
      const auto& link=*group->second;
      const auto found=std::find_if(robot.links().begin(),robot.links().end(),[&](const auto& l) { return l.name==link.link_name; });
      const auto id=static_cast<std::size_t>(found-robot.links().begin());
      const Eigen::Vector3d local=w.robot.field_T_link[id].inverse()*k.center_field;
      out<<",\"joint_group\":"<<json(link.joint_name)<<",\"group_link\":"<<json(link.link_name)
          <<",\"joint_configuration_index\":"<<link.configuration_index<<",\"center_group_link_m\":"; vector(out,local);
    }
    out<<",\"barrier_value_m\":"<<sample.value<<",\"clearance_lower_bound_m\":";
    if(sample.value>=0) out<<sample.value; else out<<"null";
    out<<",\"spatial_gradient\":"; vector(out,sample.gradient);
    const Eigen::VectorXd dq=k.jacobian.transpose()*sample.gradient;
    out<<",\"gradient_dq\":"; vector(out,dq);
    if(evaluator.spatialHessian())
    {
      out<<",\"spatial_hessian_per_m\":[";
      for(int r=0; r<3; ++r) { out<<(r ? "," : "")<<'['; for(int c=0; c<3; ++c) out<<(c ? "," : "")<<sample.hessian(r,c); out<<']'; }
      out<<']';
    }
    out<<'}';
  }
  out<<"\n  ]\n}\n"; out.close(); if(!out) throw std::runtime_error("Failed writing distance JSON");
}
} // namespace

int rokae_demo::runDistanceBSplineNode(int argc,char** argv)
{
  using namespace distance_cli;
  try
  {
    const auto setup_start=Clock::now(); const auto o=parse(argc,argv);
    const auto robot=SphericalRobotModel::fromUrdf(o.urdf); const auto default_q=configuration(o.q,robot.dof());
    DistanceBSpline field(o.h,o.field); SphereBarrierEvaluator evaluator(robot,field,o.barrier);
    auto workspace=evaluator.makeWorkspace(); ValidatedSnapshot snapshot; const double setup_ms=ms(setup_start);
    const auto run=[&](const Options& frame,const Eigen::VectorXd& q,std::size_t id) {
      auto points=readCloud(frame.cloud); // File I/O and row parsing precede core timing.
      const auto point_count=points.size();
      Times times; times.setup=setup_ms; const auto core=Clock::now(),occupancy_start=Clock::now();
      const auto rounding=std::fegetround();
      const bool input_reused=o.reuse && snapshot.matches(points,rounding);
      std::vector<VoxelIndex> keys;
      if(!input_reused) keys=buildDistanceVoxelKeys(points,o.h); // Validate every changed coordinate.
      times.occupancy=ms(occupancy_start); const auto update_start=Clock::now();
      const auto& input_keys=input_reused ? snapshot.keys : keys;
      const auto update=o.reuse ? field.update(input_keys) : field.rebuild(input_keys);
      if(o.reuse && !input_reused)
      {
        // Publish the certificate only after the map accepts this complete input.
        snapshot.points.swap(points); snapshot.keys.swap(keys);
        snapshot.rounding=rounding; snapshot.valid=true;
      }
      times.update=ms(update_start); BarrierPhaseTimes phases; const auto query_start=Clock::now();
      evaluator.evaluate(q,o.transform,workspace,o.profile ? &phases : nullptr);
      times.query=ms(query_start); times.core=ms(core);
      writeOutput(frame,robot,field,evaluator,workspace,q,update,point_count,id,times,input_reused,o.profile ? &phases : nullptr);
      if(o.stream)
      {
        std::cout<<std::setprecision(17)<<"{\"frame\":"<<id<<",\"cache_hit\":"<<(update.unchanged ? "true" : "false")
            <<",\"input_snapshot_reused\":"<<(input_reused ? "true" : "false")
            <<",\"evaluator_reused\":"<<(id ? "true" : "false")<<",\"occupied_voxels\":"<<field.occupiedKeys().size()<<",\"environment_update\":";
        updateJson(std::cout,update,o.reuse);
        std::cout<<",\"query_preparation\":"; preparationJson(std::cout,workspace.query_preparation);
        std::cout<<",\"occupancy_ms\":"<<times.occupancy<<",\"raw_validation_ms\":"<<times.validation<<",\"map_update_ms\":"<<times.update
            <<",\"query_ms\":"<<times.query<<",\"core_ms\":"<<times.core<<'}'<<std::endl;
      }
      else std::cout<<"Wrote "<<workspace.links.size()<<" link distance lower bounds to "<<frame.output<<'\n';
    };
    if(!o.stream) run(o,default_q,0);
    else
    {
      std::size_t index=0; std::string row;
      while(std::getline(std::cin,row))
      {
        if(!row.empty() && row.back()=='\r') row.pop_back();
        if(row.empty() || row.front()=='#') continue;
        const auto first=row.find('\t'); const auto second=first==std::string::npos ? std::string::npos : row.find('\t',first+1);
        if(first==std::string::npos || first==0 || first+1==row.size() ||
           (second!=std::string::npos && (second==first+1 || second+1==row.size() || row.find('\t',second+1)!=std::string::npos)))
          throw std::invalid_argument("Invalid stream row");
        Options frame=o; frame.cloud=row.substr(0,first);
        frame.output=row.substr(first+1,second==std::string::npos ? std::string::npos : second-first-1);
        const auto q=second==std::string::npos ? default_q : configuration(list(row.substr(second+1)),robot.dof()); run(frame,q,index++);
      }
      if(std::cin.bad() || !index) throw std::invalid_argument("Stream input failed or contains no frames");
    }
    return EXIT_SUCCESS;
  }
  catch(const std::exception& error)
  { usage(argv[0]); std::cerr<<"distance_bspline_node failed: "<<error.what()<<'\n'; return EXIT_FAILURE; }
}
