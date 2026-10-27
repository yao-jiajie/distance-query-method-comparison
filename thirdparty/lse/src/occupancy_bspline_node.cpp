#include <rokae_demo/sphere_barrier_evaluator.hpp>
#include <rokae_demo/distance_bspline_cli.hpp>
#include <rokae_demo/sparse_voxel_occupancy.hpp>

#include <Eigen/Geometry>
#include <algorithm>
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

namespace
{
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
struct Options
{
  fs::path urdf,cloud,output;
  double h=0.01, radius_step=0, clearance_error=0, clearance_alpha=0;
  rokae_demo::OccupancyBSplineOptions field;
  rokae_demo::SphereBarrierOptions barrier;
  bool stream=false,reuse=true,profile=false,metric=true;
  std::vector<double> q;
  Eigen::Isometry3d field_T_base=Eigen::Isometry3d::Identity();
};
double ms(Clock::time_point start)
{ return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }
double number(const std::string& s)
{
  std::size_t parsed=0;
  const double result=std::stod(s,&parsed);
  if(parsed!=s.size() || !std::isfinite(result)) throw std::invalid_argument("Invalid finite number: "+s);
  return result;
}
std::size_t count(const std::string& s)
{
  if(s.empty() || s.find_first_not_of("0123456789")!=std::string::npos)
    throw std::invalid_argument("Invalid positive count: "+s);
  std::size_t parsed=0;
  const auto value=std::stoull(s,&parsed);
  if(parsed!=s.size() || !value || value>std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("Invalid positive count: "+s);
  return static_cast<std::size_t>(value);
}
bool boolean(const std::string& s)
{
  if(s!="true" && s!="false") throw std::invalid_argument("Expected true or false: "+s);
  return s=="true";
}
std::vector<double> list(const std::string& s)
{
  std::vector<double> values; std::istringstream input(s); std::string item;
  while(std::getline(input,item,',')) values.push_back(number(item));
  if(values.empty() || s.back()==',') throw std::invalid_argument("Invalid comma-separated list");
  return values;
}
Eigen::VectorXd configuration(const std::vector<double>& values,std::size_t dof)
{
  if(values.size()!=dof) throw std::invalid_argument("Joint configuration has wrong dimension");
  return Eigen::Map<const Eigen::VectorXd>(values.data(),static_cast<Eigen::Index>(values.size()));
}
void usage(const char* name)
{
  std::cerr << "Usage: " << name << " robot.urdf environment.xyz output.json [options]\n"
      << "Required: --q q1,q2,...\n"
      << "Optional:\n"
      << "  --voxel-size METERS (default 0.01)\n"
      << "  --field-backend occupancy|distance (default occupancy; distance uses distance_bspline_node options)\n"
      << "  --value-unit m|dimensionless (default m; nonnegative values are clearance lower bounds)\n"
      << "  --margin METERS (default 0; incorporated into dilation)\n"
      << "  --bspline-threshold VALUE (default 0.1; dimensionless)\n"
      << "  --radius-step METERS (default 0; exact radius layers, otherwise round upward)\n"
      << "  --barrier-link-error VALUE (default 0.005; dimensionless)\n"
      << "  --barrier-link-alpha VALUE (alternative to barrier-link-error)\n"
      << "  --link-clearance-error METERS (alternative to dimensionless barrier smoothing)\n"
      << "  --link-clearance-alpha 1/M (alternative to link-clearance-error)\n"
      << "  --query-workers COUNT (default min(6, hardware concurrency))\n"
      << "  --spatial-hessian true|false (default false; spatial derivatives only)\n"
      << "  --field-from-base x,y,z,roll,pitch,yaw\n"
      << "  --profile-query true|false\n"
      << "  --stream true|false (cloud/output must be -; stdin cloud<TAB>output[<TAB>q_csv])\n"
      << "  --reuse-environment true|false (default true; false rebuilds each stream frame)\n"
      << "  --bspline-max-coefficients COUNT (default 2000000 across all layers)\n"
      << "  --bspline-max-update-contributions COUNT (default 50000000)\n"
      << "  --bspline-max-stencil-candidates COUNT (default 2000000 per layer)\n";
}
Options parse(int argc,char** argv)
{
  if(argc<4) throw std::invalid_argument("Expected URDF, XYZ cloud and output JSON");
  Options o;
  o.urdf=argv[1]; o.cloud=argv[2]; o.output=argv[3];
  o.barrier.workers=std::min(6u,std::max(1u,std::thread::hardware_concurrency()));
  std::set<std::string> seen;
  for(int i=4; i<argc; i+=2)
  {
    if(i+1==argc) throw std::invalid_argument("Missing option value");
    const std::string flag=argv[i],value=argv[i+1];
    if(!seen.insert(flag).second) throw std::invalid_argument("Repeated option: "+flag);
    if(flag=="--voxel-size") o.h=number(value);
    else if(flag=="--field-backend") { if(value!="occupancy") throw std::invalid_argument("Unknown field backend"); }
    else if(flag=="--q") o.q=list(value);
    else if(flag=="--margin") o.barrier.margin=number(value);
    else if(flag=="--bspline-threshold") o.field.threshold=number(value);
    else if(flag=="--radius-step") o.radius_step=number(value);
    else if(flag=="--barrier-link-error") o.barrier.max_smoothing_error=number(value);
    else if(flag=="--barrier-link-alpha") o.barrier.alpha=number(value);
    else if(flag=="--link-clearance-error") o.clearance_error=number(value);
    else if(flag=="--link-clearance-alpha") o.clearance_alpha=number(value);
    else if(flag=="--value-unit")
    {
      if(value!="m" && value!="dimensionless") throw std::invalid_argument("value-unit requires m or dimensionless");
      o.metric=value=="m";
    }
    else if(flag=="--query-workers") o.barrier.workers=count(value);
    else if(flag=="--spatial-hessian") o.barrier.spatial_hessian=boolean(value);
    else if(flag=="--profile-query") o.profile=boolean(value);
    else if(flag=="--stream") o.stream=boolean(value);
    else if(flag=="--reuse-environment") o.reuse=boolean(value);
    else if(flag=="--bspline-max-coefficients") o.field.max_coefficients=count(value);
    else if(flag=="--bspline-max-update-contributions") o.field.max_update_contributions=count(value);
    else if(flag=="--bspline-max-stencil-candidates") o.field.max_stencil_candidates=count(value);
    else if(flag=="--field-from-base")
    {
      const auto t=list(value);
      if(t.size()!=6) throw std::invalid_argument("field-from-base requires six values");
      o.field_T_base.translation()=Eigen::Vector3d(t[0],t[1],t[2]);
      o.field_T_base.linear()=(Eigen::AngleAxisd(t[5],Eigen::Vector3d::UnitZ())*
          Eigen::AngleAxisd(t[4],Eigen::Vector3d::UnitY())*
          Eigen::AngleAxisd(t[3],Eigen::Vector3d::UnitX())).toRotationMatrix();
    }
    else throw std::invalid_argument("Unknown option: "+flag);
  }
  if(seen.count("--barrier-link-alpha"))
  {
    if(seen.count("--barrier-link-error")) throw std::invalid_argument("Choose barrier alpha or error");
    if(o.barrier.alpha<=0) throw std::invalid_argument("Barrier alpha must be positive");
    o.barrier.max_smoothing_error=0;
  }
  if(seen.count("--link-clearance-error") || seen.count("--link-clearance-alpha"))
  {
    if(!o.metric || seen.count("--barrier-link-alpha") || seen.count("--barrier-link-error") ||
       (seen.count("--link-clearance-error") && seen.count("--link-clearance-alpha")))
      throw std::invalid_argument("Choose one meter smoothing option in meter output mode; do not mix units");
    if((seen.count("--link-clearance-error") && o.clearance_error<=0) ||
       (seen.count("--link-clearance-alpha") && o.clearance_alpha<=0))
      throw std::invalid_argument("Meter smoothing parameters must be positive");
  }
  if(o.h<=0 || o.q.empty() || o.radius_step<0 || o.barrier.margin<0 ||
     (o.barrier.alpha==0 && o.barrier.max_smoothing_error<=0))
    throw std::invalid_argument("Invalid voxel size, q, radius step, margin or smoothing");
  if(o.stream && (o.cloud!="-" || o.output!="-"))
    throw std::invalid_argument("Stream mode requires cloud and output to be -");
  if(!o.stream && !o.reuse) throw std::invalid_argument("reuse-environment false requires stream mode");
  return o;
}
std::vector<rokae_demo::VoxelPoint> readCloud(const fs::path& path)
{
  std::ifstream input(path);
  if(!input) throw std::runtime_error("Cannot read XYZ cloud: "+path.string());
  std::vector<rokae_demo::VoxelPoint> points; std::string line;
  while(std::getline(input,line))
  {
    const auto comment=line.find('#');
    if(comment!=std::string::npos) line.resize(comment);
    std::istringstream row(line); row>>std::ws;
    if(row.eof()) continue;
    double x=0,y=0,z=0;
    if(!(row>>x>>y>>z) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
      throw std::invalid_argument("Invalid XYZ row in "+path.string());
    row>>std::ws;
    if(!row.eof()) throw std::invalid_argument("XYZ requires exactly three columns");
    points.emplace_back(x,y,z);
  }
  if(input.bad()) throw std::runtime_error("Failed reading XYZ cloud");
  return points; // Empty complete snapshot removes all obstacles.
}
std::string json(const std::string& text)
{
  std::ostringstream out; out<<'"';
  for(const unsigned char c : text)
    if(c=='"') out<<"\\\"";
    else if(c=='\\') out<<"\\\\";
    else if(c<32) out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<static_cast<unsigned>(c)<<std::dec;
    else out<<static_cast<char>(c);
  out<<'"'; return out.str();
}
template<class Derived> void vector(std::ostream& out,const Eigen::MatrixBase<Derived>& v)
{
  out<<'[';
  for(Eigen::Index i=0; i<v.size(); ++i) out<<(i ? "," : "")<<v[i];
  out<<']';
}
void updateJson(std::ostream& out,const rokae_demo::OccupancyBSplineUpdate& s,bool reuse)
{
  out<<"{\"mode\":"<<json(!reuse || s.initial ? "full" : s.unchanged ? "unchanged" : "incremental")
      <<",\"generation\":"<<s.generation<<",\"added_voxels\":"<<s.added_voxels
      <<",\"removed_voxels\":"<<s.removed_voxels<<",\"contributions\":"<<s.contributions
      <<",\"changed_coefficients\":"<<s.changed_coefficients
      <<",\"reference_count_changes\":"<<s.reference_count_changes<<'}';
}
struct Times { double setup=0,occupancy=0,validation=0,update=0,query=0,core=0; };
void writeOutput(const Options& o,const rokae_demo::SphericalRobotModel& robot,
    const rokae_demo::OccupancyBSpline& field,const rokae_demo::SphereBarrierEvaluator& evaluator,
    const rokae_demo::SphereBarrierWorkspace& w,const Eigen::VectorXd& q,
    const rokae_demo::OccupancyBSplineUpdate& update,std::size_t points,std::size_t frame,
    const Times& times,const rokae_demo::BarrierPhaseTimes* profile)
{
  const double scale=o.metric ? field.clearanceScaleMeters() : 1.;
  for(const auto& link : w.links)
    if(!std::isfinite(scale*link.value) || !std::isfinite(scale*link.hard_minimum) ||
       !std::isfinite(scale*link.smoothing_bound) || !(scale*link.gradient_q).allFinite())
      throw std::overflow_error("Unrepresentable output link value or gradient");
  for(std::size_t i=0; i<w.samples.size(); ++i)
  {
    const Eigen::Vector3d spatial=scale*w.samples[i].gradient;
    const Eigen::VectorXd dq=w.robot.spheres[i].jacobian.transpose()*spatial;
    if(!std::isfinite(scale*w.samples[i].value) || !spatial.allFinite() ||
       !(scale*w.samples[i].hessian).allFinite() || !dq.allFinite())
      throw std::overflow_error("Unrepresentable output sphere value or derivatives");
  }
  if(fs::weakly_canonical(o.output)==fs::weakly_canonical(o.cloud) ||
     fs::weakly_canonical(o.output)==fs::weakly_canonical(o.urdf))
    throw std::invalid_argument("Output must differ from cloud and URDF inputs");
  if(!o.output.parent_path().empty()) fs::create_directories(o.output.parent_path());
  std::ofstream out(o.output);
  if(!out) throw std::runtime_error("Cannot write output: "+o.output.string());
  out<<std::setprecision(17)<<"{\n  \"schema\":"<<(o.metric ? 2 : 1)<<",\n"
      <<"  \"value_kind\":"<<json(o.metric ? "lipschitz_scaled_occupancy_clearance_proxy_m" : "conservative_occupancy_bspline_barrier")<<",\n"
      <<"  \"value_unit\":"<<json(o.metric ? "m" : "dimensionless")<<",\n  \"length_unit\":\"m\",\n"
      <<"  \"safety_reference\":\"complete_snapshot_occupied_voxel_union\",\n"
      <<"  \"certificate_kind\":\"constructive_occupancy_enclosure_not_cbf_certificate\",\n"
      <<"  \"spatial_smoothness\":\"C2_each_snapshot\",\n"
      <<"  \"time_model\":\"discrete_snapshots\",\n"
      <<"  \"robot\":"<<json(robot.name())<<",\n  \"urdf\":"<<json(o.urdf.string())
      <<",\n  \"cloud\":"<<json(o.cloud.string())<<",\n  \"frame\":"<<frame
      <<",\n  \"point_count\":"<<points<<",\n  \"occupied_voxels\":"<<field.occupiedKeys().size()
      <<",\n  \"voxel_size_m\":"<<field.voxelSize()<<",\n  "<<json(o.metric ? "occupancy_threshold" : "threshold")<<':'<<field.threshold()
      <<",\n  \"threshold_upper_limit\":"<<field.maximumThreshold()
      <<",\n  \"coordinate_guard_voxels\":"<<field.coordinate_guard
      <<",\n  \"maximum_abs_grid_index\":"<<field.maximum_abs_index
      <<",\n  \"global_margin_m\":"<<o.barrier.margin<<",\n  \"radius_step_m\":"<<o.radius_step
      <<",\n  "<<json(o.metric ? "link_alpha_per_m" : "barrier_link_alpha")<<':'<<evaluator.alpha()/scale
      <<",\n  "<<json(o.metric ? "maximum_link_smoothing_bound_m" : "maximum_link_smoothing_bound")<<':'<<scale*evaluator.maximumSmoothingBound()
      <<",\n  \"query_workers\":"<<evaluator.workerCount()
      <<",\n  \"controls_per_sphere_query\":64,\n  \"gradient_order\":\"joint_order\",\n"
      <<"  \"geometry_generation\":"<<w.generation<<",\n";
  if(o.metric)
    out<<"  \"field_gradient_norm_bound_per_m\":"<<field.gradientNormBoundPerMeter()
        <<",\n  \"metric_scale_m\":"<<scale
        <<",\n  \"far_field_barrier_m\":"<<scale*field.threshold()
        <<",\n  \"clearance_bound_domain\":\"nonnegative_barrier_values\",\n"
        <<"  \"negative_value_meaning\":\"conservative_model_violation_not_penetration_depth\",\n";
  out<<"  \"environment_update\":";
  updateJson(out,update,o.reuse);
  out<<",\n  \"timing_ms\":{\"process_setup\":"<<times.setup
      <<",\"occupancy\":"<<times.occupancy<<",\"raw_validation\":"<<times.validation
      <<",\"map_update\":"<<times.update<<",\"query\":"<<times.query<<",\"core\":"<<times.core<<'}';
  if(profile) out<<",\n  \"query_phase_ms\":{\"kinematics\":"<<profile->kinematics_ms
      <<",\"field\":"<<profile->field_ms<<",\"reduction\":"<<profile->reduction_ms<<'}';
  out<<",\n  \"work_limits\":{\"max_coefficients\":"<<o.field.max_coefficients
      <<",\"max_update_contributions\":"<<o.field.max_update_contributions
      <<",\"max_stencil_candidates\":"<<o.field.max_stencil_candidates<<'}'
      <<",\n  \"layers\":[";
  for(std::size_t l=0; l<field.layerCount(); ++l)
    out<<(l ? "," : "")<<"{\"id\":"<<l<<",\"dilation_radius_m\":"<<field.dilationRadius(l)
        <<",\"stencil_size\":"<<field.stencilSize(l)<<",\"occupied_coefficients\":"<<field.coefficientCount(l)<<'}';
  out<<"],\n  \"joint_order\":[";
  for(std::size_t i=0; i<robot.jointNames().size(); ++i) out<<(i ? "," : "")<<json(robot.jointNames()[i]);
  out<<"],\n  \"configuration\":"; vector(out,q);
  out<<",\n  \"field_from_base\":[";
  for(int r=0; r<4; ++r) for(int c=0; c<4; ++c) out<<((r || c) ? "," : "")<<o.field_T_base.matrix()(r,c);
  out<<"],\n  \"links\":[\n";
  std::map<std::string,const rokae_demo::LinkBarrierResult*> group_by_link;
  for(std::size_t i=0; i<w.links.size(); ++i)
  {
    const auto& link=w.links[i];
    for(const auto& source : link.source_links) group_by_link.emplace(source,&link);
    out<<(i ? ",\n" : "")<<"    {\"name\":"<<json(link.link_name)<<",\"joint\":"<<json(link.joint_name)
        <<",\"joint_configuration_index\":"<<link.configuration_index<<",\"source_links\":[";
    for(std::size_t s=0; s<link.source_links.size(); ++s) out<<(s ? "," : "")<<json(link.source_links[s]);
    out<<"],\"sphere_count\":"<<link.sphere_count<<','<<json(o.metric ? "barrier_value_m" : "barrier_value")<<':'<<scale*link.value
        <<','<<json(o.metric ? "hard_min_barrier_m" : "hard_min_barrier")<<':'<<scale*link.hard_minimum
        <<",\"minimum_sphere\":"<<link.minimum_sphere
        <<','<<json(o.metric ? "smoothing_bound_m" : "smoothing_bound")<<':'<<scale*link.smoothing_bound;
    if(o.metric)
    {
      out<<",\"clearance_lower_bound_m\":";
      if(link.value>=0) out<<scale*link.value; else out<<"null";
    }
    const Eigen::VectorXd gradient=scale*link.gradient_q;
    out<<",\"gradient_dq\":"; vector(out,gradient); out<<'}';
  }
  out<<"\n  ],\n  \"spheres\":[\n";
  for(std::size_t i=0; i<robot.spheres().size(); ++i)
  {
    const auto& sphere=robot.spheres()[i]; const auto& k=w.robot.spheres[i]; const auto& sample=w.samples[i];
    out<<(i ? ",\n" : "")<<"    {\"id\":"<<i<<",\"link\":"<<json(sphere.link_name)
        <<",\"radius_m\":"<<sphere.radius<<",\"layer\":"<<evaluator.sphereLayer(i)
        <<",\"dilation_radius_m\":"<<field.dilationRadius(evaluator.sphereLayer(i))
        <<",\"center_urdf_link_m\":"; vector(out,sphere.center_link);
    out<<",\"center_field_m\":"; vector(out,k.center_field);
    const auto group=group_by_link.find(sphere.link_name);
    if(group==group_by_link.end()) out<<",\"joint_group\":null,\"group_link\":null,\"joint_configuration_index\":null,\"center_group_link_m\":null";
    else
    {
      const auto& link=*group->second;
      const auto found=std::find_if(robot.links().begin(),robot.links().end(),
          [&](const auto& model_link) { return model_link.name==link.link_name; });
      const auto id=static_cast<std::size_t>(found-robot.links().begin());
      const Eigen::Vector3d local=w.robot.field_T_link[id].inverse()*k.center_field;
      out<<",\"joint_group\":"<<json(link.joint_name)<<",\"group_link\":"<<json(link.link_name)
          <<",\"joint_configuration_index\":"<<link.configuration_index<<",\"center_group_link_m\":";
      vector(out,local);
    }
    out<<','<<json(o.metric ? "barrier_value_m" : "barrier_value")<<':'<<scale*sample.value;
    if(o.metric)
    {
      out<<",\"clearance_lower_bound_m\":";
      if(sample.value>=0) out<<scale*sample.value; else out<<"null";
    }
    const Eigen::Vector3d spatial=scale*sample.gradient;
    out<<','<<json(o.metric ? "spatial_gradient" : "spatial_gradient_per_m")<<':'; vector(out,spatial);
    const Eigen::VectorXd dq=k.jacobian.transpose()*spatial;
    out<<",\"gradient_dq\":"; vector(out,dq);
    if(evaluator.spatialHessian())
    {
      out<<','<<json(o.metric ? "spatial_hessian_per_m" : "spatial_hessian_per_m2")<<":[";
      for(int r=0; r<3; ++r) { out<<(r ? "," : "")<<'[';
        for(int c=0; c<3; ++c) out<<(c ? "," : "")<<scale*sample.hessian(r,c);
        out<<']'; }
      out<<']';
    }
    out<<'}';
  }
  out<<"\n  ]\n}\n";
  out.close();
  if(!out) throw std::runtime_error("Failed writing barrier JSON");
}
} // namespace

int main(int argc,char** argv)
{
  for(int i=4; i+1<argc; i+=2)
    if(std::string(argv[i])=="--field-backend" && std::string(argv[i+1])=="distance")
      return rokae_demo::runDistanceBSplineNode(argc,argv);
  try
  {
    const auto setup_start=Clock::now();
    const auto o=parse(argc,argv);
    const auto robot=rokae_demo::SphericalRobotModel::fromUrdf(o.urdf);
    const auto default_q=configuration(o.q,robot.dof());
    std::vector<double> radii;
    for(const auto& sphere : robot.spheres())
      radii.push_back(rokae_demo::conservativeSphereRadius(sphere.radius,o.barrier.margin,o.radius_step));
    rokae_demo::OccupancyBSpline field(o.h,std::move(radii),o.field);
    auto barrier_options=o.barrier;
    if(o.clearance_error>0) barrier_options.max_smoothing_error=o.clearance_error/field.clearanceScaleMeters();
    if(o.clearance_alpha>0)
    {
      barrier_options.alpha=o.clearance_alpha*field.clearanceScaleMeters();
      barrier_options.max_smoothing_error=0;
    }
    rokae_demo::SphereBarrierEvaluator evaluator(robot,field,barrier_options);
    if(o.metric && !std::isfinite(evaluator.alpha()/field.clearanceScaleMeters()))
      throw std::invalid_argument("Unrepresentable meter smoothing parameter");
    auto workspace=evaluator.makeWorkspace();
    const double setup_ms=ms(setup_start);
    const auto run=[&](const Options& frame,const Eigen::VectorXd& q,std::size_t id) {
      const auto points=readCloud(frame.cloud); // File I/O is outside core timing.
      Times times; times.setup=setup_ms;
      const auto core=Clock::now(),occupancy_start=Clock::now();
      rokae_demo::SparseVoxelOccupancy occupancy;
      occupancy.voxel_size=o.h;
      if(!points.empty()) occupancy=rokae_demo::buildSparseVoxelOccupancy(points,o.h);
      times.occupancy=ms(occupancy_start);
      const auto validation_start=Clock::now();
      if(!points.empty()) rokae_demo::validateSparseVoxelOccupancy(occupancy,points);
      times.validation=ms(validation_start);
      const auto update_start=Clock::now();
      const auto update=o.reuse ? field.update(occupancy.occupied_voxels) : field.rebuild(occupancy.occupied_voxels);
      times.update=ms(update_start);
      rokae_demo::BarrierPhaseTimes phases;
      const auto query_start=Clock::now();
      evaluator.evaluate(q,o.field_T_base,workspace,o.profile ? &phases : nullptr);
      times.query=ms(query_start); times.core=ms(core);
      writeOutput(frame,robot,field,evaluator,workspace,q,update,points.size(),id,times,o.profile ? &phases : nullptr);
      if(o.stream)
      {
        std::cout<<std::setprecision(17)<<"{\"frame\":"<<id<<",\"cache_hit\":"<<(update.unchanged ? "true" : "false")
            <<",\"evaluator_reused\":"<<(id ? "true" : "false")<<",\"occupied_voxels\":"<<field.occupiedKeys().size()
            <<",\"environment_update\":"; updateJson(std::cout,update,o.reuse);
        std::cout<<",\"occupancy_ms\":"<<times.occupancy<<",\"raw_validation_ms\":"<<times.validation
            <<",\"map_update_ms\":"<<times.update<<",\"query_ms\":"<<times.query<<",\"core_ms\":"<<times.core<<'}'<<std::endl;
      }
      else std::cout<<"Wrote "<<workspace.links.size()<<" link barrier results to "<<frame.output<<'\n';
    };
    if(!o.stream) run(o,default_q,0);
    else
    {
      std::size_t index=0; std::string row;
      while(std::getline(std::cin,row))
      {
        if(!row.empty() && row.back()=='\r') row.pop_back();
        if(row.empty() || row.front()=='#') continue;
        const auto first=row.find('\t');
        const auto second=first==std::string::npos ? std::string::npos : row.find('\t',first+1);
        if(first==std::string::npos || first==0 || first+1==row.size() ||
           (second!=std::string::npos && (second==first+1 || second+1==row.size() || row.find('\t',second+1)!=std::string::npos)))
          throw std::invalid_argument("Invalid stream row");
        Options frame=o;
        frame.cloud=row.substr(0,first);
        frame.output=row.substr(first+1,second==std::string::npos ? std::string::npos : second-first-1);
        const auto q=second==std::string::npos ? default_q : configuration(list(row.substr(second+1)),robot.dof());
        run(frame,q,index++);
      }
      if(std::cin.bad() || !index) throw std::invalid_argument("Stream input failed or contains no frames");
    }
    return EXIT_SUCCESS;
  }
  catch(const std::exception& error)
  { usage(argv[0]); std::cerr<<"occupancy_bspline_node failed: "<<error.what()<<'\n'; return EXIT_FAILURE; }
}
