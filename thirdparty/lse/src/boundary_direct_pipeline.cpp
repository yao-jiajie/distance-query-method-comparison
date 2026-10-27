#include <rokae_demo/boundary_direct_tree.hpp>
#include <rokae_demo/halfspace_compiled_tree.hpp>
#include <rokae_demo/boundary_smooth_distance.hpp>
#include <rokae_demo/direct_checkpoint.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>

namespace rokae_demo
{
namespace
{
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Metrics=std::map<std::string,double>;
enum class ValidationCacheMode { Auto,None,Exact };
double ms(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }
void require(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
struct Options
{
  fs::path input,output,checkpoint;std::string stage="all"; double h=0; std::size_t samples=1000;
  std::size_t max_probe_ops=1000000000, max_query_ops=8000000000ULL;
  bool query=false, dag=true, cross_check=false, compact=true, minimal_audit=false; BoundaryDirectOptions work;
  bool share_subexpressions=true; ValidationCacheMode validation_cache=ValidationCacheMode::Auto;
  bool smooth=false; HS::SmoothTreeOptions smoothing{0,0,false,true}; SmoothDistanceAuditOptions distance_audit;
};
std::size_t integer(const std::string& value)
{
  require(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos,"Expected nonnegative integer");
  const auto n=std::stoull(value); require(n<=std::numeric_limits<std::size_t>::max(),"Integer overflow"); return n;
}
Options parse(int argc,char** argv)
{
  require(argc>=3,"Expected input.xyz and output folder"); Options o; o.input=argv[1]; o.output=argv[2];
  std::set<std::string> seen;
  for(int i=3;i<argc;i+=2)
  {
    const std::string flag=argv[i]; require(i+1<argc && seen.insert(flag).second,"Missing/repeated direct option");
    const std::string v=argv[i+1];
    if(flag=="--stage") { require(v=="all" || v=="build" || v=="audit","Invalid native stage");o.stage=v; }
    else if(flag=="--construction-checkpoint")o.checkpoint=v;
    else if(flag=="--execution-profile")
    { require(v=="legacy" || v=="compact","execution-profile must be legacy/compact"); o.compact=v=="compact"; }
    else if(flag=="--sign-budget-model")
    { require(v=="scalar-equivalent" || v=="packed-v2","Invalid sign budget model");o.work.signs.packed_work_budget=v=="packed-v2"; }
    else if(flag=="--audit-scope")
    { require(v=="full" || v=="scene-minimal-v1","Audit scope must be full/scene-minimal-v1");o.minimal_audit=v=="scene-minimal-v1"; }
    else if(flag=="--audit-mode")
    { require(v=="legacy" || v=="streaming-v2","Invalid audit mode");
      o.distance_audit.streaming=o.distance_audit.execution_work_budget=v=="streaming-v2"; }
    else if(flag=="--audit-lse-kernel")
    { require(v=="checked" || v=="zero-exact","Audit LSE kernel must be checked/zero-exact");o.smoothing.checked_zero_kernel=v=="zero-exact"; }
    else if(flag=="--audit-point-cache")
    { require(v=="legacy" || v=="bounded-v1","Audit point cache must be legacy/bounded-v1");o.distance_audit.bounded_point_cache=v=="bounded-v1"; }
    else if(flag=="--audit-point-cache-capacity")
    { const auto n=integer(v);require(n>=1 && n<=1048576,"Audit point-cache capacity must be 1..1048576");o.distance_audit.point_cache_capacity=n; }
    else if(flag=="--audit-workers")
    { const auto n=integer(v);require(n>=1 && n<=2,"Audit workers must be 1 or 2");o.distance_audit.workers=static_cast<unsigned>(n); }
    else if(flag=="--audit-batch-size")
    { const auto n=integer(v);require(n>=1 && n<=4096,"Audit batch size must be 1..4096");o.distance_audit.batch_size=n; }
    else if(flag=="--boundary-max-dag-nodes") o.work.max_dag_nodes=integer(v);
    else if(flag=="--boundary-max-dag-edges") o.work.max_dag_edges=integer(v);
    else if(flag=="--pipeline") require(v=="octree","Expected --pipeline octree routing name");
    else if(flag=="--tree-source") require(v=="boundary","Expected --tree-source boundary");
    else if(flag=="--boundary-expression") require(v=="direct","Expected direct expression");
    else if(flag=="--boundary-occupancy") require(v=="voxels","Direct requires sparse voxel occupancy, not Octree");
    else if(flag=="--boundary-diagnostics") require(v=="true","Direct sign certification cannot be disabled");
    else if(flag=="--boundary-query")
    { require(v=="dag" || v=="recursive","boundary-query must be dag/recursive"); o.dag=v=="dag"; }
    else if(flag=="--boundary-query-cross-check")
    { require(v=="true" || v=="false","boundary-query-cross-check must be true/false"); o.cross_check=v=="true"; }
    else if(flag=="--execution-sharing")
    { require(v=="none" || v=="structural","execution-sharing must be none/structural"); o.share_subexpressions=v=="structural"; }
    else if(flag=="--validation-cache")
    {
      require(v=="auto" || v=="none" || v=="exact","validation-cache must be auto/none/exact");
      o.validation_cache=v=="auto" ? ValidationCacheMode::Auto : v=="exact" ? ValidationCacheMode::Exact : ValidationCacheMode::None;
    }
    else if(flag=="--sign-propagation")
    { require(v=="scalar" || v=="packed","sign-propagation must be scalar/packed"); o.work.signs.packed_sign_propagation=v=="packed"; }
    else if(flag=="--distance-field")
    { require(v=="exact" || v=="lse","distance-field must be exact/lse (exact preserves the existing tree only)"); o.smooth=v=="lse"; }
    else if(flag=="--lse-kernel")
    { require(v=="generic" || v=="binary","lse-kernel must be generic/binary"); o.smoothing.binary_kernel=v=="binary"; }
    else if(flag=="--lse-beta" || flag=="--lse-error")
    {
      std::size_t used=0; const double n=std::stod(v,&used);
      require(used==v.size() && std::isfinite(n) && n>0,"LSE parameter must be finite positive");
      if(flag=="--lse-beta") o.smoothing.beta=n; else o.smoothing.max_error=n;
    }
    else if(flag=="--sdf-max-work") o.distance_audit.max_work=integer(v);
    else if(flag=="--sdf-gradient-samples") o.distance_audit.gradient_samples=integer(v);
    else if(flag=="--sdf-zero-rays") o.distance_audit.zero_rays=integer(v);
    else if(flag=="--voxel-size")
    { std::size_t used=0; o.h=std::stod(v,&used); require(used==v.size() && std::isfinite(o.h) && o.h>0,"voxel-size must be finite positive meters"); }
    else if(flag=="--validation-samples") o.samples=integer(v);
    else if(flag=="--boundary-max-cells") o.work.max_canonical_cells=integer(v);
    else if(flag=="--boundary-max-direct-nodes") o.work.max_nodes=integer(v);
    else if(flag=="--boundary-max-expanded-nodes") o.work.max_expanded_nodes=integer(v);
    else if(flag=="--boundary-max-split-checks") o.work.max_split_checks=integer(v);
    else if(flag=="--boundary-max-direct-depth")
    { const auto n=integer(v); require(n<=256,"Direct depth exceeds 256"); o.work.max_depth=static_cast<unsigned>(n); }
    else if(flag=="--boundary-max-strata") o.work.signs.max_strata=integer(v);
    else if(flag=="--boundary-max-sign-ops") o.work.signs.max_sign_operations=integer(v);
    else if(flag=="--boundary-max-probe-ops") o.max_probe_ops=integer(v);
    else if(flag=="--boundary-max-query-ops") o.max_query_ops=integer(v);
    else if(flag=="--query-benchmark")
    { require(v=="true" || v=="false","query-benchmark must be true/false"); o.query=v=="true"; }
    else throw std::invalid_argument("Unsupported direct option (no sweep/prisms/Octree/fallback): "+flag);
  }
  require(o.h>0 && o.max_probe_ops && o.max_query_ops && o.work.signs.max_strata && o.work.signs.max_sign_operations,
          "Explicit positive voxel-size and positive validation work limits required");
  if(o.smooth)
    require((o.smoothing.beta>0)!=(o.smoothing.max_error>0) && o.distance_audit.max_work>0,
            "LSE requires exactly one of --lse-beta / --lse-error and a positive audit work limit");
  else require(!seen.count("--lse-beta") && !seen.count("--lse-error") && !seen.count("--lse-kernel") && !seen.count("--sdf-max-work") &&
               !seen.count("--sdf-gradient-samples") && !seen.count("--sdf-zero-rays") && !seen.count("--validation-cache"),
               "LSE options require --distance-field lse");
  require(o.stage=="all" || (o.compact && o.smooth && !o.checkpoint.empty()),"Staged execution requires compact LSE and an explicit checkpoint path");
  if(o.compact)
  {
    require(o.dag && !o.cross_check && o.share_subexpressions,
            "Compact execution requires DAG structural sharing without recursive cross-checks");
    require(!seen.count("--boundary-max-expanded-nodes"),
            "Expanded-reference cap is legacy-only; compact execution uses independent DAG caps");
    o.work.intern_subexpressions=true;
    o.work.materialize_expression=false;
    o.work.enforce_expanded_limit=false;
  }
  if(o.minimal_audit) {
    require(o.smooth && o.dag && !o.cross_check && !o.query,
            "Minimal audit requires LSE/DAG without recursive checks or query benchmarks");
    require((!seen.count("--validation-samples") || o.samples==0) &&
            (!seen.count("--sdf-gradient-samples") || o.distance_audit.gradient_samples==0) &&
            (!seen.count("--sdf-zero-rays") || o.distance_audit.zero_rays==0),
            "Minimal audit uses a fixed 64-point cap; random/gradient/zero-ray requests require full scope");
  }
  o.smoothing.share_subexpressions=o.distance_audit.share_subexpressions=o.share_subexpressions;
  return o;
}
std::vector<VoxelPoint> readCloud(const fs::path& path)
{
  std::ifstream in(path); require(bool(in),"Cannot read XYZ"); std::vector<VoxelPoint> points; std::string line;
  while(std::getline(in,line))
  {
    const auto comment=line.find('#'); if(comment!=std::string::npos) line.resize(comment);
    std::istringstream row(line); row>>std::ws; if(row.eof()) continue;
    double x,y,z; require(bool(row>>x>>y>>z) && std::isfinite(x) && std::isfinite(y) && std::isfinite(z),"Invalid XYZ point");
    row>>std::ws; require(row.eof(),"XYZ requires exactly three columns"); points.emplace_back(x,y,z);
  }
  require(!in.bad() && !points.empty(),"Empty/unreadable XYZ"); return points;
}
std::ofstream file(const fs::path& path)
{
  std::ofstream out(path); require(bool(out),"Cannot write direct output"); out.exceptions(std::ios::badbit|std::ios::failbit);
  out<<std::setprecision(17)<<std::boolalpha; return out;
}
template<class Range> void array(std::ostream& out,const Range& v)
{ out<<'['; bool first=true; for(const auto& x:v) { if(!first) out<<','; first=false; out<<x; } out<<']'; }
std::vector<HS::Vec3> randomPoints(const SparseVoxelOccupancy& o,std::size_t count)
{
  std::mt19937_64 generator(20260909); std::uniform_real_distribution<double> unit(-.05,1.05);
  const auto& b=o.sampling_box; std::vector<HS::Vec3> points; points.reserve(count);
  for(std::size_t i=0;i<count;++i)
    points.push_back({b.lower[0]+unit(generator)*(b.upper[0]-b.lower[0]),b.lower[1]+unit(generator)*(b.upper[1]-b.lower[1]),
                      b.lower[2]+unit(generator)*(b.upper[2]-b.lower[2])});
  return points;
}

// Scene acceptance uses saved-mesh vertices. Keep a bounded numerical bridge
// from the separately certified hard DAG to the LSE field, without SDF or
// gradient diagnostics. The 64 candidate locations are independent of cell count.
SmoothDistanceAudit sceneMinimalAudit(const Options& o,const SparseVoxelOccupancy& occupancy,
  const OctreeBoundary& boundary,const BoundaryDirectResult& tree,const std::vector<VoxelPoint>& raw,const HS::CompiledTree& hard,
  const HS::SmoothTree& smooth,Metrics& metrics)
{
  struct Point { HS::Vec3 point; bool raw=false; };
  std::vector<Point> points;std::vector<HS::ValidationPointKey> keys;
  points.reserve(64);keys.reserve(64);
  const auto add=[&](const HS::Vec3& point,bool raw=false) {
    const HS::ValidationPointKey key(point);
    for(std::size_t i=0;i<keys.size();++i) if(keys[i]==key) { points[i].raw|=raw;return; }
    require(points.size()<64,"Minimal audit probe cap exceeded");
    keys.push_back(key);points.push_back({point,raw});
  };
  const auto pick=[](std::size_t count,std::size_t cap,const auto& take) {
    const auto n=std::min(count,cap);
    for(std::size_t i=0;i<n;++i) {
      // Include both ends without multiplying a potentially large count.
      const auto id=n==1 ? 0 : ((count-1)/(n-1))*i+((count-1)%(n-1))*i/(n-1);
      take(id);
    }
  };
  pick(raw.size(),8,[&](std::size_t i) { add({raw[i].x(),raw[i].y(),raw[i].z()},true); });
  // Native occupancy validation checks every input point; numerical auditing
  // samples at most eight input points and eight occupied keys.
  pick(occupancy.occupied_voxels.size(),8,[&](std::size_t i) {
    const auto b=octreeGridBox(occupancy.occupied_voxels[i],{1,1,1},o.h);
    add({b.lower[0]+(b.upper[0]-b.lower[0])/2,b.lower[1]+(b.upper[1]-b.lower[1])/2,
         b.lower[2]+(b.upper[2]-b.lower[2])/2});
  });
  const auto& box=occupancy.sampling_box;double exterior[3][3];
  for(unsigned a=0;a<3;++a) {
    exterior[a][0]=box.lower[a]-o.h*.25;
    exterior[a][1]=box.lower[a]+(box.upper[a]-box.lower[a])/2;
    exterior[a][2]=box.upper[a]+o.h*.25;
  }
  for(unsigned x=0;x<3;++x)for(unsigned y=0;y<3;++y)for(unsigned z=0;z<3;++z)
    add({exterior[0][x],exterior[1][y],exterior[2][z]});
  pick(boundary.patches.size(),7,[&](std::size_t i) {
    const auto& patch=boundary.patches[i];const auto c=octreeBoundaryCorners(patch);double p[3];
    for(unsigned a=0;a<3;++a) {
      const double lo=static_cast<double>(c[0][a])*o.h,hi=static_cast<double>(c[2][a])*o.h;
      p[a]=lo+(hi-lo)/2;
    }
    for(const double offset:{0.,-.25,.25}) {
      auto q=HS::Vec3{p[0],p[1],p[2]};
      if(patch.axis==0)q.x+=patch.sign*offset*o.h;
      else if(patch.axis==1)q.y+=patch.sign*offset*o.h;
      else q.z+=patch.sign*offset*o.h;
      add(q);
    }
  });
  require(!points.empty() && points.size()<=64,"Invalid minimal audit probe schedule");
  const auto count=points.size(),hard_work=hard.workPerQuery(),smooth_work=smooth.workPerQuery();
  require(hard_work && count<=o.max_probe_ops/hard_work,"Minimal hard probe work limit");
  require(smooth_work<=std::numeric_limits<std::size_t>::max()-64 &&
          count<=o.distance_audit.max_work/(smooth_work+64),"Minimal LSE audit work limit");
  HS::detail::BatchWorkerPool pool(o.distance_audit.workers);
  std::vector<std::vector<double>> hard_workspace(o.distance_audit.workers,hard.makeWorkspace());
  std::vector<std::vector<double>> smooth_workspace(o.distance_audit.workers,smooth.makeValueWorkspace());
  std::vector<double> q(count),values(count);
  auto start=Clock::now();
  HS::detail::evaluatePointBatch(count,pool,[&](std::size_t worker,std::size_t begin,std::size_t end) {
    for(auto i=begin;i<end;++i)q[i]=hard.evaluate(points[i].point,hard_workspace[worker]);
  });
  metrics["tested_points"]=metrics["raw_points_classified_free"]=metrics["world_sign_errors"]=0;
  metrics["scalar_cross_checks"]=metrics["scalar_cross_check_errors"]=0;
  for(std::size_t i=0;i<count;++i) {
    const auto& p=points[i];const int expected=boundaryDirectExpectedSign(tree,o.h,p.point);
    const int actual=(q[i]>0)-(q[i]<0);const bool occupied=occupancy.contains(p.point);
    ++metrics["tested_points"];
    if(!std::isfinite(q[i]) || actual!=expected || occupied!=(expected>=0) || (p.raw && !occupied)) {
      ++metrics["world_sign_errors"];throw std::runtime_error("Minimal hard world-sign check failed");
    }
  }
  metrics["probe_validation_ms"]=ms(start);
  metrics["world_probe_evaluations"]=count;metrics["world_probe_cache_hits"]=0;
  metrics["world_audit_workers"]=o.distance_audit.workers;metrics["world_batch_size"]=count;
  metrics["world_batch_flushes"]=1;metrics["world_peak_batch_probes"]=count;
  metrics["world_bounded_point_cache"]=metrics["world_point_cache_storage_bytes"]=metrics["world_point_cache_evictions"]=0;
  start=Clock::now();
  HS::detail::evaluatePointBatch(count,pool,[&](std::size_t worker,std::size_t begin,std::size_t end) {
    for(auto i=begin;i<end;++i)values[i]=smooth.evaluate(points[i].point,smooth_workspace[worker]);
  });
  SmoothDistanceAudit result;auto& m=result.metrics;
  m["bound_errors"]=m["upper_order_errors"]=m["false_free_count"]=0;
  for(std::size_t i=0;i<count;++i) {
    const double hard_value=-q[i],value=values[i];
    const auto& p=points[i];const bool occupied=occupancy.contains(p.point);
    const double tolerance=64*std::numeric_limits<double>::epsilon()*smooth.sourceNodeCount()*
      (1+std::max(std::abs(hard_value),std::abs(value)));
    m["upper_order_errors"]+=value>hard_value;
    m["bound_errors"]+=hard_value-value>smooth.errorBound()+tolerance;
    m["false_free_count"]+=value>0 && occupied;
    require(std::isfinite(value) && value<=hard_value && hard_value-value<=smooth.errorBound()+tolerance &&
            !(value>0 && occupied),"Minimal LSE finite/conservativeness/bound check failed");
    result.probes.push_back({p.point,{},hard_value,value,0.});
  }
  m["probe_limit"]=64;m["distance_probes"]=m["probe_evaluations"]=m["retained_probes"]=count;
  m["audit_workers"]=o.distance_audit.workers;m["peak_batch_probes"]=count;
  m["full_numeric_audit_performed"]=m["gradient_audit_performed"]=m["reference_distance_audit_performed"]=m["zero_ray_audit_performed"]=0;
  m["work_used"]=count*(smooth_work+64);m["audit_ms"]=ms(start);
  metrics["sdf_reference_prepare_ms"]=0;metrics["sdf_validation_ms"]=m["audit_ms"];
  metrics["validation_ms"]=metrics["certificate_ms"]+metrics["probe_validation_ms"];
  return result;
}

template<class Function> double queryMedian(const std::vector<HS::Vec3>& points,Function f)
{
  std::vector<double> times; volatile double sink=0;
  for(const auto& p:points) sink=f(p);
  for(unsigned repeat=0;repeat<7;++repeat)
  {
    double sum=0; const auto start=Clock::now();
    for(unsigned round=0;round<5;++round) for(const auto& p:points) sum+=f(p);
    times.push_back(ms(start)*1000/(5*points.size())); sink=sum;
  }
  (void)sink; std::sort(times.begin(),times.end()); return times[3];
}
void writeDirectTree(const fs::path& path,const BoundaryDirectResult& r,const char* kind)
{
  auto out=file(path);
  out<<"{\"pipeline\":\"boundary-direct\",\"length_unit\":\"m\",\"halfspace_offset_unit\":\"m\","
     <<"\"tree_kind\":\""<<kind<<"\",\"sign_convention\":\"psi(x)=n^T x-offset; inside iff root<=0\",\"leaves\":[";
  for(std::size_t i=0;i<r.tree.leaves.size();++i)
  {
    const auto& p=r.tree.leaves[i];
    out<<(i ? "," : "")<<"{\"id\":"<<p.id<<",\"normal\":["<<p.normal.x<<','<<p.normal.y<<','<<p.normal.z
       <<"],\"point\":["<<p.point.x<<','<<p.point.y<<','<<p.point.z<<"],\"offset\":"<<p.offset<<",\"convex_part_ids\":";
    array(out,p.convex_part_ids); out<<",\"source_face_ids\":";array(out,p.source_face_ids);out<<'}';
  }
  out<<"],\"nodes\":[";
  for(std::size_t i=0;i<r.serialized.nodes.size();++i)
  {
    const auto& n=r.serialized.nodes[i];
    out<<(i ? "," : "")<<"{\"id\":"<<n.id<<",\"type\":\""<<HS::operatorName(n.op)
       <<"\",\"leaf_id\":"<<n.leaf_id<<",\"children\":";
    array(out,n.children);out<<'}';
  }
  out<<"],\"root_id\":"<<r.serialized.root_id<<"}\n";out.close();
}
void geometryOutputs(const Options& o,const SparseVoxelOccupancy& occupancy,const OctreeBoundary& boundary,
                     const BoundaryDirectResult& r,const BoundarySignDiagnostics& d,const Metrics& m)
{
  writeDirectTree(o.output/"free_direct_tree_raw.json",r,"raw");
  writeDirectTree(o.output/"free_direct_tree_simplified.json",r,"simplified");
  writeVoxelBoundary(o.output,o.h,boundary);
  writeBoundaryDirectDiagnostics(o.output/"boundary_sign_diagnostics.json",r,d);
  auto registry=file(o.output/"boundary_supports.json"); registry<<"{\"length_unit\":\"m\",\"supports\":[";
  for(std::size_t i=0;i<r.registry.supports.size();++i)
  {
    const auto& s=r.registry.supports[i]; registry<<(i ? "," : "")<<"{\"id\":"<<i<<",\"axis\":"<<s.axis
      <<",\"coordinate_grid\":"<<s.coordinate<<",\"coordinate_m\":"<<static_cast<double>(s.coordinate)*o.h<<",\"patches\":";
    array(registry,s.patches); registry<<'}';
  }
  registry<<"],\"leaf_sources\":[";
  for(std::size_t i=0;i<r.leaf_sources.size();++i)
    registry<<(i ? "," : "")<<"{\"leaf_id\":"<<i<<",\"support\":"<<r.leaf_sources[i].first<<",\"sign\":"<<r.leaf_sources[i].second<<'}';
  registry<<"]}\n"; registry.close();
  auto splits=file(o.output/"direct_splits.json");
  splits<<"{\"rule\":\"min(mixed_children,max_child_canonical_cells,axis,cut_rank)\",\"includes_unbounded_cells\":true,\"dimensions\":";
  array(splits,r.dimensions); splits<<",\"splits\":[";
  for(std::size_t i=0;i<r.splits.size();++i)
  {
    const auto& s=r.splits[i]; splits<<(i ? "," : "")<<"{\"lower\":"; array(splits,s.lower); splits<<",\"upper\":"; array(splits,s.upper);
    splits<<",\"support\":"<<s.support<<",\"cut_rank\":"<<s.cut<<",\"left_occupied\":"<<s.left_occupied<<",\"right_occupied\":"<<s.right_occupied<<'}';
  }
  splits<<"]}\n"; splits.close();
  auto reference=file(o.output/"occupancy_reference.json");
  reference<<"{\"schema\":2,\"debug_only\":true,\"backend\":\"voxels\",\"voxel_size\":"<<o.h<<",\"occupied_keys\":[";
  for(std::size_t i=0;i<occupancy.occupied_voxels.size();++i) { if(i) reference<<','; array(reference,occupancy.occupied_voxels[i]); }
  reference<<"]}\n"; reference.close();
  auto validation=file(o.output/"validation_report.json");
  validation<<"{\"passed\":true,\"strict_sign_certified\":true,\"standalone_tree_is_strict_complement\":true,"
    <<"\"zero_level_set\":\"boundary_of_closed_voxel_union\",\"certificate\":\"all_support_plane_arrangement_strata_including_unbounded\","
    <<"\"tested_points\":"<<m.at("tested_points")<<",\"raw_points_classified_free\":"<<m.at("raw_points_classified_free")
    <<",\"world_sign_errors\":"<<m.at("world_sign_errors")
    <<",\"scalar_cross_checks\":"<<m.at("scalar_cross_checks")<<",\"scalar_cross_check_errors\":"<<m.at("scalar_cross_check_errors")
    <<",\"floating_probe_scope\":\""<<(o.minimal_audit ? "bounded_64" : "full_voxel_probes")<<"\""
    <<",\"full_world_probe_audit_performed\":"<<!o.minimal_audit
    <<",\"query_backend\":\""<<(o.dag ? "dag" : "recursive")<<"\",\"failures\":[]}\n";
  validation.close();
}
} // namespace

int runBoundaryDirectPipeline(int argc,char** argv)
{
  try
  {
    auto o=parse(argc,argv);if(o.stage!="all")fs::remove(o.output/"strict_free_space.json"); Metrics m; auto start=Clock::now(); const auto raw=readCloud(o.input); m["input_io_ms"]=ms(start);
    const auto core=Clock::now(); start=Clock::now();
    SparseVoxelOccupancy occupancy;OctreeBoundary boundary;BoundaryDirectResult r;
    if(o.stage=="audit") {
      const auto current_io=m["input_io_ms"];
      direct_checkpoint::load(o.checkpoint,o.h,occupancy,boundary,r,m);
      m["input_io_ms"]=current_io;m["construction_restored"]=1;
      require(r.construction_interned && r.emitted_nodes<=o.work.max_dag_nodes && r.emitted_edges<=o.work.max_dag_edges &&
        r.allocated_nodes<=o.work.max_nodes && r.split_checks<=o.work.max_split_checks && r.expression_depth<=o.work.max_depth &&
        r.recursion_depth<=o.work.max_depth && r.occupied.size()<=o.work.max_canonical_cells,"Restored construction exceeds current build limits");
    } else {
      occupancy=buildSparseVoxelOccupancy(raw,o.h);m["occupancy_ms"]=ms(start);
      boundary=extractSparseVoxelBoundary(occupancy);r=buildBoundaryDirectTree(occupancy,boundary,o.work);
      m["geometry_core_ms"]=ms(core);
    }
    start=Clock::now();
    std::shared_ptr<const HS::CompiledTree> program; std::vector<double> workspace;
    if(o.dag || o.cross_check || o.smooth)
    {
      if(r.construction_interned && o.share_subexpressions)
        program=std::make_shared<const HS::CompiledTree>(r.serialized,r.tree.leaves,HS::preinterned_program);
      else program=std::make_shared<const HS::CompiledTree>(r.serialized,r.tree.leaves,o.share_subexpressions);
      if(o.dag || o.cross_check) workspace=program->makeWorkspace();
    }
    m["evaluator_compile_ms"]=program ? ms(start) : 0;
    std::optional<HS::SmoothTree> smooth;
    std::vector<double> smooth_workspace; std::vector<HS::ValueGradient> gradient_workspace;
    start=Clock::now();
    if(o.smooth)
    {
      smooth.emplace(program,o.smoothing);
      require(&smooth->compiledProgram()==program.get(),"Smooth tree did not retain the shared execution program");
      smooth_workspace=smooth->makeValueWorkspace();
      if(!o.minimal_audit)gradient_workspace=smooth->makeGradientWorkspace();
    }
    if(smooth) m["smooth_compile_ms"]=ms(start);
    constexpr std::size_t automatic_cache_min_work=256;
    const bool use_validation_cache=smooth && !o.minimal_audit && (o.validation_cache==ValidationCacheMode::Exact ||
      (o.validation_cache==ValidationCacheMode::Auto && smooth->workPerQuery()>=automatic_cache_min_work));
    o.distance_audit.cache_probes=use_validation_cache;
    m["validation_cache_requested_auto"]=o.validation_cache==ValidationCacheMode::Auto;
    m["validation_cache_selected"]=use_validation_cache;
    m["validation_cache_auto_min_work"]=automatic_cache_min_work;
    const std::size_t query_work=o.dag ? program->workPerQuery() : r.expanded_nodes;
    require(!o.cross_check || program->workPerQuery()<=std::numeric_limits<std::size_t>::max()-r.expanded_nodes,
            "Direct cross-check work estimate overflow");
    const std::size_t probe_work=o.cross_check ? program->workPerQuery()+r.expanded_nodes : query_work;
    const auto value=[&](const HS::Vec3& p) { return o.dag ? program->evaluate(p,workspace) : HS::evaluate(r.tree.raw,r.tree.leaves,p); };
    if(o.stage=="audit")m["audit_restore_and_compile_ms"]=ms(core);
    else m["core_runtime_ms"]=m["core_build_time"]=ms(core);
    if(o.stage=="build") {
      fs::create_directories(o.output);start=Clock::now();
      direct_checkpoint::save(o.checkpoint,o.h,occupancy,boundary,r,m);
      m["construction_checkpoint_export_ms"]=ms(start);
      auto metrics=file(o.output/"construction_metrics.json");metrics<<'{';bool first=true;
      for(const auto& item:m) { metrics<<(first ? "" : ",")<<'"'<<item.first<<"\":"<<item.second;first=false; }metrics<<"}\n";metrics.close();
      auto entry=file(o.output/"construction.json");entry<<"{\"schema\":1,\"validated\":false,\"scope\":\"Private construction checkpoint; not a publishable model\"}\n";entry.close();
      std::cout<<"Construction saved; unvalidated, no model published.\n";return 0;
    }
    start=Clock::now(); validateSparseVoxelOccupancy(occupancy,raw); const auto d=validateBoundaryDirectTree(occupancy,boundary,r,o.work);
    m["certificate_ms"]=ms(start);
    if(!d.applied || !d.strict_sign_certified)
    {
      fs::create_directories(o.output); writeBoundaryDirectDiagnostics(o.output/"boundary_sign_failure.json",r,d);
      throw std::runtime_error("Direct strict sign certificate failed/skipped; no new tree published. See boundary_sign_failure.json");
    }
    std::optional<HS::ValidationValueCache> validation_cache;
    std::optional<BoundaryDistanceReference> distance_reference; std::optional<SmoothDistanceAudit> distance_audit;
    m["audit_minimal"]=o.minimal_audit;m["full_world_probe_audit_performed"]=!o.minimal_audit;
    if(o.minimal_audit)distance_audit=sceneMinimalAudit(o,occupancy,boundary,r,raw,*program,*smooth,m);
    else {
    start=Clock::now(); std::size_t budget=o.max_probe_ops/probe_work;
    if(use_validation_cache && o.dag) validation_cache.emplace(program,
      o.distance_audit.bounded_point_cache ? o.distance_audit.point_cache_capacity : 200000,o.distance_audit.bounded_point_cache);
    m["tested_points"]=m["world_sign_errors"]=m["raw_points_classified_free"]=0;
    m["scalar_cross_checks"]=m["scalar_cross_check_errors"]=0;
    {
    HS::detail::BatchWorkerPool pool(o.distance_audit.workers);
    std::vector<std::vector<double>> worker_work(o.distance_audit.workers,program ? program->makeWorkspace() : std::vector<double>{});
    const auto check_value=[&](const HS::Vec3& p,bool is_raw,double q) {
      const int actual=(q>0)-(q<0);
      if(o.cross_check)
      {
        const double reference=o.dag ? HS::evaluate(r.tree.raw,r.tree.leaves,p) : program->evaluate(p,workspace);
        ++m["scalar_cross_checks"];
        if(q!=reference || std::signbit(q)!=std::signbit(reference))
        { ++m["scalar_cross_check_errors"]; throw std::runtime_error("Direct compiled/recursive scalar or signed-zero mismatch"); }
      }
      const int expected=boundaryDirectExpectedSign(r,o.h,p); const bool occupied=occupancy.contains(p);
      ++m["tested_points"]; m["raw_points_classified_free"]+=is_raw && q<0;
      if(!std::isfinite(q) || actual!=expected || occupied!=(expected>=0) || (is_raw && !occupied))
      {
        ++m["world_sign_errors"]; std::ostringstream why;
        why<<std::setprecision(17)<<"Direct world sign failure at ("<<p.x<<','<<p.y<<','<<p.z<<"): expected "<<expected<<", q="<<q;
        throw std::runtime_error(why.str());
      }
    };
    std::vector<HS::Vec3> points;std::vector<unsigned char> raw_flags;
    const auto capacity=o.distance_audit.batch_size;
    points.reserve(capacity);raw_flags.reserve(capacity);
    std::size_t flushes=0,peak=0;
    const auto flush=[&] {
      if(points.empty())return;
      ++flushes;peak=std::max(peak,points.size());std::vector<double> values(points.size());
      if(validation_cache)validation_cache->evaluateBatch(points,values,pool,worker_work);
      else if(o.dag)HS::detail::evaluatePointBatch(points.size(),pool,[&](std::size_t worker,std::size_t begin,std::size_t end) {
        for(auto i=begin;i<end;++i)values[i]=program->evaluate(points[i],worker_work[worker]);
      });
      else for(std::size_t i=0;i<points.size();++i)values[i]=value(points[i]);
      for(std::size_t i=0;i<points.size();++i)check_value(points[i],raw_flags[i],values[i]);
      points.clear();raw_flags.clear();
    };
    const auto check=[&](const HS::Vec3& p,bool is_raw=false) {
      require(budget>0,"Direct world probe work limit; no new tree published");--budget;
      points.push_back(p);raw_flags.push_back(is_raw);if(points.size()==capacity)flush();
    };
    require(raw.size()<=budget && o.samples<=budget-raw.size(),"Direct requested probe work limit");
    for(const auto& p:raw) check({p.x(),p.y(),p.z()},true);
    for(const auto& key:occupancy.occupied_voxels)
    {
      const auto b=octreeGridBox(key,{1,1,1},o.h);
      check({b.lower[0]+(b.upper[0]-b.lower[0])/2,b.lower[1]+(b.upper[1]-b.lower[1])/2,b.lower[2]+(b.upper[2]-b.lower[2])/2});
      for(unsigned mask=0;mask<8;++mask) check({(mask&1)?b.upper[0]:b.lower[0],(mask&2)?b.upper[1]:b.lower[1],(mask&4)?b.upper[2]:b.lower[2]});
    }
    for(const auto& patch:boundary.patches)
    {
      const auto corners=octreeBoundaryCorners(patch); double p[3]{};
      for(unsigned a=0;a<3;++a) { const double lo=static_cast<double>(corners[0][a])*o.h,hi=static_cast<double>(corners[2][a])*o.h; p[a]=lo+(hi-lo)/2; }
      check({p[0],p[1],p[2]}); p[patch.axis]-=.25*o.h; check({p[0],p[1],p[2]}); p[patch.axis]+=.5*o.h; check({p[0],p[1],p[2]});
    }
    for(const auto& p:randomPoints(occupancy,o.samples)) check(p);
    flush();m["world_audit_workers"]=o.distance_audit.workers;
    m["world_batch_size"]=capacity;m["world_batch_flushes"]=flushes;m["world_peak_batch_probes"]=peak;
    }
    m["world_bounded_point_cache"]=o.distance_audit.bounded_point_cache;
    m["world_point_cache_storage_bytes"]=validation_cache ? validation_cache->boundedStorageBytes() : 0;
    m["world_point_cache_evictions"]=validation_cache ? validation_cache->evictions() : 0;
    m["world_probe_cache_hits"]=validation_cache ? validation_cache->hits() : 0;
    m["world_probe_evaluations"]=validation_cache ? validation_cache->evaluations() : m["tested_points"];
    m["probe_validation_ms"]=ms(start); m["validation_ms"]=m["certificate_ms"]+m["probe_validation_ms"]; m["total_ms"]=ms(core);
    }
    if(smooth)
    {
      if(!o.minimal_audit) {
      start=Clock::now(); distance_reference.emplace(o.h,boundary);
      m["sdf_reference_prepare_ms"]=ms(start); start=Clock::now();
      distance_audit=auditSmoothDistance(occupancy,boundary,raw,randomPoints(occupancy,o.samples),*smooth,*distance_reference,
                                        o.distance_audit,validation_cache ? &*validation_cache : nullptr);
      m["sdf_validation_ms"]=ms(start)+m["sdf_reference_prepare_ms"];
      distance_audit->metrics["full_numeric_audit_performed"]=1;
      }
      for(const auto& item:distance_audit->metrics) m["distance_"+item.first]=item.second;
      m["exact_validation_ms"]=m["validation_ms"]; m["validation_ms"]+=m["sdf_validation_ms"]; m["total_ms"]=ms(core);
      m["lse_beta"]=smooth->beta(); m["lse_error_bound_m"]=smooth->errorBound(); m["lse_path_weight"]=smooth->errorWeight();
      m["smooth_program_bytes"]=smooth->programBytes();
      m["smooth_checked_zero_kernel"]=smooth->checkedZeroKernelEnabled();
      m["smooth_checked_zero_kernel_active"]=smooth->checkedZeroKernelActive();
      m["smooth_execution_nodes"]=smooth->nodeCount(); m["smooth_shared_nodes"]=smooth->sharedNodeCount();
      m["smooth_execution_edges"]=smooth->edgeCount();
      m["smooth_exp_calls_per_query"]=smooth->expCallsPerQuery(); m["smooth_log_calls_per_query"]=smooth->logCallsPerQuery();
      m["smooth_binary_kernel"]=smooth->binaryKernelEnabled(); m["smooth_binary_nodes"]=smooth->binaryNodeCount();
      m["smooth_generic_nodes"]=smooth->logCallsPerQuery()-smooth->binaryNodeCount();
      m["smooth_reuses_compiled_program"]=1;
      m["smooth_value_workspace_bytes"]=smooth_workspace.capacity()*sizeof(double);
      m["smooth_gradient_workspace_bytes"]=gradient_workspace.capacity()*sizeof(HS::ValueGradient);
      m["validation_cache_entries"]=validation_cache ? validation_cache->size() : 0;
    }
    m["raw_points"]=raw.size(); m["occupied_voxels"]=occupancy.occupied_voxels.size(); m["voxel_size"]=o.h;
    m["octree_nodes"]=m["free_rectangles"]=m["free_prisms"]=m["exterior_free_branches"]=m["fallback"]=m["simplifier_applied"]=0;
    m["raw_exposed_faces"]=boundary.faces.size(); m["merged_boundary_patches"]=boundary.patches.size();
    m["boundary_extraction_ms"]=boundary.extraction_ms; m["boundary_merge_ms"]=boundary.merge_ms;
    m["registry_ms"]=r.registry_ms; m["canonical_ms"]=r.canonical_ms; m["tree_ms"]=r.tree_ms;
    m["canonical_cells"]=r.occupied.size(); m["split_count"]=r.splits.size(); m["split_checks"]=r.split_checks;
    m["allocated_tree_nodes"]=r.allocated_nodes;
    m["dag_edges"]=r.dag_edges; m["emitted_dag_nodes"]=r.emitted_nodes; m["emitted_dag_edges"]=r.emitted_edges;
    m["expanded_counts_saturated"]=r.expanded_counts_saturated;
    m["expanded_limit_enforced"]=o.work.enforce_expanded_limit;
    m["construction_interned"]=r.construction_interned;
    m["expression_materialized"]=bool(r.tree.raw);
    m["sign_planned_strata"]=d.planned_strata; m["sign_estimated_operations"]=d.estimated_operations;
    m["sign_operation_budget"]=o.work.signs.max_sign_operations;
    m["sign_packed_work_estimate"]=d.packed_operations;m["sign_packed_budget_v2"]=d.packed_budget;
    m["tree_nodes"]=m["raw_tree_nodes"]=m["constructed_tree_nodes"]=m["simplified_tree_nodes"]=r.constructed_nodes;
    m["expanded_node_references"]=r.expanded_nodes; m["plane_references"]=r.expanded_plane_refs;
    m["query_node_visits"]=o.dag ? program->nodeCount() : r.expanded_nodes;
    m["query_work_estimate"]=query_work; m["query_cross_check_enabled"]=o.cross_check;
    m["execution_structural_sharing"]=o.share_subexpressions;
    m["compiled_shared_nodes"]=program ? program->sharedNodeCount() : 0;
    m["compiled_program_bytes"]=program ? program->programBytes() : 0;
    m["execution_program_instances"]=program ? 1 : 0;
    m["query_workspace_bytes"]=workspace.capacity()*sizeof(double);
    m["unique_halfspaces"]=r.tree.leaves.size(); m["recursion_depth"]=r.recursion_depth; m["expression_depth"]=r.expression_depth;
    m["phi_full"]=r.phi_full; m["phi_folded"]=r.phi_folded;
    m["artificial_zero_faces"]=d.free_zeros[2]; m["artificial_zero_edges"]=d.free_zeros[1]; m["artificial_zero_vertices"]=d.free_zeros[0];
    m["occupied_zero_faces"]=d.occupied_zeros[2]; m["occupied_zero_edges"]=d.occupied_zeros[1]; m["occupied_zero_vertices"]=d.occupied_zeros[0];
    m["strata_count"]=d.strata_count; m["true_boundary_sign_errors"]=d.boundary_sign_errors;
    m["sign_packed_propagation"]=o.work.signs.packed_sign_propagation;
    m["sign_propagation_batches"]=o.work.signs.packed_sign_propagation ? (d.strata_count+63)/64 : d.strata_count;
    m["strict_sign_certified"]=m["sign_certificate_applied"]=m["passed"]=1; m["query_benchmark_enabled"]=o.query;
    m["query_zero_guard_fraction"]=0;
    fs::create_directories(o.output);
    if(o.query)
    {
      const auto queries=randomPoints(occupancy,1024); std::vector<HS::Vec3> boundary_points;
      for(const auto& patch:boundary.patches) for(const auto& key:octreeBoundaryCorners(patch))
        if(boundary_points.size()<1024) boundary_points.push_back({static_cast<double>(key[0])*o.h,static_cast<double>(key[1])*o.h,static_cast<double>(key[2])*o.h});
      require(queries.size()+boundary_points.size()<=o.max_query_ops/query_work/36,"Direct query benchmark work limit");
      const auto strict=[&](const auto& p) { return value(p)<0; };
      start=Clock::now(); m["strict_free_query_us"]=m["query_time"]=queryMedian(queries,strict);
      m["boundary_strict_free_query_us"]=queryMedian(boundary_points,strict); m["query_benchmark_ms"]=ms(start);
      if(smooth)
      {
        const auto extra_work=2*smooth->workPerQuery()+distance_reference->patchCount();
        const auto remaining_query_work=o.max_query_ops/36-(queries.size()+boundary_points.size())*query_work;
        require(queries.size()<=remaining_query_work/extra_work,"Smooth query benchmark work limit");
        start=Clock::now();
        m["smooth_value_query_us"]=queryMedian(queries,[&](const auto& p) { return smooth->evaluate(p,smooth_workspace); });
        m["smooth_gradient_query_us"]=queryMedian(queries,[&](const auto& p) {
          const auto s=smooth->evaluateWithGradient(p,gradient_workspace); return s.value+s.gradient.x+s.gradient.y+s.gradient.z;
        });
        m["reference_sdf_query_us"]=queryMedian(queries,[&](const auto& p) { return distance_reference->signedDistance(p,occupancy); });
        m["smooth_query_benchmark_ms"]=ms(start);
      }
      auto samples=file(o.output/"query_samples.json"); samples<<'{';
      const auto group=[&](const char* name,const auto& ps,bool comma) {
        samples<<(comma?",":"")<<'"'<<name<<"\":[";
        for(std::size_t i=0;i<ps.size();++i) samples<<(i?",":"")<<'['<<ps[i].x<<','<<ps[i].y<<','<<ps[i].z<<']';
        samples<<']';
      };
      group("random",queries,false); group("boundary",boundary_points,true); samples<<",\"artificial_seams\":[]}\n"; samples.close();
    }
    start=Clock::now(); geometryOutputs(o,occupancy,boundary,r,d,m);
    if(smooth) writeSmoothDistance(o.output,*smooth,*distance_audit,o.minimal_audit);
    m["output_io_ms"]=ms(start);
    auto metrics=file(o.output/"benchmark.json");
    metrics<<"[{\"pipeline\":\"boundary-direct\",\"expression_mode\":\"direct\",\"occupancy_backend\":\"voxels\","
      <<"\"query_backend\":\""<<(o.dag ? "dag" : "recursive")<<"\",\"length_unit\":\"m\",\"time_unit\":\"ms\",\"query_time_unit\":\"us\"";
    for(const auto& item:m) metrics<<",\n\""<<item.first<<"\":"<<item.second;
    metrics<<"}]\n"; metrics.close();
    // Publish entry point LAST, only after all certification and export succeed.
    auto manifest=file(o.output/"strict_free_space.json");
    manifest<<"{\"schema\":2,\"length_unit\":\"m\",\"target\":\"R3_minus_closed_occupied_voxel_union\","
      <<"\"tree_set\":\"closure_of_nonoccupied_domain\",\"classifier\":\"root_lt_zero\",\"requires_zero_guard\":false,"
      <<"\"strict_sign_certified\":true,\"zero_level_set\":\"boundary_V\",\"fallback\":false,\"simplifier_applied\":false,"
      <<"\"tree\":\"free_direct_tree_simplified.json\",\"raw_tree\":\"free_direct_tree_raw.json\",\"is_signed_distance\":false,"
      <<"\"query_backend\":\""<<(o.dag ? "dag" : "recursive")<<"\",\"occupancy_backend\":\"voxels\",\"occupancy_reference\":\"occupancy_reference.json\",\"occupancy_reference_required_for_query\":false}\n";
    manifest.close();
    std::cout<<"Boundary direct: certified q<0 free, q=0 true voxel boundary, q>0 occupied interior; root-only query.\n";
    if(smooth) std::cout<<"Smooth distance: positive-free upper-LSE proxy with analytic gradient; shifted zero set, NOT exact Euclidean SDF.\n";
    for(const auto& item:m) std::cout<<item.first<<": "<<item.second<<'\n';
    return 0;
  }
  catch(const std::exception& e) { std::cerr<<"Boundary direct error: "<<e.what()<<'\n'; return 1; }
}
} // namespace rokae_demo
