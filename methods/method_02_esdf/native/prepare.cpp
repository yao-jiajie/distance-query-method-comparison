#include "adapter.h"
#include <fcl/geometry/shape/convex.h>
#include <atomic>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>

namespace method02 {
namespace {
mora::SE3 matrix(const Json& j) {
  auto m=mora::SE3::Identity();for(int r=0;r<4;++r)for(int c=0;c<4;++c)m.matrix()(r,c)=j.at(r).at(c);return m;
}
Json rows(const Pose& p) {
  Json j=Json::array();for(int r=0;r<4;++r)j.push_back({p[4*r],p[4*r+1],p[4*r+2],p[4*r+3]});return j;
}
Json export_model(method01::Scene& scene,const Json& baseline) {
  const auto zero=scene.inspect(State{});const auto inventory=scene.inventory();
  auto robot=std::make_shared<mora::Robot>(baseline.at("robot").at("urdf").get<std::string>(),mora::CollisionModelType::kMixGroup,0,false);
  robot->SetBaseTransform(matrix(baseline.at("robot").at("base_transform")));
  std::vector<mora::kinodynamics::LinkDH> dh;
  for(const auto& d:baseline.at("robot").at("calibrated_dh"))dh.emplace_back(d.at(0),d.at(1),d.at(2),d.at(3));
  robot->SetDHparams(dh,mora::GeometricCompensationType::kFull);
  if(robot->GetFlexibility().norm()!=0.)throw std::runtime_error("Nonzero flexibility cannot be imported into rigid SHUA kinematics");
  const auto effective=robot->GetDHparams();const auto directions=robot->GetJointDirection();
  const auto base=pose(zero.at("link_poses").at(0));
  Json model={{"base",rows(base)},{"nodes",Json::array()},{"bodies",Json::array()},{"spheres",Json::array()},{"pairs",Json::array()},
    {"source","SHUA adapters/mora/core.py: calibrated effective DH axes and MORA zero-frame anchors"}};
  Pose chain=Identity();std::map<std::string,int> group_ids;
  std::map<std::string,int> object_ids;
  for(const auto& p:inventory.at("objects"))object_ids.emplace(p.at("id").get<std::string>(),p.at("index").get<int>());
  for(std::size_t i=0;i<8;++i) {
    Json twist={0.,0.,0.,0.,0.,0.};
    if(i==0) {
      const auto& e=effective.at(0);DhRow row;row.a=e.a;row.alpha=e.alpha;row.d=e.d;row.theta=e.theta;chain=DhTransform(row,true);
    }else if(i<7) {
      const double dir=directions.at(i-1);const mora::Vector3 axis(chain[2]*dir,chain[6]*dir,chain[10]*dir),point(chain[3],chain[7],chain[11]);
      const mora::Vector3 v=-axis.cross(point);twist={axis.x(),axis.y(),axis.z(),v.x(),v.y(),v.z()};
      const auto& e=effective.at(i);DhRow row;row.a=e.a;row.alpha=e.alpha;row.d=e.d;row.theta=e.theta;chain=Compose(chain,DhTransform(row,false));
    }
    const auto home=Compose(InverseRigid(base),pose(zero.at("link_poses").at(i)));
    model["nodes"].push_back({{"id",i},{"parent",i==0 ? -1 : int(i)-1},{"kind",i>0 && i<7 ? 1 : 0},{"q_index",i>0 && i<7 ? int(i)-1 : -1},{"twist",twist},{"home",rows(home)}});
    const auto& group=baseline.at("sphere_groups").at(i);group_ids.emplace(group.at("name").get<std::string>(),int(i));
    model["bodies"].push_back({{"id",i},{"node",i},{"name",group.at("name")},{"transform",inventory.at("sphere_frames").at(i)}});
    for(const auto& s:group.at("spheres"))model["spheres"].push_back({{"id",object_ids.at(s.at("id").get<std::string>())},{"source_id",s.at("id")},{"body",i},{"center_m",s.at("center_m")},{"radius_m",s.at("radius_m")}});
  }
  int pair=0;
  for(auto it=inventory.at("enabled_group_pairs").begin();it!=inventory.at("enabled_group_pairs").end();++it)if(it.value().at("channel")=="self") {
    auto split=it.key().find(" | ");
    model["pairs"].push_back({{"id",pair++},{"map_id",-1},{"body_a",group_ids.at(it.key().substr(0,split))},{"body_b",group_ids.at(it.key().substr(split+3))},{"kind",0},{"category",1}});
  }
  if(pair!=17)throw std::runtime_error("Expected seventeen self body pairs");
  for(int i=1;i<8;++i)model["pairs"].push_back({{"id",1000+i},{"map_id",0},{"body_a",i},{"body_b",-1},{"kind",1},{"category",0}});
  return model;
}
Json export_geometry(const method01::Scene& scene) {
  Json parts=Json::array();
  for(const auto& p:scene.engine().pieces())if(!p.moving) {
    auto* convex=dynamic_cast<const fcl::Convexd*>(p.fcl->collisionGeometry().get());
    if(!convex)throw std::runtime_error("Fixed runtime geometry is not FCL Convex");
    Json vertices=Json::array(),triangles=Json::array();
    for(const auto& v:convex->getVertices()) {
      const mora::Vector3 w=p.fcl->getTransform()*v;vertices.push_back({w.x(),w.y(),w.z()});
    }
    const auto& faces=convex->getFaces();std::size_t k=0;
    for(int f=0;f<convex->getFaceCount();++f) {
      const int n=faces.at(k++);if(n<3)throw std::runtime_error("Degenerate runtime convex face");
      for(int t=1;t+1<n;++t)triangles.push_back({faces.at(k),faces.at(k+t),faces.at(k+t+1)});
      k+=n;
    }
    if(k!=faces.size())throw std::runtime_error("Unexpected convex polygon layout");
    parts.push_back({{"id",p.id},{"baseline_index",std::size_t(&p-scene.engine().pieces().data())},{"vertices_world_m",vertices},{"triangles",triangles}});
  }
  if(parts.size()!=288)throw std::runtime_error("Expected exactly 288 runtime fixed convex pieces");
  return {{"source","Exact FCL Convex vertices/faces/transforms loaded by the frozen Method1B request"},{"parts",parts}};
}
}

int prepare(const Json& request) {
  const std::filesystem::path directory=request.at("field_directory").get<std::string>();
  std::filesystem::create_directories(directory);
  const auto baseline=read_json(request.at("baseline_request").get<std::string>());
  const auto start=Clock::now();method01::Scene scene(baseline);
  const auto model=export_model(scene,baseline);const auto geometry=export_geometry(scene);
  write_json(directory/"model.json",model);write_json(directory/"geometry.json",geometry);write_json(directory/"inventory.json",scene.inventory());
  auto compiled=compile(model,"none");Context reference(compiled);std::vector<float> centers(1064*3);
  double pose_error=0.,center_error=0.;
  for(const auto& c:request.at("fk_reference_cases")) {
    const auto q=c.at("q_internal_rad").get<State>();double actual[8*16];
    Check(shua_v1_link_poses(reference.native,q.data(),6,actual,8));
    for(int i=0;i<8;++i) {auto expected=pose(c.at("link_poses").at(i));for(int k=0;k<16;++k)pose_error=std::max(pose_error,std::abs(actual[i*16+k]-expected[k]));}
    reference.centers(q,centers);const auto inspection=scene.inspect(q);
    std::map<std::string,mora::Vector3> expected;
    for(const auto& p:inspection.at("pieces"))expected.emplace(p.at("id").get<std::string>(),matrix(p.at("world_from_collision")).translation());
    for(std::size_t i=0;i<model.at("spheres").size();++i) {
      const auto& p=expected.at(model.at("spheres").at(i).at("source_id").get<std::string>());
      for(int d=0;d<3;++d)center_error=std::max(center_error,std::abs(double(centers[3*i+d])-p[d]));
    }
  }
  if(pose_error>1e-12 || center_error>2e-7)throw std::runtime_error("SHUA calibrated FK/sphere binding mismatch");
  const auto model_seconds=seconds(start,Clock::now());
  const auto states=load_states(baseline.at("states_binary").get<std::string>(),baseline.at("state_count"));
  const auto scan_start=Clock::now();
  std::vector<std::size_t> eligible;
  for(std::size_t i=0;i<model.at("spheres").size();++i)if(model.at("spheres")[i].at("body")!=0)eligible.push_back(i);
  if(eligible.size()!=1037)throw std::runtime_error("Wrong environment sphere mask");
  const unsigned threads=request.at("threads");if(threads!=8)throw std::runtime_error("Expected eight preflight workers");
  std::atomic<std::size_t> next{0},done{0};std::atomic<bool> failed{false};std::mutex mutex;std::exception_ptr exception;
  struct Bounds {std::array<double,3> lo{INFINITY,INFINITY,INFINITY},hi{-INFINITY,-INFINITY,-INFINITY};};
  std::vector<Bounds> bounds(threads);std::vector<std::thread> workers;
  for(unsigned lane=0;lane<threads;++lane)workers.emplace_back([&,lane]{
    try {
      Context context(compiled);std::vector<float> xyz(1064*3);
      while(!failed) {
        const auto first=next.fetch_add(4096);if(first>=states.size())break;
        const auto end=std::min(states.size(),first+4096);
        for(auto k=first;k<end;++k) {
          context.centers(states[k],xyz);
          for(auto i:eligible)
            for(int d=0;d<3;++d){bounds[lane].lo[d]=std::min(bounds[lane].lo[d],double(xyz[3*i+d]));bounds[lane].hi[d]=std::max(bounds[lane].hi[d],double(xyz[3*i+d]));}
        }
        const auto count=done.fetch_add(end-first)+end-first;
        if(count%65536<4096 || count==states.size()) {std::lock_guard<std::mutex> lock(mutex);std::cout<<Json({{"phase","domain_scan"},{"completed",count},{"total",states.size()}}).dump()<<std::endl;}
      }
    }catch(...){failed=true;std::lock_guard<std::mutex> lock(mutex);if(!exception)exception=std::current_exception();}
  });
  for(auto& w:workers)w.join();
  if(exception)std::rethrow_exception(exception);
  Bounds all;for(const auto& b:bounds)for(int d=0;d<3;++d){all.lo[d]=std::min(all.lo[d],b.lo[d]);all.hi[d]=std::max(all.hi[d],b.hi[d]);}
  const double resolution=double(float(request.at("resolution_m").get<double>()));
  std::array<double,3> origin{};std::array<uint64_t,3> dims{};uint64_t nodes=1;
  for(int d=0;d<3;++d){origin[d]=double(float(std::floor(all.lo[d]/resolution)*resolution-4*resolution));dims[d]=uint64_t(std::ceil((all.hi[d]+4*resolution-origin[d])/resolution))+1;nodes*=dims[d];}
  const Json result={{"complete",true},{"source_state_count",states.size()},{"threads",threads},{"query_spheres_per_state",1037},{"center_min_m",all.lo},{"center_max_m",all.hi},{"origin_m",origin},{"dims_xyz",dims},{"resolution_m",resolution},{"requested_resolution_m",request.at("resolution_m")},{"grid_points",nodes},{"field_bytes",nodes*4},{"within_int32_gather",nodes<=INT32_MAX},{"model_export_and_validation_seconds",model_seconds},{"domain_scan_seconds",seconds(scan_start,Clock::now())},{"fk_max_matrix_difference",pose_error},{"sphere_center_max_coordinate_difference_m",center_error},{"field_cache_key",request.at("field_cache_key")}};
  write_json(directory/"preflight.json",result);std::cout<<Json({{"phase","preflight_complete"},{"field_bytes",nodes*4},{"dims",dims}}).dump()<<std::endl;return 0;
}
} // namespace method02
