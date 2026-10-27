#include "query.h"
#include <mora/env_objects/box_object.h>
#include <mora/env_objects/sphere_object.h>
#include <mora/env_objects/mesh_object.h>
#include <mora/collision/collision_checker.h>
#include <mora/collision/collision_utils.h>
#include <mora/common/logger_helper.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace method01 {
namespace {
mora::SE3 at(double x) {auto t=mora::SE3::Identity();t.translation().x()=x;return t;}
Piece box(std::string id,double x,double size,bool moving,bool base=false,std::string group="") {
  auto object=std::make_shared<mora::BoxObject>(mora::Vector3(size,size,size),at(x));object->SetName(id);
  object->SetCollisionObjectType(moving ? ((base ? mora::CollisionObjectType::kRobotBase : mora::CollisionObjectType::kRobotForearm) | mora::CollisionObjectType::kActiveRobot0) : mora::CollisionObjectType::kEnv);
  return {id,group.empty()?id:group,object,nullptr,moving};
}
Piece sphere(std::string id,double x,double radius,std::string group="") {
  auto object=std::make_shared<mora::SphereObject>(radius,at(x));object->SetName(id);
  object->SetCollisionObjectType(mora::CollisionObjectType::kRobotForearm | mora::CollisionObjectType::kActiveRobot0);
  return {id,group.empty()?id:group,object,nullptr,true};
}
Piece convex_cube() {
  Eigen::Matrix3Xd vertices(3,8);
  vertices<<-.05,.05,.05,-.05,-.05,.05,.05,-.05,
            -.05,-.05,.05,.05,-.05,-.05,.05,.05,
            -.05,-.05,-.05,-.05,.05,.05,.05,.05;
  Eigen::Matrix3Xi triangles(3,12);
  triangles<<0,0,4,4,0,0,1,1,2,2,3,3,
             2,3,5,6,1,5,2,6,3,7,0,4,
             1,2,6,7,5,4,6,5,7,6,4,7;
  auto object=std::make_shared<mora::MeshObject>(vertices,triangles,mora::SE3::Identity(),true);
  object->SetName("convex_cube");object->SetCollisionObjectType(mora::CollisionObjectType::kEnv);
  return {"convex_cube","convex_cube",object,nullptr,false};
}
void close(double actual,double expected,const std::string& name) {
  if(!std::isfinite(actual)||std::abs(actual-expected)>1e-6)throw std::runtime_error(name+": "+std::to_string(actual)+" != "+std::to_string(expected));
}
}

Json self_test() {
  Json cases=Json::array();
  for(double center:{.2,.07201,.07199,.06,.04,.0}) {
    std::vector<Piece> p{sphere("moving_sphere",center,.01),convex_cube()};
    DistanceQuery query(p);query.update();const auto hit=query.query(false,nullptr);
    close(hit.distance,center-.06,"analytic sphere/convex distance");
    if(!hit.witness_valid)throw std::runtime_error("Invalid sphere/convex witness");
    cases.push_back({{"name","sphere_convex_separation_contact_penetration_and_inside"},{"center",center},{"distance_m",hit.distance}});
  }
  for(double center:{.2,.08101,.08099,.08,.04,.001,.0}) {
    std::vector<Piece> p{sphere("a",0,.03),sphere("b",center,.05)};
    p[0].object->SetCollisionObjectType(mora::CollisionObjectType::kRobotBase | mora::CollisionObjectType::kActiveRobot0);
    DistanceQuery query(p);query.update();const auto hit=query.query(true,nullptr);
    close(hit.distance,center-.08,"analytic sphere/sphere distance");
    close(query.analytic_sphere_self(),center-.08,"independent sphere reference");
    if(center>0. && !hit.witness_valid)throw std::runtime_error("Invalid sphere/sphere witness");
    if(center==0. && hit.witness_valid)throw std::runtime_error("Coincident-center sphere witness must be marked invalid");
    cases.push_back({{"name","sphere_sphere_separation_contact_penetration"},{"center",center},{"distance_m",hit.distance}});
  }
  for(double center:{1.,.12,.11201,.11199,.1,.08}) {
    std::vector<Piece> pieces{box("moving",0,.1,true),box("fixed",center,.1,false)};
    DistanceQuery query(pieces);query.update();std::uint64_t checks=0;
    const auto result=query.query(false,&checks);
    if(!std::isfinite(result.distance))std::cerr<<query.inventory().dump(2)<<'\n';
    close(result.distance,center-.1,"analytic box distance");
    if(!result.witness_valid)throw std::runtime_error("Invalid box witness");
    cases.push_back({{"name","box_separation_contact_penetration"},{"center",center},{"distance",result.distance},{"checks",checks}});
  }
  {
    auto env=std::make_shared<mora::PlanEnvironment>();
    auto a=box("base",0,.1,true,true);auto b=box("forearm",.105,.1,true);
    env->AddObject(a.object);env->AddObject(b.object);env->GetCollisionChecker()->Update();
    const auto response=mora::GetFullCollisionResponse(a.object->GetCollisionObjects()[0],b.object->GetCollisionObjects()[0]);
    if(response.label!=mora::CollisionObjectTypeCategory::SameActiveRobot)throw std::runtime_error("Base/link category mismatch");
    mora::CollisionConfig cfg;cfg.calculate_distance=true;cfg.calculate_contacts=true;
    cfg.distance_threshold=.012;cfg.self_distance_threshold=.001;cfg.compute_distance_early_exit=false;
    if(env->DetectCollision(cfg))throw std::runtime_error("MORA base/link pair did not use self margin");
    std::vector<Piece> p{a,b};DistanceQuery query(p);query.update();close(query.query(true,nullptr).distance,.005,"base self margin category");
    cases.push_back({{"name","base_pair_uses_same_active_robot_category"},{"distance",.005},{"native_safe_at_self_1mm",true}});
  }
  {
    std::vector<Piece> p{box("moving",0,.1,true),box("fixed",1.,.1,false)};
    DistanceQuery query(p);query.update();close(query.query(false,nullptr).distance,.9,"before pose update");
    p[0].object->SetTransform(at(.7));query.update();
    close(query.query(false,nullptr).distance,.2,"after pose update");
    cases.push_back({{"name","moving_pose_and_aabb_update"},{"distance",.2}});
  }
  {
    std::vector<Piece> p{box("moving",0,.4,true),box("shallow",.35,.4,false),box("deep",.10,.4,false)};
    DistanceQuery query(p);query.update();const auto h=query.query(false,nullptr);
    close(h.distance,-.30,"all overlapping candidates");
    if(p[h.b].id!="deep")throw std::runtime_error("Missed deepest overlapping pair");
    cases.push_back({{"name","overlap_pruning"},{"distance",h.distance}});
  }
  {
    std::vector<Piece> p{box("moving",0,.1,true),box("far",1.2,.1,false),box("nearest",1.,.1,false)};
    DistanceQuery query(p);query.update();close(query.query(false,nullptr).distance,.9,"nearest outside threshold");
    cases.push_back({{"name","nearest_outside_threshold"},{"distance",.9}});
  }
  {
    std::vector<Piece> p{box("ignored_base",0,.1,true,true),box("moving_forearm",1.,.1,true),box("fixed",.08,.1,false)};
    DistanceQuery query(p);query.update();close(query.query(false,nullptr).distance,.82,"environment response mask");
    close(query.query(true,nullptr).distance,.9,"self channel");
    cases.push_back({{"name","environment_and_self_filters"},{"inventory",query.inventory()}});
  }
  {
    std::vector<Piece> p{box("a",0,.1,true,false,"rigid_body"),box("b",.08,.1,true,false,"rigid_body")};
    DistanceQuery query(p);query.update();const auto h=query.query(true,nullptr);
    if(h.a!=-1 || !std::isinf(h.distance))throw std::runtime_error("Same rigid body was checked against itself");
    cases.push_back({{"name","rigid_body_self_exclusion"},{"passed",true}});
  }
  {
    auto env=std::make_shared<mora::PlanEnvironment>();
    auto a=box("active",0,.1,true);auto b=box("env",1.,.1,false);
    env->AddObject(a.object);env->AddObject(b.object);
    mora::CollisionConfig cfg;cfg.calculate_distance=true;cfg.calculate_contacts=true;
    cfg.compute_distance_early_exit=false;cfg.distance_threshold=.012;cfg.num_max_contacts=1;
    env->DetectCollision(cfg);const auto& r=env->GetCollisionChecker()->GetDetailResult();
    cases.push_back({{"name","mora_threshold_probe"},{"expected_geometric_distance_m",.9},
      {"native_minimum_distance",r.minimum_distance},{"native_contacts",r.contacts.size()},
      {"native_is_threshold_censored",r.minimum_distance>1e10}});
  }
  return {{"passed",true},{"distance_tolerance_m",1e-6},{"cases",cases}};
}
}  // namespace method01

int main(int argc,char** argv) {
  try {
    if(argc!=2)throw std::runtime_error("Usage: mora_tests output.json");
    std::filesystem::path out=argv[1];
    mora::SetLogDirectory((out.parent_path()/"test_mora_logs").string());mora::SetLoggerLevel(mora::LogLevel::kSilence);
    const auto report=method01::self_test();std::ofstream(out)<<report.dump(2)<<'\n';
    std::cout<<"Analytic MORA/FCL distance checks passed\n";return 0;
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
