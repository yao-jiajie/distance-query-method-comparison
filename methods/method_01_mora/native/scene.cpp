#include "query.h"
#include <mora/env_objects/mesh_object.h>
#include <mora/env_objects/object_group.h>
#include <mora/env_objects/sphere_object.h>
#include <mora/collision/collision_checker.h>
#include <algorithm>
#include <filesystem>
#include <stdexcept>

namespace method01 {
namespace {
mora::SE3 transform(const Json& data) {
  mora::SE3 out=mora::SE3::Identity();
  if(data.size()!=4)throw std::runtime_error("Expected a 4x4 transform");
  for(int r=0;r<4;++r)for(int c=0;c<4;++c)out.matrix()(r,c)=data.at(r).at(c).get<double>();
  if(!out.matrix().allFinite() || (out.linear().transpose()*out.linear()-mora::Matrix3::Identity()).norm()>1e-7 || out.linear().determinant()<0.)
    throw std::runtime_error("Invalid rigid transform");
  if((out.matrix().row(3)-Eigen::RowVector4d(0.,0.,0.,1.)).norm()>1e-12)
    throw std::runtime_error("Invalid homogeneous transform row");
  return out;
}

void flatten(const mora::ObjectsBaseSharedPtr& object,std::vector<mora::ObjectsBaseSharedPtr>& leaves) {
  if(auto group=std::dynamic_pointer_cast<mora::ObjectGroup>(object)) {
    for(auto& child:group->GetAllObjects())flatten(child,leaves);
  } else leaves.push_back(object);
}
}

Scene::Scene(const Json& request) {
  const auto& model=request.at("robot");
  environment_margin_=request.at("environment_margin_m");self_margin_=request.at("self_margin_m");
  environment_=std::make_shared<mora::PlanEnvironment>();
  robot_=std::make_shared<mora::Robot>(model.at("urdf").get<std::string>(),mora::CollisionModelType::kMixGroup,0,false);
  if(robot_->GetDOF()!=6)throw std::runtime_error("Expected six robot joints");
  robot_->SetBaseTransform(transform(model.at("base_transform")));
  std::vector<mora::kinodynamics::LinkDH> dh;
  for(const auto& row:model.at("calibrated_dh"))dh.emplace_back(row.at(0),row.at(1),row.at(2),row.at(3));
  robot_->SetDHparams(dh,mora::GeometricCompensationType::kFull);
  if(!environment_->AddRobot(robot_))throw std::runtime_error("MORA AddRobot failed");
  auto tool_geometry=mora::ObjectGroup::CreateFromURDF(request.at("tool").at("urdf").get<std::string>(),mora::CollisionModelType::kMixGroup,false);
  tool_geometry->SetName("optical_module");
  tool_=std::make_shared<mora::Tool>(tool_geometry,transform(request.at("tool").at("mount_transform")),mora::SE3::Identity());
  if(!robot_->SetTool(tool_))throw std::runtime_error("MORA tool mount failed");
  if(!environment_->ActivateRobot(0) || !environment_->SetMasterRobot(0))throw std::runtime_error("MORA activation failed");
  const auto& tops=robot_->GetAllColObjectsSharedPtr();
  const auto& descriptions=request.at("moving_groups");
  if(tops.size()!=descriptions.size())throw std::runtime_error("Unexpected robot/tool collision groups");
  for(std::size_t i=0;i<tops.size();++i) {
    std::vector<mora::ObjectsBaseSharedPtr> leaves;flatten(tops[i],leaves);
    const auto& group=descriptions.at(i);
    if(leaves.size()!=group.at("pieces").size())throw std::runtime_error("Unexpected collision count in "+group.at("name").get<std::string>());
    for(std::size_t k=0;k<leaves.size();++k) {
      // Geometry is matched by file path, rather than relying on group ordering.
      auto mesh=std::dynamic_pointer_cast<mora::MeshObject>(leaves[k]);
      if(!mesh)throw std::runtime_error("Non-mesh primitive in original convex model");
      const auto path=std::filesystem::weakly_canonical(mesh->GetFilePath());
      auto match=std::find_if(group.at("pieces").begin(),group.at("pieces").end(),[&](const Json& row){return std::filesystem::weakly_canonical(row.at("mesh").get<std::string>())==path;});
      if(match==group.at("pieces").end())throw std::runtime_error("Unexpected collision source file: "+path.string());
      const auto id=match->at("id").get<std::string>();
      leaves[k]->SetName(id);
      pieces_.push_back({id,group.at("name"),leaves[k],nullptr,true});
    }
  }
  for(const auto& row:request.at("fixed_pieces")) {
    const auto scale=row.at("scale").get<std::array<double,3>>();
    if(scale!=std::array<double,3>{1.,1.,1.})throw std::runtime_error("Non-unit scale requires explicit vertex scaling; refusing to ignore it");
    auto object=std::make_shared<mora::MeshObject>(row.at("mesh").get<std::string>(),transform(row.at("world_from_geometry")),true,0);
    object->SetName(row.at("id"));
    object->SetCollisionObjectType(mora::CollisionObjectType::kEnv);
    if(!environment_->AddObject(object))throw std::runtime_error("MORA fixed object registration failed");
    pieces_.push_back({row.at("id"),row.at("group"),object,nullptr,false});
  }
  if(pieces_.size()!=566)throw std::runtime_error("Expected exactly 278 moving and 288 fixed convex pieces");
  set_state(model.at("home_internal_rad").get<State>());
  std::sort(pieces_.begin(),pieces_.end(),[](const Piece& a,const Piece& b){return a.id<b.id;});
  environment_->GetCollisionChecker()->Update();
  query_=std::make_unique<DistanceQuery>(pieces_);
  const auto representation=request.value("moving_representation",std::string("convex"));
  if(representation=="spheres")use_spheres(request);
  else if(representation!="convex")throw std::runtime_error("Unknown moving representation");
  native_config_.calculate_collision=true;native_config_.calculate_distance=true;
  native_config_.calculate_self_collision=true;native_config_.calculate_contacts=true;
  native_config_.distance_threshold=environment_margin_;native_config_.self_distance_threshold=self_margin_;
  native_config_.compute_distance_early_exit=true;native_config_.num_max_contacts=1;
}

void Scene::use_spheres(const Json& request) {
  // Resolve masks on the original model before replacing only the query geometry.
  convex_filter_reference_=query_->inventory();
  const auto& tops=robot_->GetAllColObjectsSharedPtr();
  mora::VectorOfSE3 poses;
  robot_->ComputeLinkPose(robot_->GetCurrentJointPosition(),&poses);
  const auto& groups=request.at("sphere_groups");
  if(groups.size()!=8 || poses.size()!=8)throw std::runtime_error("Expected eight sphere bodies");
  std::vector<Piece> replacement;
  std::unordered_map<std::string,std::size_t> source_counts;
  for(const auto& p:pieces_)++source_counts[p.group];
  // A single sphere-body mask can only represent uniform child masks.
  for(auto it=convex_filter_reference_.at("enabled_group_pairs").begin();it!=convex_filter_reference_.at("enabled_group_pairs").end();++it) {
    const auto split=it.key().find(" | ");
    if(split==std::string::npos || it.value().at("piece_pairs").get<std::size_t>()!=
       source_counts.at(it.key().substr(0,split))*source_counts.at(it.key().substr(split+3)))
      throw std::runtime_error("Nonuniform original child collision masks");
  }
  for(std::size_t i=0;i<groups.size();++i) {
    const auto& group=groups.at(i);
    const auto name=group.at("name").get<std::string>();
    const auto offset=poses[i].inverse()*tops[i]->GetTransform();
    sphere_frame_offsets_.push_back(offset);
    std::vector<mora::ObjectsBaseSharedPtr> leaves;flatten(tops[i],leaves);
    leaves.front()->CollisionObjectTypeRefresh();
    const auto type=leaves.front()->GetCollisionObjectType();
    for(const auto& leaf:leaves) {
      leaf->CollisionObjectTypeRefresh();
      if(leaf->GetCollisionObjectType()!=type)throw std::runtime_error("Nonuniform collision types in "+name);
    }
    for(const auto& row:group.at("spheres")) {
      // The source top already includes collision origin. Verify it against the
      // supplied URDF, then apply it exactly once, as SHUA's SphereScene does.
      if((offset.matrix()-transform(row.at("collision_origin")).matrix()).cwiseAbs().maxCoeff()>1e-7)
        throw std::runtime_error("Sphere collision origin differs from calibrated body frame: "+name);
      const auto local=row.at("center_m").get<std::array<double,3>>();
      const mora::Vector3 center(local[0],local[1],local[2]);
      const double radius=row.at("radius_m");
      if(!center.allFinite() || !std::isfinite(radius) || radius<=0.)throw std::runtime_error("Invalid supplied sphere");
      auto object=std::make_shared<mora::SphereObject>(radius,mora::Vector3(tops[i]->GetTransform()*center));
      const auto id=row.at("id").get<std::string>();
      object->SetName(id);object->SetCollisionObjectType(type);
      replacement.push_back({id,name,object,nullptr,true});
      sphere_bindings_.push_back({object,i,center});
    }
  }
  for(const auto& p:pieces_)if(!p.moving)replacement.push_back(p);
  if(sphere_bindings_.size()!=1064 || replacement.size()!=1352)throw std::runtime_error("Expected 1064 spheres and 288 fixed convex pieces");
  query_.reset();pieces_=std::move(replacement);
  std::sort(pieces_.begin(),pieces_.end(),[](const Piece& a,const Piece& b){return a.id<b.id;});
  query_=std::make_unique<DistanceQuery>(pieces_);
  const auto actual=query_->inventory().at("enabled_group_pairs");
  const auto& expected=convex_filter_reference_.at("enabled_group_pairs");
  if(actual.size()!=expected.size())throw std::runtime_error("Sphere body-pair filter count changed");
  for(auto it=expected.begin();it!=expected.end();++it)
    if(!actual.contains(it.key()) || actual.at(it.key()).at("channel")!=it.value().at("channel"))
      throw std::runtime_error("Sphere body-pair filter changed: "+it.key());
  spheres_=true;
}

void Scene::set_state(const State& q) {
  mora::JointArray joints(6);
  for(int i=0;i<6;++i) {
    if(!std::isfinite(q[i]))throw std::runtime_error("Nonfinite joint state");
    joints[i]=q[i];
  }
  if(!spheres_)robot_->SetJointPosition(joints);
  else {
    mora::VectorOfSE3 poses;robot_->ComputeLinkPose(joints,&poses);
    mora::VectorOfSE3 frames;
    for(std::size_t i=0;i<poses.size();++i)frames.push_back(poses[i]*sphere_frame_offsets_[i]);
    for(const auto& sphere:sphere_bindings_) {
      mora::SE3 world=mora::SE3::Identity();
      world.translation()=frames[sphere.body]*sphere.center;
      sphere.object->SetTransform(world);
    }
  }
}

Result Scene::query(const State& q,bool profile) {
  Result out;
  if(!profile) {
    set_state(q);query_->update();
    out.environment=query_->query(false,&out.environment_checks);
    out.self=query_->query(true,&out.self_checks);
    out.safe=out.environment.distance>=environment_margin_ && out.self.distance>=self_margin_;
    return out;
  }
  auto t=Clock::now();set_state(q);query_->update();auto t1=Clock::now();
  out.environment=query_->query(false,&out.environment_checks);auto t2=Clock::now();
  out.self=query_->query(true,&out.self_checks);auto t3=Clock::now();
  if(profile) {
    out.update_seconds=seconds(t,t1);out.environment_seconds=seconds(t1,t2);out.self_seconds=seconds(t2,t3);
  }
  out.safe=out.environment.distance>=environment_margin_ && out.self.distance>=self_margin_;
  return out;
}

Result Scene::exhaustive(const State& q) {
  set_state(q);query_->update();Result out;
  out.environment=query_->exhaustive(false,&out.environment_checks);
  out.self=query_->exhaustive(true,&out.self_checks);
  out.safe=out.environment.distance>=environment_margin_ && out.self.distance>=self_margin_;
  return out;
}

bool Scene::native_safe(const State& q) {
  if(spheres_)throw std::runtime_error("Native MORA predicate uses the convex model; unavailable for sphere queries");
  set_state(q);return !environment_->DetectCollision(native_config_);
}

Json Scene::inspect(const State& q) {
  set_state(q);mora::VectorOfSE3 poses;mora::JointArray joints(6);
  for(int i=0;i<6;++i)joints[i]=q[i];
  robot_->ComputeLinkPose(joints,&poses);
  Json matrices=Json::array();for(const auto& p:poses)matrices.push_back(matrix_json(p));
  Json objects=Json::array();for(const auto& p:pieces_)objects.push_back({{"id",p.id},{"world_from_collision",matrix_json(p.object->GetTransform())}});
  return {{"q_internal_rad",q},{"link_poses",matrices},{"pieces",objects}};
}

Json Scene::inventory() const {
  auto out=query_->inventory();
  out["moving_representation"]=spheres_ ? "spheres" : "convex";
  out["implementation_id"]=spheres_ ? "method_01b_spheres_fcl" : "method_01a_convex_fcl";
  if(spheres_) {
    out["original_convex_group_masks_preserved"]=true;
    out["sphere_sphere_solver"]="FCL analytic unsigned sphere distance; analytic collision contact depth on overlap";
    out["original_convex_enabled_group_pairs"]=convex_filter_reference_.at("enabled_group_pairs");
    out["sphere_frames"]=Json::array();
    for(const auto& offset:sphere_frame_offsets_)out["sphere_frames"].push_back(matrix_json(offset));
  }
  return out;
}
}  // namespace method01
