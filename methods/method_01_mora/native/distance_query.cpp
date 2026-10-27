#include "query.h"
#include <mora/collision/collision_utils.h>
#include <fcl/narrowphase/distance.h>
#include <fcl/narrowphase/collision.h>
#include <fcl/geometry/shape/sphere.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace method01 {
double seconds(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double>(stop-start).count();
}

DistanceQuery::DistanceQuery(std::vector<Piece>& pieces) : pieces_(pieces) {
  const auto n = pieces.size();
  masks_.resize(n*n, 0);
  for (std::size_t i=0;i<n;++i) {
    // MORA applies SetCollisionObjectType lazily. Resolve it before freezing masks.
    pieces[i].object->CollisionObjectTypeRefresh();
    auto objects=pieces[i].object->GetCollisionObjects();
    if (objects.size()!=1 || !objects[0])
      throw std::runtime_error("Expected one FCL object for piece " + pieces[i].id);
    pieces[i].fcl=objects[0];
    objects[0]->computeAABB();
    indices_.emplace(objects[0], static_cast<int>(i));
    (pieces[i].moving ? moving_ : fixed_).push_back(objects[0]);
  }
  for (std::size_t a=0;a<n;++a) for (std::size_t b=a+1;b<n;++b) {
    if (!pieces[a].moving && !pieces[b].moving) continue;
    const bool self=pieces[a].moving && pieces[b].moving;
    if (self && pieces[a].group==pieces[b].group) continue;
    const auto full=mora::GetFullCollisionResponse(pieces[a].fcl,pieces[b].fcl);
    const auto& response=full.response;
    if (!response.collision && !response.self_collision) continue;
    // Base/link pairs may have collision=true and self_collision=false. MORA
    // still uses the self margin because their category is SameActiveRobot.
    if(self!=(full.label==mora::CollisionObjectTypeCategory::SameActiveRobot))
      throw std::runtime_error("MORA response category differs from fixed/moving channel: " + pieces[a].id + " vs " + pieces[b].id);
    masks_[a*n+b]=masks_[b*n+a]=self ? 2 : 1;
  }
  moving_manager_.registerObjects(moving_);
  fixed_manager_.registerObjects(fixed_);
  moving_manager_.setup(); fixed_manager_.setup();
}

void DistanceQuery::update() {
  for (auto* object:moving_) object->computeAABB();
  moving_manager_.update();
}

bool DistanceQuery::enabled(int a, int b, bool self) const {
  return masks_[a*pieces_.size()+b]==(self ? 2 : 1);
}

void DistanceQuery::evaluate(int a, int b, Context& context) {
  if (!enabled(a,b,context.self)) return;
  if ((!context.self && !pieces_[a].moving) || (context.self && a>b)) std::swap(a,b);
  fcl::DistanceRequestd request;
  const bool sphere_pair=pieces_[a].fcl->collisionGeometry()->getNodeType()==fcl::GEOM_SPHERE &&
                         pieces_[b].fcl->collisionGeometry()->getNodeType()==fcl::GEOM_SPHERE;
  // FCL's unsigned sphere/sphere dispatch is analytic; its generic signed GJK
  // path needlessly approximates even separated spheres. On overlap, use FCL's
  // analytic contact depth and reconstruct surface witnesses from its normal.
  request.enable_signed_distance=!sphere_pair;
  request.enable_nearest_points=true;
  request.gjk_solver_type=fcl::GST_LIBCCD;
  fcl::DistanceResultd result;
  fcl::distance(pieces_[a].fcl,pieces_[b].fcl,request,result);
  if(sphere_pair && result.min_distance<0.) {
    fcl::CollisionRequestd contact_request;contact_request.enable_contact=true;
    contact_request.num_max_contacts=1;contact_request.gjk_solver_type=fcl::GST_LIBCCD;
    fcl::CollisionResultd contact_result;
    fcl::collide(pieces_[a].fcl,pieces_[b].fcl,contact_request,contact_result);
    if(!contact_result.numContacts())throw std::runtime_error("FCL sphere overlap without a contact");
    const auto& contact=contact_result.getContact(0);
    const auto* sa=static_cast<const fcl::Sphered*>(pieces_[a].fcl->collisionGeometry().get());
    const auto* sb=static_cast<const fcl::Sphered*>(pieces_[b].fcl->collisionGeometry().get());
    result.min_distance=-contact.penetration_depth;
    result.nearest_points[0]=pieces_[a].fcl->getTranslation()+sa->radius*contact.normal;
    result.nearest_points[1]=pieces_[b].fcl->getTranslation()-sb->radius*contact.normal;
  }
  ++context.checks;
  const double d=result.min_distance;
  if (!std::isfinite(d) || d==std::numeric_limits<double>::max())
    throw std::runtime_error("FCL did not return a finite distance: " + pieces_[a].id + " vs " + pieces_[b].id);
  if (d<context.best.distance || (d==context.best.distance && std::make_pair(a,b)<std::make_pair(context.best.a,context.best.b))) {
    auto& hit=context.best;
    hit.distance=d;hit.a=a;hit.b=b;
    hit.point_a=result.nearest_points[0];hit.point_b=result.nearest_points[1];
    hit.witness_valid=hit.point_a.allFinite() && hit.point_b.allFinite() &&
      std::abs((hit.point_a-hit.point_b).norm()-std::abs(d))<=1e-5+1e-4*std::abs(d);
  }
}

bool DistanceQuery::callback(mora::collision::CollisionObject* a,
                             mora::collision::CollisionObject* b, void* data, double& bound) {
  auto& context=*static_cast<Context*>(data);
  context.query->evaluate(context.query->indices_.at(a),context.query->indices_.at(b),context);
  // AABB distances cannot bound negative penetration depths. Keep a positive
  // traversal bound once penetrating so every overlapping candidate is visited.
  // This floor changes pruning only; no offset is added to the reported distance.
  bound=std::max(context.best.distance,1e-12);
  return false;
}

Hit DistanceQuery::query(bool self, std::uint64_t* checks) {
  Context context{this,self,{}};
  if (self) moving_manager_.distance(&context,callback);
  else if (!moving_.empty() && !fixed_.empty()) moving_manager_.distance(&fixed_manager_,&context,callback);
  if (checks) *checks=context.checks;
  return context.best;
}

Hit DistanceQuery::exhaustive(bool self, std::uint64_t* checks) {
  Context context{this,self,{}};
  for (std::size_t a=0;a<pieces_.size();++a)
    for (std::size_t b=a+1;b<pieces_.size();++b) evaluate(a,b,context);
  if (checks) *checks=context.checks;
  return context.best;
}

double DistanceQuery::analytic_sphere_self() const {
  double minimum=std::numeric_limits<double>::infinity();
  for(std::size_t a=0;a<pieces_.size();++a)for(std::size_t b=a+1;b<pieces_.size();++b) {
    if(!enabled(a,b,true))continue;
    auto sa=dynamic_cast<const fcl::Sphered*>(pieces_[a].fcl->collisionGeometry().get());
    auto sb=dynamic_cast<const fcl::Sphered*>(pieces_[b].fcl->collisionGeometry().get());
    if(!sa || !sb)throw std::runtime_error("Analytic sphere reference requires sphere geometry");
    const auto d=(pieces_[a].fcl->getTranslation()-pieces_[b].fcl->getTranslation()).norm()-sa->radius-sb->radius;
    minimum=std::min(minimum,d);
  }
  return minimum;
}

Json DistanceQuery::inventory() const {
  Json objects=Json::array(), groups=Json::object();
  for (std::size_t i=0;i<pieces_.size();++i) {
    const auto& p=pieces_[i];
    objects.push_back({{"index",i},{"id",p.id},{"group",p.group},{"moving",p.moving},
      {"mora_type_mask",static_cast<unsigned>(p.object->GetCollisionObjectType())}});
    const auto* geometry=p.fcl->collisionGeometry().get();
    objects.back()["fcl_node_type"]=static_cast<int>(geometry->getNodeType());
    if(const auto* sphere=dynamic_cast<const fcl::Sphered*>(geometry)) {
      objects.back()["geometry"]="sphere";objects.back()["radius_m"]=sphere->radius;
    }
  }
  std::uint64_t environment_pairs=0,self_pairs=0;
  for (std::size_t a=0;a<pieces_.size();++a) for(std::size_t b=a+1;b<pieces_.size();++b) {
    const auto mask=masks_[a*pieces_.size()+b];
    if (!mask) continue;
    (mask==1 ? environment_pairs : self_pairs)++;
    const auto key=pieces_[a].group+" | "+pieces_[b].group;
    if(!groups.contains(key)) groups[key]={{"channel",mask==1 ? "environment" : "self"},{"piece_pairs",0}};
    groups[key]["piece_pairs"]=groups[key]["piece_pairs"].get<unsigned>()+1;
  }
  return {{"objects",objects},{"moving_pieces",moving_.size()},{"fixed_pieces",fixed_.size()},
    {"enabled_environment_piece_pairs",environment_pairs},{"enabled_self_piece_pairs",self_pairs},
    {"enabled_group_pairs",groups},{"solver","FCL GST_LIBCCD, signed distance, nearest points"},
    {"distance_tolerance_m",fcl::DistanceRequestd{}.distance_tolerance}};
}

Json matrix_json(const mora::SE3& t) {
  Json rows=Json::array();
  for(int r=0;r<4;++r) {Json row=Json::array();for(int c=0;c<4;++c)row.push_back(t.matrix()(r,c));rows.push_back(row);}
  return rows;
}

Json hit_json(const Hit& hit,const std::vector<Piece>& pieces) {
  Json out={{"distance_m",std::isfinite(hit.distance) ? Json(hit.distance) : Json(nullptr)},
    {"has_enabled_pair",hit.a>=0},{"witness_valid",hit.witness_valid}};
  if(hit.a>=0) {
    out["a"]=pieces.at(hit.a).id;out["b"]=pieces.at(hit.b).id;
    out["a_index"]=hit.a;out["b_index"]=hit.b;
    if(hit.witness_valid) {
      out["point_a_world_m"]={hit.point_a.x(),hit.point_a.y(),hit.point_a.z()};
      out["point_b_world_m"]={hit.point_b.x(),hit.point_b.y(),hit.point_b.z()};
    }
  }
  return out;
}

Json result_json(const Result& r,const std::vector<Piece>& p,double em,double sm) {
  return {{"environment",hit_json(r.environment,p)},{"self",hit_json(r.self,p)},
    {"safe",r.safe},{"environment_clearance_m",r.environment.distance-em},
    {"self_clearance_m",r.self.distance-sm},{"environment_narrowphase_checks",r.environment_checks},
    {"self_narrowphase_checks",r.self_checks}};
}
}  // namespace method01
