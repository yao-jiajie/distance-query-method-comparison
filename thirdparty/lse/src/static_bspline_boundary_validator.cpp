#include "boundary_enclosure.hpp"
#include "distance_bspline_cli_common.hpp"
#include <boost/property_tree/xml_parser.hpp>
#include <deque>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace rokae_demo;
namespace B=rokae_demo::boundary;
namespace C=rokae_demo::distance_cli;
namespace
{
template<class Range> void numbers(std::ostream& out,const Range& xs)
{
  out<<'['; bool first=true; for(const auto x:xs) { if(!first) out<<','; out<<x; first=false; } out<<']';
}
void intervalJson(std::ostream& out,B::Interval x) { out<<'['<<x.lo<<','<<x.hi<<']'; }
void boxJson(std::ostream& out,const std::vector<B::Interval>& q)
{
  out<<'['; for(std::size_t j=0;j<q.size();++j) { if(j) out<<','; intervalJson(out,q[j]); } out<<']';
}
struct Domain { std::vector<double> lower,upper,velocity; };
Domain limits(const SphericalRobotModel& robot,const std::filesystem::path& path)
{
  boost::property_tree::ptree document; boost::property_tree::read_xml(path.string(),document);
  std::map<std::string,const boost::property_tree::ptree*> joints;
  for(const auto& row:document.get_child("robot"))
    if(row.first=="joint") joints.emplace(row.second.get<std::string>("<xmlattr>.name"),&row.second);
  Domain d;
  for(const auto& name:robot.jointNames())
  {
    const auto& node=*joints.at(name);
    const auto lo=node.get<double>("limit.<xmlattr>.lower"),hi=node.get<double>("limit.<xmlattr>.upper");
    const auto v=node.get<double>("limit.<xmlattr>.velocity");
    if(!std::isfinite(lo) || !std::isfinite(hi) || !std::isfinite(v) || lo>=hi || v<=0)
      throw std::invalid_argument("Validator requires finite ordered URDF limits and positive velocity: "+name);
    d.lower.push_back(lo); d.upper.push_back(hi); d.velocity.push_back(v);
  }
  if(d.lower.empty() || d.lower.size()>B::Jet::capacity) throw std::invalid_argument("Validator supports 1..16 finite DOF");
  return d;
}
std::vector<B::Interval> readBox(std::istream& input,const Domain& domain)
{
  std::string low,high,extra;
  if(!(input>>low>>high) || input>>extra) throw std::invalid_argument("Expected lower CSV and upper CSV");
  const auto a=C::list(low),b=C::list(high);
  if(a.size()!=domain.lower.size() || b.size()!=a.size()) throw std::invalid_argument("Box dimension mismatch");
  std::vector<B::Interval> box;
  for(std::size_t j=0;j<a.size();++j)
  {
    if(a[j]<domain.lower[j] || b[j]>domain.upper[j]) throw std::invalid_argument("Box outside URDF limits");
    box.emplace_back(a[j],b[j]);
  }
  return box;
}
Eigen::VectorXd pose(const std::string& csv,const Domain& d)
{
  auto q=C::configuration(C::list(csv),d.lower.size());
  for(std::size_t j=0;j<d.lower.size();++j)
    if(q[j]<d.lower[j] || q[j]>d.upper[j]) throw std::invalid_argument("Pose outside URDF limits");
  return q;
}
}
int main(int argc,char** argv)
{
  try
  {
    // Same field/transform/options parser as the static node; output must be '-'.
    auto o=C::parse(argc,argv,true);
    if(o.output!="-" || !o.stream || o.field.query_only)
      throw std::invalid_argument("Use output '-' --stream true and full field storage");
    const auto robot=SphericalRobotModel::fromUrdf(o.urdf); const auto domain=limits(robot,o.urdf);
    DistanceBSpline field(o.h,o.field); field.rebuild(buildDistanceVoxelKeys(C::readCloud(o.cloud),o.h));
    const auto generation=field.generation();
    SphereBarrierEvaluator evaluator(robot,field,o.barrier); auto w=evaluator.makeWorkspace();
    const auto groups=B::sphereGroups(robot,w);
    std::vector<std::vector<std::size_t>> deps;
    std::vector<B::Interval> scale;
    for(std::size_t j=0;j<robot.dof();++j) scale.push_back((B::Interval(domain.upper[j])-B::Interval(domain.lower[j]))/B::Interval(2));
    for(const auto& g:groups) deps.push_back(B::dependencies(robot,g));
    std::cout<<std::setprecision(17)<<"{\"event\":\"ready\",\"schema\":1,\"generation\":"<<generation
      <<",\"scene_build_count\":1,\"occupied_voxels\":"<<field.occupiedKeys().size()
      <<",\"alpha_per_m\":"<<evaluator.alpha()<<",\"voxel_size_m\":"<<field.voxelSize()
      <<",\"cap_m\":"<<field.capMeters()<<",\"margin_m\":"<<o.barrier.margin
      <<",\"far_field_m\":"<<field.farFieldValueMeters()<<",\"mpfr_version\":"<<C::json(mpfr_get_version())
      <<",\"interval_precision_bits\":128,\"interval_target\":\"real_function_of_published_double_constants\",\"joint_order\":[";
    for(std::size_t j=0;j<robot.dof();++j) std::cout<<(j ? "," : "")<<C::json(robot.jointNames()[j]);
    std::cout<<"],\"lower\":"; numbers(std::cout,domain.lower);
    std::cout<<",\"upper\":"; numbers(std::cout,domain.upper);
    std::cout<<",\"velocity\":"; numbers(std::cout,domain.velocity);
    std::cout<<",\"links\":[";
    for(std::size_t l=0;l<groups.size();++l)
    {
      std::cout<<(l ? "," : "")<<"{\"name\":"<<C::json(w.links[l].link_name)<<",\"sphere_indices\":";
      numbers(std::cout,groups[l]); std::cout<<",\"dependencies\":"; numbers(std::cout,deps[l]); std::cout<<'}';
    }
    std::cout<<"]}"<<std::endl;
    // Detailed comparisons are lazy and retain independent caller-owned workspaces.
    std::vector<std::unique_ptr<SphereBarrierEvaluator>> checks;
    std::vector<SphereBarrierWorkspace> check_workspaces;
    const auto query=[&](const Eigen::VectorXd& q) {
      const auto& links=evaluator.evaluate(q,o.transform,w);
      bool first=true;
      for(const auto& link:links)
      {
        if(!first) std::cout<<' ';
        first=false; std::cout<<link.value;
        for(Eigen::Index j=0;j<q.size();++j) std::cout<<' '<<link.gradient_q[j];
      }
      std::cout<<'\n';
    };
    std::string row;
    while(std::getline(std::cin,row))
    {
      if(row.empty()) continue;
      std::istringstream input(row); std::string op; input>>op;
      if(op=="quit") break;
      if(op=="q" || op=="detail")
      {
        std::string csv,extra; if(!(input>>csv) || input>>extra) throw std::invalid_argument("Expected pose CSV");
        const auto q=pose(csv,domain);
        if(op=="q") query(q);
        else
        {
          if(checks.empty()) for(const auto mode:{DistanceFullQueryMode::Direct,DistanceFullQueryMode::Cached,DistanceFullQueryMode::SIMD})
          {
            auto options=o.barrier; options.full_query_mode=mode;
            checks.push_back(std::make_unique<SphereBarrierEvaluator>(robot,field,options));
            check_workspaces.push_back(checks.back()->makeWorkspace());
          }
          evaluator.evaluate(q,o.transform,w);
          std::cout<<"{\"q\":"; numbers(std::cout,q); std::cout<<",\"generation\":"<<w.generation<<",\"paths\":[";
          for(std::size_t m=0;m<checks.size();++m)
          {
            const auto& links=checks[m]->evaluate(q,o.transform,check_workspaces[m]);
            std::cout<<(m ? "," : "")<<'[';
            for(std::size_t l=0;l<links.size();++l)
            {
              std::cout<<(l ? "," : "")<<"{\"value\":"<<links[l].value<<",\"gradient\":";
              numbers(std::cout,links[l].gradient_q); std::cout<<'}';
            }
            std::cout<<']';
          }
          std::cout<<"],\"spheres\":[";
          for(std::size_t i=0;i<w.samples.size();++i)
          {
            const auto& s=w.samples[i]; const auto& k=w.robot.spheres[i];
            VoxelIndex first;
            for(int a=0;a<3;++a) first[a]=static_cast<std::int64_t>(std::floor(k.center_field[a]/field.voxelSize()-.5))-1;
            bool full_cap=true;
            for(int a=0;a<4;++a) for(int b=0;b<4;++b) for(int c=0;c<4;++c)
              full_cap=full_cap && field.controlValue({first[0]+a,first[1]+b,first[2]+c})==field.capMeters();
            std::cout<<(i ? "," : "")<<"{\"index\":"<<i<<",\"value\":"<<s.value<<",\"center\":";
            numbers(std::cout,k.center_field); std::cout<<",\"spatial_gradient\":"; numbers(std::cout,s.gradient);
            std::cout<<",\"joint_gradient\":"; numbers(std::cout,(k.jacobian.transpose()*s.gradient).eval());
            std::cout<<",\"jacobian\":[";
            for(int a=0;a<3;++a) { if(a) std::cout<<','; numbers(std::cout,k.jacobian.row(a)); }
            std::cout<<"],\"full_cap\":"<<(full_cap ? "true" : "false")<<'}';
          }
          std::cout<<"]}\n";
        }
      }
      else if(op=="batch")
      {
        std::size_t n=0; std::string extra;
        if(!(input>>n) || !n || n>4096 || input>>extra) throw std::invalid_argument("Batch count must be 1..4096");
        for(std::size_t i=0;i<n;++i) { if(!std::getline(std::cin,row)) throw std::invalid_argument("Truncated batch"); query(pose(row,domain)); }
      }
      else if(op=="interval")
      {
        std::size_t l=0; if(!(input>>l) || l>=groups.size()) throw std::invalid_argument("Bad link index");
        const auto box=readBox(input,domain);
        const auto result=B::encloseLink(robot,field,evaluator,o.transform,groups[l],box);
        std::cout<<"{\"value\":"; intervalJson(std::cout,result.value);
        std::cout<<",\"gradient\":"; boxJson(std::cout,result.gradient);
        std::cout<<",\"gradient_z_lower\":"<<B::normLower(result.gradient,scale)
          <<",\"coarse_spheres\":"<<result.coarse_spheres<<",\"spatial_cells\":"<<result.spatial_cells<<"}\n";
      }
      else throw std::invalid_argument("Unknown command; expected q, batch, detail, interval or quit");
      if(field.generation()!=generation) throw std::logic_error("Scene generation changed");
      std::cout.flush();
    }
    if(std::cin.bad()) throw std::runtime_error("Validator input failed");
    return 0;
  }
  catch(const std::exception& e) { std::cerr<<"static_bspline_boundary_validator failed: "<<e.what()<<'\n'; return 1; }
}
