#include "distance_bspline_cli_common.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc,char** argv)
{
  using namespace rokae_demo;
  using namespace rokae_demo::distance_cli;
  try
  {
    const auto startup_start=Clock::now();
    const auto o=parse(argc,argv,true);
    const auto robot=SphericalRobotModel::fromUrdf(o.urdf);
    Eigen::VectorXd default_q;
    if(!o.q.empty()) default_q=configuration(o.q,robot.dof());
    DistanceBSpline field(o.h,o.field);
    SphereBarrierEvaluator evaluator(robot,field,o.barrier);
    auto workspace=evaluator.makeWorkspace();
    StaticSceneInitialization initialization;
    initialization.setup_ms=ms(startup_start);
    {
      const auto read_start=Clock::now();
      const auto points=readCloud(o.cloud);
      initialization.point_count=points.size();
      initialization.cloud_read_ms=ms(read_start);
      const auto occupancy_start=Clock::now();
      const auto keys=buildDistanceVoxelKeys(points,o.h);
      initialization.occupancy_ms=ms(occupancy_start);
      const auto build_start=Clock::now();
      initialization.update=field.rebuild(keys); // The only map mutation in this executable.
      initialization.map_build_ms=ms(build_start);
    } // Discard raw points and temporary keys before accepting any poses.
    if(workspace.full_distance_cache)
    {
      const auto read_start=Clock::now();
      initialization.read_view=field.prepareFullQueries({},*workspace.full_distance_cache);
      initialization.read_view_ms=ms(read_start);
    }
    initialization.total_ms=ms(startup_start);
    const DistanceBSpline& scene=field;
    DistanceBSplineUpdate static_update;
    static_update.unchanged=true;
    static_update.generation=initialization.update.generation;
    static_update.source_blocks=initialization.update.source_blocks;
    static_update.algorithm="static";

    const auto run=[&](const Options& frame,const Eigen::VectorXd& q,std::size_t id) {
      Times times; times.setup=initialization.setup_ms;
      BarrierPhaseTimes phases;
      const auto pose_start=Clock::now();
      evaluator.evaluate(q,o.transform,workspace,o.profile ? &phases : nullptr);
      times.query=times.core=ms(pose_start);
      writeOutput(frame,robot,scene,evaluator,workspace,q,static_update,initialization.point_count,
          id,times,true,o.profile ? &phases : nullptr,&initialization);
      if(o.stream)
      {
        std::cout<<std::setprecision(17)<<"{\"event\":\"pose\",\"frame\":"<<id
            <<",\"scene_mode\":\"static\",\"scene_build_count\":1,\"geometry_generation\":"<<static_update.generation
            <<",\"occupied_voxels\":"<<scene.occupiedKeys().size()<<",\"environment_update\":";
        updateJson(std::cout,static_update,true,"static");
        std::cout<<",\"query_preparation\":"; preparationJson(std::cout,workspace.query_preparation);
        std::cout<<",\"occupancy_ms\":0,\"raw_validation_ms\":0,\"map_update_ms\":0,\"query_ms\":"<<times.query
            <<",\"core_ms\":"<<times.core<<'}'<<std::endl;
      }
      else std::cout<<"Wrote "<<workspace.links.size()<<" static-scene link distance lower bounds to "<<frame.output<<'\n';
    };
    if(!o.stream) run(o,default_q,0);
    else
    {
      std::cout<<std::setprecision(17)<<"{\"event\":\"scene_ready\",\"scene_mode\":\"static\",\"occupied_voxels\":"
          <<scene.occupiedKeys().size()<<",\"geometry_generation\":"<<static_update.generation
          <<",\"static_scene_initialization\":";
      initializationJson(std::cout,initialization); std::cout<<'}'<<std::endl;
      std::size_t index=0; std::string row;
      while(std::getline(std::cin,row))
      {
        if(!row.empty() && row.back()=='\r') row.pop_back();
        if(row.empty() || row.front()=='#') continue;
        const auto tab=row.find('\t');
        if(tab==std::string::npos || tab==0 || tab+1==row.size() || row.find('\t',tab+1)!=std::string::npos)
          throw std::invalid_argument("Static stream requires q1,q2,...<TAB>output.json");
        Options frame=o; frame.output=row.substr(tab+1);
        if(frame.output=="-") throw std::invalid_argument("Pose output must be a JSON file path");
        const auto q=configuration(list(row.substr(0,tab)),robot.dof());
        run(frame,q,index++);
      }
      if(std::cin.bad() || !index) throw std::invalid_argument("Static stream input failed or contains no poses");
    }
    return EXIT_SUCCESS;
  }
  catch(const std::exception& error)
  {
    usage(argv[0],true);
    std::cerr<<"static_distance_bspline_node failed: "<<error.what()<<'\n';
    return EXIT_FAILURE;
  }
}
