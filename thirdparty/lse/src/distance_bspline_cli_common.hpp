#pragma once

// Internal CLI helpers shared by the snapshot and static-scene executables.
// Scene lifetime and frame input are owned by each executable's run loop.
#include <rokae_demo/sphere_barrier_evaluator.hpp>
#include <chrono>
#include <filesystem>
#include <ostream>
#include <string>
#include <vector>

namespace rokae_demo::distance_cli
{
using Clock=std::chrono::steady_clock;
struct Options
{
  std::filesystem::path urdf,cloud,output;
  double h=.01;
  DistanceBSplineOptions field;
  SphereBarrierOptions barrier;
  bool stream=false,reuse=true,profile=false;
  std::vector<double> q;
  Eigen::Isometry3d transform=Eigen::Isometry3d::Identity();
};
struct Times { double setup=0,occupancy=0,validation=0,update=0,query=0,core=0; };
struct StaticSceneInitialization
{
  std::size_t point_count=0;
  double setup_ms=0,cloud_read_ms=0,occupancy_ms=0,map_build_ms=0,read_view_ms=0,total_ms=0;
  DistanceBSplineUpdate update;
  DistanceBSplineQueryPreparation read_view;
};

double ms(Clock::time_point start);
std::vector<double> list(const std::string& text);
Eigen::VectorXd configuration(const std::vector<double>& q,std::size_t dof);
void usage(const char* name,bool static_scene=false);
Options parse(int argc,char** argv,bool static_scene=false);
std::vector<VoxelPoint> readCloud(const std::filesystem::path& path);
std::string json(const std::string& text);
void updateJson(std::ostream& out,const DistanceBSplineUpdate& update,bool reuse,
    const char* mode=nullptr);
void preparationJson(std::ostream& out,const DistanceBSplineQueryPreparation& preparation);
void initializationJson(std::ostream& out,const StaticSceneInitialization& scene);
void writeOutput(const Options& options,const SphericalRobotModel& robot,
    const DistanceBSpline& field,const SphereBarrierEvaluator& evaluator,
    const SphereBarrierWorkspace& workspace,const Eigen::VectorXd& q,
    const DistanceBSplineUpdate& update,std::size_t points,std::size_t frame,
    const Times& times,bool input_reused,const BarrierPhaseTimes* profile,
    const StaticSceneInitialization* scene=nullptr);
}
