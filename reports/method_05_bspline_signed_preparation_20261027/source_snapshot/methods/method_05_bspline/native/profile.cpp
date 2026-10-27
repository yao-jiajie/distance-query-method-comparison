// Bounded algorithm profile: one pass per different implementation, eight outer
// workers, no FK, self-collision, file output or full-trajectory timing claims.
#include "bspline.h"
#include <rokae_demo/distance_bspline.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <unistd.h>

using namespace method05;
using Json=nlohmann::json;
using Clock=std::chrono::steady_clock;
namespace {
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
bool same(double a,double b){return std::memcmp(&a,&b,8)==0;}
constexpr std::size_t states=512,spheres=1037;
struct Result{double value=0;std::size_t index=0;Point gradient{};};
}
int main(int argc,char** argv) {
 const auto temporary=std::filesystem::temp_directory_path()/("method05-profile-"+std::to_string(getpid()));
 try {
  if(argc!=2)throw std::invalid_argument("Usage: bspline_profile output.json");
  std::filesystem::create_directory(temporary);
  Policy p(.002,.008);Box box{{-10,-10,-10},{12,12,12}};
  Occupancy occupancy({{{{-5,-4,-3},{1,2,1}},-1,144}},{});
  auto t=Clock::now();const auto built=build(occupancy,p,box,temporary/"controls.bin");const auto build_seconds=elapsed(t);
  Field field(p,box,temporary/"controls.bin");
  std::vector<rokae_demo::VoxelIndex> keys;
  for(int x=-5;x<1;++x)for(int y=-4;y<2;++y)for(int z=-3;z<1;++z)keys.push_back({x,y,z});
  rokae_demo::DistanceBSplineOptions o;o.cap_m=p.cap;o.workers=1;
  o.max_query_cache_controls=131072;o.full_build=rokae_demo::DistanceBSplineBuild::EDT;
  t=Clock::now();rokae_demo::DistanceBSpline old(p.h,o);old.rebuild(keys);const auto upstream_build_seconds=elapsed(t);
  std::vector<double> radii;std::vector<std::int64_t> ids;std::vector<Point> initial;
  for(std::size_t i=0;i<spheres;++i){
    initial.push_back({-.011+.0016*(i%13),-.009+.0014*(i%11),-.007+.0012*(i%9)});
    radii.push_back(.0001*(i%5));ids.push_back(2000-i);
  }
  std::array<std::vector<Result>,3> outputs;Json paths=Json::array();
  for(int mode=0;mode<3;++mode) {
    outputs[mode].resize(states);std::vector<std::thread> workers;
    std::array<QueryStats,8> stats{};std::exception_ptr error;std::mutex mutex;
    t=Clock::now();
    try {for(unsigned lane=0;lane<8;++lane)workers.emplace_back([&,lane]{try {
      QueryCache cache;rokae_demo::DistanceBSplineFullQueryCache original_cache;
      std::vector<rokae_demo::DistanceBSplineSample> original_samples(spheres);
      std::vector<Point> points=initial;std::vector<Eigen::Vector3d> eigen(spheres);
      for(auto s=states*lane/8;s<states*(lane+1)/8;++s) {
        for(std::size_t i=0;i<spheres;++i) {
          points[i]=initial[i];points[i][0]+=.00003*(s%3);
          if(mode==0)eigen[i]=Eigen::Vector3d(points[i][0],points[i][1],points[i][2]);
        }
        if(mode==0) {
          old.prepareFullQueries(eigen,original_cache);
          old.evaluateFullPreparedBatch(eigen,original_cache,0,spheres,original_samples,false,true);
          std::size_t winner=0;double best=original_samples[0].value_m-radii[0];
          for(std::size_t i=1;i<spheres;++i) {
            const auto v=original_samples[i].value_m-radii[i];
            if(v<best || (v==best && ids[i]<ids[winner])){best=v;winner=i;}
          }
          const auto& g=original_samples[winner].gradient;
          outputs[mode][s]={best,winner,{g[0],g[1],g[2]}};
        } else {
          const auto m=minimum(field,points,radii,ids,cache,mode==2);
          outputs[mode][s]={m.clearance,m.index,m.gradient};
        }
      }
      stats[lane]=cache.statistics;
    }catch(...){std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();}});
    }catch(...){for(auto& worker:workers)worker.join();throw;}
    for(auto& worker:workers)worker.join();
    if(error)std::rethrow_exception(error);
    const auto seconds=elapsed(t);QueryStats sum;
    for(const auto& s:stats){sum.refreshed_stencils+=s.refreshed_stencils;sum.reused_stencils+=s.reused_stencils;
      sum.coefficient_reads+=s.coefficient_reads;sum.gradient_queries+=s.gradient_queries;sum.simd_points+=s.simd_points;}
    paths.push_back({{"path",mode==0?"upstream_prepared_simd_all_gradients":mode==1?"value_only_scalar_active_gradient":"value_only_avx2_active_gradient"},
      {"query_wall_seconds",seconds},{"gradient_queries",mode==0?states*spheres:sum.gradient_queries},
      {"refreshed_stencils",sum.refreshed_stencils},{"reused_stencils",sum.reused_stencils},
      {"coefficient_reads",sum.coefficient_reads},{"simd_points",sum.simd_points}});
  }
  double gradient_difference=0;bool correct=true;
  for(int mode=1;mode<3;++mode)for(std::size_t s=0;s<states;++s) {
    const auto& expected=outputs[0][s];const auto& actual=outputs[mode][s];
    correct=correct && same(expected.value,actual.value) && expected.index==actual.index;
    for(int a=0;a<3;++a)gradient_difference=std::max(gradient_difference,std::abs(expected.gradient[a]-actual.gradient[a]));
  }
  if(!correct || gradient_difference>1e-13)throw std::runtime_error("Profile paths disagree");
  Json report={{"complete",true},{"threads",8},{"passes_per_path",1},{"states",states},{"spheres_per_state",spheres},
    {"cap_m",p.cap},{"resolution_m",p.h},{"simd_available",Field::simd_available()},{"paths",paths},
    {"control_build_seconds",build_seconds},{"upstream_build_seconds",upstream_build_seconds},
    {"control_count",built.controls},{"peak_workspace_payload_bytes",built.peak_workspace_bytes},
    {"values_bitwise_equal",correct},{"maximum_gradient_difference",gradient_difference},
    {"whole_dataset_evaluation",false},{"scope","Synthetic 512-state environment kernel, 8 outer workers, one pass per path. Includes cache/thread setup; excludes FK/self/file output. Original prepared SIMD computes gradients for every sphere. Warm shared fixture; not a formal speedup prediction."}};
  std::ofstream out(argv[1]);out.exceptions(std::ios::failbit|std::ios::badbit);out<<report.dump(2)<<'\n';
  std::cout<<report.dump(2)<<'\n';std::filesystem::remove_all(temporary);return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
