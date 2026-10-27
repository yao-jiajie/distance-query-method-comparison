#include "lse.h"
#include "sampled_field.h"
#include "accelerated_query.h"
#include <mora/common/logger_helper.h>
#include <iostream>
int main(int argc,char** argv){try{
  if(argc!=3)throw std::runtime_error("Usage: lse_query prepare|construct|run|verify|query|sample-lse|sampled-query|test request.json");
  auto q=method02::read_json(std::filesystem::path(argv[2]));
  mora::SetLogDirectory(q.at("output_directory").get<std::string>()+"/mora_logs");mora::SetLoggerLevel(mora::LogLevel::kSilence);
  const std::string mode=argv[1];
  if(mode=="prepare")return method02::prepare(q);
  if(mode=="construct")return q.value("construction_profile",std::string{})=="compressed_binary_partition_phi_v1" && q.value("whole_scene_geometry",false) ? method04::construct_compressed(q) : method04::construct(q);
  if(mode=="sample-lse")return method04::sample_lse(q);
  if(mode=="sampled-query")return method04::sampled_query_points(q);
  if(mode=="run")return method04::benchmark(q);
  if(mode=="verify")return method04::verify(q);
  if(mode=="calibrate")return method04::calibrate(q);
  if(mode=="query")return method04::query_points(q);
  if(mode=="acceleration-check")return method04::acceleration_check(q);
  if(mode=="export-query-points")return method04::export_sphere_query_points(q);
  if(mode=="sphere-minimum-check")return method04::sphere_minimum_check(q);
  if(mode=="test"){auto tests=method04::analytic_tests();tests["sampled_lse_checks"]=method04::sampled_analytic_tests();tests["shared_shua_checks"]=method02::analytic_tests();method02::write_json(std::filesystem::path(q.at("output_directory").get<std::string>())/"analytic_tests.json",tests);return 0;}
  throw std::runtime_error("Invalid mode");
}catch(const std::exception& e){std::cerr<<"Method04: "<<e.what()<<'\n';return 1;}}
