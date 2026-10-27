#include "tsdf.h"
#include <mora/common/logger_helper.h>
#include <iostream>
int main(int argc,char** argv){
  try{
    if(argc!=3)throw std::runtime_error("Usage: tsdf_query prepare|run|verify|test request.json");
    const auto request=method02::read_json(argv[2]);
    mora::SetLogDirectory(request.at("output_directory").get<std::string>()+"/mora_logs");
    mora::SetLoggerLevel(mora::LogLevel::kSilence);
    const std::string mode=argv[1];
    if(mode=="prepare")return method02::prepare(request);
    if(mode=="run")return method03::benchmark(request);
    if(mode=="verify")return method03::verify(request);
    if(mode=="test"){
      auto checks=method03::analytic_tests();checks["shared_shua_checks"]=method02::analytic_tests();
      method02::write_json(std::filesystem::path(request.at("output_directory").get<std::string>())/"analytic_tests.json",checks);
      std::cout<<"TSDF and shared SHUA analytic checks passed\n";return 0;
    }
    throw std::runtime_error("Unknown mode");
  }catch(const std::exception& e){std::cerr<<"Method03 failed: "<<e.what()<<'\n';return 1;}
}
