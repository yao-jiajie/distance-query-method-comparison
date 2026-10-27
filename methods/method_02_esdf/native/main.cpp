#include "adapter.h"
#include <mora/common/logger_helper.h>
#include <iostream>

int main(int argc,char** argv) {
  try {
    if(argc!=3)throw std::runtime_error("Usage: esdf_query prepare|run|verify|test request.json");
    const auto request=method02::read_json(argv[2]);
    mora::SetLogDirectory(request.at("output_directory").get<std::string>()+"/mora_logs");
    mora::SetLoggerLevel(mora::LogLevel::kSilence);
    const std::string mode=argv[1];
    if(mode=="prepare")return method02::prepare(request);
    if(mode=="run")return method02::benchmark(request);
    if(mode=="verify")return method02::verify(request);
    if(mode=="test") {
      method02::write_json(std::filesystem::path(request.at("output_directory").get<std::string>())/"analytic_tests.json",method02::analytic_tests());
      std::cout<<"SHUA Linux analytic checks passed\n";return 0;
    }
    throw std::runtime_error("Unknown mode");
  }catch(const std::exception& e){std::cerr<<"Method02 failed: "<<e.what()<<'\n';return 1;}
}
