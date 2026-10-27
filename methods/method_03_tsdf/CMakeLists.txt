cmake_minimum_required(VERSION 3.18)
project(method_03_tsdf LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(M2 ${CMAKE_CURRENT_SOURCE_DIR}/../method_02_esdf)
add_subdirectory(${M2} ${CMAKE_CURRENT_BINARY_DIR}/shared_method02 EXCLUDE_FROM_ALL)
add_executable(tsdf_query native/main.cpp native/field.cpp native/benchmark.cpp native/tests.cpp
  ${M2}/native/adapter.cpp ${M2}/native/prepare.cpp ${M2}/native/tests.cpp)
target_include_directories(tsdf_query PRIVATE ${M2}/native ${CMAKE_CURRENT_SOURCE_DIR}/../../thirdparty/shua/src)
target_compile_definitions(tsdf_query PRIVATE EIGEN_MPL2_ONLY)
# MORA/Eigen adapter retains SSE alignment; AVX2 belongs only to shua_cpu.
target_compile_options(tsdf_query PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_link_libraries(tsdf_query PRIVATE shua_cpu method01_reference)
