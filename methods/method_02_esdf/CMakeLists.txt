cmake_minimum_required(VERSION 3.18)
project(method_02_esdf LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)
find_package(MORA CONFIG REQUIRED)
set(SHUA_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../thirdparty/shua)
add_library(shua_cpu STATIC
  ${SHUA_ROOT}/src/model/model.cpp ${SHUA_ROOT}/src/kinematics/kinematics.cpp
  ${SHUA_ROOT}/src/geometry/geometry.cpp ${SHUA_ROOT}/src/esdf/map.cpp
  ${SHUA_ROOT}/src/query/query.cpp ${SHUA_ROOT}/src/execution/execution.cpp
  ${SHUA_ROOT}/src/api/api.cpp)
target_include_directories(shua_cpu PUBLIC ${SHUA_ROOT}/include PRIVATE ${SHUA_ROOT}/src)
target_compile_options(shua_cpu PRIVATE -O3 -mavx2 -mfma -mpopcnt -ffp-contract=off)
target_link_libraries(shua_cpu PUBLIC Threads::Threads)
set(M1 ${CMAKE_CURRENT_SOURCE_DIR}/../method_01_mora)
add_library(method01_reference STATIC ${M1}/native/scene.cpp ${M1}/native/distance_query.cpp)
target_include_directories(method01_reference PUBLIC ${M1}/native)
target_compile_definitions(method01_reference PUBLIC EIGEN_MPL2_ONLY)
target_link_libraries(method01_reference PUBLIC MORA::MORA)
add_executable(esdf_query native/main.cpp native/adapter.cpp native/prepare.cpp native/benchmark.cpp native/tests.cpp)
target_include_directories(esdf_query PRIVATE ${SHUA_ROOT}/src)
# Keep Eigen/FCL/MORA adapter alignment consistent with the installed SSE SDK.
# AVX2 is isolated in shua_cpu, whose public ABI contains only scalar arrays.
target_compile_options(esdf_query PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_link_libraries(esdf_query PRIVATE shua_cpu method01_reference)
