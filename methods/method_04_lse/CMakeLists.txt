cmake_minimum_required(VERSION 3.18)
project(method_04_lse LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(M2 ${CMAKE_CURRENT_SOURCE_DIR}/../method_02_esdf)
add_subdirectory(${M2} ${CMAKE_CURRENT_BINARY_DIR}/shared_method02 EXCLUDE_FROM_ALL)
find_package(CGAL 5.6.3 EXACT REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
set(LSE ${CMAKE_CURRENT_SOURCE_DIR}/../../thirdparty/lse)
add_library(lse_core STATIC
  ${LSE}/src/conservative_voxelization.cpp ${LSE}/src/convex_cluster.cpp
  ${LSE}/src/octree_occupancy.cpp ${LSE}/src/octree_rectangular_pruning.cpp
  ${LSE}/src/octree_boundary.cpp ${LSE}/src/sparse_voxel_occupancy.cpp
  ${LSE}/src/octree_boundary_tree.cpp ${LSE}/src/boundary_local_tree.cpp
  ${LSE}/src/boundary_direct_tree.cpp native/region_pruned_smooth_tree.cpp native/local_tape.cpp native/bulk_tape.cpp native/common_subexpressions.cpp)
target_include_directories(lse_core BEFORE PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/native/query_overlay ${LSE}/include ${CMAKE_CURRENT_SOURCE_DIR}/native)
target_link_libraries(lse_core PUBLIC CGAL::CGAL Threads::Threads OpenSSL::Crypto ${CMAKE_DL_LIBS})
find_library(METHOD04_MVEC_LIBRARY mvec)
if(METHOD04_MVEC_LIBRARY)
  target_compile_definitions(lse_core PRIVATE METHOD04_LIBMVEC=1)
  target_link_libraries(lse_core PUBLIC ${METHOD04_MVEC_LIBRARY})
endif()
target_compile_definitions(lse_core PUBLIC EIGEN_MPL2_ONLY)
set_source_files_properties(native/local_tape.cpp native/bulk_tape.cpp native/region_pruned_smooth_tree.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
add_executable(lse_query native/main.cpp native/field.cpp native/compressed.cpp native/accelerated_query.cpp native/spatial_bounds.cpp native/sphere_minimum.cpp native/benchmark.cpp native/tests.cpp native/sampled_field.cpp native/sampled_tests.cpp
  ${M2}/native/adapter.cpp ${M2}/native/prepare.cpp ${M2}/native/tests.cpp)
target_include_directories(lse_query PRIVATE ${M2}/native ${CMAKE_CURRENT_SOURCE_DIR}/../../thirdparty/shua/src)
target_compile_definitions(lse_query PRIVATE EIGEN_MPL2_ONLY)
target_compile_options(lse_query PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_link_libraries(lse_query PRIVATE lse_core shua_cpu method01_reference)
