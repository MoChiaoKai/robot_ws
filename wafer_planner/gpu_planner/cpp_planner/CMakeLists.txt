# I have followed the tutorial from here:
# https://pabloariasal.github.io/2018/02/19/its-time-to-do-cmake-right/

cmake_minimum_required(VERSION 3.5)
set(CMAKE_CUDA_ARCHITECTURES 61)
set(CMAKE_CUDA_HOST_COMPILER /usr/bin/gcc-10)
project(
  idbastar
  VERSION 0.1.0
  LANGUAGES CXX CUDA)
set(ROBOT_WS "${CMAKE_CURRENT_SOURCE_DIR}/../../.." CACHE PATH "workspace root (parent of wafer_planner/, holds third_party/)")

find_package(Boost REQUIRED COMPONENTS program_options serialization
                                       stacktrace_basic)
find_package(ompl REQUIRED)

include(FindThreads)

message(STATUS "OMPL_FOUND: ${OMPL_FOUND}")
message(STATUS "OMPL_INCLUDE_DIRS: ${OMPL_INCLUDE_DIRS}")
message(STATUS "OMPL_LIBRARIES: ${OMPL_LIBRARIES}")
message(STATUS "OMPL_VERSION: ${OMPL_VERSION}")

find_package(fcl REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(crocoddyl REQUIRED)

message(STATUS "CROCO_VERSION: ${CROCODDYL_VERSION}")

# pinocchio is a dependency of crocoddyl and must be linked explicitly
# because its template functions are not fully instantiated in libcrocoddyl.so
find_package(pinocchio REQUIRED)
message(STATUS "pinocchio FOUND. pinocchio_default at ${pinocchio_default_LIBRARY}")

find_package(Eigen3 REQUIRED)

message(STATUS "FCL_INCLUDE_DIRS: ${FCL_INCLUDE_DIRS}")
message(STATUS "FCL_LIBRARIES: ${FCL_LIBRARIES}")
message(STATUS "FCL_VERSION: ${FCL_VERSION}")

# TODO: check why this is necessary
message(STATUS "Finding LZ4 libraries...")
find_library(
  LZ4_LIBRARIES
  NAMES liblz4.so
  HINTS "lz4/lib")
if(LZ4_LIBRARIES)
  message(STATUS "Found: ${LZ4_LIBRARIES}")
else()
  message(STATUS "Not found: ${LZ4_LIBRARIES}")
  message(FATAL_ERROR "Cannot find required LZ4 libraries")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED On)

set(DISABLE_DYNOBENCH_TESTS ON)
add_subdirectory(dynobench)

# --- Executables ---
add_executable(main_primitives ./src/motion_primitives/main_primitives.cpp)
add_executable(main_optimization ./src/optimization/main_optimization.cpp)
add_executable(main_dbastar ./src/dbastar/main_dbastar.cpp)
add_executable(count_traj_primitives ./src/count_traj_primitives.cpp)

# --- Libraries ---
add_library(motion_primitives ./src/motion_primitives/motion_primitives.cpp)

add_library(
  optimization
  ./src/optimization/ocp.cpp ./src/optimization/options.cpp
  ./src/optimization/croco_models.cpp ./src/optimization/generate_ocp.cpp)

add_library(dbastar ./src/dbastar/dbastar.cpp ./src/dbastar/options.cpp
                    ./src/ompl/robots.cpp ./src/dbastar/heuristics.cpp)

# --- Include directories ---
target_include_directories(
  optimization
  PUBLIC $<INSTALL_INTERFACE:include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         ${CROCODDYL_INCLUDE_DIRS}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_include_directories(
  main_optimization
  PUBLIC $<INSTALL_INTERFACE:include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_include_directories(
  motion_primitives
  PUBLIC $<INSTALL_INTERFACE:include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         ${OMPL_INCLUDE_DIRS} ${CROCODDYL_INCLUDE_DIRS}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
          ${CMAKE_CURRENT_SOURCE_DIR}/deps/nigh/src)

target_include_directories(
  dbastar
  PUBLIC $<INSTALL_INTERFACE:include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         ${OMPL_INCLUDE_DIRS}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
          ${CMAKE_CURRENT_SOURCE_DIR}/deps/nigh/src)

# --- Link libraries ---
target_link_libraries(
  dbastar
  PUBLIC Eigen3::Eigen dynobench::dynobench
  PRIVATE fcl ${OMPL_LIBRARIES} ${LZ4_LIBRARIES})

target_link_libraries(
  main_dbastar
  PUBLIC Eigen3::Eigen dbastar
  PRIVATE fcl dynobench::dynobench ${OMPL_LIBRARIES} Boost::program_options
          Boost::serialization ${LZ4_LIBRARIES})

target_link_libraries(
  motion_primitives
  PUBLIC Eigen3::Eigen dynobench::dynobench
  PRIVATE optimization
          ${CROCODDYL_LIBRARIES}
          fcl
          yaml-cpp
          Boost::program_options
          Boost::serialization
          Threads::Threads)

target_link_libraries(
  main_primitives PRIVATE motion_primitives optimization dynobench::dynobench
                          Boost::program_options Boost::serialization)

target_link_libraries(
  optimization
  PUBLIC Eigen3::Eigen dynobench::dynobench
  PRIVATE ${CROCODDYL_LIBRARIES} pinocchio::pinocchio fcl yaml-cpp Boost::program_options
          Boost::serialization libipopt.so)

target_link_libraries(
  main_optimization
  PRIVATE ${CROCODDYL_LIBRARIES}
          pinocchio::pinocchio
          optimization
          Eigen3::Eigen
          dynobench::dynobench
          fcl
          yaml-cpp
          Boost::program_options
          Boost::serialization)

target_link_libraries(
  count_traj_primitives
  PRIVATE dynobench::dynobench
          yaml-cpp
          Boost::program_options
          Boost::serialization)
add_library(gpu_kernel STATIC src/dbastar/gpu_search.cu)
set_target_properties(gpu_kernel PROPERTIES CUDA_STANDARD 14)
target_include_directories(gpu_kernel PRIVATE include)

add_executable(main_gpu_dbastar src/dbastar/main_gpu_dbastar.cpp)
target_include_directories(main_gpu_dbastar PRIVATE include ${OMPL_INCLUDE_DIRS} ${ROBOT_WS}/third_party/crocoddyl_install/include /opt/openrobots/include)
target_link_libraries(main_gpu_dbastar gpu_kernel dbastar motion_primitives optimization dynobench::dynobench)

# --- GPU db-A* (docs/Architecture_Current.md ④ + ⑥) ---
add_library(gpu_dbastar_core STATIC src/gpu_dbastar/planner.cu)
set_target_properties(gpu_dbastar_core PROPERTIES CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
target_compile_options(gpu_dbastar_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_library(gpu_dbastar_host STATIC src/gpu_dbastar/host_io.cpp)
target_link_libraries(gpu_dbastar_host PUBLIC dynobench::dynobench yaml-cpp)

# 12-08 E1: 同一演算法的 CPU 版 (1 執行緒 / OpenMP), 一律 -O3 (這個專案沒設 CMAKE_BUILD_TYPE, 其他 host 程式是 -O0)
find_package(OpenMP REQUIRED)
add_library(gpu_dbastar_cpu STATIC src/gpu_dbastar/cpu_planner.cpp)
target_compile_options(gpu_dbastar_cpu PRIVATE -O3 -march=native -DNDEBUG)
target_link_libraries(gpu_dbastar_cpu PUBLIC OpenMP::OpenMP_CXX)

add_executable(gpu_dbastar src/gpu_dbastar/main.cpp)
target_link_libraries(gpu_dbastar PRIVATE gpu_dbastar_core gpu_dbastar_cpu gpu_dbastar_host Boost::program_options
                                          Boost::serialization)

add_executable(gpu_verify src/gpu_dbastar/main_verify.cpp)
target_link_libraries(gpu_verify PRIVATE gpu_dbastar_core gpu_dbastar_host Boost::program_options
                                         Boost::serialization)
