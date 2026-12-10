# I have followed the tutorial from here:
# https://pabloariasal.github.io/2018/02/19/its-time-to-do-cmake-right/

cmake_minimum_required(VERSION 3.5)
project(
  idbastar
  VERSION 0.1.0
  LANGUAGES CXX)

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

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/analyze_primitives.cpp)  # source no longer in the tree
add_executable(analyze_primitives src/analyze_primitives.cpp)
target_link_libraries(
  analyze_primitives
  PRIVATE dynobench::dynobench
          yaml-cpp
          Boost::program_options
          Boost::serialization
          Threads::Threads)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/compute_curvature.cpp)  # source no longer in the tree
add_executable(compute_curvature src/compute_curvature.cpp)
target_link_libraries(
  compute_curvature
  PRIVATE dynobench::dynobench
          yaml-cpp
          Boost::program_options
          Boost::serialization)
endif()

# --- idbastar library and executable ---
add_library(idbastar ./src/idbastar/idbastar.cpp)
target_include_directories(
  idbastar
  PUBLIC $<INSTALL_INTERFACE:include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         ${OMPL_INCLUDE_DIRS} ${CROCODDYL_INCLUDE_DIRS}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
          ${CMAKE_CURRENT_SOURCE_DIR}/deps/nigh/src)
target_link_libraries(
  idbastar
  PUBLIC dbastar optimization dynobench::dynobench
  PRIVATE fcl yaml-cpp Boost::program_options Boost::serialization ${LZ4_LIBRARIES} ${CROCODDYL_LIBRARIES} pinocchio::pinocchio)

target_compile_definitions(idbastar PRIVATE BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS)

add_executable(main_idbastar ./src/idbastar/main_idbastar.cpp)
target_include_directories(
  main_idbastar
  PUBLIC $<INSTALL_INTERFACE:include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         ${OMPL_INCLUDE_DIRS} ${CROCODDYL_INCLUDE_DIRS}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
          ${CMAKE_CURRENT_SOURCE_DIR}/deps/nigh/src)
target_link_libraries(
  main_idbastar
  PUBLIC idbastar dbastar optimization dynobench::dynobench
  PRIVATE fcl yaml-cpp Boost::program_options Boost::serialization ${LZ4_LIBRARIES} ${CROCODDYL_LIBRARIES} pinocchio::pinocchio)
target_compile_definitions(main_idbastar PRIVATE BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS)


