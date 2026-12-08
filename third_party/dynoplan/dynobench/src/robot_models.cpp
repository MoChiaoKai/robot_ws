// #include "pinocchio/math/fwd.hpp"
// #include "pinocchio/multibody/liegroup/liegroup.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <regex>
#include <type_traits>
#include <yaml-cpp/node/iterator.h>
#include <yaml-cpp/node/node.h>
#include <yaml-cpp/node/parse.h>
#include <yaml-cpp/yaml.h>

#include "Eigen/Core"
#include "dynobench/dyno_macros.hpp"

#include <fcl/fcl.h>

#include "dynobench/general_utils.hpp"
#include "dynobench/math_utils.hpp"
#include "dynobench/motions.hpp"
#include "dynobench/robot_models.hpp"

#include "dynobench/car2.hpp"
#include "dynobench/jackal.hpp"
#include "dynobench/jackal_jerk.hpp"

namespace dynobench {

std::unique_ptr<Model_robot> robot_factory(const char *file,
                                           const Eigen::VectorXd &p_lb,
                                           const Eigen::VectorXd &p_ub) {

  std::cout << "Robot Factory: loading file: " << file << std::endl;

  if (!std::filesystem::exists(file)) {
    ERROR_WITH_INFO((std::string("file: ") + file + " not found: ").c_str());
  }

  YAML::Node node = YAML::LoadFile(file);

  assert(node["dynamics"]);
  std::string dynamics = node["dynamics"].as<std::string>();
  std::cout << STR_(dynamics) << std::endl;

  if (dynamics == "jackal" || dynamics == "jackal_v0" || dynamics == "car" || dynamics == "car_v0") {
    return std::make_unique<Model_jackal>(file, p_lb, p_ub);
  } else if (dynamics == "jackal_jerk") {
    return std::make_unique<Model_jackal_jerk>(file, p_lb, p_ub);
  } else if (dynamics == "car2" || dynamics == "car2_v0") {
    return std::make_unique<Model_car2>(file, p_lb, p_ub);
  } else {
    std::cout << "Defaulting to jackal model for dynamics: " << dynamics << std::endl;
    return std::make_unique<Model_jackal>(file, p_lb, p_ub);
  }
}

std::unique_ptr<Model_robot>
robot_factory_with_env(const std::string &robot_name,
                       const std::string &problem_name) {

  auto robot = robot_factory(robot_name.c_str());
  Problem problem(problem_name);
  load_env(*robot, problem);
  return robot;
}

std::unique_ptr<Model_robot>
joint_robot_factory(const std::vector<std::string> &robot_types,
                    const std::string &base_path, const Eigen::VectorXd &p_lb,
                    const Eigen::VectorXd &p_ub) {
  (void)robot_types; (void)base_path;
  return robot_factory((base_path + "car2_v0.yaml").c_str(), p_lb, p_ub);
}
bool check_edge_at_resolution(const Eigen::VectorXd &start,
                              const Eigen::VectorXd &goal,
                              std::shared_ptr<dynobench::Model_robot> &robot,
                              double resolution) {

  using Segment = std::pair<Eigen::VectorXd, Eigen::VectorXd>;

  if (!robot->collision_check(start)) {
    return false;
  }
  if (!robot->collision_check(goal)) {
    return false;
  }

  std::queue<Segment> queue;
  queue.push(Segment{start, goal});
  Eigen::VectorXd x(robot->nx);

  while (!queue.empty()) {

    auto [si, gi] = queue.front();
    queue.pop();

    if (robot->distance(si, gi) > resolution) {
      // check mid points
      robot->interpolate(x, si, gi, 0.5);

      if (robot->collision_check(x)) {
        // collision free.
        queue.push({si, x});
        queue.push({x, gi});
      } else {
        // collision!
        return false;
      }

      ;
    }
  }
  return true;
}

} // namespace dynobench
