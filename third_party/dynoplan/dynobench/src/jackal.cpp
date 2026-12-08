#include "dynobench/jackal.hpp"
#include <fcl/geometry/shape/box.h>

namespace dynobench {

void Jackal_params::read_from_yaml(YAML::Node &node) {
#define X(a) set_from_yaml(node, VAR_WITH_NAME(a));
  APPLYXn(JACKAL_PARAMS_INOUT);
#undef X
  set_from_yaml(node, VAR_WITH_NAME(max_jerk));
  set_from_yaml(node, VAR_WITH_NAME(max_angular_jerk));
  set_from_yaml(node, VAR_WITH_NAME(jerk_weight_lin));
  set_from_yaml(node, VAR_WITH_NAME(jerk_weight_ang));
}

void Jackal_params::read_from_yaml(const char *file) {
  std::cout << "loading file: " << file << std::endl;
  filename = file;
  YAML::Node node = YAML::LoadFile(file);
  read_from_yaml(node);
}

Model_jackal::Model_jackal(const Jackal_params &params,
                           const Eigen::VectorXd &p_lb,
                           const Eigen::VectorXd &p_ub)
    : Model_robot(std::make_shared<RnSOn>(4, 1, std::vector<size_t>{2}), 2),
      params(params) {

  const double RM_max__ = std::sqrt(std::numeric_limits<double>::max());
  const double RM_low__ = -RM_max__;
  name = "jackal";
  std::cout << "Robot name " << name << std::endl;
  std::cout << "Parameters" << std::endl;
  this->params.write(std::cout);
  std::cout << "***" << std::endl;

  u_lb << -params.max_acc_abs, -params.max_angular_acc_abs;
  u_ub << params.max_acc_abs, params.max_angular_acc_abs;
  ref_dt = params.dt;

  using V2d = Eigen::Vector2d;

  u_weight = V2d(.5, .5);
  nx_pr = 3;

  x_lb << RM_low__, RM_low__, RM_low__, params.min_vel, -params.max_angular_vel;
  x_ub << RM_max__, RM_max__, RM_max__, params.max_vel, params.max_angular_vel;

  x_desc = {"x [m]", "y [m]", "yaw [rad]", "v[m/s]", "w[rad/s]"};
  u_desc = {"a [m/s^2]", "alpha [rad/s^2]"};

  translation_invariance = 2;
  // the precomputed collision shapes of a primitive can only be shifted, not
  // rotated, so with yaw invariance the transformed trajectory is checked
  invariance_reuse_col_shape = !params.rotation_invariance;
  is_2d = true;
  nx_col = 3;
  min_turn_radius = params.min_turn_radius;

  // 12-04: use the yaml distance_weights (default params value = old hard-coded 1, .5, .2, .2)
  distance_weights = params.distance_weights;
  x_weightb.resize(5);
  x_weightb << 0, 0, 0, params.bound_weight, params.bound_weight;

  if (p_lb.size() && p_ub.size()) {
    set_position_lb(p_lb);
    set_position_ub(p_ub);
  }

  collision_geometries.emplace_back(
      std::make_shared<fcl::Boxd>(params.size[0], params.size[1], 1.0));

  ts_data.resize(1);
  col_outs.resize(1);
}

double Model_jackal::distance(const Eigen::Ref<const Eigen::VectorXd> &x,
                              const Eigen::Ref<const Eigen::VectorXd> &y) {

  DYNO_CHECK_EQ(x.size(), 5, AT);
  DYNO_CHECK_EQ(y.size(), 5, AT);
  // 12-04: yaw range checks removed, same as upstream unicycle2 (commented out there); so2_distance wraps
  // angles, and DDP output can land at -pi - eps, which made these checks abort the run
  DYNO_CHECK_EQ(params.distance_weights.size(), 4, AT);

  double d = params.distance_weights(0) * (x.head<2>() - y.head<2>()).norm() +
             params.distance_weights(1) * so2_distance(x(2), y(2)) +
             params.distance_weights(2) * std::abs(x(3) - y(3)) +
             params.distance_weights(3) * std::abs(x(4) - y(4));

  return d;
}

void Model_jackal::offset(const Eigen::Ref<const Eigen::VectorXd> &xin,
                          Eigen::Ref<Eigen::VectorXd> p) {
  if (!params.rotation_invariance) {
    Model_robot::offset(xin, p);
    return;
  }
  DYNO_CHECK_EQ(p.size(), 3, AT);
  p = xin.head<3>();
}

void Model_jackal::canonical_state(const Eigen::Ref<const Eigen::VectorXd> &xin,
                                   Eigen::Ref<Eigen::VectorXd> xout) {
  xout = xin;
  xout.head(params.rotation_invariance ? 3 : 2).setZero();
}

void Model_jackal::transform_state(const Eigen::Ref<const Eigen::VectorXd> &p,
                                   const Eigen::Ref<const Eigen::VectorXd> &xin,
                                   Eigen::Ref<Eigen::VectorXd> xout) {
  if (!params.rotation_invariance) {
    Model_robot::transform_state(p, xin, xout);
    return;
  }
  const double c = std::cos(p(2));
  const double s = std::sin(p(2));
  const double x = xin(0), y = xin(1), yaw = xin(2);
  xout = xin;
  xout(0) = p(0) + c * x - s * y;
  xout(1) = p(1) + s * x + c * y;
  xout(2) = wrap_angle(yaw + p(2));
}

void Model_jackal::canonical_primitive(std::vector<Eigen::VectorXd> &xs) {
  if (!params.rotation_invariance || xs.empty())
    return;
  const Eigen::Vector3d p0 = xs.front().head<3>();
  const double c = std::cos(p0(2));
  const double s = std::sin(p0(2));
  for (auto &x : xs) {
    const double dx = x(0) - p0(0), dy = x(1) - p0(1);
    x(0) = c * dx + s * dy;
    x(1) = -s * dx + c * dy;
    x(2) = wrap_angle(x(2) - p0(2));
  }
}

void Model_jackal::transform_primitive_last_state(
    const Eigen::Ref<const Eigen::VectorXd> &p,
    const std::vector<Eigen::VectorXd> &xs_in,
    const std::vector<Eigen::VectorXd> &us_in,
    Eigen::Ref<Eigen::VectorXd> x_out) {
  if (!params.rotation_invariance) {
    Model_robot::transform_primitive_last_state(p, xs_in, us_in, x_out);
    return;
  }
  transform_state(p, xs_in.back(), x_out);
}

void Model_jackal::transform_primitive_last_state_backward(
    const Eigen::Ref<const Eigen::VectorXd> &p,
    const std::vector<Eigen::VectorXd> &xs_in,
    const std::vector<Eigen::VectorXd> &us_in,
    Eigen::Ref<Eigen::VectorXd> x_out) {
  if (!params.rotation_invariance) {
    Model_robot::transform_primitive_last_state_backward(p, xs_in, us_in,
                                                         x_out);
    return;
  }
  transform_state(p, xs_in.back(), x_out);
}

void Model_jackal::transform_primitive(
    const Eigen::Ref<const Eigen::VectorXd> &p,
    const std::vector<Eigen::VectorXd> &xs_in,
    const std::vector<Eigen::VectorXd> &us_in, TrajWrapper &traj_out,
    std::function<bool(Eigen::Ref<Eigen::VectorXd>)> *is_valid_fun,
    int *num_valid_states) {
  if (!params.rotation_invariance) {
    Model_robot::transform_primitive(p, xs_in, us_in, traj_out, is_valid_fun,
                                     num_valid_states);
    return;
  }
  DYNO_CHECK_EQ(bool(is_valid_fun), bool(num_valid_states), AT);
  DYNO_CHECK_EQ(p.size(), 3, AT);
  DYNO_CHECK_EQ(traj_out.get_size(), xs_in.size(), AT);

  if (num_valid_states) {
    *num_valid_states = xs_in.size();
  }
  for (size_t i = 0; i < xs_in.size(); i++) {
    transform_state(p, xs_in[i], traj_out.get_state(i));
    if (is_valid_fun && !(*is_valid_fun)(traj_out.get_state(i))) {
      *num_valid_states = i;
      break;
    }
  }

  if (num_valid_states && *num_valid_states < 1) {
    return;
  }

  size_t num_controls = num_valid_states ? *num_valid_states - 1 : us_in.size();
  for (size_t i = 0; i < num_controls; i++) {
    traj_out.get_action(i) = us_in[i];
  }
}

void Model_jackal::calcV(Eigen::Ref<Eigen::VectorXd> f,
                         const Eigen::Ref<const Eigen::VectorXd> &x,
                         const Eigen::Ref<const Eigen::VectorXd> &u) {

  assert(static_cast<size_t>(f.size()) == nx);
  assert(static_cast<size_t>(x.size()) == nx);
  assert(static_cast<size_t>(u.size()) == nu);

  const double &yaw = x(2);
  const double &v = x(3);
  const double &w = x(4);

  const double &c = std::cos(yaw);
  const double &s = std::sin(yaw);

  f(0) = v * c;
  f(1) = v * s;
  f(2) = w;
  f(3) = u(0);
  f(4) = u(1);
}

void Model_jackal::calcDiffV(Eigen::Ref<Eigen::MatrixXd> Jv_x,
                             Eigen::Ref<Eigen::MatrixXd> Jv_u,
                             const Eigen::Ref<const Eigen::VectorXd> &x,
                             const Eigen::Ref<const Eigen::VectorXd> &u) {

  assert(static_cast<size_t>(Jv_x.rows()) == nx);
  assert(static_cast<size_t>(Jv_x.cols()) == nx);
  assert(static_cast<size_t>(Jv_u.rows()) == nx);
  assert(static_cast<size_t>(Jv_u.cols()) == nu);

  (void)u;

  const double &yaw = x(2);
  const double &v = x(3);

  const double &c = std::cos(yaw);
  const double &s = std::sin(yaw);

  Jv_x.setZero();
  Jv_x(0, 2) = -v * s;
  Jv_x(0, 3) = c;

  Jv_x(1, 2) = v * c;
  Jv_x(1, 3) = s;

  Jv_x(2, 4) = 1.0;

  Jv_u.setZero();
  Jv_u(3, 0) = 1.0;
  Jv_u(4, 1) = 1.0;
}

} // namespace dynobench

// ---- 12-08 jackal_jerk: 實作放在這個檔案 (build tree 不重跑 cmake, 不新增原始檔) ----
#include "dynobench/jackal_jerk.hpp"

namespace dynobench {

Model_jackal_jerk::Model_jackal_jerk(const Jackal_params &params,
                                     const Eigen::VectorXd &p_lb,
                                     const Eigen::VectorXd &p_ub)
    : Model_robot(std::make_shared<RnSOn>(6, 1, std::vector<size_t>{2}), 2),
      params(params) {

  const double RM_max__ = std::sqrt(std::numeric_limits<double>::max());
  const double RM_low__ = -RM_max__;
  name = "jackal_jerk";
  std::cout << "Robot name " << name << std::endl;
  this->params.write(std::cout);

  u_lb << -params.max_jerk, -params.max_angular_jerk;
  u_ub << params.max_jerk, params.max_angular_jerk;
  ref_dt = params.dt;

  u_weight = Eigen::Vector2d(params.jerk_weight_lin, params.jerk_weight_ang);
  nx_pr = 3;

  x_lb << RM_low__, RM_low__, RM_low__, params.min_vel, -params.max_angular_vel,
      -params.max_acc_abs, -params.max_angular_acc_abs;
  x_ub << RM_max__, RM_max__, RM_max__, params.max_vel, params.max_angular_vel,
      params.max_acc_abs, params.max_angular_acc_abs;

  x_desc = {"x [m]", "y [m]", "yaw [rad]", "v[m/s]", "w[rad/s]", "a [m/s^2]", "alpha [rad/s^2]"};
  u_desc = {"jerk [m/s^3]", "angular jerk [rad/s^3]"};

  translation_invariance = 2;
  invariance_reuse_col_shape = true;
  is_2d = true;
  nx_col = 3;
  min_turn_radius = params.min_turn_radius;

  distance_weights = params.distance_weights;
  x_weightb.resize(7);
  x_weightb << 0, 0, 0, params.bound_weight, params.bound_weight, params.bound_weight, params.bound_weight;

  if (p_lb.size() && p_ub.size()) {
    set_position_lb(p_lb);
    set_position_ub(p_ub);
  }

  collision_geometries.emplace_back(
      std::make_shared<fcl::Boxd>(params.size[0], params.size[1], 1.0));

  ts_data.resize(1);
  col_outs.resize(1);
}

double Model_jackal_jerk::distance(const Eigen::Ref<const Eigen::VectorXd> &x,
                                   const Eigen::Ref<const Eigen::VectorXd> &y) {
  DYNO_CHECK_EQ(x.size(), 7, AT);
  DYNO_CHECK_EQ(y.size(), 7, AT);
  return params.distance_weights(0) * (x.head<2>() - y.head<2>()).norm() +
         params.distance_weights(1) * so2_distance(x(2), y(2)) +
         params.distance_weights(2) * std::abs(x(3) - y(3)) +
         params.distance_weights(3) * std::abs(x(4) - y(4));
}

void Model_jackal_jerk::calcV(Eigen::Ref<Eigen::VectorXd> f,
                              const Eigen::Ref<const Eigen::VectorXd> &x,
                              const Eigen::Ref<const Eigen::VectorXd> &u) {
  const double c = std::cos(x(2)), s = std::sin(x(2));
  f(0) = x(3) * c;
  f(1) = x(3) * s;
  f(2) = x(4);
  f(3) = x(5);
  f(4) = x(6);
  f(5) = u(0);
  f(6) = u(1);
}

void Model_jackal_jerk::calcDiffV(Eigen::Ref<Eigen::MatrixXd> Jv_x,
                                  Eigen::Ref<Eigen::MatrixXd> Jv_u,
                                  const Eigen::Ref<const Eigen::VectorXd> &x,
                                  const Eigen::Ref<const Eigen::VectorXd> &u) {
  (void)u;
  const double c = std::cos(x(2)), s = std::sin(x(2)), v = x(3);
  Jv_x.setZero();
  Jv_x(0, 2) = -v * s;
  Jv_x(0, 3) = c;
  Jv_x(1, 2) = v * c;
  Jv_x(1, 3) = s;
  Jv_x(2, 4) = 1.0;
  Jv_x(3, 5) = 1.0;
  Jv_x(4, 6) = 1.0;
  Jv_u.setZero();
  Jv_u(5, 0) = 1.0;
  Jv_u(6, 1) = 1.0;
}

} // namespace dynobench
