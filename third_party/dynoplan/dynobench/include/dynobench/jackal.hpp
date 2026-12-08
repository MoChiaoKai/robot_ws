#pragma once

#include "dynobench/for_each_macro.hpp"
#include "dynobench/robot_models_base.hpp"

namespace dynobench {

struct Jackal_params {

  Jackal_params(const char *file) { read_from_yaml(file); }
  Jackal_params() = default;
  using Vector5d = Eigen::Matrix<double, 5, 1>;

  double dt = .1;
  double max_vel = 2.0;
  double min_vel = -2.0;
  double max_angular_vel = 2.5;
  double max_acc_abs = 2.5;
  double max_angular_acc_abs = 5.0;

  // Lateral slip safety: tire-ground friction limit
  // a_c = |v * w| must not exceed mu * g
  double friction_coeff = 0.6; // lateral tire-ground friction coefficient
  double gravity = 9.81;       // [m/s^2]

  // 12-03: minimum turning radius, |w| <= |v| / R (no turning in place); 0 = off
  double min_turn_radius = 0.;
  // 12-04: DDP state-bound penalty weight on v, w (upstream unicycle2: 200); 0 = old jackal behaviour (no penalty)
  double bound_weight = 0.;
  // 12-08 jackal_jerk (三階: 狀態加 a, alpha, 控制 = jerk): jerk 上限 (箱型限制) 與 DDP 代價權重 (w * jerk)^2
  double max_jerk = 20.;
  double max_angular_jerk = 100.;
  double jerk_weight_lin = .3;
  double jerk_weight_ang = .3;

  // SE(2) invariance: offset = (x, y, yaw) and primitives are rotated as well
  // as translated when applied. When false only (x, y) is an offset.
  bool rotation_invariance = false;

  double mass = 17.0;          // Vehicle mass [kg] (from Data Sheet)
  double max_payload = 20.0;   // Max payload [kg] (from Data Sheet)

  std::string shape = "box";
  std::string filename = "";

  Eigen::Vector2d size = Eigen::Vector2d(0.508, 0.43);
  Eigen::VectorXd distance_weights = Eigen::Vector4d(1, .5, .2, .2);

#define JACKAL_PARAMS_INOUT                                                    \
  dt, max_vel, min_vel, max_angular_vel, max_acc_abs, max_angular_acc_abs,    \
      friction_coeff, gravity, min_turn_radius, bound_weight, rotation_invariance, mass, max_payload,          \
      shape, filename, size, distance_weights

  void read_from_yaml(YAML::Node &node);
  void read_from_yaml(const char *file);

  void inline write(std::ostream &out) const {

    const std::string be = "";
    const std::string af = ": ";

#define X(a) out << be << STR(a, af) << std::endl;
    APPLYXn(JACKAL_PARAMS_INOUT);
#undef X
    // 12-08 jackal_jerk 參數 (APPLYXn 最多 20 個, 另外寫)
    out << "max_jerk: " << max_jerk << "\nmax_angular_jerk: " << max_angular_jerk << "\njerk_weight_lin: " << jerk_weight_lin
        << "\njerk_weight_ang: " << jerk_weight_ang << std::endl;
  }
};

struct Model_jackal : Model_robot {
  virtual ~Model_jackal() = default;

  Jackal_params params;

  Model_jackal(const Jackal_params &params = Jackal_params(),
               const Eigen::VectorXd &p_lb = Eigen::VectorXd(),
               const Eigen::VectorXd &p_ub = Eigen::VectorXd());

  virtual void write_params(std::ostream &out) override { params.write(out); }

  virtual void sample_uniform(Eigen::Ref<Eigen::VectorXd> x) override {
    Model_robot::sample_uniform(x);
    x(2) = (Eigen::VectorXd::Random(1)(0)) * M_PI;
  }

  // --- SE(2) invariance (only active if params.rotation_invariance) ---
  // offset p = (x, y, yaw); a canonical primitive starts at (0, 0, 0, v, w)
  // and is applied at p by rotating its (x, y) by yaw, then translating.
  virtual size_t get_offset_dim() override {
    return params.rotation_invariance ? 3 : translation_invariance;
  }

  virtual void offset(const Eigen::Ref<const Eigen::VectorXd> &xin,
                      Eigen::Ref<Eigen::VectorXd> p) override;

  virtual void canonical_state(const Eigen::Ref<const Eigen::VectorXd> &xin,
                               Eigen::Ref<Eigen::VectorXd> xout) override;

  virtual void transform_state(const Eigen::Ref<const Eigen::VectorXd> &p,
                               const Eigen::Ref<const Eigen::VectorXd> &xin,
                               Eigen::Ref<Eigen::VectorXd> xout) override;

  virtual void canonical_primitive(std::vector<Eigen::VectorXd> &xs) override;

  virtual void
  transform_primitive_last_state(const Eigen::Ref<const Eigen::VectorXd> &p,
                                 const std::vector<Eigen::VectorXd> &xs_in,
                                 const std::vector<Eigen::VectorXd> &us_in,
                                 Eigen::Ref<Eigen::VectorXd> x_out) override;

  virtual void transform_primitive_last_state_backward(
      const Eigen::Ref<const Eigen::VectorXd> &p,
      const std::vector<Eigen::VectorXd> &xs_in,
      const std::vector<Eigen::VectorXd> &us_in,
      Eigen::Ref<Eigen::VectorXd> x_out) override;

  virtual void transform_primitive(
      const Eigen::Ref<const Eigen::VectorXd> &p,
      const std::vector<Eigen::VectorXd> &xs_in,
      const std::vector<Eigen::VectorXd> &us_in, TrajWrapper &traj_out,
      std::function<bool(Eigen::Ref<Eigen::VectorXd>)> *is_valid_fun = nullptr,
      int *num_valid_states = nullptr) override;

  virtual int number_of_r_dofs() override { return 4; }
  virtual int number_of_so2() override { return 1; }
  virtual void indices_of_so2(int &k, std::vector<size_t> &vect) override {
    vect.push_back(k + 2);
    k += 5;
  }
  virtual int number_of_robot() override { return 1; }
  virtual void calcV(Eigen::Ref<Eigen::VectorXd> f,
                     const Eigen::Ref<const Eigen::VectorXd> &x,
                     const Eigen::Ref<const Eigen::VectorXd> &u) override;

  virtual void calcDiffV(Eigen::Ref<Eigen::MatrixXd> Jv_x,
                         Eigen::Ref<Eigen::MatrixXd> Jv_u,
                         const Eigen::Ref<const Eigen::VectorXd> &x,
                         const Eigen::Ref<const Eigen::VectorXd> &u) override;

  virtual double distance(const Eigen::Ref<const Eigen::VectorXd> &x,
                          const Eigen::Ref<const Eigen::VectorXd> &y) override;

  virtual void interpolate(Eigen::Ref<Eigen::VectorXd> xt,
                           const Eigen::Ref<const Eigen::VectorXd> &from,
                           const Eigen::Ref<const Eigen::VectorXd> &to,
                           double dt) override {
    Eigen::VectorXd dx(nx);
    state->diff(from, to, dx);
    state->integrate(from, dt * dx, xt);
  }

  virtual double
  lower_bound_time(const Eigen::Ref<const Eigen::VectorXd> &x,
                   const Eigen::Ref<const Eigen::VectorXd> &y) override {
    double v_max = std::max(std::abs(params.max_vel), std::abs(params.min_vel));
    double t_pos = (v_max > 1e-6) ? (x.head<2>() - y.head<2>()).norm() / v_max : 0.0;
    double d_yaw = std::abs(so2_distance(x(2), y(2)));
    double t_yaw = (params.max_angular_vel > 1e-6) ? d_yaw / params.max_angular_vel : 0.0;
    return std::max(t_pos, t_yaw);
  }

  // Lateral slip check: centripetal acceleration a_c = |v * w| <= mu * g
  virtual bool is_state_valid(const Eigen::Ref<const Eigen::VectorXd> &x) override {
    bool base_valid = Model_robot::is_state_valid(x);
    double a_c = std::abs(x(3) * x(4)); // |v * w|
    bool slip_safe = (a_c <= params.friction_coeff * params.gravity);
    bool turn_ok = params.min_turn_radius <= 0 ||
                   std::abs(x(4)) * params.min_turn_radius <= std::abs(x(3)) + 1e-6;
    return base_valid && slip_safe && turn_ok;
  }

  virtual double
  lower_bound_time_vel(const Eigen::Ref<const Eigen::VectorXd> &x,
                       const Eigen::Ref<const Eigen::VectorXd> &y) override {
    return lower_bound_time(x, y);
  }

  virtual double
  lower_bound_time_pr(const Eigen::Ref<const Eigen::VectorXd> &x,
                      const Eigen::Ref<const Eigen::VectorXd> &y) override {
    return lower_bound_time(x, y);
  }
};

} // namespace dynobench
