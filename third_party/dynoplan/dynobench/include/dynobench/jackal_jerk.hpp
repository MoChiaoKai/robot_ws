#pragma once
// 12-08 三階 Jackal / LD-90: 狀態 (x, y, yaw, v, w, a, alpha), 控制 = (jerk, angular jerk).
// 用途: DDP 直接懲罰 jerk (u_weight = jerk_weight_lin / _ang). 加速度上下限變成狀態上下限 (bound_weight 懲罰 + 可行性檢查).
// 與二階 jackal 的關係: Euler 一步 v+ = v + dt a, a+ = a + dt j; 把 (a, alpha) 狀態當成二階模型的控制, 軌跡完全一致.
// 只給 DDP (main_optimization) 用, 不支援基元的 SE(2) 不變.
#include "dynobench/jackal.hpp"

namespace dynobench {

struct Model_jackal_jerk : Model_robot {
  virtual ~Model_jackal_jerk() = default;

  Jackal_params params;

  Model_jackal_jerk(const Jackal_params &params = Jackal_params(),
                    const Eigen::VectorXd &p_lb = Eigen::VectorXd(),
                    const Eigen::VectorXd &p_ub = Eigen::VectorXd());

  virtual void write_params(std::ostream &out) override { params.write(out); }

  virtual void sample_uniform(Eigen::Ref<Eigen::VectorXd> x) override {
    Model_robot::sample_uniform(x);
    x(2) = (Eigen::VectorXd::Random(1)(0)) * M_PI;
  }

  virtual int number_of_r_dofs() override { return 6; }
  virtual int number_of_so2() override { return 1; }
  virtual void indices_of_so2(int &k, std::vector<size_t> &vect) override {
    vect.push_back(k + 2);
    k += 7;
  }
  virtual int number_of_robot() override { return 1; }

  virtual void calcV(Eigen::Ref<Eigen::VectorXd> f,
                     const Eigen::Ref<const Eigen::VectorXd> &x,
                     const Eigen::Ref<const Eigen::VectorXd> &u) override;

  virtual void calcDiffV(Eigen::Ref<Eigen::MatrixXd> Jv_x,
                         Eigen::Ref<Eigen::MatrixXd> Jv_u,
                         const Eigen::Ref<const Eigen::VectorXd> &x,
                         const Eigen::Ref<const Eigen::VectorXd> &u) override;

  // 終點/起點距離只看前 5 維 (同二階 jackal); a, alpha 由 DDP 的終點代價拉到 goal 值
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

  virtual double lower_bound_time(const Eigen::Ref<const Eigen::VectorXd> &x,
                                  const Eigen::Ref<const Eigen::VectorXd> &y) override {
    double v_max = std::max(std::abs(params.max_vel), std::abs(params.min_vel));
    double t_pos = (v_max > 1e-6) ? (x.head<2>() - y.head<2>()).norm() / v_max : 0.0;
    double d_yaw = std::abs(so2_distance(x(2), y(2)));
    double t_yaw = (params.max_angular_vel > 1e-6) ? d_yaw / params.max_angular_vel : 0.0;
    return std::max(t_pos, t_yaw);
  }

  virtual bool is_state_valid(const Eigen::Ref<const Eigen::VectorXd> &x) override {
    bool base_valid = Model_robot::is_state_valid(x);
    double a_c = std::abs(x(3) * x(4));
    bool slip_safe = (a_c <= params.friction_coeff * params.gravity);
    bool turn_ok = params.min_turn_radius <= 0 ||
                   std::abs(x(4)) * params.min_turn_radius <= std::abs(x(3)) + 1e-6;
    return base_valid && slip_safe && turn_ok;
  }

  virtual double lower_bound_time_vel(const Eigen::Ref<const Eigen::VectorXd> &x,
                                      const Eigen::Ref<const Eigen::VectorXd> &y) override {
    return lower_bound_time(x, y);
  }

  virtual double lower_bound_time_pr(const Eigen::Ref<const Eigen::VectorXd> &x,
                                     const Eigen::Ref<const Eigen::VectorXd> &y) override {
    return lower_bound_time(x, y);
  }
};

} // namespace dynobench
