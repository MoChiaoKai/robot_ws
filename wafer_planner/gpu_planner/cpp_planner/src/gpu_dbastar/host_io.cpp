#include "host_io.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>

#include "dynobench/motions.hpp"
#include "dynobench/robot_models.hpp"

namespace gdb {

namespace {

double wrap(double a) {
  a = std::fmod(a + M_PI, 2 * M_PI);
  if (a < 0) a += 2 * M_PI;
  return a - M_PI;
}

bool ends_with(const std::string &s, const std::string &suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

}  // namespace

RobotParams load_robot(const std::string &models_base_path) {
  std::string base = models_base_path;
  if (!base.empty() && base.back() != '/') base += '/';
  const YAML::Node n = YAML::LoadFile(base + "jackal.yaml");
  RobotParams rp;
  if (n["dt"]) rp.dt = n["dt"].as<float>();
  if (n["max_vel"]) rp.v_max = n["max_vel"].as<float>();
  if (n["min_vel"]) rp.v_min = n["min_vel"].as<float>();
  if (n["max_angular_vel"]) rp.w_max = n["max_angular_vel"].as<float>();
  const float mu = n["friction_coeff"] ? n["friction_coeff"].as<float>() : 0.6f;
  const float g = n["gravity"] ? n["gravity"].as<float>() : 9.81f;
  rp.mu_g = mu * g;
  if (n["size"]) {
    rp.half_len = n["size"][0].as<float>() / 2;
    rp.half_wid = n["size"][1].as<float>() / 2;
  }
  if (n["distance_weights"])
    for (int k = 0; k < 4; ++k) rp.wd[k] = n["distance_weights"][k].as<float>();
  rp.se2 = n["rotation_invariance"] && n["rotation_invariance"].as<bool>();
  return rp;
}

Map load_map(const std::string &env_file) {
  const YAML::Node e = YAML::LoadFile(env_file);
  const YAML::Node E = e["environment"];
  Map m;
  for (int k = 0; k < 2; ++k) {
    m.lo[k] = E["min"][k].as<float>();
    m.hi[k] = E["max"][k].as<float>();
  }
  for (const auto &o : E["obstacles"]) {
    if (o["type"] && o["type"].as<std::string>() != "box")
      throw std::runtime_error("only box obstacles are supported");
    m.ocx.push_back(o["center"][0].as<float>());
    m.ocy.push_back(o["center"][1].as<float>());
    m.ohx.push_back(o["size"][0].as<float>() / 2);
    m.ohy.push_back(o["size"][1].as<float>() / 2);
  }
  const YAML::Node r = e["robots"][0];
  for (int k = 0; k < 5; ++k) {
    m.start[k] = r["start"][k].as<float>();
    m.goal[k] = r["goal"][k].as<float>();
  }
  return m;
}

HeuMap load_heu_map(const std::string &file) {
  HeuMap h;
  const YAML::Node n = YAML::LoadFile(file);
  for (const auto &it : n["heu_map"]) {
    const YAML::Node x = it["x"];
    h.x.push_back(x[0].as<float>());
    h.y.push_back(x[1].as<float>());
    h.th.push_back(x[2].as<float>());
    h.v.push_back(x.size() > 3 ? x[3].as<float>() : 0.f);
    h.w.push_back(x.size() > 4 ? x[4].as<float>() : 0.f);
    // 到不了終點的節點存的是 DBL_MAX, float 放不下; 截到 1e30 (仍遠大於 CPU 的初值 1e8, 不會被選到)
    h.d.push_back(float(std::min(it["d"].as<double>(), 1e30)));
  }
  return h;
}

Library build_library(const std::string &motions_file, const RobotParams &rp, const Options &opt,
                      HostPrims *hp) {
  dynobench::Trajectories trajs;
  if (ends_with(motions_file, ".bin")) trajs.load_file_boost(motions_file.c_str());
  else trajs.load_file_yaml(motions_file.c_str());
  if (int(trajs.data.size()) > opt.max_motions) trajs.data.resize(opt.max_motions);
  if (opt.shuffle_seed >= 0) {   // 打亂基元順序 (同一輪的候選依編號處理, 順序會影響去重時誰先插入)
    std::mt19937 g(opt.shuffle_seed);
    std::shuffle(trajs.data.begin(), trajs.data.end(), g);
  }

  Library lib;
  const int N = int(trajs.data.size());
  lib.N = N;
  hp->x.assign(N, {});
  hp->u.assign(N, {});
  hp->rot.assign(N, 0);
  for (int p = 0; p < N; ++p) {
    const auto &t = trajs.data[p];
    auto &X = hp->x[p];
    for (const auto &s : t.states) X.push_back({s(0), s(1), s(2), s(3), s(4)});
    for (const auto &a : t.actions) hp->u[p].push_back({a(0), a(1)});
    const bool rr = rp.se2 || (opt.rest_rotate && std::fabs(X[0][3]) <= opt.rest_eps &&
                               std::fabs(X[0][4]) <= opt.rest_eps);
    hp->rot[p] = rr;
    if (rr) {   // 同 Model_jackal::canonical_primitive: 起點轉到 (0, 0, 0)
      const double x0 = X[0][0], y0 = X[0][1], t0 = X[0][2], c = std::cos(t0), s = std::sin(t0);
      for (auto &q : X) {
        const double dx = q[0] - x0, dy = q[1] - y0;
        q[0] = c * dx + s * dy;
        q[1] = -s * dx + c * dy;
        q[2] = wrap(q[2] - t0);
      }
    }
    lib.L = std::max(lib.L, int(X.size()));
  }
  const int L = lib.L;
  const double dt = rp.dt;
  lib.len.resize(N);
  lib.enabled.assign(N, 1);
  lib.rot = hp->rot;
  for (auto *v : {&lib.sx, &lib.sy, &lib.sth, &lib.sv, &lib.sw, &lib.jerk, &lib.rev, &lib.turn, &lib.ua, &lib.ub})
    v->assign(size_t(N) * L, 0.f);
  lib.gint.assign(size_t(N) * L, 0);
  lib.fs_idx.assign(N, -1);
  lib.fs_sign.assign(N, 0);
  lib.start_th.resize(N); lib.start_v.resize(N); lib.start_w.resize(N);
  lib.doff.assign(N + 1, 0);
  const double off[2] = {-opt.circle_offset, opt.circle_offset};

  for (int p = 0; p < N; ++p) {
    const auto &X = hp->x[p];
    const auto &U = hp->u[p];
    const int n = int(X.size());
    lib.len[p] = n;
    // 和平移無關的檢查 (v、ω 上限、側滑) 載入時做一次
    for (const auto &q : X)
      if (q[3] < rp.v_min - 1e-8 || q[3] > rp.v_max + 1e-8 || std::fabs(q[4]) > rp.w_max + 1e-8 ||
          std::fabs(q[3] * q[4]) > rp.mu_g)
        lib.enabled[p] = 0;
    lib.n_disabled += !lib.enabled[p];

    double J = 0, R = 0, T = 0;
    int last = 0, gears = 0;
    for (int t = 0; t < L; ++t) {
      const int k = std::min(t, n - 1);   // 補齊的部分重複最後一個狀態
      const size_t q = size_t(p) * L + t;
      lib.sx[q] = float(X[k][0]); lib.sy[q] = float(X[k][1]); lib.sth[q] = float(X[k][2]);
      lib.sv[q] = float(X[k][3]); lib.sw[q] = float(X[k][4]);
      if (t < n) {
        // 用到第 t 個狀態: 動作數 t, 倒車 / 轉角算狀態 0..t-1, 換檔算狀態 0..t
        if (t >= 2) {
          const double da = U[t - 1][0] - U[t - 2][0], db = U[t - 1][1] - U[t - 2][1];
          J += (da * da + db * db) / dt;
        }
        if (t >= 1) {
          lib.ua[q] = float(U[t - 1][0]); lib.ub[q] = float(U[t - 1][1]);
          const double v = X[t - 1][3];
          if (v < 0) R += -v * dt;
          T += std::fabs(X[t - 1][4]) * dt;
        }
        const double v = X[t][3];
        if (std::fabs(v) > 0.05) {
          const int sg = v > 0 ? 1 : -1;
          if (last != 0 && sg != last) ++gears;
          if (lib.fs_idx[p] < 0) { lib.fs_idx[p] = t; lib.fs_sign[p] = sg; }
          last = sg;
        }
      }
      lib.jerk[q] = float(J); lib.rev[q] = float(R); lib.turn[q] = float(T); lib.gint[q] = gears;
    }
    lib.start_th[p] = float(X[0][2]); lib.start_v[p] = float(X[0][3]); lib.start_w[p] = float(X[0][4]);

    // Lipschitz SDF 用的密集取樣: 航向先展開 (unwrap), 再讓兩個圓心每步移動 <= dense_step
    std::vector<std::array<double, 3>> P(n);
    for (int k = 0; k < n; ++k) {
      P[k] = {X[k][0], X[k][1], X[k][2]};
      if (k > 0) P[k][2] = P[k - 1][2] + wrap(X[k][2] - X[k - 1][2]);
    }
    auto center = [&](const std::array<double, 3> &q, int c) {
      return std::array<double, 2>{q[0] + off[c] * std::cos(q[2]), q[1] + off[c] * std::sin(q[2])};
    };
    std::vector<std::array<double, 3>> Dn{P[0]};
    for (int k = 0; k + 1 < n; ++k) {
      double mv = 0;
      for (int c = 0; c < 2; ++c) {
        const auto a = center(P[k], c), b = center(P[k + 1], c);
        mv = std::max(mv, std::hypot(b[0] - a[0], b[1] - a[1]));
      }
      const int m = std::max(1, int(std::ceil(mv / opt.dense_step)));
      for (int j = 1; j <= m; ++j) {
        const double a = double(j) / m;
        Dn.push_back({P[k][0] + a * (P[k + 1][0] - P[k][0]), P[k][1] + a * (P[k + 1][1] - P[k][1]),
                      P[k][2] + a * (P[k + 1][2] - P[k][2])});
      }
    }
    double arc[2] = {0, 0};
    for (size_t j = 0; j < Dn.size(); ++j) {
      if (j > 0)
        for (int c = 0; c < 2; ++c) {
          const auto a = center(Dn[j - 1], c), b = center(Dn[j], c);
          arc[c] += std::hypot(b[0] - a[0], b[1] - a[1]);
        }
      lib.dx.push_back(float(Dn[j][0])); lib.dy.push_back(float(Dn[j][1])); lib.dth.push_back(float(Dn[j][2]));
      lib.arc0.push_back(float(arc[0])); lib.arc1.push_back(float(arc[1]));
    }
    lib.doff[p + 1] = int(lib.dx.size());
  }

  // 分桶: quota 庫的 (v, ω) 格, iv = round(v / dv), iw = round(ω / dw) (同 quota_library.py)
  std::vector<int> iv(N), iw(N);
  int iv_lo = 0, iv_hi = 0, iw_lo = 0, iw_hi = 0;
  bool first = true;
  for (int p = 0; p < N; ++p) {
    iv[p] = int(std::nearbyint(lib.start_v[p] / opt.bin_dv));
    iw[p] = int(std::nearbyint(lib.start_w[p] / opt.bin_dw));
    if (!lib.enabled[p]) continue;
    if (first) { iv_lo = iv_hi = iv[p]; iw_lo = iw_hi = iw[p]; first = false; }
    iv_lo = std::min(iv_lo, iv[p]); iv_hi = std::max(iv_hi, iv[p]);
    iw_lo = std::min(iw_lo, iw[p]); iw_hi = std::max(iw_hi, iw[p]);
  }
  lib.bin_iv0 = iv_lo; lib.bin_niv = iv_hi - iv_lo + 1;
  lib.bin_iw0 = iw_lo; lib.bin_niw = iw_hi - iw_lo + 1;
  const int nb = lib.bin_niv * lib.bin_niw;
  lib.bin_count.assign(nb, 0);
  lib.bin_start.assign(nb, 0);
  for (int p = 0; p < N; ++p)
    if (lib.enabled[p]) ++lib.bin_count[(iv[p] - iv_lo) * lib.bin_niw + (iw[p] - iw_lo)];
  for (int b = 1; b < nb; ++b) lib.bin_start[b] = lib.bin_start[b - 1] + lib.bin_count[b - 1];
  lib.bin_items.assign(N - lib.n_disabled, 0);
  std::vector<int> fill(nb, 0);
  for (int p = 0; p < N; ++p)
    if (lib.enabled[p]) {
      const int b = (iv[p] - iv_lo) * lib.bin_niw + (iw[p] - iw_lo);
      lib.bin_items[lib.bin_start[b] + fill[b]++] = p;
    }
  return lib;
}

HostTraj reconstruct(const SearchResult &res, const HostPrims &hp, const RobotParams &rp, const Map &map) {
  HostTraj out;
  const auto &path = res.path;
  if (path.empty()) return out;
  auto st = [](const PathEdge &e) {
    return std::array<double, 5>{e.state[0], e.state[1], e.state[2], e.state[3], e.state[4]};
  };
  if (path.size() == 1) {
    out.x.push_back(st(path[0]));
    return out;
  }
  (void)map;
  const size_t M = path.size() - 1;
  for (size_t i = 0; i < M; ++i) {
    const auto ns = st(path[i]);
    const auto &X = hp.x[path[i + 1].prim];
    const int take_until = path[i + 1].inter;
    const double c = std::cos(ns[2]), s = std::sin(ns[2]);
    std::vector<std::array<double, 5>> xs(X.size());
    for (size_t k = 0; k < X.size(); ++k) {
      auto q = X[k];
      if (hp.rot[path[i + 1].prim]) {
        const double x = q[0], y = q[1];
        q[0] = ns[0] + c * x - s * y;
        q[1] = ns[1] + s * x + c * y;
        q[2] = wrap(q[2] + ns[2]);
      } else {
        q[0] += ns[0];
        q[1] += ns[1];
      }
      xs[k] = q;
    }
    const size_t take = take_until != -1 ? size_t(take_until) + 1 : xs.size();
    for (size_t k = 0; k < take; ++k) {
      if (k + 1 < take) out.x.push_back(xs[k]);
      else if (i == M - 1) out.x.push_back(st(path[i + 1]));
    }
  }
  for (size_t i = 0; i < M; ++i) {
    const auto &U = hp.u[path[i + 1].prim];
    const int take_until = path[i + 1].inter;
    const size_t take = take_until != -1 ? size_t(take_until) : U.size();
    for (size_t k = 0; k < take; ++k) out.u.push_back(U[k]);
  }
  return out;
}

void write_traj_yaml(const std::string &file, const HostTraj &t, const std::string &env_file,
                     const std::string &models_base_path, double dt) {
  dynobench::Problem problem(env_file.c_str());
  std::string base = models_base_path;
  if (!base.empty() && base.back() != '/') base += '/';
  problem.models_base_path = base;
  std::shared_ptr<dynobench::Model_robot> robot = dynobench::robot_factory(
      (base + problem.robotType + ".yaml").c_str(), problem.p_lb, problem.p_ub);
  dynobench::load_env(*robot, problem);
  dynobench::Trajectory traj;
  for (const auto &q : t.x) {
    Eigen::VectorXd v(5);
    v << q[0], q[1], q[2], q[3], q[4];
    traj.states.push_back(v);
  }
  for (const auto &a : t.u) {
    Eigen::VectorXd v(2);
    v << a[0], a[1];
    traj.actions.push_back(v);
  }
  traj.start = problem.start;
  traj.goal = problem.goal;
  traj.cost = traj.actions.size() * dt;
  if (!traj.states.empty()) {
    traj.check(robot, false);
    traj.update_feasibility(dynobench::Feasibility_thresholds(), false);
  }
  std::ofstream out(file);
  traj.to_yaml_format(out);
}

bool read_traj_states(const std::string &file, std::vector<float> &x, std::vector<float> &y,
                      std::vector<float> &th) {
  const YAML::Node n = YAML::LoadFile(file);
  YAML::Node S = n["states"];
  if (!S && n["result"] && n["result"][0]) S = n["result"][0]["states"];
  if (!S) return false;
  x.clear(); y.clear(); th.clear();
  for (const auto &s : S) {
    x.push_back(s[0].as<float>());
    y.push_back(s[1].as<float>());
    th.push_back(s[2].as<float>());
  }
  return true;
}

}  // namespace gdb
