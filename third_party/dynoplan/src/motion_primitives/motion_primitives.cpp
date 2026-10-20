#include "dynoplan/motion_primitives/motion_primitives.hpp"
#include "crocoddyl/core/utils/timer.hpp"
#include "dynobench/dyno_macros.hpp"
#include "dynoplan/optimization/ocp.hpp"
#include <thread>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <chrono>
#include <iomanip>
#include <mutex>
#include <atomic>

namespace dynoplan {

void sort_motion_primitives_rand_config(
    const dynobench::Trajectories &__trajs,

    dynobench::Trajectories &trajs_out,
    std::shared_ptr<dynobench::Model_robot> robot, int top_k) {

  dynobench::Trajectories trajs = __trajs;

  for (auto &t : trajs.data) {
    if (!t.start.size()) {
      CHECK(t.states.size(), AT);
      t.start = t.states.front();
    } else {
      DYNO_CHECK_LEQ((t.start - t.states.front()).norm(), 1e-7, AT);
    }
    if (!t.goal.size()) {
      CHECK(t.states.size(), AT);
      t.goal = t.states.back();
    } else {
      DYNO_CHECK_LEQ((t.goal - t.states.back()).norm(), 1e-7, AT);
    }
  }

  if (top_k == -1 || top_k > static_cast<int>(trajs.data.size())) {
    top_k = trajs.data.size();
  }

  for (const auto &traj : trajs.data) {
    DYNO_CHECK_LEQ((traj.states.front() - traj.start).norm(), 1e-8, AT);
    DYNO_CHECK_LEQ((traj.states.back() - traj.goal).norm(), 1e-8, AT);
  }

  std::vector<int> used_motions;
  std::set<int> unused_motions;

  for (size_t i = 0; i < trajs.data.size(); i++) {
    unused_motions.insert(i);
  }

  enum class Mode { START, GOAL, BOTH };

  Mode mode = Mode::BOTH;
  Eigen::VectorXd x(robot->nx), _x(robot->nx), goal(robot->nx);

  size_t num_translation = robot->get_translation_invariance();
  if (num_translation) {
    Eigen::VectorXd p_lb(num_translation);
    Eigen::VectorXd p_ub(num_translation);
    p_lb.setOnes();
    p_lb *= -1;
    p_ub.setOnes();
    robot->setPositionBounds(p_lb, p_ub);
  }

  for (size_t i = 0; i < top_k; i++) {

    if (i % 1000 == 0) {
      CSTR_(i);
    }

    int best_index = -1;

    switch (mode) {

    case Mode::START: {
      robot->sample_uniform(_x);
      robot->canonical_state(_x, x);

      double min_d = std::sqrt(std::numeric_limits<double>::max());
      for (auto &u : unused_motions) {
        auto &traj = trajs.data.at(u);
        double d = robot->distance(x, traj.states.front());
        if (d < min_d) {
          min_d = d;
          best_index = u;
        }
      }

    } break;

      // sample one configuration
    case Mode::GOAL: {
      robot->sample_uniform(goal);
      double min_d = std::sqrt(std::numeric_limits<double>::max());
      for (auto &u : unused_motions) {
        auto &traj = trajs.data.at(u);
        double d = robot->distance(goal, traj.states.back());
        if (d < min_d) {
          min_d = d;
          best_index = u;
        }
      }

    } break;

    case Mode::BOTH: {

      robot->sample_uniform(_x);
      robot->canonical_state(_x, x);

      robot->sample_uniform(goal);

      double min_d = std::sqrt(std::numeric_limits<double>::max());
      for (auto &u : unused_motions) {
        auto &traj = trajs.data.at(u);
        double d = robot->distance(goal, traj.states.back()) +
                   robot->distance(x, traj.states.front());

        if (d < min_d) {
          min_d = d;
          best_index = u;
        }
      }

      NOT_IMPLEMENTED;

    } break;
    default:
      NOT_IMPLEMENTED;
    }
    DYNO_CHECK_GEQ(best_index, 0, AT);
    DYNO_CHECK_LEQ(best_index, trajs.data.size() - 1, AT);
    // assert(best_index < traj.data.size());

    used_motions.push_back(best_index);
    unused_motions.erase(best_index);
  }

  for (auto &i : used_motions) {
    CSTR_(i);
    trajs_out.data.push_back(trajs.data.at(i));
  }
}

void sort_motion_primitives(
    const dynobench::Trajectories &__trajs, dynobench::Trajectories &trajs_out,
    std::function<double(const Eigen::VectorXd &, const Eigen::VectorXd &)>
        distance_fun,
    int top_k, bool naive) {

  dynobench::Trajectories trajs = __trajs;

  for (auto &t : trajs.data) {
    if (!t.start.size()) {
      CHECK(t.states.size(), AT);
      t.start = t.states.front();
    } else {
      DYNO_CHECK_LEQ((t.start - t.states.front()).norm(), 1e-7, AT);
    }
    if (!t.goal.size()) {
      CHECK(t.states.size(), AT);
      t.goal = t.states.back();
    } else {
      DYNO_CHECK_LEQ((t.goal - t.states.back()).norm(), 1e-7, AT);
    }
  }

  if (top_k == -1 || top_k > static_cast<int>(trajs.data.size())) {
    top_k = trajs.data.size();
  }

  for (const auto &traj : trajs.data) {
    DYNO_CHECK_LEQ((traj.states.front() - traj.start).norm(), 1e-8, AT);
    DYNO_CHECK_LEQ((traj.states.back() - traj.goal).norm(), 1e-8, AT);
  }

  auto goal_dist = [&](const dynobench::Trajectory &a,
                       const dynobench::Trajectory &b) {
    return distance_fun(a.goal, b.goal);
  };
  auto start_dist = [&](const dynobench::Trajectory &a,
                        const dynobench::Trajectory &b) {
    return distance_fun(a.start, b.start);
  };

  // use as first/seed motion the one that moves furthest
  size_t next_best_motion = 0;
  double largest_d = 0;
  for (size_t i = 0; i < trajs.data.size(); i++) {
    auto &traj = trajs.data.at(i);
    double d = distance_fun(traj.start, traj.goal);
    if (d > largest_d) {
      largest_d = d;
      next_best_motion = i;
    }
  }

  std::vector<size_t> used_motions;
  std::set<size_t> unused_motions;

  for (size_t i = 0; i < trajs.data.size(); i++) {
    unused_motions.insert(i);
  }

  used_motions.push_back(next_best_motion);
  unused_motions.erase(next_best_motion);

  if (naive) {

    bool finished = false;
    while (!finished) {

      // chose the best (MAX) from not not_chosen
      double best = std::numeric_limits<double>::lowest();
      int next_best = -1;

      for (auto &j : unused_motions) {

        // compute score

        double s1 = std::numeric_limits<double>::max();
        double s2 = std::numeric_limits<double>::max();

        for (auto &k : used_motions) {
          double _s1 = start_dist(trajs.data.at(j), trajs.data.at(k));
          double _s2 = goal_dist(trajs.data.at(j), trajs.data.at(k));
          s1 = std::min(s1, _s1);
          s2 = std::min(s2, _s2);
        }
        double __best = s1 + s2;

        if (__best > best) {
          best = __best;
          next_best = j;
        }
      }

      used_motions.push_back(next_best);
      unused_motions.erase(next_best);

      finished = used_motions.size() == top_k;
    }

  } else {

    std::vector<std::pair<double, double>> distance_map(trajs.data.size());

    for (auto &mi : unused_motions) {
      auto &m = trajs.data.at(mi);
      CHECK(used_motions.size(), AT);
      distance_map.at(mi).first =
          start_dist(m, trajs.data.at(used_motions.at(0)));
      distance_map.at(mi).second =
          goal_dist(m, trajs.data.at(used_motions.at(0)));
    }

    // TODO: evaluate if I should use a joint space!
    //

    CSTR_(top_k);
    for (size_t k = 1; k < top_k; ++k) {
      if (k % 1000 == 0) {
        CSTR_(k);
      }
      auto it = std::max_element(
          unused_motions.begin(), unused_motions.end(), [&](auto &a, auto &b) {
            return distance_map.at(a).first + distance_map.at(a).second <
                   distance_map.at(b).first + distance_map.at(b).second;
          });

      next_best_motion = *it;
      used_motions.push_back(*it);
      unused_motions.erase(*it);

      // update
      std::for_each(
          unused_motions.begin(), unused_motions.end(), [&](auto &mi) {
            distance_map.at(mi).first = std::min(
                distance_map.at(mi).first,
                start_dist(trajs.data.at(mi), trajs.data.at(next_best_motion)));

            distance_map.at(mi).second = std::min(
                distance_map.at(mi).second,
                goal_dist(trajs.data.at(mi), trajs.data.at(next_best_motion)));
          });
    }
  }

  for (auto &i : used_motions) {
    trajs_out.data.push_back(trajs.data.at(i));
  }
}

void split_motion_primitives(const dynobench::Trajectories &in,
                             const std::string &dynamics,
                             dynobench::Trajectories &out,
                             const Options_primitives &options_primitives) {

  auto robot =
      dynobench::robot_factory((options_primitives.models_base_path +
                                dynobench::robot_type_to_path(dynamics))
                                   .c_str());

  std::random_device rd;  // a seed for the random number engine
  std::mt19937 gen(rd()); // Standard mersenne_twister_engine seeded with rd()

  for (size_t i = 0; i < in.data.size(); i++) {
    const auto &traj = in.data.at(i);
    const size_t T = traj.actions.size();
    std::uniform_int_distribution<> distrib_start(
        0, T - options_primitives.min_length_cut);
    std::uniform_int_distribution<> distrib_length(
        options_primitives.min_length_cut,
        std::min(options_primitives.max_length_cut, T));

    size_t num_splits =
        std::min(std::max(int(T / options_primitives.min_length_cut), 0),
                 static_cast<int>(options_primitives.max_splits));

    for (size_t j = 0; j < num_splits; j++) {
      size_t start = distrib_start(gen);
      size_t length = distrib_length(gen);

      if (start + length > T) {
        start = T - length;
      }

      if (j == 0) {
        // I always generate one primitive with the original start!
        start = 0;
      }

      else if (j == 1) {
        // the second primitive contains the goal
        start = T - length;
      }

      dynobench::Trajectory new_traj;
      std::cout << "i: " << i << " " << "start: " << start
                << " length:" << length << std::endl;
      new_traj.states = std::vector<Eigen::VectorXd>{
          traj.states.begin() + start,
          traj.states.begin() + start + length + 1};
      new_traj.actions = std::vector<Eigen::VectorXd>{
          traj.actions.begin() + start, traj.actions.begin() + start + length};
      //
      Eigen::VectorXd first_state = new_traj.states.front();

      for (auto &state : new_traj.states) {
        state.head(robot->translation_invariance) -=
            first_state.head(robot->translation_invariance);
      }
      robot->canonical_primitive(new_traj.states);

      new_traj.start = new_traj.states.front();
      new_traj.goal = new_traj.states.back();
      new_traj.cost = robot->traj_cost(new_traj.states, new_traj.actions);
      new_traj.info = "i:" + std::to_string(i) + "-s:" + std::to_string(start) +
                      "-l:" + std::to_string(length);
      out.data.push_back(new_traj);
    }
  }
}

size_t improve_motion_primitives(const Options_trajopt &options_trajopt,
                                 const dynobench::Trajectories &__trajs_in,
                                 const std::string &dynamics,
                                 dynobench::Trajectories &trajs_out,
                                 const Options_primitives &options_primitives,
                                 const std::string &progress_log_file) {

  dynobench::Trajectories trajs_in = __trajs_in;
  trajs_out.data.resize(trajs_in.data.size());

  size_t NUM_THREADS = options_primitives.num_threads > 0 ? options_primitives.num_threads : 1;
  unsigned int total_hw_cores = std::thread::hardware_concurrency();

  std::atomic<size_t> next_index{0};
  std::atomic<size_t> completed_count{0};
  std::atomic<size_t> num_improves{0};
  std::atomic<size_t> num_failed{0};
  std::mutex print_mutex;

  auto wall_start = std::chrono::steady_clock::now();

  std::cout << "\n=======================================================" << std::endl;
  std::cout << "Starting Motion Primitives Improvement:" << std::endl;
  std::cout << "  Total primitives: " << trajs_in.data.size() << std::endl;
  std::cout << "  Parallel workers: " << NUM_THREADS << " (1 core per worker)" << std::endl;
  std::cout << "  Hardware cores detected: " << total_hw_cores << std::endl;
  if (!progress_log_file.empty()) {
    std::cout << "  Live progress log: " << progress_log_file << std::endl;
  }
  std::cout << "=======================================================\n" << std::endl;

  // Detect available CPU cores allocated to this process (e.g. from taskset)
  cpu_set_t current_mask;
  CPU_ZERO(&current_mask);
  std::vector<int> assigned_cores;
  if (sched_getaffinity(0, sizeof(cpu_set_t), &current_mask) == 0) {
    for (int c = 0; c < CPU_SETSIZE; c++) {
      if (CPU_ISSET(c, &current_mask)) {
        assigned_cores.push_back(c);
      }
    }
  }
  if (assigned_cores.empty()) {
    for (size_t c = 0; c < total_hw_cores; c++) {
      assigned_cores.push_back(static_cast<int>(c));
    }
  }

  std::vector<std::thread> threads;

  for (size_t j = 0; j < NUM_THREADS; j++) {
    threads.push_back(std::thread([&, NUM_THREADS, j, assigned_cores] {
      // Pin this thread to CPU core (respecting process affinity from taskset)
      int core_id = assigned_cores[j % assigned_cores.size()];
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(core_id, &cpuset);
      int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
      if (rc != 0) {
        std::lock_guard<std::mutex> lock(print_mutex);
        std::cerr << "Warning: Failed to set thread affinity for thread " << j
                  << " to core " << core_id << std::endl;
      }

      // Create a thread-local robot_model instance for complete thread-safety
      std::shared_ptr<dynobench::Model_robot> local_robot_model =
          dynobench::robot_factory((options_primitives.models_base_path +
                                    options_primitives.dynamics + ".yaml")
                                       .c_str());

      while (true) {
        size_t i = next_index.fetch_add(1);
        if (i >= trajs_in.data.size()) {
          break;
        }

        auto &traj = trajs_in.data.at(i);
        auto t_prim_start = std::chrono::steady_clock::now();
        bool improved = false;
        double old_cost = 0.0;
        double new_cost = 0.0;

        try {
          traj.check(local_robot_model, false);
          traj.update_feasibility();

          if (traj.cost > 1e3) {
            traj.cost = local_robot_model->traj_cost(traj.states, traj.actions);
          }
          old_cost = traj.cost;

          dynobench::Problem problem;
          dynobench::Trajectory traj_out;
          CHECK(traj.states.size(), AT);
          CHECK(traj.actions.size(), AT);
          problem.goal = traj.states.back();
          problem.start = traj.states.front();
          problem.robotType = dynamics;
          problem.models_base_path = options_primitives.models_base_path;
          problem.robotTypes.resize(1);

          Result_opti opti_out;

          trajectory_optimization(problem, traj, options_trajopt, traj_out,
                                  opti_out);

          DYNO_CHECK_EQ(opti_out.feasible, traj_out.feasible, AT);
          if (traj_out.feasible) {
            DYNO_CHECK_LEQ(
                std::abs(traj_out.cost -
                         local_robot_model->traj_cost(traj_out.states, traj_out.actions)),
                1e-10, AT);
          }
          new_cost = traj_out.cost;

          bool states_valid = true;
          for (const auto &x : traj_out.states) {
            if (!local_robot_model->is_state_valid(x)) {
              states_valid = false;
              break;
            }
          }

          if (traj_out.feasible && states_valid &&
              traj_out.cost + 1e-5 < traj.cost) {
            trajs_out.data.at(i) = traj_out;
            num_improves.fetch_add(1);
            improved = true;
          } else {
            trajs_out.data.at(i) = traj;
          }

        } catch (const std::exception &e) {
          trajs_out.data.at(i) = traj;
          num_failed.fetch_add(1);
        }

        auto t_prim_end = std::chrono::steady_clock::now();
        double prim_elapsed = std::chrono::duration<double>(t_prim_end - t_prim_start).count();
        size_t done = completed_count.fetch_add(1) + 1;

        double total_elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall_start).count();
        double speed = (total_elapsed > 0.0) ? (done / total_elapsed) : 0.0;
        double eta_sec = (speed > 0.0) ? ((trajs_in.data.size() - done) / speed) : 0.0;

        {
          std::lock_guard<std::mutex> lock(print_mutex);
          std::cout << "[Core " << std::setw(2) << core_id << "]"
                    << "[Progress " << std::setw(5) << done << "/" << trajs_in.data.size()
                    << " (" << std::fixed << std::setprecision(1) << (100.0 * done / trajs_in.data.size()) << "%)] "
                    << "Prim #" << std::setw(5) << i << ": "
                    << std::setprecision(3) << prim_elapsed << "s | "
                    << "Elapsed: " << std::setprecision(1) << total_elapsed << "s ("
                    << (total_elapsed / 60.0) << "m) | "
                    << "ETA: " << (eta_sec / 60.0) << "m | "
                    << "Improved: " << num_improves.load();
          if (improved) {
            std::cout << " (Cost: " << std::setprecision(3) << old_cost << " -> " << new_cost << ")";
          }
          std::cout << std::endl;

          if (!progress_log_file.empty() && (done % 50 == 0 || done == trajs_in.data.size())) {
            std::ofstream prog(progress_log_file, std::ios::out | std::ios::trunc);
            if (prog.is_open()) {
              prog << "status: " << (done == trajs_in.data.size() ? "COMPLETED" : "RUNNING") << std::endl;
              prog << "completed: " << done << " / " << trajs_in.data.size() << " ("
                   << std::fixed << std::setprecision(2) << (100.0 * done / trajs_in.data.size()) << "%)" << std::endl;
              prog << "improved: " << num_improves.load() << std::endl;
              prog << "failed_exceptions: " << num_failed.load() << std::endl;
              prog << "elapsed_seconds: " << std::setprecision(1) << total_elapsed << std::endl;
              prog << "elapsed_time: " << (total_elapsed / 60.0) << " min (" << (total_elapsed / 3600.0) << " hours)" << std::endl;
              prog << "speed_prim_per_sec: " << std::setprecision(2) << speed << std::endl;
              prog << "eta_seconds: " << std::setprecision(1) << eta_sec << std::endl;
              prog << "eta_time: " << (eta_sec / 60.0) << " min (" << (eta_sec / 3600.0) << " hours)" << std::endl;
              prog.close();
            }
          }
        }
      }
    }));
  }

  for (auto &th : threads) {
    th.join();
  }

  double final_elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - wall_start).count();

  std::cout << "\n=======================================================" << std::endl;
  std::cout << "All " << trajs_in.data.size() << " primitives processed." << std::endl;
  std::cout << "Total improved: " << num_improves.load() << " / " << trajs_in.data.size()
            << " (" << std::fixed << std::setprecision(2)
            << (trajs_in.data.size() > 0 ? (100.0 * num_improves.load() / trajs_in.data.size()) : 0.0) << "%)" << std::endl;
  std::cout << "Total time elapsed: " << std::setprecision(2) << final_elapsed << " s ("
            << (final_elapsed / 60.0) << " min, "
            << (final_elapsed / 3600.0) << " hours)" << std::endl;
  std::cout << "=======================================================\n" << std::endl;

  return num_improves.load();
}

void make_canonical(const dynobench::Trajectories &trajectories,
                    dynobench::Trajectories &trajectories_out,
                    const std::string &dynamics) {

  auto robot_model =
      dynobench::robot_factory(dynobench::robot_type_to_path(dynamics).c_str());

  //
  Eigen::VectorXd offset(robot_model->get_offset_dim());
  Eigen::VectorXd x0(robot_model->nx);

  trajectories_out.data.resize(trajectories.data.size());

  for (size_t i = 0; i < trajectories.data.size(); i++) {
    auto &traj = trajectories.data.at(i);
    // robot_model->offset(traj.states.at(i), offset);
    robot_model->canonical_state(traj.states.front(), x0);
    std::vector<Eigen::VectorXd> xx = traj.states;
    robot_model->rollout(x0, traj.actions, xx);

    dynobench::Trajectory &traj_out = trajectories_out.data.at(i);
    traj_out.actions = traj.actions;
    traj_out.states = xx;
    traj_out.goal = traj_out.states.back();
    traj_out.start = traj_out.states.front();
  }
}

void generate_primitives_random(const Options_primitives &options_primitives,
                                dynobench::Trajectories &trajectories) {

  auto robot_model = dynobench::robot_factory(
      dynobench::robot_type_to_path(options_primitives.dynamics).c_str());

  size_t num_translation = robot_model->get_translation_invariance();
  if (num_translation) {
    Eigen::VectorXd p_lb(num_translation);
    Eigen::VectorXd p_ub(num_translation);
    p_lb.setOnes();
    p_lb *= -1;
    p_ub.setOnes();
    robot_model->setPositionBounds(p_lb, p_ub);
  }

  auto time_start = std::chrono::steady_clock::now();
  size_t attempts = 0;
  bool finished = false;
  while (!finished) {

    Eigen::VectorXd start(robot_model->nx);

    robot_model->sample_uniform(start);

    if (num_translation) {
      start.head(num_translation).setZero();
    }

    std::cout << "Trying to Generate a path from " << std::endl;

    CSTR_V(start);

    int ref = options_primitives.ref_time_steps;

    // random u's

    size_t nu = robot_model->nu;
    std::vector<Eigen::VectorXd> us;
    for (size_t i = 0; i < ref; i++) {
      Eigen::VectorXd u =
          robot_model->get_u_lb() +
          .5 * (Eigen::VectorXd::Random(nu) + Eigen::VectorXd::Ones(nu))
                   .cwiseProduct(
                       (robot_model->get_u_ub() - robot_model->get_u_lb()));
      us.push_back(u);
    }

    std::vector<Eigen::VectorXd> xs(us.size() + 1,
                                    Eigen::VectorXd::Zero(robot_model->nx));
    robot_model->rollout(start, us, xs);

    dynobench::Trajectory traj;
    traj.start = start;
    traj.states = xs;
    traj.actions = us;
    traj.goal = traj.states.back();
    trajectories.data.push_back(traj);

    attempts++;

    if (attempts >= options_primitives.max_attempts) {
      finished = true;
    }

    if (trajectories.data.size() >= options_primitives.max_num_primitives) {
      finished = true;
    }

    if (options_primitives.time_limit > 0 &&
        get_time_stamp_ms(time_start) / 1000. >=
        options_primitives.time_limit) {
      finished = true;
    }
  }

  CSTR_(attempts);
  CSTR_(trajectories.data.size());
  double success_rate = double(trajectories.data.size()) / attempts;
  CSTR_(success_rate);
}

void generate_primitives(const Options_trajopt &options_trajopt,
                         const Options_primitives &options_primitives,
                         dynobench::Trajectories &trajectories) {

  // generate an empty problem
  //

  bool finished = false;

  int num_primitives = 0;

  auto robot_model =
      dynobench::robot_factory((options_primitives.models_base_path +
                                options_primitives.dynamics + ".yaml")
                                   .c_str());

  size_t num_translation = robot_model->get_translation_invariance();
  // given pairs are already canonical and the caller controls their extent,
  // so the [-1, 1] position box is only used for uniform sampling
  if (num_translation && !options_primitives.start_goal_file.size()) {
    Eigen::VectorXd p_lb(num_translation);
    Eigen::VectorXd p_ub(num_translation);
    p_lb.setOnes();
    p_lb *= -1;
    p_ub.setOnes();
    robot_model->setPositionBounds(p_lb, p_ub);
  }

  // optional list of given start/goal pairs (instead of uniform sampling)
  std::vector<Eigen::VectorXd> given_starts, given_goals;
  std::vector<int> given_steps;
  if (options_primitives.start_goal_file.size()) {
    std::ifstream fin(options_primitives.start_goal_file);
    CHECK(fin.good(), AT);
    const size_t nx = robot_model->nx;
    std::string line;
    while (std::getline(fin, line)) {
      std::istringstream iss(line);
      std::vector<double> v;
      double d;
      while (iss >> d)
        v.push_back(d);
      if (v.size() < 2 * nx)
        continue; // empty line or comment
      given_starts.push_back(Eigen::Map<Eigen::VectorXd>(v.data(), nx));
      given_goals.push_back(Eigen::Map<Eigen::VectorXd>(v.data() + nx, nx));
      given_steps.push_back(v.size() > 2 * nx ? int(v[2 * nx]) : -1);
    }
    std::cout << "loaded " << given_starts.size() << " start/goal pairs from "
              << options_primitives.start_goal_file << std::endl;
    CHECK(given_starts.size(), AT);
  }
  size_t next_given = 0;

  auto time_start = std::chrono::steady_clock::now();
  size_t attempts = 0;

  // Silence stdout during the generation loop (ocp.cpp prints hundreds of
  // lines per attempt). Save the original buffer and redirect to /dev/null.
  std::streambuf *orig_cout_buf = std::cout.rdbuf();
  std::ofstream devnull("/dev/null");
  std::cout.rdbuf(devnull.rdbuf());

  while (!finished) {

    Eigen::VectorXd start(robot_model->nx);
    Eigen::VectorXd goal(robot_model->nx);
    size_t ref_time_steps = options_primitives.ref_time_steps;

    if (given_starts.size()) {
      if (next_given >= given_starts.size())
        break;
      start = given_starts.at(next_given);
      goal = given_goals.at(next_given);
      if (given_steps.at(next_given) > 0)
        ref_time_steps = given_steps.at(next_given);
      next_given++;
      attempts++;
      if (!robot_model->is_state_valid(start) ||
          !robot_model->is_state_valid(goal))
        continue;
    } else {

    robot_model->sample_uniform(start);
    if (!robot_model->is_state_valid(start)) {
      continue;
    }

    if (!options_primitives.use_random_displacemenet) {
      robot_model->sample_uniform(goal);
      if (!robot_model->is_state_valid(goal)) {
        continue;
      }
    } else {
      // sample a random displacement for small primitives
      Eigen::VectorXd d_ub(start.size());
      Eigen::VectorXd d_lb(start.size());

      if (start.size() >= 5) {
        // Jackal 5D: [x, y, theta, v, w]
        d_lb(0) = -0.35; d_ub(0) = 0.35; // Position x: ±0.35 m
        d_lb(1) = -0.35; d_ub(1) = 0.35; // Position y: ±0.35 m
        d_lb(2) = -1.57; d_ub(2) = 1.57; // Yaw theta: ±90 deg
        d_lb(3) = -0.80; d_ub(3) = 0.80; // Linear velocity v: ±0.8 m/s
        d_lb(4) = -1.50; d_ub(4) = 1.50; // Angular velocity w: ±1.5 rad/s
      } else {
        d_lb.setConstant(-0.4);
        d_ub.setConstant(0.4);
      }

      Eigen::VectorXd rand_01 = 0.5 * (Eigen::VectorXd::Random(start.size()) +
                                       Eigen::VectorXd::Ones(start.size()));
      Eigen::VectorXd d = d_lb + (d_ub - d_lb).cwiseProduct(rand_01);

      goal = start + d;
      // wrap yaw angle to [-pi, pi]
      while (goal(2) > M_PI) goal(2) -= 2.0 * M_PI;
      while (goal(2) < -M_PI) goal(2) += 2.0 * M_PI;
      robot_model->ensure(goal);

      // check that goal state is within model limits
      if (!robot_model->is_state_valid(goal)) {
        continue;
      }
    }
    } // end of sampling a start/goal pair
    if (num_translation) {
      goal.head(num_translation) -= start.head(num_translation);
      start.head(num_translation).setZero();
    }

    std::cout << "Trying to Generate a path betweeen " << std::endl;

    // start.setZero();
    // start(6) = 1.;

    CSTR_V(start);
    CSTR_V(goal);

    dynobench::Problem problem;
    problem.models_base_path = options_primitives.models_base_path;
    problem.goal = goal;
    problem.start = start;
    problem.robotType = options_primitives.dynamics;
    problem.robotTypes.resize(1);
    // double try

    std::vector<double> try_rates{.5, 1., 2.};

    bool is_first = true;
    bool solved = false;
    dynobench::Trajectory traj_first;
    for (const auto &try_rate : try_rates) {
      dynobench::Trajectory init_guess;
      init_guess.num_time_steps =
          int(try_rate * ref_time_steps);

      dynobench::Trajectory traj;
      Result_opti opti_out;

      trajectory_optimization(problem, init_guess, options_trajopt, traj,
                              opti_out);

      if (is_first) {
        traj_first = traj;
        is_first = false;
      }

      // reject primitives whose intermediate states violate model limits
      // (e.g. the Jackal lateral slip constraint |v * w| <= mu * g)
      bool states_valid = true;
      if (opti_out.feasible) {
        for (const auto &x : traj.states) {
          if (!robot_model->is_state_valid(x)) {
            states_valid = false;
            break;
          }
        }
      }

      if (opti_out.feasible && states_valid) {
        solved = true;
        CHECK(traj.states.size(), AT);
        traj.start = traj.states.front();
        traj.goal = traj.states.back();
        trajectories.data.push_back(traj);
        break;
      } else {
        // if (options_primitives.adapt_infeas_primitives) {
        //   ERROR_WITH_INFO("not implemented");
        // }
      }
    }

    if (!solved && options_primitives.adapt_infeas_primitives) {
      std::cout << "adapting a motion primitive" << std::endl;
      CHECK(traj_first.states.size(), AT);
      CHECK(traj_first.actions.size(), AT);
      traj_first.start = traj_first.states.front();
      traj_first.goal = traj_first.states.back();
      trajectories.data.push_back(traj_first);
    }

    if (!given_starts.size())
      attempts++;

    if (attempts >= options_primitives.max_attempts) {
      finished = true;
    }

    if (trajectories.data.size() >= options_primitives.max_num_primitives) {
      finished = true;
    }

    if (options_primitives.time_limit > 0 &&
        get_time_stamp_ms(time_start) / 1000. >=
        options_primitives.time_limit) {
      finished = true;
    }
  }

  // Restore stdout for the final statistics output
  std::cout.rdbuf(orig_cout_buf);

  CSTR_(attempts);
  CSTR_(trajectories.data.size());
  double success_rate = double(trajectories.data.size()) / attempts;
  CSTR_(success_rate);
  double total_time_sec = get_time_stamp_ms(time_start) / 1000.0;
  CSTR_(total_time_sec);
  std::cout << "Total time elapsed: " << total_time_sec << " s (" << total_time_sec / 60.0 << " min)" << std::endl;
}

} // namespace dynoplan
