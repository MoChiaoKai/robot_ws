
#include "dynoplan/motion_primitives/motion_primitives.hpp"
#include <chrono>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <sstream>
#include <unistd.h>

enum class PRIMITIVE_MODE {
  generate = 0,
  improve = 1,
  split = 2,
  sort = 3,
  merge = 4,
  check = 5,
  stats = 6,
  cut = 7,
  shuffle = 8,
  generate_rand = 9,
  make_canonical = 10,
  bintoyaml = 11,
  yamltobin = 12,
  sort_with_rand_config = 13,
  reduce_set = 14,
  classify = 15,
  binning = 16,
};

using namespace dynobench;
using namespace dynoplan;

int main(int argc, const char *argv[]) {

  std::cout << "seed with time and pid" << std::endl;
  srand((unsigned int)time(0) ^ ((unsigned int)getpid() << 16));

  CSTR_(__FILE__);
  CSTR_(argc);

  std::cout << "argv: " << std::endl;
  for (int i = 0; i < argc; i++) {
    std::cout << argv[i] << std::endl;
  }

  std::string in_file;
  std::string in_file2;
  int interleave = 0;
  std::string out_file = "auto";
  int mode_gen_id = 0;
  std::string cfg_file = "";
  size_t num_bins_v = 7;
  size_t num_bins_w = 9;
  Options_trajopt options_trajopt;
  Options_primitives options_primitives;

  po::options_description desc("Allowed options");
  desc.add_options()("help", "produce help message");
  set_from_boostop(desc, VAR_WITH_NAME(in_file));
  set_from_boostop(desc, VAR_WITH_NAME(in_file2));
  set_from_boostop(desc, VAR_WITH_NAME(interleave));
  set_from_boostop(desc, VAR_WITH_NAME(out_file));
  set_from_boostop(desc, VAR_WITH_NAME(mode_gen_id));
  set_from_boostop(desc, VAR_WITH_NAME(cfg_file));
  set_from_boostop(desc, VAR_WITH_NAME(num_bins_v));
  set_from_boostop(desc, VAR_WITH_NAME(num_bins_w));
  options_primitives.add_options(desc);
  options_trajopt.add_options(desc);

  try {
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help") != 0u) {
      std::cout << desc << "\n";
      return 0;
    }
  } catch (po::error &e) {
    std::cerr << e.what() << std::endl << std::endl;
    std::cerr << desc << std::endl;
    return 1;
  }

  if (cfg_file != "") {
    options_trajopt.read_from_yaml(cfg_file.c_str());
  }

  std::cout << " *** options_primitives *** " << std::endl;
  options_primitives.print(std::cout);
  std::cout << " *** " << std::endl;
  std::cout << " *** options_trajopt *** " << std::endl;
  options_trajopt.print(std::cout);
  std::cout << " *** " << std::endl;

  PRIMITIVE_MODE mode = static_cast<PRIMITIVE_MODE>(mode_gen_id);

  std::shared_ptr<dynobench::Model_robot> robot_model =
      dynobench::robot_factory((options_primitives.models_base_path +
                                options_primitives.dynamics + ".yaml")
                                   .c_str());

  if (mode == PRIMITIVE_MODE::make_canonical) {
    dynobench::Trajectories trajectories, trajectories_out;

    trajectories.load_file_boost(in_file.c_str());

    if (options_primitives.max_num_primitives > 0 &&
        static_cast<size_t>(options_primitives.max_num_primitives) <
            trajectories.data.size()) {
      trajectories.data.resize(options_primitives.max_num_primitives);
    }

    if (out_file == "auto") {
      out_file = in_file + ".ca.bin";
    }

    make_canonical(trajectories, trajectories_out,
                   options_primitives.models_base_path +
                       options_primitives.dynamics);

    trajectories_out.save_file_boost(out_file.c_str());
    trajectories_out.save_file_yaml((out_file + ".yaml").c_str(), 1000);

    trajectories_out.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::generate_rand) {
    dynobench::Trajectories trajectories;

    generate_primitives_random(options_primitives, trajectories);

    trajectories.save_file_boost(out_file.c_str());
    trajectories.save_file_yaml((out_file + ".1000.yaml").c_str(), 1000);
    trajectories.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::merge) {
    // in_file / in_file2: comma separated lists of .bin files, concatenated.
    // interleave = 1 alternates in_file and in_file2 (e.g. long/short 50-50).
    auto load_list = [](const std::string &files) {
      dynobench::Trajectories out;
      std::stringstream ss(files);
      std::string f;
      while (std::getline(ss, f, ',')) {
        if (f.empty())
          continue;
        dynobench::Trajectories tt;
        tt.load_file_boost(f.c_str());
        out.data.insert(out.data.end(), tt.data.begin(), tt.data.end());
      }
      return out;
    };

    dynobench::Trajectories a = load_list(in_file);
    dynobench::Trajectories b = load_list(in_file2);
    dynobench::Trajectories trajectories;

    if (interleave) {
      size_t ia = 0, ib = 0;
      while (ia < a.data.size() || ib < b.data.size()) {
        if (ia < a.data.size())
          trajectories.data.push_back(a.data.at(ia++));
        if (ib < b.data.size())
          trajectories.data.push_back(b.data.at(ib++));
      }
    } else {
      trajectories.data = a.data;
      trajectories.data.insert(trajectories.data.end(), b.data.begin(),
                               b.data.end());
    }

    if (options_primitives.max_num_primitives > 0 &&
        static_cast<size_t>(options_primitives.max_num_primitives) <
            trajectories.data.size()) {
      trajectories.data.resize(options_primitives.max_num_primitives);
    }

    std::cout << "merge: " << a.data.size() << " + " << b.data.size()
              << " -> " << trajectories.data.size() << std::endl;
    trajectories.save_file_boost(out_file.c_str());
    trajectories.save_file_yaml((out_file + ".yaml").c_str(), 1000);
  }

  if (mode == PRIMITIVE_MODE::yamltobin) {
    // inverse of bintoyaml: a yaml list of {states, actions}; start, goal and
    // cost are recomputed since the yaml reader does not load them
    dynobench::Trajectories trajectories;
    trajectories.load_file_yaml(in_file.c_str());
    for (auto &t : trajectories.data) {
      t.start = t.states.front();
      t.goal = t.states.back();
      t.cost = robot_model->traj_cost(t.states, t.actions);
    }
    if (out_file == "auto") {
      out_file = in_file + ".bin";
    }
    CSTR_(trajectories.data.size());
    trajectories.save_file_boost(out_file.c_str());
  }

  if (mode == PRIMITIVE_MODE::bintoyaml) {
    dynobench::Trajectories trajectories;
    trajectories.load_file_boost(in_file.c_str());

    // Should I partition?

    size_t max_primitives_per_file = 20000;
    size_t num_files = trajectories.data.size() / max_primitives_per_file;
    if (trajectories.data.size() % max_primitives_per_file != 0) {
      num_files += 1;
    }

    for (size_t i = 0; i < num_files; i++) {

      dynobench::Trajectories tt;
      size_t start_index = i * max_primitives_per_file;
      size_t end_index =
          std::min((i + 1) * max_primitives_per_file, trajectories.data.size());
      tt.data = {trajectories.data.begin() + start_index,
                 trajectories.data.begin() + end_index};
      tt.save_file_yaml((in_file + ".p" + std::to_string(i) + ".yaml").c_str());
    }
  }

  size_t gen_attempts = 0;
  size_t gen_num_primitives = 0;
  double gen_success_rate = 0.0;
  double gen_total_time_sec = 0.0;

  size_t improve_num_primitives = 0;
  size_t improve_num_improved = 0;
  double improve_total_time_sec = 0.0;

  if (mode == PRIMITIVE_MODE::generate) {
    dynobench::Trajectories trajectories;

    auto gen_time_start = std::chrono::steady_clock::now();
    generate_primitives(options_trajopt, options_primitives, trajectories);
    auto gen_time_end = std::chrono::steady_clock::now();

    gen_total_time_sec = std::chrono::duration<double>(gen_time_end - gen_time_start).count();
    gen_num_primitives = trajectories.data.size();
    // Estimate attempts: attempts >= num_primitives (exact value already printed by generate_primitives)
    // We store num_primitives for the log; success_rate is also printed inside generate_primitives.

    trajectories.save_file_boost(out_file.c_str());
    trajectories.save_file_yaml((out_file + ".yaml").c_str());
    trajectories.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::improve) {
    dynobench::Trajectories trajectories, trajectories_out;

    trajectories.load_file_boost(in_file.c_str());

    if (options_primitives.max_num_primitives > 0 &&
        static_cast<size_t>(options_primitives.max_num_primitives) <
            trajectories.data.size()) {
      std::cout << "Limiting primitives to: " << options_primitives.max_num_primitives << std::endl;
      trajectories.data.resize(options_primitives.max_num_primitives);
    } else {
      std::cout << "No primitive count limit: improving all " << trajectories.data.size() << " primitives." << std::endl;
    }

    if (out_file == "auto") {
      out_file = in_file + ".im.bin";
    }

    improve_num_primitives = trajectories.data.size();
    std::string progress_log_file = out_file + ".progress.log";

    auto improve_start = std::chrono::steady_clock::now();

    improve_num_improved = improve_motion_primitives(
        options_trajopt, trajectories, options_primitives.dynamics,
        trajectories_out, options_primitives, progress_log_file);

    auto improve_end = std::chrono::steady_clock::now();
    improve_total_time_sec = std::chrono::duration<double>(improve_end - improve_start).count();

    trajectories_out.save_file_boost(out_file.c_str());
    trajectories_out.save_file_yaml((out_file + ".yaml").c_str(), 1000);

    trajectories_out.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::split) {
    dynobench::Trajectories trajectories, trajectories_out;
    trajectories.load_file_boost(in_file.c_str());


    split_motion_primitives(trajectories, options_primitives.dynamics,
                            trajectories_out, options_primitives);

    // std::vector<bool> valid(trajectories_out.data.size(), true);
    dynobench::Trajectories __trajectories_out;
    for (size_t i = 0; i < trajectories_out.data.size(); i++) {
      auto &traj = trajectories_out.data.at(i);
      // traj.check(robot_model, true);
      traj.check(robot_model);
      traj.update_feasibility();
      if (traj.feasible) {
        __trajectories_out.data.push_back(traj);
      }
    }

    trajectories_out = __trajectories_out;

    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(trajectories_out.data.begin(), trajectories_out.data.end(), g);
    if (out_file == "auto") {
      out_file = in_file + ".sp.bin";
    }

    trajectories_out.save_file_boost(out_file.c_str());
    trajectories_out.save_file_yaml((out_file + ".yaml").c_str(), 1000);
    trajectories_out.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::sort) {
    dynobench::Trajectories trajectories, trajectories_out;
    trajectories.load_file_boost(in_file.c_str());
    CSTR_(trajectories.data.size());

    if (options_primitives.max_num_primitives > 0 &&
        static_cast<size_t>(options_primitives.max_num_primitives) <
            trajectories.data.size()) {
      trajectories.data.resize(options_primitives.max_num_primitives);
    }

    sort_motion_primitives(
        trajectories, trajectories_out,
        [&](const auto &x, const auto &y) {
          return robot_model->distance(x, y);
        },
        options_primitives.max_num_primitives);

    const bool debug = false;
    if (debug) {
      dynobench::Trajectories trajectories_out_debug;
      sort_motion_primitives(
          trajectories, trajectories_out_debug,
          [&](const auto &x, const auto &y) {
            return robot_model->distance(x, y);
          },
          options_primitives.max_num_primitives, true);

      // check that the trajectories are the same
      for (size_t t = 0; t < trajectories_out_debug.data.size(); t++) {

        auto &traj = trajectories_out_debug.data.at(t);
        auto &traj2 = trajectories_out.data.at(t);

        DYNO_CHECK_LEQ((traj.start - traj2.start).norm(), 1e-6, AT);
        DYNO_CHECK_LEQ((traj.goal - traj2.goal).norm(), 1e-6, AT);
      }
    }

    // check that they are valid...

    for (auto &traj : trajectories_out.data) {
      traj.check(robot_model, true);
      traj.update_feasibility();

      if (!traj.feasible) {
        WARN_WITH_INFO("Trajectory is not feasible -- could happen when I "
                       "transform to cannonical form");
      }
    }

    if (out_file == "auto") {
      out_file = in_file + ".so.bin";
    }

    CSTR_(trajectories_out.data.size());
    trajectories_out.save_file_boost(out_file.c_str());
    trajectories_out.save_file_yaml((out_file + ".yaml").c_str(), 1000);

    trajectories_out.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::sort_with_rand_config) {
    dynobench::Trajectories trajectories, trajectories_out;
    trajectories.load_file_boost(in_file.c_str());
    CSTR_(trajectories.data.size());

    // if (options_primitives.max_num_primitives > 0 &&
    //     static_cast<size_t>(options_primitives.max_num_primitives) <
    //         trajectories.data.size()) {
    //   trajectories.data.resize(options_primitives.max_num_primitives);
    // }

    std::shared_ptr<dynobench::Model_robot> robot_model =
        dynobench::robot_factory(
            dynobench::robot_type_to_path(options_primitives.dynamics).c_str());

    sort_motion_primitives_rand_config(trajectories, trajectories_out,
                                       robot_model,
                                       options_primitives.max_num_primitives);

    // check that they are valid...

    for (auto &traj : trajectories_out.data) {
      traj.check(robot_model, true);
      traj.update_feasibility();

      if (!traj.feasible) {
        WARN_WITH_INFO("Trajectory is not feasible -- could happen when I "
                       "transform to cannonical form");
      }
    }

    if (out_file == "auto") {
      out_file = in_file + ".so2.bin";
    }

    CSTR_(trajectories_out.data.size());
    trajectories_out.save_file_boost(out_file.c_str());
    trajectories_out.save_file_yaml((out_file + ".yaml").c_str(), 1000);

    trajectories_out.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::check) {
    dynobench::Trajectories trajectories;
    trajectories.load_file_boost(in_file.c_str());
    CSTR_(trajectories.data.size());

    for (auto &traj : trajectories.data) {
      traj.check(robot_model);
      traj.update_feasibility();
      CHECK(traj.feasible, AT);
    }

    trajectories.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::cut) {
    dynobench::Trajectories trajectories;
    trajectories.load_file_boost(in_file.c_str());
    CSTR_(trajectories.data.size());

    trajectories.data.resize(options_primitives.max_num_primitives);

    if (out_file == "auto") {
      out_file = in_file + ".c" +
                 std::to_string(options_primitives.max_num_primitives) + ".bin";
    }

    trajectories.save_file_boost(out_file.c_str());
    trajectories.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::stats) {
    dynobench::Trajectories trajectories;
    trajectories.load_file_boost(in_file.c_str());
    if (options_primitives.max_num_primitives > 0 &&
        options_primitives.max_num_primitives < trajectories.data.size())
      trajectories.data.resize(options_primitives.max_num_primitives);
    if (out_file == "auto") {
      out_file = in_file + ".stats.yaml";
    }
    CSTR_(trajectories.data.size());
    trajectories.compute_stats(out_file.c_str());
    std::cout << "writing stats to " << "/tmp/tmp_stats.yaml" << std::endl;
    std::filesystem::copy(out_file, "/tmp/tmp_stats.yaml",
                          std::filesystem::copy_options::overwrite_existing);
  }

  if (mode == PRIMITIVE_MODE::shuffle) {
    dynobench::Trajectories trajectories;
    trajectories.load_file_boost(in_file.c_str());
    if (options_primitives.max_num_primitives > 0 &&
        options_primitives.max_num_primitives < trajectories.data.size())
      trajectories.data.resize(options_primitives.max_num_primitives);
    CSTR_(trajectories.data.size());

    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(trajectories.data.begin(), trajectories.data.end(), g);
    if (out_file == "auto") {
      out_file = in_file + ".sh.bin";
    }

    trajectories.save_file_boost(out_file.c_str());
    trajectories.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::reduce_set) {

    dynobench::Trajectories trajectories;
    trajectories.load_file_boost(in_file.c_str());

    if (options_primitives.max_num_primitives > 0 &&
        options_primitives.max_num_primitives < trajectories.data.size())
      trajectories.data.resize(options_primitives.max_num_primitives);

    if (out_file == "auto") {
      out_file = in_file + ".less.bin";
    }

    trajectories.save_file_boost(out_file.c_str());
    trajectories.compute_stats("/tmp/tmp_stats.yaml");
  }

  if (mode == PRIMITIVE_MODE::classify) {
    dynobench::Trajectories trajectories;
    trajectories.load_file_boost(in_file.c_str());
    std::cout << "Loaded " << trajectories.data.size() << " primitives" << std::endl;

    // Curvature thresholds (configurable)
    double kappa_fine_threshold = 2.0;   // κ > 2.0 → Fine
    double kappa_coarse_threshold = 0.5; // κ ≤ 0.5 → Coarse, else Medium
    double eps = 0.01; // prevent division by zero for in-place rotation

    dynobench::Trajectories fine_trajs, medium_trajs, coarse_trajs;
    std::vector<double> all_kappas;

    for (size_t i = 0; i < trajectories.data.size(); i++) {
      const auto &traj = trajectories.data[i];
      // Compute average curvature: κ_avg = mean( |ω| / max(|v|, ε) )
      double kappa_sum = 0.0;
      size_t count = 0;
      for (const auto &state : traj.states) {
        double v_abs = std::abs(state(3));
        double w_abs = std::abs(state(4));
        kappa_sum += w_abs / std::max(v_abs, eps);
        count++;
      }
      double kappa_avg = (count > 0) ? kappa_sum / count : 0.0;
      all_kappas.push_back(kappa_avg);

      if (kappa_avg > kappa_fine_threshold) {
        fine_trajs.data.push_back(traj);
      } else if (kappa_avg > kappa_coarse_threshold) {
        medium_trajs.data.push_back(traj);
      } else {
        coarse_trajs.data.push_back(traj);
      }
    }

    // Print statistics
    std::cout << "\n=== Curvature Classification Results ===" << std::endl;
    std::cout << "Thresholds: Fine > " << kappa_fine_threshold
              << ", Medium > " << kappa_coarse_threshold
              << ", Coarse <= " << kappa_coarse_threshold << std::endl;
    std::cout << "Fine   (high curvature): " << fine_trajs.data.size()
              << " primitives" << std::endl;
    std::cout << "Medium (mid  curvature): " << medium_trajs.data.size()
              << " primitives" << std::endl;
    std::cout << "Coarse (low  curvature): " << coarse_trajs.data.size()
              << " primitives" << std::endl;

    // Compute and print curvature distribution
    if (!all_kappas.empty()) {
      std::sort(all_kappas.begin(), all_kappas.end());
      double kappa_min = all_kappas.front();
      double kappa_max = all_kappas.back();
      double kappa_median = all_kappas[all_kappas.size() / 2];
      double kappa_mean = std::accumulate(all_kappas.begin(), all_kappas.end(), 0.0) / all_kappas.size();
      std::cout << "\nCurvature distribution:" << std::endl;
      std::cout << "  min:    " << kappa_min << std::endl;
      std::cout << "  median: " << kappa_median << std::endl;
      std::cout << "  mean:   " << kappa_mean << std::endl;
      std::cout << "  max:    " << kappa_max << std::endl;
    }

    // Derive output file paths from in_file
    std::string base = in_file;
    // Remove .bin extension if present
    if (base.size() > 4 && base.substr(base.size() - 4) == ".bin") {
      base = base.substr(0, base.size() - 4);
    }

    std::string fine_file = base + "_fine.bin";
    std::string medium_file = base + "_medium.bin";
    std::string coarse_file = base + "_coarse.bin";

    if (fine_trajs.data.size() > 0) {
      fine_trajs.save_file_boost(fine_file.c_str());
      fine_trajs.save_file_yaml((fine_file + ".yaml").c_str(), 1000);
      std::cout << "\nSaved Fine   → " << fine_file << std::endl;
    }
    if (medium_trajs.data.size() > 0) {
      medium_trajs.save_file_boost(medium_file.c_str());
      medium_trajs.save_file_yaml((medium_file + ".yaml").c_str(), 1000);
      std::cout << "Saved Medium → " << medium_file << std::endl;
    }
    if (coarse_trajs.data.size() > 0) {
      coarse_trajs.save_file_boost(coarse_file.c_str());
      coarse_trajs.save_file_yaml((coarse_file + ".yaml").c_str(), 1000);
      std::cout << "Saved Coarse → " << coarse_file << std::endl;
    }

    if (out_file == "auto") {
      out_file = base + "_classified";
    }
  }

  if (mode == PRIMITIVE_MODE::binning) {
    dynobench::Trajectories trajectories;
    trajectories.load_file_boost(in_file.c_str());
    std::cout << "Loaded " << trajectories.data.size() << " primitives for 2D Dynamic State Binning" << std::endl;

    double v_min = -2.0, v_max = 2.0;
    double w_min = -4.0, w_max = 4.0;

    std::cout << "Binning grid configuration: " << std::endl;
    std::cout << "  v range: [" << v_min << ", " << v_max << "], num_bins_v = " << num_bins_v << std::endl;
    std::cout << "  w range: [" << w_min << ", " << w_max << "], num_bins_w = " << num_bins_w << std::endl;
    size_t total_bins = num_bins_v * num_bins_w;
    std::cout << "  total 2D state bins: " << total_bins << std::endl;

    double dv = (v_max - v_min) / num_bins_v;
    double dw = (w_max - w_min) / num_bins_w;

    std::vector<std::vector<uint32_t>> bins(total_bins);

    for (size_t i = 0; i < trajectories.data.size(); ++i) {
      const auto &traj = trajectories.data[i];
      if (traj.states.empty()) continue;
      double v0 = traj.states[0](3);
      double w0 = traj.states[0](4);

      int iv = std::floor((v0 - v_min) / dv);
      int iw = std::floor((w0 - w_min) / dw);
      iv = std::max(0, std::min(static_cast<int>(num_bins_v) - 1, iv));
      iw = std::max(0, std::min(static_cast<int>(num_bins_w) - 1, iw));

      size_t bin_id = iv * num_bins_w + iw;
      bins[bin_id].push_back(static_cast<uint32_t>(i));
    }

    // Statistics
    size_t non_empty = 0;
    size_t min_count = std::numeric_limits<size_t>::max();
    size_t max_count = 0;
    for (size_t b = 0; b < total_bins; ++b) {
      size_t cnt = bins[b].size();
      if (cnt > 0) {
        non_empty++;
        min_count = std::min(min_count, cnt);
      }
      max_count = std::max(max_count, cnt);
    }
    double avg_count = trajectories.data.size() > 0 ? static_cast<double>(trajectories.data.size()) / total_bins : 0.0;
    double avg_non_empty = non_empty > 0 ? static_cast<double>(trajectories.data.size()) / non_empty : 0.0;

    std::cout << "\n=== 2D Dynamic State Binning Results ===" << std::endl;
    std::cout << "Non-empty bins: " << non_empty << " / " << total_bins 
              << " (" << (100.0 * non_empty / total_bins) << "%)" << std::endl;
    std::cout << "Primitives per bin (all bins): avg = " << avg_count << std::endl;
    std::cout << "Primitives per bin (non-empty): min = " << (non_empty > 0 ? min_count : 0) 
              << ", avg = " << avg_non_empty << ", max = " << max_count << std::endl;

    // Print 2D Grid map of counts
    std::cout << "\n2D Grid Distribution [v (rows) x w (cols)]:" << std::endl;
    std::cout << "       ";
    for (size_t iw = 0; iw < num_bins_w; ++iw) {
      double w_center = w_min + (iw + 0.5) * dw;
      std::cout << std::setw(6) << std::fixed << std::setprecision(1) << w_center;
    }
    std::cout << "  (w_center)" << std::endl;

    for (size_t iv = 0; iv < num_bins_v; ++iv) {
      double v_center = v_min + (iv + 0.5) * dv;
      std::cout << "v=" << std::setw(4) << std::fixed << std::setprecision(1) << v_center << " |";
      for (size_t iw = 0; iw < num_bins_w; ++iw) {
        size_t bin_id = iv * num_bins_w + iw;
        std::cout << std::setw(6) << bins[bin_id].size();
      }
      std::cout << " |" << std::endl;
    }

    // Build CSR representation
    std::vector<uint32_t> csr_offsets(total_bins + 1, 0);
    std::vector<uint32_t> csr_counts(total_bins, 0);
    std::vector<uint32_t> csr_primitives;
    csr_primitives.reserve(trajectories.data.size());

    for (size_t b = 0; b < total_bins; ++b) {
      csr_offsets[b] = static_cast<uint32_t>(csr_primitives.size());
      csr_counts[b] = static_cast<uint32_t>(bins[b].size());
      for (uint32_t prim_id : bins[b]) {
        csr_primitives.push_back(prim_id);
      }
    }
    csr_offsets[total_bins] = static_cast<uint32_t>(csr_primitives.size());

    std::string base = in_file;
    if (base.size() > 4 && base.substr(base.size() - 4) == ".bin") {
      base = base.substr(0, base.size() - 4);
    }
    std::string table_file = base + "_state_bins.bin";
    std::ofstream out_bin(table_file, std::ios::binary);
    if (out_bin.is_open()) {
      uint32_t nv = num_bins_v, nw = num_bins_w;
      float f_vmin = v_min, f_vmax = v_max, f_wmin = w_min, f_wmax = w_max;
      out_bin.write(reinterpret_cast<const char*>(&nv), sizeof(nv));
      out_bin.write(reinterpret_cast<const char*>(&nw), sizeof(nw));
      out_bin.write(reinterpret_cast<const char*>(&f_vmin), sizeof(f_vmin));
      out_bin.write(reinterpret_cast<const char*>(&f_vmax), sizeof(f_vmax));
      out_bin.write(reinterpret_cast<const char*>(&f_wmin), sizeof(f_wmin));
      out_bin.write(reinterpret_cast<const char*>(&f_wmax), sizeof(f_wmax));

      out_bin.write(reinterpret_cast<const char*>(csr_offsets.data()), (total_bins + 1) * sizeof(uint32_t));
      out_bin.write(reinterpret_cast<const char*>(csr_counts.data()), total_bins * sizeof(uint32_t));
      out_bin.write(reinterpret_cast<const char*>(csr_primitives.data()), csr_primitives.size() * sizeof(uint32_t));
      out_bin.close();
      std::cout << "\nSaved GPU-ready CSR Bin Table → " << table_file << std::endl;
      std::cout << "  CSR Offsets bytes: " << (total_bins + 1) * sizeof(uint32_t) << std::endl;
      std::cout << "  CSR Counts bytes: " << total_bins * sizeof(uint32_t) << std::endl;
      std::cout << "  CSR Indices bytes: " << csr_primitives.size() * sizeof(uint32_t) << std::endl;
    }

    if (out_file == "auto") {
      out_file = base + "_state_bins";
    }
  }

  std::ofstream log(out_file + ".log");
  log << "argv: " << std::endl;
  for (int i = 0; i < argc; i++) {
    log << " " << argv[i] << std::endl;
  }
  log << "out: " << out_file << std::endl;
  log << "time: " << get_time_stamp() << std::endl;
  log << "options_primitives:" << std::endl;
  options_primitives.print(log, "  ");

  if (mode == PRIMITIVE_MODE::generate) {
    log << std::endl;
    log << "--- generate statistics ---" << std::endl;
    log << "trajectories.data.size(): " << gen_num_primitives << std::endl;
    log << "total_time_sec: " << gen_total_time_sec << std::endl;
    log << "Total time elapsed: " << gen_total_time_sec << " s ("
        << gen_total_time_sec / 60.0 << " min)" << std::endl;
  }

  if (mode == PRIMITIVE_MODE::improve) {
    log << std::endl;
    log << "--- improve statistics ---" << std::endl;
    log << "trajectories.data.size(): " << improve_num_primitives << std::endl;
    log << "num_improved: " << improve_num_improved << std::endl;
    log << "num_unchanged: " << (improve_num_primitives >= improve_num_improved ? (improve_num_primitives - improve_num_improved) : 0) << std::endl;
    log << "improve_success_rate: " << std::fixed << std::setprecision(4)
        << (improve_num_primitives > 0 ? double(improve_num_improved) / improve_num_primitives : 0.0) << " ("
        << std::setprecision(2) << (improve_num_primitives > 0 ? (100.0 * improve_num_improved / improve_num_primitives) : 0.0) << " %)" << std::endl;
    log << "total_time_sec: " << std::setprecision(2) << improve_total_time_sec << std::endl;
    log << "Total time elapsed: " << improve_total_time_sec << " s ("
        << (improve_total_time_sec / 60.0) << " min, "
        << (improve_total_time_sec / 3600.0) << " hours)" << std::endl;
    log << "avg_time_per_primitive_sec: "
        << (improve_num_primitives > 0 ? improve_total_time_sec / improve_num_primitives : 0.0) << std::endl;
    log << "num_threads: " << options_primitives.num_threads << std::endl;
  }

  return 0;
}
