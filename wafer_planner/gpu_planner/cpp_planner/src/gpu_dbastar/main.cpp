// gpu_dbastar: 整個 db-A* 在 GPU 上跑 (docs/Architecture_Current.md ④), 解出後用 GPU 做 ⑥ 精確連續碰撞檢查.
//
// --preset doc (預設)  照架構文件: 分桶 (同一格)、碰撞前截斷 K = 32 / 8、Lipschitz SDF 碰撞、
//                      品質懲罰 (jerk 0.2、倒車 2、換檔 2、轉角 0.3)、h = 到終點的時間下界。
//                      SE(2) 由 --models_base_path 的 rotation_invariance 決定 (文件用 data/models_se2)。
// --preset cpu         和目前 CPU 基準 (run_benchmark.py) 相同: 不分桶、不截斷、車體方塊只查狀態點、
//                      weight_jerk 0.05、roadmap 啟發函數 (需要 --heu_map_file)、batch 1。
// 每個開關都可以單獨覆蓋。輸出的軌跡檔格式和 main_dbastar 相同, 可以直接接 main_optimization。
#include <boost/program_options.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>

#include "host_io.hpp"
#include "cpu_planner.hpp"
#include "planner.cuh"

namespace po = boost::program_options;
using namespace gdb;

namespace {

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void apply_preset(const std::string &preset, Options &o) {
  if (preset == "doc") {
    o.bins = true; o.bin_neighbors = 0;
    o.sdf_k_narrow = 32; o.sdf_k_open = 8; o.sdf_d_narrow = 0.3f; o.sdf_d_open = 0.8f;
    o.sdf_w_progress = 1.f; o.sdf_clearance_cap = 0.f;
    o.collision = kCollisionSdf;
    o.weight_jerk = 0.2f; o.weight_reverse = 2.f; o.weight_gear = 2.f; o.weight_turn = 0.3f;
    o.heuristic = 0;
    o.batch = 32;
  } else if (preset == "cpu") {
    o.bins = false;
    o.sdf_k_narrow = o.sdf_k_open = 0;
    o.collision = kCollisionBox;
    o.weight_jerk = 0.05f; o.weight_reverse = o.weight_gear = o.weight_turn = 0.f;
    o.heuristic = 1;
    o.batch = 1;
  } else {
    throw std::runtime_error("unknown preset " + preset);
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::string env_file, motions_file, models_base_path, out_file, results_file, heu_map_file;
  std::string preset = "doc", collision, eval_map, loop, resolve, backend = "gpu";
  po::options_description desc("gpu_dbastar");
  // 沒給的選項用 preset 的值, 所以這裡都不設預設值
  desc.add_options()("help", "")
      ("env_file", po::value(&env_file)->required(), "")
      ("motionsFile", po::value(&motions_file)->required(), "")
      ("models_base_path", po::value(&models_base_path)->required(), "")
      ("outFile", po::value(&out_file), "解軌跡 (dynoplan 格式)")
      ("results_file", po::value(&results_file), "結果與統計 (yaml)")
      ("heu_map_file", po::value(&heu_map_file), "roadmap 啟發函數 (heuristic 1)")
      ("preset", po::value(&preset), "doc | cpu")
      ("delta", po::value<float>(), "")("alpha", po::value<float>(), "")
      ("delta_factor_goal", po::value<float>(), "")("cost_delta_factor", po::value<float>(), "")
      ("heuristic", po::value<int>(), "0 時間下界 / 1 roadmap")("connect_radius_h", po::value<float>(), "")
      ("heu_zero_vel", po::value<int>(), "roadmap 查詢時把 v, ω 當 0 (dynoplan 實際上沒有歸零)")
      ("weight_heuristic", po::value<float>(), "")
      ("weight_jerk", po::value<float>(), "")("weight_reverse", po::value<float>(), "")
      ("weight_gear", po::value<float>(), "")("weight_turn", po::value<float>(), "")
      ("search_timelimit", po::value<double>(), "ms")("max_expands", po::value<long>(), "")
      ("max_motions", po::value<int>(), "")("shuffle_seed", po::value<int>(), ">= 0: 打亂基元順序")
      ("batch", po::value<int>(), "每輪取出的節點數")("max_nodes", po::value<int>(), "")
      ("bins", po::value<int>(), "0 / 1")("bin_dv", po::value<float>(), "")("bin_dw", po::value<float>(), "")
      ("bin_neighbors", po::value<int>(), "")
      ("sdf_k_narrow", po::value<int>(), "0 = 不截斷")("sdf_k_open", po::value<int>(), "")
      ("sdf_d_narrow", po::value<float>(), "")("sdf_d_open", po::value<float>(), "")
      ("sdf_w_progress", po::value<float>(), "")("sdf_clearance_cap", po::value<float>(), "")
      ("jerk_junction", po::value<int>(), "1 = 搜尋代價加上基元接頭的 jerk (weight_jerk * |Δu|²/dt)")
      ("rest_rotate", po::value<int>(), "1 = 平移模式下, 靜止起步的基元套用時旋轉到節點朝向")
      ("topk_fallback", po::value<int>(), "1 = 截斷過的節點放回 open 再展開一次不截斷: 全部撞到的馬上, 其餘延後到一般 open 用完 (只有 --loop device)")
      ("collision", po::value(&collision), "box | sdf | hybrid")
      ("obs_grid", po::value<int>(), "1 = 方塊碰撞先用均勻格粗篩 (預設), 0 = 對全部方塊做 SAT (舊版)")
      ("topk_select", po::value<int>(), "1 = 截斷用 radix select (預設), 0 = 兩兩比較排名 (舊版)")
      ("conf_hash", po::value<int>(), "1 = 同一輪近鄰用雜湊格 (預設), 0 = 兩兩比較 (舊版)")
      ("resolve_block", po::value<int>(), "這輪候選數 <= 此值時決定插入只用一個 block (預設 2048), 0 = 整個 GPU (舊版)")
      ("eval_map", po::value(&eval_map),
       "warp (每條候選一個 warp, lane = 時間步) | thread (每條候選一個 thread) | g16 / g8 (每條候選 16 / 8 個 lane)")
      ("backend", po::value(&backend), "gpu (預設) | cpu (同一演算法的 CPU 版, E1)")
      ("threads", po::value<int>(), "--backend cpu 的 OpenMP 執行緒數 (預設 1)")
      ("loop", po::value(&loop), "device (預設, 整個搜尋在 GPU 上, 中間不回 CPU) | host (CPU 控制迴圈, 對照用)")
      ("resolve", po::value(&resolve), "parallel (預設) | serial (單一 thread 逐條決定插入; --loop host 一定是 serial)")
      ("sdf_resolution", po::value<float>(), "")("dense_step", po::value<float>(), "")
      ("verify_step", po::value<float>()->default_value(0.01f), "⑥ 驗證的移動間距")
      ("verbose", po::value<int>(), "");
  po::variables_map vm;
  try {
    po::store(po::parse_command_line(argc, argv, desc), vm);
    if (vm.count("help")) { std::cout << desc << std::endl; return 0; }
    po::notify(vm);
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n" << desc << std::endl;
    return 1;
  }

  Options opt;
  apply_preset(preset, opt);
#define SET(name, field) if (vm.count(#name)) opt.field = vm[#name].as<decltype(opt.field)>();
  SET(delta, delta) SET(alpha, alpha) SET(delta_factor_goal, delta_factor_goal)
  SET(cost_delta_factor, cost_delta_factor) SET(heuristic, heuristic) SET(connect_radius_h, connect_radius_h)
  SET(weight_heuristic, weight_heuristic) SET(weight_jerk, weight_jerk) SET(weight_reverse, weight_reverse)
  SET(weight_gear, weight_gear) SET(weight_turn, weight_turn) SET(search_timelimit, timelimit_ms)
  SET(max_expands, max_expands) SET(max_motions, max_motions) SET(shuffle_seed, shuffle_seed)
  SET(batch, batch) SET(max_nodes, max_nodes)
  SET(bin_dv, bin_dv) SET(bin_dw, bin_dw) SET(bin_neighbors, bin_neighbors) SET(sdf_k_narrow, sdf_k_narrow)
  SET(sdf_k_open, sdf_k_open) SET(sdf_d_narrow, sdf_d_narrow) SET(sdf_d_open, sdf_d_open)
  SET(sdf_w_progress, sdf_w_progress) SET(sdf_clearance_cap, sdf_clearance_cap)
  SET(sdf_resolution, sdf_resolution) SET(dense_step, dense_step) SET(verbose, verbose)
#undef SET
  if (vm.count("bins")) opt.bins = vm["bins"].as<int>() != 0;
  if (vm.count("heu_zero_vel")) opt.heu_zero_vel = vm["heu_zero_vel"].as<int>() != 0;
  if (vm.count("topk_select")) opt.topk_select = vm["topk_select"].as<int>();
  if (vm.count("conf_hash")) opt.conf_hash = vm["conf_hash"].as<int>();
  if (vm.count("resolve_block")) opt.resolve_block = vm["resolve_block"].as<int>();
  if (vm.count("obs_grid")) opt.obs_grid = vm["obs_grid"].as<int>();
  if (vm.count("topk_fallback")) opt.topk_fallback = vm["topk_fallback"].as<int>() != 0;
  if (vm.count("jerk_junction")) opt.jerk_junction = vm["jerk_junction"].as<int>() != 0;
  if (vm.count("rest_rotate")) opt.rest_rotate = vm["rest_rotate"].as<int>() != 0;
  if (vm.count("threads")) opt.threads = vm["threads"].as<int>();
  if (backend == "cpu") opt.backend = 1;
  else if (backend != "gpu") { std::cerr << "unknown --backend " << backend << std::endl; return 1; }
  if (!collision.empty()) {
    if (collision == "sdf") opt.collision = kCollisionSdf;
    else if (collision == "hybrid") opt.collision = kCollisionHybrid;
    else if (collision == "box") opt.collision = kCollisionBox;
    else { std::cerr << "unknown --collision " << collision << std::endl; return 1; }
  }
  if (!eval_map.empty()) {
    if (eval_map == "warp") opt.eval_map = 0;
    else if (eval_map == "thread") opt.eval_map = 1;
    else if (eval_map == "g16") opt.eval_map = 2;
    else if (eval_map == "g8") opt.eval_map = 3;
    else { std::cerr << "unknown --eval_map " << eval_map << std::endl; return 1; }
  }
  if (!loop.empty()) {
    if (loop == "device") opt.loop = 0;
    else if (loop == "host") opt.loop = 1;
    else { std::cerr << "unknown --loop " << loop << std::endl; return 1; }
  }
  if (!resolve.empty()) {
    if (resolve == "parallel") opt.resolve = 0;
    else if (resolve == "serial") opt.resolve = 1;
    else { std::cerr << "unknown --resolve " << resolve << std::endl; return 1; }
  }
  if (opt.loop == 1) opt.resolve = 1;
  if (opt.heuristic == 1 && heu_map_file.empty()) {
    std::cerr << "heuristic 1 (roadmap) needs --heu_map_file" << std::endl;
    return 1;
  }

  const double t0 = now_ms();
  const RobotParams rp = load_robot(models_base_path);
  const Map map = load_map(env_file);
  HeuMap heu;
  if (opt.heuristic == 1) heu = load_heu_map(heu_map_file);
  HostPrims hp;
  const Library lib = build_library(motions_file, rp, opt, &hp);
  const double t_load = now_ms() - t0;

  SearchResult res;
  if (opt.backend == 1) {
    CpuPlanner planner(lib, map, heu, rp, opt);
    res = planner.search();
  } else {
    GpuPlanner planner(lib, map, heu, rp, opt);
    res = planner.search();
  }
  const SearchStats &s = res.stats;

  HostTraj traj;
  bool verified = false;
  int first_bad = -1;
  double t_verify = 0;
  if (res.status == kSolved) {
    traj = reconstruct(res, hp, rp, map);
    std::vector<float> x, y, th;
    for (const auto &q : traj.x) { x.push_back(float(q[0])); y.push_back(float(q[1])); th.push_back(float(q[2])); }
    verified = gpu_verify(map, rp, x, y, th, vm["verify_step"].as<float>(), &first_bad, &t_verify);
    if (!out_file.empty()) write_traj_yaml(out_file, traj, env_file, models_base_path, rp.dt);
  }
  const double traj_cost = traj.u.size() * rp.dt;

  std::printf("gpu_dbastar %s | %s | cost %.2f (search %.3f) | search %.1f ms (sdf %.1f, upload %.1f) | "
              "expands %ld rounds %ld nodes %ld | cand %ld checked %ld free %ld | coarse verified %d\n",
              status_name(res.status), preset.c_str(), traj_cost, res.cost, s.t_search_ms, s.t_sdf_ms,
              s.t_upload_ms, s.expands, s.rounds, s.nodes, s.candidates, s.checked, s.collision_free,
              int(verified));

  if (!results_file.empty()) {
    std::ofstream o(results_file);
    o << "alg: gpu_dbastar\n";
    o << "preset: " << preset << "\n";
    o << "env_file: " << env_file << "\n";
    o << "motionsFile: " << motions_file << "\n";
    o << "models_base_path: " << models_base_path << "\n";
    o << "se2: " << int(rp.se2) << "\n";
    o << "options:\n"
      << "  delta: " << opt.delta << "\n  alpha: " << opt.alpha << "\n  batch: " << opt.batch
      << "\n  heuristic: " << opt.heuristic << "\n  heu_zero_vel: " << int(opt.heu_zero_vel)
      << "\n  bins: " << int(opt.bins)
      << "\n  bin_neighbors: " << opt.bin_neighbors << "\n  sdf_k_narrow: " << opt.sdf_k_narrow
      << "\n  sdf_k_open: " << opt.sdf_k_open << "\n  sdf_clearance_cap: " << opt.sdf_clearance_cap
      << "\n  topk_fallback: " << int(opt.topk_fallback) << "\n  jerk_junction: " << int(opt.jerk_junction)
      << "\n  rest_rotate: " << int(opt.rest_rotate)
      << "\n  backend: " << (opt.backend == 1 ? "cpu" : "gpu") << "\n  threads: " << opt.threads
      << "\n  collision: "
      << (opt.collision == kCollisionSdf ? "sdf" : opt.collision == kCollisionHybrid ? "hybrid" : "box")
      << "\n  eval_map: " << std::vector<std::string>{"warp", "thread", "g16", "g8"}[opt.eval_map]
      << "\n  obs_grid: " << opt.obs_grid << "\n  topk_select: " << opt.topk_select << "\n  conf_hash: " << opt.conf_hash << "\n  resolve_block: " << opt.resolve_block
      << "\n  loop: " << (opt.loop == 0 ? "device" : "host")
      << "\n  resolve: " << (opt.resolve == 0 ? "parallel" : "serial")
      << "\n  weight_jerk: " << opt.weight_jerk << "\n  weight_reverse: " << opt.weight_reverse
      << "\n  weight_gear: " << opt.weight_gear << "\n  weight_turn: " << opt.weight_turn
      << "\n  search_timelimit: " << opt.timelimit_ms << "\n";
    o << "status: " << status_name(res.status) << "\n";
    o << "solved: " << int(res.status == kSolved) << "\n";
    o << "cost: " << traj_cost << "\n";
    o << "cost_search: " << res.cost << "\n";
    o << "time_search: " << s.t_search_ms << "\n";
    o << "time_sdf: " << s.t_sdf_ms << "\n";
    o << "time_upload: " << s.t_upload_ms << "\n";
    o << "time_load: " << t_load << "\n";
    o << "time_verify: " << t_verify << "\n";
    o << "coarse_verified: " << int(verified) << "\n";
    o << "coarse_first_bad: " << first_bad << "\n";
    o << "num_primitives: " << lib.N << "\n";
    o << "disabled_primitives: " << lib.n_disabled << "\n";
    o << "data:\n"
      << "  expands: " << s.expands << "\n  rounds: " << s.rounds << "\n  nodes: " << s.nodes
      << "\n  candidates: " << s.candidates << "\n  checked: " << s.checked
      << "\n  checked_pad32: " << s.checked_pad32 << "\n  t_eval_kernel_ms: " << s.t_eval_kernel_ms
      << "\n  collision_free: " << s.collision_free << "\n  inserted: " << s.inserted
      << "\n  updated: " << s.updated << "\n  proposal_overflow: " << s.proposal_overflow
      << "\n  conflict_overflow: " << s.conflict_overflow << "\n  t_select_ms: " << s.t_select_ms
      << "\n  t_filter_ms: " << s.t_filter_ms << "\n  t_eval_ms: " << s.t_eval_ms
      << "\n  t_dedup_ms: " << s.t_dedup_ms << "\n  t_resolve_ms: " << s.t_resolve_ms
      << "\n  t_dold_ms: " << s.t_dold_ms << "\n  t_conf_ms: " << s.t_conf_ms << "\n  t_ins_ms: " << s.t_ins_ms
      << "\n  resolve_passes: " << s.resolve_passes << "\n  topk_fallbacks: " << s.topk_fallbacks << "\n  topk_deferred: " << s.topk_deferred << "\n";
  }
  return res.status == kSolved ? 0 : 2;
}
