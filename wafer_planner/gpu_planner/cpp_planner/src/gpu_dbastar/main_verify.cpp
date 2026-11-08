// gpu_verify: ⑥ 輸出前精確連續碰撞檢查 (GPU 版, 和 online/mppi_refine.py 的 verify_collision 相同的規則).
// 用法: gpu_verify --env_file E --models_base_path M traj1.yaml [traj2.yaml ...]
// 每個軌跡檔輸出一行: <檔名> <通過 0/1> <第一個出問題的區段 (-1 = 沒有)> <ms>
#include <boost/program_options.hpp>

#include <cstdio>
#include <iostream>

#include "host_io.hpp"
#include "planner.cuh"

namespace po = boost::program_options;
using namespace gdb;

int main(int argc, char **argv) {
  std::string env_file, models_base_path;
  std::vector<std::string> files;
  float step = 0.01f;
  po::options_description desc("gpu_verify");
  desc.add_options()("help", "")("env_file", po::value(&env_file)->required(), "")
      ("models_base_path", po::value(&models_base_path)->required(), "")
      ("step", po::value(&step), "車體任一點每次最多移動多少 (m)")
      ("traj", po::value(&files)->multitoken(), "");
  po::positional_options_description pos;
  pos.add("traj", -1);
  po::variables_map vm;
  try {
    po::store(po::command_line_parser(argc, argv).options(desc).positional(pos).run(), vm);
    if (vm.count("help")) { std::cout << desc << std::endl; return 0; }
    po::notify(vm);
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n" << desc << std::endl;
    return 1;
  }
  const RobotParams rp = load_robot(models_base_path);
  const Map map = load_map(env_file);
  int n_fail = 0;
  for (const auto &f : files) {
    std::vector<float> x, y, th;
    if (!read_traj_states(f, x, y, th)) {
      std::printf("%s -1 -1 0\n", f.c_str());
      continue;
    }
    int bad;
    double ms;
    const bool ok = gpu_verify(map, rp, x, y, th, step, &bad, &ms);
    n_fail += !ok;
    std::printf("%s %d %d %.3f\n", f.c_str(), int(ok), bad, ms);
  }
  return n_fail ? 2 : 0;
}
