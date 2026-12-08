// 主機端: 讀模型 / 地圖 / 基元庫 / roadmap, 把基元庫轉成 SoA, 重建解軌跡並寫成 dynoplan 格式.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "common.hpp"

namespace gdb {

// 原始 (double) 基元, 只留在主機端給重建軌跡用 (SE(2) 模式下已轉成標準形式)
struct HostPrims {
  std::vector<std::vector<std::array<double, 5>>> x;
  std::vector<std::vector<std::array<double, 2>>> u;
  std::vector<uint8_t> rot;   // 同 Library::rot
};

struct HostTraj {
  std::vector<std::array<double, 5>> x;
  std::vector<std::array<double, 2>> u;
};

RobotParams load_robot(const std::string &models_base_path);
Map load_map(const std::string &env_file);
HeuMap load_heu_map(const std::string &file);
Library build_library(const std::string &motions_file, const RobotParams &rp, const Options &opt,
                      HostPrims *hp);

// 和 dynoplan from_solution_to_yaml_and_traj 相同的接法
HostTraj reconstruct(const SearchResult &res, const HostPrims &hp, const RobotParams &rp, const Map &map);

// 用 dynobench 寫成和 CPU 版相同的軌跡 yaml (含可行性欄位)
void write_traj_yaml(const std::string &file, const HostTraj &t, const std::string &env_file,
                     const std::string &models_base_path, double dt);

// 讀軌跡檔的狀態 (頂層 states, 或 result[0].states)
bool read_traj_states(const std::string &file, std::vector<float> &x, std::vector<float> &y,
                      std::vector<float> &th);

}  // namespace gdb
