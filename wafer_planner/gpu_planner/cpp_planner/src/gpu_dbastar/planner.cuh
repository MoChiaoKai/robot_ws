// GPU db-A* 與輸出前驗證的對外介面 (實作在 planner.cu).
#pragma once

#include "common.hpp"

namespace gdb {

class GpuPlanner {
public:
  // 上傳基元庫、地圖、roadmap, 並在 GPU 上建距離場 (SDF).
  GpuPlanner(const Library &lib, const Map &map, const HeuMap &heu, const RobotParams &rp,
             const Options &opt);
  ~GpuPlanner();
  GpuPlanner(const GpuPlanner &) = delete;
  GpuPlanner &operator=(const GpuPlanner &) = delete;

  SearchResult search();
  double sdf_ms() const;
  double upload_ms() const;

private:
  struct Impl;
  Impl *impl_;
  SearchResult search_device();   // --loop device (全 GPU); --loop host 在 search() 裡
};

// ⑥ 精確連續碰撞檢查: 狀態之間線性插值, 車體任一點每次移動 <= step;
// 每個插值位姿檢查車體中心在地圖內、車體長方形不碰障礙方塊 (SAT).
// 回傳是否通過; first_bad = 第一個出問題的區段索引 (通過時為 -1).
bool gpu_verify(const Map &map, const RobotParams &rp, const std::vector<float> &x,
                const std::vector<float> &y, const std::vector<float> &th, float step,
                int *first_bad, double *ms = nullptr);

}  // namespace gdb
