// 12-08 E1 消融: 和 GPU db-A* (planner.cu, --loop device) 同一個演算法的 CPU 版 (1 執行緒 / OpenMP 多執行緒).
// 每輪的語意逐步照 k_search: 取出 f 最小的 batch 個節點 -> 篩候選 (分桶、接點距離、碰撞前截斷)
// -> 檢查候選 (邊界 + 車體方塊、中途終點、h、g) -> 有退路的截斷 -> 和舊節點去重 -> 同一輪新節點之間的近鄰
// -> 依固定順序決定插入 (逐條) -> 更新舊節點、插入新節點.
// 只有資料結構換成 CPU 上合理的寫法, 結果不變: open list 用 binary heap (懶刪除), 障礙方塊用均勻格做粗篩
// (再用同一個 SAT 精確判斷), 碰撞一撞到就停, 同一輪近鄰用雜湊格查 (GPU 是兩兩比較), 截斷用部分排序.
// 只支援 --collision box (主設定).
#pragma once

#include "common.hpp"

namespace gdb {

class CpuPlanner {
public:
  CpuPlanner(const Library &lib, const Map &map, const HeuMap &heu, const RobotParams &rp, const Options &opt);
  ~CpuPlanner();
  CpuPlanner(const CpuPlanner &) = delete;
  CpuPlanner &operator=(const CpuPlanner &) = delete;

  SearchResult search();
  double sdf_ms() const;
  double upload_ms() const;

private:
  struct Impl;
  Impl *impl_;
};

}  // namespace gdb
