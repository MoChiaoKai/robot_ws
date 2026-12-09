// GPU db-A*: 主機與裝置共用的資料結構 (不含 Eigen / dynobench, 讓 .cu 檔可以直接引用).
//
// 架構對應 docs/Architecture_Current.md ④ 與 ⑥:
//   基元   AoS -> SoA (每個欄位一個陣列, 每條補齊到 L 個狀態, 同一條連續存放, float32)
//   地圖   障礙方塊 SoA 陣列放常數記憶體; 距離場 (SDF) 放 texture memory
//   展開   每個 thread 篩一條基元 -> 每個 warp 檢查一條候選 (lane = 時間步 / 路徑片段)
//   搜尋   每輪從 open list 取 f 最小的 batch 個節點 (batch = 1 就是原本的 A*);
//          預設整個搜尋在一個常駐 kernel 裡跑完 (--loop device), 中間不回 CPU
//   去重   空間雜湊格做精確半徑查詢; 同一輪的新節點依固定順序處理; 舊節點用 64 位元 atomicMin 更新
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gdb {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

// Jackal 模型參數 (data/models*/jackal.yaml)
struct RobotParams {
  float dt = 0.1f;
  float v_max = 2.f, v_min = -2.f, w_max = 4.f;
  float mu_g = 0.6f * 9.81f;
  float half_len = 0.254f, half_wid = 0.215f;   // 車體長方形半長、半寬
  float wd[4] = {1.f, 0.5f, 0.2f, 0.2f};        // Jackal 距離權重: 位置、航向、v、ω
  bool se2 = false;                             // rotation_invariance (SE(2) 模式)
};

// box: 車體長方形只查狀態點 (= CPU 的 FCL); sdf: 兩個圓 + Lipschitz 跳躍 (文件);
// hybrid: 先用 sdf, 沒過的再用 box 判一次 (圓比車體大, 單用 sdf 會把貼牆但沒撞的判成碰撞)
enum Collision { kCollisionBox = 0, kCollisionSdf = 1, kCollisionHybrid = 2 };

struct Options {
  // db-A* (和 dynoplan Options_dbastar 同名同義)
  float delta = 0.8f, alpha = 0.5f;
  float delta_factor_goal = 1.f, cost_delta_factor = 1.f;
  int heuristic = 0;               // 0: lower_bound_time 到終點 (文件), 1: roadmap (heu_map_file)
  float connect_radius_h = 0.5f;
  // roadmap 查詢半徑內的點時, 是否把節點的 v, ω 當成 0. dynoplan 的 Heu_roadmap 想歸零, 但 Jackal 沒有實作
  // set_0_velocity (基底類別什麼都不做), 所以 CPU 版實際上是帶著速度查; 預設和 CPU 版一致.
  bool heu_zero_vel = false;
  float weight_heuristic = 1.f;
  float weight_jerk = 0.f, weight_reverse = 0.f, weight_gear = 0.f, weight_turn = 0.f;
  // 12-08 接頭 jerk: 1 = 搜尋代價另加「父節點那條基元最後一步的動作 -> 這條第一步的動作」的跳動
  //       weight_jerk * |Δu|² / dt (和基元內部 ∫jerk² dt 同單位, 同一個權重). 起點節點沒有前一個動作, 不算.
  bool jerk_junction = false;
  // 12-08 靜止起步的基元可旋轉: 平移模式下, 起點 |v|,|ω| <= rest_eps 的基元存成標準形式 (起點 (0,0,0)),
  //       套用時轉到節點朝向 (動力學對 SE(2) 不變). 不用加基元, 每個朝向都有原地轉 / 倒退可用.
  bool rest_rotate = false;
  double rest_eps = 1e-3;
  // 12-08 E1: 0 = GPU (planner.cu), 1 = CPU 版同一演算法 (cpu_planner.cpp); threads = CPU 版的 OpenMP 執行緒數
  int backend = 0;
  int threads = 1;
  double timelimit_ms = 120000.;
  long max_expands = 1000000;
  int max_motions = 1 << 30;
  int shuffle_seed = -1;           // >= 0: 載入後打亂基元順序

  // GPU 搜尋
  int batch = 32;                  // 每輪取出的節點數
  int max_nodes = 1 << 21;         // 節點陣列容量

  // 分桶 (quota 庫的 (v, ω) 格)
  bool bins = false;
  float bin_dv = 0.4f, bin_dw = 0.8f;
  int bin_neighbors = 0;

  // 碰撞檢查前截斷 (sdf_k_narrow = 0 代表不截斷)
  int sdf_k_narrow = 0, sdf_k_open = 0;
  float sdf_d_narrow = 0.3f, sdf_d_open = 0.8f;
  float sdf_w_progress = 1.f, sdf_clearance_cap = 1.f;
  // 12-06 有退路的截斷 (只有 --loop device): 截斷過的節點放回 open, 下次取出時不截斷 (檢查全部候選).
  //   留下的 K 條全部撞到 -> 照原本的 f 馬上重新展開; 否則延後 (f + 1e6): 一般 open 節點都用完才展開.
  //   所以正常找得到路時行為不變, 而宣告 EMPTY_QUEUE 前每條被截掉的候選都會檢查到 (完備). LD-90 起點卡死時發現的.
  bool topk_fallback = false;

  // 碰撞
  int collision = kCollisionBox;
  float sdf_resolution = 0.02f;
  float circle_offset = 0.127f, circle_radius = 0.25f;   // 車體用兩個圓覆蓋
  float dense_step = 0.01f;                              // Lipschitz 檢查的路徑取樣間距
  // 碰撞檢查的平行方式: 0 = 每條候選一個 warp (lane = 時間步, 每桶幾條都不浪費 lane);
  // 1 = 每條候選一個 thread (一個 warp 同時檢查 32 條, 即「每桶 32 條、一個 lane 一條基元」的設計);
  // 2 / 3 = 每條候選 16 / 8 個 lane (一個 warp 放 2 / 4 條; 基元多半比 32 步短, 減少空 lane)
  int eval_map = 0;
  // 搜尋迴圈: 0 = device (預設, 整個搜尋一個常駐 kernel, 階段之間 grid.sync, 中間不回 CPU; 需要 batch <= 32);
  // 1 = host (舊版: CPU 控制迴圈, 每輪讀回幾個計數器再決定下一個 kernel 的大小; 對照用, 結果相同)
  int loop = 0;
  // 決定同一輪哪些新節點插入: 0 = parallel (預設, 一回合一回合平行決定, 結果和逐條相同; 只有 --loop device),
  // 1 = serial (單一 thread 依編號逐條處理; --loop host 一定是這個)
  int resolve = 0;
  // 12-08 方塊碰撞的粗篩 (GPU): 1 = 障礙方塊放進 0.25 m 均勻格, 每個狀態只做附近方塊的 SAT (同 --backend cpu, 結果不變);
  // 0 = 舊版, 每個狀態對全部方塊做 SAT
  int obs_grid = 1;
  // 12-09 GPU 演算法複雜度和 CPU 版對齊 (結果不變): topk_select 1 = 截斷用 radix select 找第 K 名 (O(n), 同 CPU 的 nth_element),
  // 0 = 舊版兩兩比較排名 (O(n^2)); conf_hash 1 = 同一輪新節點之間的近鄰用雜湊格查 (同 CPU), 0 = 舊版兩兩比較 (O(E^2), 只有 --loop device 有新版)
  int topk_select = 1;
  int conf_hash = 1;
  // 12-09 決定插入: 這輪候選數 E <= resolve_block 時只由一個 block 做 (回合之間用 __syncthreads, 不用 grid.sync); 0 = 一律整個 GPU (舊版)
  int resolve_block = 2048;

  int verbose = 0;
};

// 基元庫 (SoA). 狀態陣列為 [N * L], 第 p 條第 t 步在 p * L + t.
struct Library {
  int N = 0, L = 0;
  int n_disabled = 0;                   // 狀態超出 v / ω / 側滑限制而停用的基元數
  std::vector<int> len;                 // 每條的狀態數
  std::vector<uint8_t> enabled;
  std::vector<uint8_t> rot;             // 1 = 套用時旋轉到節點朝向 (SE(2) 模式全部, 或 --rest_rotate 的靜止起步基元)
  std::vector<float> sx, sy, sth, sv, sw;
  // 依「最後使用的狀態 t」累加的 cost 項 (t = len - 1 是整條, 中途到終點時是中間的 t)
  std::vector<float> jerk, rev, turn;   // ∫jerk² (動作數 t)、倒車距離、轉角
  std::vector<float> ua, ub;            // 進入狀態 t 的動作 u[t-1] (t >= 1; t = 0 填 0), 接頭 jerk 用
  std::vector<int> gint;                // 狀態 0..t 之間的換檔次數 (不含與父節點)
  std::vector<int> fs_idx, fs_sign;     // 第一個 |v| > 0.05 的狀態與其方向 (-1 / 0 代表沒有)
  std::vector<float> start_th, start_v, start_w;
  // Lipschitz SDF 檢查用的密集取樣 (CSR): 第 p 條在 [doff[p], doff[p + 1])
  std::vector<int> doff;
  std::vector<float> dx, dy, dth, arc0, arc1;
  // 分桶: 格 (iv, iw) -> bin_items[bin_start[b] .. + bin_count[b]]
  int bin_iv0 = 0, bin_niv = 0, bin_iw0 = 0, bin_niw = 0;
  std::vector<int> bin_start, bin_count, bin_items;
};

struct Map {
  float lo[2] = {0, 0}, hi[2] = {0, 0};
  float start[5] = {0}, goal[5] = {0};
  std::vector<float> ocx, ocy, ohx, ohy;   // 障礙方塊: 中心、半寬、半高
};

struct HeuMap {   // roadmap 啟發函數 (dynoplan heu_map 檔)
  std::vector<float> x, y, th, v, w, d;
};

enum Status { kSolved = 0, kEmptyQueue = 1, kMaxTime = 2, kMaxExpands = 3, kNodePoolFull = 4 };
inline const char *status_name(int s) {
  static const char *names[] = {"SOLVED", "EMPTY_QUEUE", "MAX_TIME", "MAX_EXPANDS", "NODE_POOL_FULL"};
  return names[s];
}

struct PathEdge {        // 解路徑上的一個節點 (第 0 個是起點)
  float state[5];
  int prim = -1;          // 從上一個節點到這裡用的基元
  int inter = -1;         // 中途到終點時用到第幾個狀態 (-1 = 整條)
};

struct SearchStats {
  long expands = 0, rounds = 0, nodes = 0;
  long candidates = 0;        // 通過接點檢查 (與分桶) 的候選
  long checked = 0;           // 截斷後實際做碰撞檢查的候選
  long checked_pad32 = 0;     // 每個節點的候選數補到 32 的倍數 (一個 warp 只做同一個節點) 時要開的 lane 數
  long collision_free = 0;    // 通過碰撞與邊界檢查的
  long inserted = 0, updated = 0, proposal_overflow = 0, conflict_overflow = 0;
  double t_sdf_ms = 0, t_upload_ms = 0, t_search_ms = 0;
  double t_select_ms = 0, t_filter_ms = 0, t_eval_ms = 0, t_dedup_ms = 0;
  double t_eval_kernel_ms = 0;   // 只算碰撞檢查 kernel (k_eval / k_eval_thread)
  double t_resolve_ms = 0;       // 去重裡「決定哪些新節點插入」那一步 (t_dedup_ms 的一部分)
  long resolve_passes = 0;       // 平行決定插入的回合數 (所有輪加總)
  double t_dold_ms = 0, t_conf_ms = 0, t_ins_ms = 0;   // GPU 去重的細項: 和舊節點去重 / 同一輪近鄰 / 更新舊節點 + 插入 (+ t_resolve_ms = t_dedup_ms)
  long topk_fallbacks = 0;       // 有退路的截斷: 留下的全部撞到, 馬上重新展開 (不截斷) 的次數
  long topk_deferred = 0;        // 有退路的截斷: 延後節點真的被取出展開的次數 (一般 open 節點用完之後)
};

struct SearchResult {
  int status = kEmptyQueue;
  float cost = 0;               // 終點節點的 g
  std::vector<PathEdge> path;   // 起點 -> 終點
  SearchStats stats;
};

}  // namespace gdb
