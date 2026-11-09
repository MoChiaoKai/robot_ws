# GPU db-A*（`gpu_dbastar`）與 GPU 輸出前驗證（`gpu_verify`）

把 `docs/Architecture_Current.md` 的 ④ 粗略路線搜尋和 ⑥ 輸出前驗證整個搬到 GPU 上，精修（軌跡最佳化）不在範圍內。
開發用 GPU：GTX 1060（sm_61、CUDA 11.5）。

## 檔案

| 檔案 | 內容 |
|---|---|
| `common.hpp` | 主機與 GPU 共用的資料結構：選項、基元庫（SoA）、地圖、roadmap、結果 |
| `host_io.hpp/.cpp` | 主機端：讀模型 / 地圖 / 基元庫 / roadmap，把基元庫轉成 SoA 並預先算好和位置無關的項；重建解軌跡並寫成 dynoplan 格式 |
| `planner.cuh/.cu` | GPU：建 SDF、搜尋的所有 kernel、主迴圈、⑥ 驗證 |
| `main.cpp` | `gpu_dbastar` 指令（選項名稱和 `main_dbastar` 相同） |
| `main_verify.cpp` | `gpu_verify` 指令（⑥ 驗證任意軌跡檔） |

建置：`cd ../../build && make gpu_dbastar gpu_verify`（目標定義在 `CMakeLists.txt` 最後）。

## 五個部分從 CPU 到 GPU 的改變

| 部分 | CPU（dynoplan） | GPU |
|---|---|---|
| 基元 | 每條一個物件（`std::vector<Eigen::VectorXd>`，長度不一）+ nigh KD-tree + 每條一棵 FCL AABB 樹 | **AoS → SoA**：每個欄位一個 float32 陣列，每條補齊到 L 個狀態、同一條連續存放；和位置無關的 cost（∫jerk²、倒車、轉角、換檔）與 v / ω / 側滑檢查在載入時先算好；Lipschitz 用的密集取樣與弧長；(v, ω) 分桶 |
| 地圖 | FCL 碰撞物件 + AABB 樹；roadmap 存在 nigh KD-tree | **FCL 碰撞物件 → 障礙方塊的 SoA 陣列**（中心、半寬、半高），放常數記憶體（≤ 3000 個）；SDF 在 GPU 上算（每格一個 thread），放 texture memory（硬體雙線性插值）；roadmap 節點攤平成陣列 |
| 展開 | 對候選的 for 迴圈 | (1) 每個 thread 篩一條基元（取代 KD-tree，可選分桶與碰撞前截斷）；(2) 每個 warp 檢查一條候選，lane = 時間步（方塊碰撞）或路徑片段（Lipschitz SDF），`__any_sync` 合併；中途終點用 `__ballot_sync`；roadmap 啟發函數由 32 個 lane 分工再用 `__shfl_xor_sync` 取最小 |
| 搜尋 | boost 二元堆積 + 指標串起來的節點 | 事先配置的節點陣列（SoA，父節點存編號）；open list = 節點上的旗標，每輪依 (f 小, g 大, 編號小) **取前 batch 個**一起展開（batch = 1 就是原本的 A*）。**整個搜尋在一個常駐 kernel 裡跑完**（`k_search`，cooperative launch，階段之間 `grid.sync()`），中間不回 CPU；取前 batch 個 = 每個 warp 留前 32 名再合併（不必全部排序）；回溯也在 GPU 上 |
| 去重 | 邊搜尋邊插入的 nigh KD-tree 半徑查詢 | 空間雜湊格（(x, y, θ) 分格，格寬 = 半徑，查 27 格）做**精確**半徑查詢；同一輪的新節點**平行**決定插入哪些（一回合一回合：排在前面的近鄰都決定了就能決定自己），結果和 CPU 逐條插入相同；搶著更新同一個節點時用 64 位元 `atomicMin`（g 的位元 + 順序）只留 g 最小的 |

⑥ 驗證：每個插值位姿一個 thread，車體長方形對障礙方塊（SAT），車體任一點每次移動 ≤ 1 cm，`atomicMin` 找第一個出問題的區段。

## 搜尋迴圈：全 GPU（`--loop device`，預設）

流程圖：`docs/figures/gpu_dbastar_flow_allgpu.html`。

- 每次查詢只和 CPU 交換兩次：
  1. 起點、終點進去（節點陣列歸零、放入起點）；
  2. 搜尋結束後一次拷回狀態、統計和解路徑。
- 每一輪的階段：
  - S1：上一輪收尾，每個 warp / block 選前 32 名。
  - S2：block 0 合併，取前 batch 個，檢查停止條件。
  - S3：篩候選。
  - S4：檢查候選。
  - S5：和舊節點去重。
  - S6：同輪近鄰。
  - S7：決定插入。
  - S8：更新舊節點、插入新節點。
- 階段之間用 `grid.sync()`（GTX 1060 上約 1 µs）。
- 計數器放在 GPU 記憶體，兩份輪流用。每個 thread 自己讀，停止條件也一樣，所以全部 thread 一起離開迴圈。
- 常駐 kernel 的 block 數 = 每個 SM 放得下的數量 × SM 數。
  - `__launch_bounds__(256, GDB_SEARCH_MIN_BLOCKS)` 把暫存器限制在 48 個，每個 SM 放 5 個 block（GTX 1060 上 50 個 block）。
  - 1 / 3 / 4 / 5 / 6 都試過，5 最平均。暫存器沒限制時（約 110 個），每個 SM 只放得下 2 個 block，檢查和去重反而比舊版慢。
- `--batch` 要 ≤ 32，因為選節點是用一個 warp 的 32 個 lane 排序。
- `--loop host`：舊版，CPU 控制迴圈。
  - 每輪讀回 5 次計數器，再決定下一個 kernel 要開多大；選節點用 CUB 全部排序；回溯在 CPU。
  - 留著做對照，結果完全相同。
- `--resolve serial`：決定插入改回單一 thread 逐條處理，只有 `--loop device` 能選；`--loop host` 一定是 serial。
  - 平行版（預設）每輪約 2–3 回合。結果和逐條處理完全相同，只有統計值 `updated` 的定義不同：平行版每個被更新的新節點算一次。
  - 在 SE(2) δ0.6 N500 barn0 上，逐條處理佔 GPU 時間 58%：69.7 ms，平行後 1.2 ms。
- 一致性：
  - `--loop host` 和 `--loop device`（parallel / serial）在 9 組設定 × 3 張圖上，展開數、節點數、cost、粗略軌跡都相同。
  - BARN 260 張的比對在 `run_c.log` 那一批。
- 結果檔多了：
  - `t_resolve_ms`：決定插入的時間，是 `t_dedup_ms` 的一部分；
  - `resolve_passes`：平行決定的總回合數。
- `--loop device` 時，各段時間是控制 thread 在 `grid.sync()` 之後用 GPU 計時器量的：
  - `t_select_ms` = S1–S2，`t_filter_ms` = S3，`t_eval_ms` = `t_eval_kernel_ms` = S4，`t_dedup_ms` = S5–S8。

## 預設組合與開關

| 選項 | `--preset doc`（預設，照架構文件） | `--preset cpu`（和目前 CPU 基準相同） |
|---|---|---|
| 平移 / SE(2) | 由 `--models_base_path` 的 `rotation_invariance` 決定；文件用 `data/models_se2` + `distmatch_quota_se2_b0` | `data/models` + `distmatch_quota_b0` |
| `--bins` / `--bin_neighbors` | 1 / 0（只取同一個 (v, ω) 格，格寬同 quota 庫 0.4 × 0.8） | 0 |
| `--sdf_k_narrow` / `--sdf_k_open` | 32 / 8（`--sdf_clearance_cap 0`：只看往終點的進展） | 0（不截斷） |
| `--collision` | `sdf`（兩個圓 + Lipschitz 跳躍） | `box`（車體方塊只查狀態點，= FCL） |
| 品質懲罰 `--weight_jerk / reverse / gear / turn` | 0.2 / 2 / 2 / 0.3 | 0.05 / 0 / 0 / 0 |
| `--heuristic` | 0（到終點的時間下界） | 1（roadmap，需要 `--heu_map_file`） |
| `--batch` | 32 | 1 |

其他開關：
- `--collision hybrid`：先用 SDF，沒過的再用車體方塊判一次。兩個圓比車體大（前後各多約 12 cm、兩側各多約 3.5 cm），單用 `sdf` 會把貼牆但沒撞的位姿判成碰撞（BARN 260 張裡有 11 張的起點就是這樣）。
- `--heu_zero_vel 1`：roadmap 查詢時把 v、ω 當 0。dynoplan 的 `Heu_roadmap` 本來想這樣做，但 Jackal 沒有實作 `set_0_velocity`（基底類別什麼都不做），所以 CPU 版實際上是帶著速度查；預設和 CPU 版一致。
- `--shuffle_seed`：載入後打亂基元順序（同一輪的候選依編號處理）。
- `--eval_map thread`：消融用。碰撞檢查改成一個 thread 一條候選，也就是 `GPU_Architecture.md` 原本「每桶 32、一個 lane 一條基元」的設計。搜尋結果相同，但慢 4～18 倍，見 `results/analysis/gpu_dbastar/README.md` 4.1 節。預設 `warp`：一個 warp 一條候選，lane = 時間步。
- 結果檔另外記錄 `t_eval_kernel_ms`（只算碰撞檢查 kernel）和 `checked_pad32`（每個節點的候選數補到 32 的倍數後的 lane 數）。
- 除錯（只有 `--loop host`）：環境變數 `GDB_TRACE=<檔>` 記錄每次取出的節點；格式和 `src/dbastar` 那份 CPU 程式的 `DBASTAR_TRACE` 相同（那份另有 `DBASTAR_SORT_IDX=1` 讓候選依編號處理），可以逐步對照。

## 和 CPU 版的一致性

在候選順序相同（CPU 用 `DBASTAR_SORT_IDX=1`）、`--preset cpu --batch 1` 時，逐步比對 260 張 barn_test：
- 257 張每一次取出的節點（狀態、g、h）都相同。
- 另外 3 張是 roadmap 點剛好落在查詢半徑邊界、float 和 double 判斷不同；這 3 張的展開數和最後 cost 仍然相同。
- 260 張的展開數與 cost 全部相同。

實驗結果見 `results/analysis/gpu_dbastar/README.md`。
