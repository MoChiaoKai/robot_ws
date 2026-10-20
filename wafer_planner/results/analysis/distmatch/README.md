# distmatch 基元庫與 Jackal SE(2) 旋轉不變性（2026-10-20）

## 1. Jackal SE(2) 旋轉不變性

`jackal.yaml` 新增參數 `rotation_invariance`，預設為 `false`，所以原本的行為與既有結果都不會改變。設為 `true` 時：

| 函式 | 行為 |
|---|---|
| `get_offset_dim` | 3 |
| `offset(x)` | `(x, y, yaw)` |
| `canonical_state` | 把 x、y、yaw 歸零，只保留 v、w |
| `transform_state` / `transform_primitive` / `transform_primitive_last_state(_backward)` | 先把基元的 (x, y) 旋轉 yaw，再平移；狀態的 yaw 加上 offset 的 yaw 後 wrap |
| `canonical_primitive` | 基類新增的 virtual，預設不做事。Jackal 用它把基元轉到起點座標系 |
| `invariance_reuse_col_shape` | `false`。預先算好的碰撞形狀只能平移、不能旋轉，因此改為檢查轉換後的軌跡 |

改動的檔案：
- `dynobench/{include/dynobench/jackal.hpp, src/jackal.cpp, include/dynobench/robot_models_base.hpp}`
- `src/ompl/robots.cpp`：`load_motion_primitives_new` 載入基元時呼叫 `canonical_primitive`
- `src/motion_primitives/motion_primitives.cpp`：split 也呼叫 `canonical_primitive`

`gpu_planner/cpp_planner` 的對應副本同步了同樣的改動。GPU kernel 本來就會自己旋轉基元，所以不需要改。

驗證（barn5，long 庫，`rotation_invariance: true`）：
- DB-A* 在 N=100 與 N=250 都有解。
- 解軌跡在每段基元內的 (x, y) 動力學殘差為 0。唯一的不連續是基元接點的 (v, w) 跳躍，這和只有平移不變的模式相同。
- Crocoddyl 後優化結果皆可行。
- iDb-A*（含 `add_primitives_opt`）也成功：90 s 內得到 2 個可行解。

注意：
- 開啟 SE(2) 後，每條基元在任何航向都可套用，分支數會暴增。N=1000 時每次展開約有 217 個後繼，60 s 內只展開了 397 個節點。因此 SE(2) 模式適合 N≈100 到 250 的小庫，或者搭配 `--limit_branching_factor` 使用。
- `tdbastar.hpp:194` 的 backward 路徑寫死了 `head(2)`，`dbrrt` 用 `-offset` 當作反轉換。這兩處都沒有支援 SE(2)；Jackal 目前也沒有用到它們。

## 2. 分佈匹配庫 `primitives/distmatch/`（現有 long / short / mixed 未動）

一鍵重現：`bash scripts/distmatch/generate_distmatch_primitives.sh`

| 步驟 | 腳本 | 內容 |
|---|---|---|
| 0 | `train_solutions.py` | 從 297 張訓練 world 隨機抽 40 張，**排除 0/4/5**。以 make_barn_env 的 grid frame 建環境，跑 DB-A*（mixed 3000）加 Crocoddyl。24 張得到可行解，共 3250 個狀態，中位數 \|v\|=0.37、\|w\|=0.38 |
| 1 | `sample_pairs.py` | 抽 16000 對起終點，分三類（見下方說明）。所有起點都轉到隨機 yaw |
| 2 | `main_primitives` mode 0 / 1 | 新增 `--start_goal_file`，讀入給定的起終點對再優化。10 個 chunk 平行，15995 對成功 |
| 3 | mode 4 → mode 2 | 合併後 split（min 6、max 40、最多 3 段），得到 29718 段 |
| 4 | `postprocess.py canon/filter` → mode 12 → mode 3 | 先轉成起點座標系的標準形式，再做碰撞過濾（見下方說明），保留 25722 條。之後在 SE(2) 標準形式下排序（farthest-point）。mode 12 `yamltobin` 是新實作的 |
| 5 | `postprocess.py rerotate` → mode 4 | 每條基元轉到隨機起始 yaw，然後切出 N = 500、1000、3000、5000、8000、10000 |

步驟 1 的三類起終點對：
- 40% 直接截取訓練解的片段。
- 45% 合成：起點 (v, w) 從經驗分佈重抽樣；終點速度與起點同號，終點位姿由 v、w 線性漸變的 rollout 得到再加擾動，因此終點的位移方向會和速度方向一致。
- 15% 靜止：靜止起點、靜止終點，或兩端都靜止（原地轉向或短距離移動）。

步驟 4 的碰撞過濾：
- 把基元以 SE(2) 方式擺到訓練地圖解所經過的 600 個位姿上。
- 在 10% 以下的擺放中不碰撞的基元會被丟掉。
- 只使用訓練地圖。

最終庫的檢查：
- 動力學殘差 ≤ 2e-5。
- 最大 \|v·w\| 為 5.83，低於上限 5.886。
- 狀態與控制量都在邊界內。
- 前 N 條確實就是排序後的前 N 條。

## 3. 比較

比較的設定：
- 分析腳本是 `analyze_prims_v3.py` 與 `map_relevance_v3.py`，新增了 `--libs`、`--n`、`--se2`、`--out` 選項。
- 預設參數下，`analyze_prims_v3.py` 與原本的 v3 結果完全相同（267 個欄位都一致）。
- `map_relevance_v3.py` 改為讓每個庫使用同一組經過狀態，所以數字和舊的 v3 會有些微差異。
- 結果放在 `compare/`。

### 3.1 前 1000 條（N=1000），只有平移不變

| | long | short | mixed | distmatch |
|---|---|---|---|---|
| 起點 \|v\| / \|w\| 中位數 | 0.92 / 1.84 | 0.83 / 1.69 | 0.89 / 1.76 | **0.54 / 0.90** |
| 換檔比例 | 0.93 | 0.97 | 0.95 | **0.52** |
| 三張測試地圖上從未可用 | 0.285 | 0.151 | 0.227 | **0.037** |
| 每個經過狀態可用的基元數（barn0 / 4 / 5） | 7.7 / 4.1 / 12.3 | 14.5 / 10.3 / 18.1 | 11.2 / 7.2 / 15.1 | **21.6 / 13.1 / 29.7** |
| 規劃器冗餘（r=0.4 去重後保留） | 998 | 906 | 973 | 968 |
| 時長中位數 [s] / 位移中位數 [m] | 2.5 / 0.67 | 2.0 / 0.27 | 2.0 / 0.36 | 1.2 / 0.78 |

N=10000 時，distmatch 的換檔比例降到 0.29，從未可用降到 0.011（long 為 0.295），可用數是 long 的 3.3 到 5.4 倍。BARN 測試解的目標分佈是中位數 \|v\| 0.38、\|w\| 0.56；distmatch 的起點分佈已經往這個方向移動，但還沒有完全對上。

### 3.2 代價

分佈集中也有代價。N=10000 時，distmatch 在 r=0.4 去重後只剩 4245 條，long 有 9741 條。在 SE(2) 模式下只剩 1366 條，和 short 的 1397 條相當。所以 SE(2) 模式下 10000 條大多是冗餘的，1000 到 3000 條就足夠。

### 3.3 前綴排序的效果

`compare/prefix_vs_random.txt` 比較前 N 條與同庫中隨機 N 條的覆蓋程度：
- long / short / mixed 的前綴和隨機抽的完全一樣，證實這些庫沒有排序。
- distmatch 排序後，**p90 覆蓋距離**較好：N=1000 時 0.383，隨機為 0.434；N=3000 時 0.258，隨機為 0.314。
- 但**中位數**較差：N=1000 時 0.291，隨機為 0.255。這是 farthest-point 排序的取捨：優先覆蓋尾端，犧牲了密集區域。

### 3.4 小型 DB-A* benchmark

測試地圖只用於評估。每個設定只跑 1 次，時間上限 60 s，所以結果雜訊大。

- **平移模式，N=500/1000**（`bench_smoke/`）：
  - distmatch：6/6 有原始解，5/6 可行，代價中位數約 8.8。
  - long：6/6 可行，代價約 10.6。
  - mixed：6/6 可行，代價約 17.6。
- **SE(2) 模式，N=100/250**（`bench_smoke_se2_small/`）：
  - distmatch N=100：3/3 可行，2 到 7 s。
  - long N=100：3/3 可行，5 到 15 s。
  - mixed N=100：2/3 可行。
- **SE(2) 模式，N=500/1000**：幾乎全部逾時，原因是上面提到的分支數暴增。

要下結論，需要用 `run_benchmark_fair.py` 跑多次重複。
