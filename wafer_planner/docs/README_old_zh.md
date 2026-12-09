# wafer_planner：晶圓廠搬運機器人規劃

**目標**：快、品質好、符合物理約束的路徑規劃。

**流程**：GPU db-A* / iDb-A* 找出粗略路線 → MPPI（以 jerk 為控制量）精修 → 精確碰撞驗證。

**約束**：無碰撞、側滑 |v·ω| ≤ μg、jerk 上限、不倒車。

**架構說明**：[docs/Architecture_Current.md](docs/Architecture_Current.md)

**目前狀態**：CPU 原型已驗證；GPU 移植是下一步。

## 目錄

```
robot_ws/
├── wafer_planner/                 # 本專案
│   ├── offline/                   # 離線建庫
│   │   ├── distmatch/             #   依環境分佈生成基元（generate_distmatch_primitives.sh）
│   │   ├── binning/               #   GPU 分桶基元庫（build_binned_libs.py）
│   │   ├── ablation/              #   消融用的建庫腳本、依分佈重抽樣
│   │   └── uniform/               #   舊的均勻隨機基元生成（對照組）
│   ├── online/
│   │   └── mppi_refine.py         # MPPI 精修 + 安全濾波 + 精確碰撞驗證
│   ├── experiments/
│   │   ├── run_benchmark.py       # barn0/4/5 規劃 benchmark（DB-A* / iDb-A*）
│   │   ├── analyze_benchmark.py   # benchmark 統計報告
│   │   └── compare_refiners.py    # 同一條粗略路線：MPPI vs Crocoddyl
│   ├── analysis/                  # 基元庫統計、可用性、分桶覆蓋率、SDF 碰撞檢查評估
│   ├── tools/                     # BARN 地圖轉換、動力學驗證
│   ├── legacy/                    # 側滑約束改版前的舊腳本（備查，不保證能執行）
│   ├── gpu_planner/               # GPU 規劃器（dynoplan 的 fork + gpu_search.cu）
│   ├── data/
│   │   ├── primitives/            # 所有基元庫（見下表）
│   │   ├── envs/jackal/           # barn0 / barn4 / barn5 測試地圖、empty
│   │   ├── models/jackal.yaml     # Jackal 模型（rotation_invariance: false）
│   │   ├── models_se2/jackal.yaml # 同上，但 rotation_invariance: true
│   │   ├── training/              # 訓練地圖的環境、解、經驗分佈 train_states.npz
│   │   └── BARN_dataset/          # BARN 原始資料（300 張地圖）
│   ├── results/
│   │   ├── benchmarks/            # 規劃實驗結果（見下表）
│   │   └── analysis/              # 分析輸出（original_libs、ablation、binning、mppi、distmatch）
│   └── docs/                      # 文件（見下表）
└── third_party/
    ├── dynoplan/                  # db-A* / iDb-A*（CPU，已修改：分桶、Top-K、SE(2)、運動品質成本）
    └── crocoddyl_install/
```

`robot_ws/` 根目錄下的 `dynoplan`、`gpu_planner`、`crocoddyl_install` 是 symlink。保留它們只是因為 CMake 的建置快取寫死了舊的絕對路徑；重新建置之後就可以刪除。

## 基元庫（data/primitives/）

| 目錄 | 內容 |
|---|---|
| `distmatch/` | 依環境分佈生成，N = 500–10000，只有平移不變 |
| `binning/` | GPU 分桶庫：binH（混合式，建議使用）、binQ（分位數切法）、binU（不分桶），各 4032 條，以及桶邊界 `*.bins` |
| `long/`、`short/`、`mixed/` | 均勻隨機生成（對照組） |
| `ablation/` | distmatch 消融：dm_nofilter、dm_nosplit、dm_headsplit、dm_resample、uni_post（頂層同名項目是 symlink） |
| `pools/` | 舊 long/short 基元池（標準化 + 碰撞過濾），用來補分桶庫的稀疏桶 |
| `chunks/`、`chunks_distmatch/` | 重建用的中間檔（合併後的最佳化結果、標準化與過濾後的候選） |
| `sdfsel/`、`quality/` | benchmark 設定：每種設定一個 symlink 庫加上 `.search` 參數檔 |

## 實驗結果（results/benchmarks/）

| 目錄 | 實驗 |
|---|---|
| `original_libs/` | long / short / mixed，`tsearch_max_rate` 1.0，5 次重複（側滑改版後的第一個 benchmark） |
| `libs_tsearch1/` | distmatch、long、short、mixed，`tsearch_max_rate` 1.0 |
| `libs/` | distmatch、long、short、mixed，`tsearch_max_rate` 2.0（主要的基元庫比較） |
| `distmatch_ablation/` | distmatch 消融：拿掉分佈匹配、碰撞過濾或切段，以及只留開頭段、依分佈重抽樣 |
| `binning/` | 分桶比較：binU、binUr、binQ、binH（SE(2)） |
| `sdf_selection/` | Top-K 截斷的 K 值掃描 |
| `sdf_selection_ablation/` | Top-K 打分消融（前進、SDF、兩者、隨機）與固定上限對照 |
| `motion_quality/` | 粗略規劃是否考慮運動品質（Q0 / Q1） |

分析輸出（`results/analysis/mppi/`）：

| 檔案 | 內容 |
|---|---|
| `v5_dbastar_compare.csv` | MPPI vs Crocoddyl（`libs` 的粗略路線） |
| `quality_compare.csv` | `motion_quality` 的粗略路線經 MPPI 精修 |
| `safe_libs.csv`、`safe_quality.csv` | 安全版 MPPI（含終端煞停與航向對齊）的違規率比較 |

## 文件（docs/）

| 文件 | 內容 |
|---|---|
| `Research_Overview.md` | **研究總覽：從這份開始讀** |
| `Architecture_Current.md`、`architecture_current.png` | **目前架構圖與逐步說明** |
| `interview_architecture.png` | 面試用架構圖（由 `tools/draw_interview_architecture.py` 產生） |
| `Motion_Primitives_Generation.md` | 基元生成細節與所有實驗紀錄（§1–13） |
| `Contributions.md` | **論文貢獻（精簡版）**：研究動機、3 項主要貢獻、支援設計、已排除項目、待辦 |
| `Literature_Review.md` | **文獻調查摘要**：各元件的分類、最接近的前人工作、可以與不要主張的內容 |
| `research_notes/` | 文獻調查的原始筆記與完整引用（英文） |
| `Plan.md` | 研究時程規劃 |
| `Problem_Formulation.md`、`Problem_Formulation_EN.md` | 問題定義（中、英） |
| `GPU_Architecture.md` | GPU 架構設計（早期版本；分桶方式已更新為混合式） |
| `JACKAL_DATA_SHEET.pdf`、`BARN_300_maps_catalog.pdf` | 參考資料 |
| `Primitives test.xlsx`、`all_benchmark_parsed.json`、`iDbAstar_修改比較.xlsx` | 早期的測試紀錄 |
| `system_architecture.png`、`system_architecture_vertical.png` | 早期的架構圖 |

## 常用指令

```bash
# 規劃 benchmark（barn0/4/5 各跑一次）
python3 experiments/run_benchmark.py --maps barn0 barn4 barn5 --reps 1 --types distmatch --tsearch_max_rate 2.0 --out results/benchmarks/<名稱>

# MPPI 精修單一粗略路線
python3 online/mppi_refine.py --env barn5 --coarse <粗略路線_traj.yaml> --j_max 2,4

# 重建 GPU 分桶基元庫
python3 offline/binning/build_binned_libs.py
```
