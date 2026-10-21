## 研究簡介

本研究針對晶圓廠（半導體廠）內的差速搬運機器人（AMR），在五維狀態空間 $(x, y, \theta, v, \omega)$ 下考量真實物理極限（kinodynamics）。目標是讓路徑規劃**快、品質好、符合物理約束**。硬體驗證平台為 Clearpath Jackal。

**架構**分為兩階段：

1. **GPU 平行的運動基元搜尋**（db-A* / iDb-A*）：找出粗略路線。
2. **MPPI 精修**：在 jerk 上限內產生平滑軌跡；安全濾波器保持側滑與禁止倒車；輸出前以連續碰撞檢查驗證。

基元庫依環境分佈離線生成，並依 GPU 的執行模型（warp）分桶組織。詳見 `Architecture_Current.md`、`Contributions.md`。

## 研究目標

* **即時運算能力（Real-time Efficiency）**：以 GPU 平行化大幅縮短規劃時間。CPU 原型目前約 1–2 s 找到粗略路線，MPPI 約 5–10 s；具體目標數字待 GPU 原型完成後訂定。
* **物理安全性（Physical Feasibility）**：
  * 無碰撞，以連續驗證保證。
  * 不側滑：|v·ω| ≤ μg。
  * jerk 不超過上限。
  * 不倒車。
  * 終端完全靜止並對齊航向。
* **軌跡品質（Trajectory Quality）**：時間短、jerk 低、路徑不曲折。
* **工業落地價值（Industrial Applicability）**：以晶圓廠搬運為應用情境，透過 Isaac Sim 模擬或實機驗證。

---

## 已完成（8–10 月）

* 環境架設，trace Kino-PAX 與 iDb-A* 的程式碼。
* 確定 5D 運動方程與控制邊界；以側滑約束取代永遠不會起作用的翻覆約束。
* **基元庫**：
  * 依環境分佈生成（distmatch）。
  * 混合式 (v, ω) 分桶（每桶容量為 32 的倍數）。
  * 消融實驗已完成。
* **CPU 原型**：
  * 分桶展開、碰撞檢查前 Top-K 截斷（首解 170–280 s → 1–2 s）。
  * SE(2) 旋轉不變性。
  * SDF 距離場。
* **碰撞檢查評估**：選定 Lipschitz 跳躍式檢查（精確，查詢數約 1/4）。固定間隔檢查與預測式遮罩在窄迷宮不可行。
* **MPPI 原型**（CPU）：
  * 以 jerk 為控制量。
  * 提前煞車安全濾波。
  * 連續碰撞驗證。
  * 終端煞停並原地對齊。
* 三次文獻調查（`Literature_Review.md`）。
* `Problem Formulation`（已更新：jerk 上限、禁止倒車、終端加速度為零）。

**已排除的原計畫項目**：

| 項目 | 原因 |
|---|---|
| 曲率三分類（Coarse / Medium / Fine） | 分佈極不平均，改用分佈匹配 + 分桶 |
| 依地圖複雜度選擇基元組合 | 前人已做過；整張地圖用一組設定太粗 |
| SDF 動態切換基元庫 | 消融實驗顯示 SDF 選擇無效 |

---

## 剩餘時程

* **10 月（剩下）：補齊 CPU 實驗**
  * 公平對照組：
    * DB-A* + Crocoddyl 加上相同約束與驗證
    * SMPPI 或事後平滑的 MPPI
    * 不加濾波的 MPPI
  * `Related Work` 初稿（依 `Literature_Review.md`）
* **11 月：GPU 搜尋核心**
  * SDF 上傳至 CUDA Texture Memory。
  * 基元庫依桶連續存放於 global memory。
  * 展開 kernel：一個 block 處理一桶，依序做打分 → 取前 K 條 → Lipschitz SDF 碰撞檢查。
  * 5D Hash Grid 去重，以 `atomicMin` 做無鎖的 cost 更新。
  * 在 GPU 上跑出一條抵達終點的路線。
* **12 月：GPU 搜尋完成**
  * iDb-A* 外層迴圈，或單輪取第一個解。
  * 與 CPU 結果比對正確性，並調整效能。
  * `Introduction`
* **1 月：GPU MPPI**
  * jerk 控制、安全濾波器、終端控制器。
  * 與搜尋銜接，資料留在 GPU（zero-copy）；碰撞驗證可留在 CPU。
  * `Proposed Methods`
* **2 月：擴大評估**
  * 使用更多 BARN 測試地圖。
  * jerk 上限與 μ 的敏感度掃描。
  * （選配）安全濾波器的前向不變性證明。
* **3 月：主要實驗（Benchmarking）**
  * CPU 與 GPU 比較。
  * 與 Kino-PAX 比較。
  * 與 Hybrid A* 或 Nav2 Smac 接 MPPI 的組合比較。
  * 與原有的 DB-A* + Crocoddyl 比較。
  * `Experiments`
* **4 月：模擬與實機**
  * Isaac Sim 模擬（或 Jackal 實機）。
  * （選配）多樹協同與跨樹拼接：若 GPU 版在複雜地圖的成功率不足才做。
* **5 月：完稿與口試準備**

---

## Checkpoints

- **10 月底**：公平對照組完成，`Problem Formulation` 與 `Related Work` 定稿。
- **12 月底**：GPU 搜尋能找出與 CPU 版相同品質的路線，且明顯更快。
- **1 月底**：GPU 端到端（搜尋 + MPPI）可運作，完成第四章初稿。
- **3 月底**：實驗數據收齊，完成第五章。
- **5 月**：論文初稿完成，準備口試。

**注意**：開發用 GPU 為 GTX 1060（sm_61、CUDA 11.5），效能數字以實測的這張卡為準。
