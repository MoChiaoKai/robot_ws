# 文獻調查摘要（2026-10-21）

本文件合併了三次新穎性調查。原始筆記與完整引用在 `docs/research_notes/`。

分類方式：

- **C**（Contribution）：調查範圍內找不到前例。
- **R**（Revise）：修改既有方法。
- **A**（Apply）：直接採用既有方法。

## 各元件的分類

| 元件 | 分類 | 最接近的前人工作 | 可以主張 | 不要主張 |
|---|---|---|---|---|
| 依環境分佈生成基元（distmatch） | R（偏 C） | Franke et al. 2025（diffusion 生成 db-A* 基元，arXiv 2503.05539）；De Iaco 2019（從資料學 lattice 控制集）；Ichter 2018（學習取樣分佈） | 顯式、可解釋的 (v, ω) 分佈匹配；訓練與測試地圖分離；消融顯示分佈匹配顯著有效（p ≈ 0.01–0.02） | 首創從解學習基元；最遠點排序與取用解片段（皆來自 db-A* / iDb-A*） |
| GPU warp 感知分桶基元庫 | C | Kino-PAX 2024（每節點一組執行緒，但用隨機控制）；Merrill 2012（GPU 圖搜尋的執行期負載平衡）；GA* 2015；McNaughton 2009 | 離線依使用頻率與 warp 寬度設計每桶容量，以配合固定的執行緒映射 | 第一個 GPU lattice／基元規劃器 |
| 碰撞檢查前 Top-K 截斷 | R | db-A* 的 `limit_branching_factor`；beam search、PEA*；Likhachev & Ferguson 2009；González-Sieira 2019 | 在分桶 db-A* 中，於碰撞檢查**之前**依目標進度截斷，比原生上限快約 100 倍 | 依 SDF 選基元（消融證明 SDF 打分無效）；完備性 |
| 基元利用率量化 | 研究動機 | 最小控制集文獻（Pivtoraiko & Kelly 2005；Botros & Smith 2019） | 首次量化隨機基元庫在窄迷宮的利用率（0.1–0.9%） | 首次發現隨機基元庫有冗餘 |
| 基元庫評估指標 | 量測工具 | Jarin-Lipschitz 2021（dispersion）；Botros & Smith（t-spanning）；De Iaco 2019 | 在規劃器實際經過的狀態上量測 | 第一個基元庫品質指標 |
| db-A* / iDb-A* | A | Hönig et al. 2022；Ortiz-Haro et al. 2023 | — | — |
| SE(2) 旋轉不變性 | A | Pivtoraiko 2009；Bergman 2019；Nav2 Smac | 把 db-A* 系列從只有平移不變推廣到 SE(2) | 核心貢獻 |
| Lipschitz SDF 碰撞檢查 | A | Schwarzer–Saha–Latombe 2005；Hart 1996（sphere tracing）；cuRobo | 實驗量化：只查狀態點會漏掉 0.1–0.3% 碰撞；固定間隔檢查有 42–94% 誤判 | 新演算法 |
| jerk 控制 MPPI | A | SMPPI（Kim, Park, Kwak, Bae, Lee，RA-L 2022）；Heins & Schoellig 2023；π-MPPI 2025 | RMS jerk 從約 16 降到 1.1（實證） | 首個 jerk MPPI；首個硬性 jerk 上限 |
| 提前煞車安全濾波器 | R | GS-MPPI 2024（濾波器放進 rollout）；Braking ICS、RTD、RSS（預估煞停後果）；Shield-MPPI 2023 | 依 jerk 推導煞停狀態，保護側滑與不倒車，且不破壞 jerk 上限 | 首個 MPPI 安全濾波；形式化保證（目前只有實驗 97/97） |
| 輸出前連續碰撞驗證 | A | Schwarzer 2005；TrajOpt 2014；EXACT-MPPI、OA-MPPI 2026 | 實證發現：原有管線 50–77% 違規，碰撞全部發生在狀態點之間 | 發現點間漏檢（已知問題）；未附誤差界的「精確連續」 |
| 側滑約束 \|v·ω\| ≤ μg | A | 標準車輛物理（需另補引用） | — | 新約束 |
| 運動品質搜尋成本 | A（未調查） | Hybrid A* 的 Voronoi field 成本 | — | 任何新穎性 |
| **整合管線（晶圓廠）** | **C（系統層級）** | Hybrid A*-guided MPPI 2025；Global-MPPI 2024；RRT-MPPI 2023；GS-MPPI；EXACT-MPPI | 第一個同時具備以下要素的管線：GPU 基元搜尋、jerk 控制 MPPI、側滑與不倒車濾波、輸出驗證，並應用於晶圓廠 AMR | 兩階段結構本身（搜尋 + MPPI 是常見做法）；「安全保證」；符合 SEMI |

已確認不做或不成立的項目：

- **依地圖選基元**：已有 APPL、HyperPlan 等前例，決定不實作。
- **依 SDF 選擇基元**：消融實驗顯示沒有效果。

## 晶圓廠與 SEMI 標準

- 找不到任何 SEMI 標準訂有搬運的 jerk 或振動數值上限。
  - SEMI E47.1：FOUP 機械規格。
  - SEMI D43：針對平面顯示器，已停用。
- 文獻提供的是風險機制，不是數值上限：
  - 晶圓固有頻率 16–18 Hz、41–50 Hz（Müller et al. 2017）。
  - 破裂門檻約 350 m/s²。
  - 振動會造成顆粒產生與 wafer walking。
- 因此 **jerk 上限與 μ 應寫成「設計參數」**，並做敏感度掃描，不能寫成「符合 SEMI 規範」。
- 晶圓廠 AMR 的運動規劃在學術文獻中幾乎是空白，振動研究都集中在 OHT 與 FOUP 的硬體。

## 審稿會要求的對照組（尚未完成）

1. **DB-A* + Crocoddyl 加上相同約束與相同驗證**：最重要。目前 Crocoddyl 沒有側滑約束，也沒有驗證，比較不公平。
2. **SMPPI，或 Nav2 式事後平滑的 MPPI**：作為 jerk 控制 MPPI 的對照。
3. **不加濾波、只用懲罰項的 MPPI**：證明濾波器有必要。
4. **Hybrid A* 或 Nav2 Smac → MPPI**：作為前端的對照。

## 尚待查證

- db-A* 與 iDb-A* 的正式發表出處（兩份筆記的說法不一致）。
- Franke 2025 之後是否有更接近的新論文。
- μ = 0.6 的摩擦係數引用。
- Steele & Biswas 2006 的實際振動限值（在付費牆內）。
