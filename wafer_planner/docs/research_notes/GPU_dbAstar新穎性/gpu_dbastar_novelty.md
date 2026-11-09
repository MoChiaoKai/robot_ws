# 新貢獻二「全 GPU 的 db-A*」新穎性查證（2026-11-09）

**背景：**原本的貢獻二「GPU warp 感知分桶基元庫」（C）被實驗推翻：
- 一個 warp 一條候選快 4～18 倍，庫不用湊 32；
- 搜尋時分桶在同樣速度下和縮小 N 品質一樣。

改提的貢獻二：全 GPU 的 db-A*。內容是：
- 每輪展開 batch 個節點；
- 一個 warp 檢查一條候選，lane = 時間步；
- 常駐 kernel，搜尋過程不回 CPU；
- 半徑去重的同輪衝突用平行決定，結果和逐條插入完全相同；
- batch = 1 時和 dynoplan 逐步相同。

**做法：**
- 網路搜尋 9 次，讀了 4 篇全文：DFT\*、PAKR、ICS'26 GPU A\*、Blelloch 2012 摘要。
- 加上 `基元庫貢獻新穎性調查/c3_gpu_parallel_planning.md` 已查過的 GA\*、Kino-PAX(+)、PrismPlan、McNaughton、Merrill、pRRTC、VAMP。
- 沒有讀 DFT\* 附錄 A–C 和它的程式碼。搜尋範圍有限，「沒找到」不等於「沒有」。

## 逐項結果

| 子項 | 最接近的前例 | 分類 |
|---|---|---|
| 整個搜尋在一個常駐 kernel 裡，階段之間 grid-wide barrier，不回 CPU | **Al Khansa, Gómez-Luna, Mouawad, El Hajj, "Parallel Bidirectional A\* Search for GPU-Accelerated Pathfinding", ICS 2026**：「The entire search is performed by a single grid launched by a single kernel call」，用 cooperative groups 在每輪之間同步，格點圖。**PAKR**（Gao, Lu, Kingston, arXiv 2607.03987, 2026）：「fuse the entire planning loop into a single GPU kernel」（JAX，RRT 類） | **A** |
| 每輪取一批節點一起展開 | GA\*（Zhou & Zeng, AAAI 2015，數千個 priority queue）；BGPQ（Chen et al. 2021，批次 heap）；ICS'26（bucket queue，每輪取剛好填滿 GPU 的量）；DFT-A\*（每次展開一批 cost 最小的節點） | **A** |
| 一條動作切給多個 thread，每個 thread 查一個時間點 | pRRTC（arXiv 2503.06757）、cpRRTC（arXiv 2505.06791）：一個 block 一段動作，一個 thread 一個 waypoint | **A**（小調整：用 warp 而不是 block，因為基元只有 6～32 步） |
| GPU 上用有限的基元 / 指令集展開，並剪掉重複狀態 | **DFT\***（Deshpande & How, MIT, arXiv 2608.26314, 2026-08）：有限指令集套到每個節點，依格子量化保留每格 cost 最小的一個（dominance pruning），每層一次 fused CUDA kernel，一個 thread 一組（節點, 指令），在 Dynobench 上和 iDb-A\* 比。Kino-PAX+（隨機控制 + 區域最佳）。McNaughton 2011（GPU lattice） | 前例存在 → 我們的版本是 **R** |
| 半徑去重 + 同輪衝突的平行決定，結果和逐條插入完全相同 | **Blelloch, Fineman, Shun, SPAA 2012**：依固定順序的平行貪婪 MIS 和序列結果相同（演算法本身）。GA\* 用雜湊找完全相同的狀態；ICS'26 用每個頂點的 atomicMin f（同一個頂點編號）；DFT\* 用格子量化，沒有主張和序列版相同。**沒找到**把它用在運動規劃的半徑去重（含更新舊節點、換父節點）並保證和序列版逐步相同的 | **R**（把已知的平行貪婪套進 db-A\* 去重；在運動規劃中沒找到前例） |
| GPU 版 db-A\*（δ 半徑接點，batch = 1 時和 dynoplan 逐步相同） | 沒找到任何 GPU / CUDA 版 db-A\* 或 iDb-A\* | 「第一個 GPU db-A\*」成立，但只是「把某個演算法搬上 GPU」，新穎性弱 |

## 結論

- **新的貢獻二整體是 R，不是 C。**
  - 常駐 kernel、批次展開、warp 映射都有直接前例。
  - 2026 年還多了兩篇很近的：ICS'26 全 GPU A\*、DFT\* GPU 有限指令樹搜尋。
- **可以主張：**
  - 第一個 GPU 版 db-A\*，而且和序列版逐步等價（batch = 1 時逐步相同，任何 batch 下同輪去重結果都和逐條插入相同）；
  - 用 Blelloch 2012 的平行貪婪做半徑去重；
  - 在 BARN 260 張上結果相同、快約 500 倍；
  - 消融發現：搜尋時分桶 = 縮小 N；δ 決定速度、N 決定品質。
- **不要主張：**
  - 第一個 GPU 基元搜尋（McNaughton 2011、DFT\* 2026）；
  - 第一個全 GPU 常駐的 A\*（ICS'26）；
  - warp 映射是新的（pRRTC / cpRRTC）。
- **一定要引用並說明差別：DFT\***（最近的競爭者）

  | | DFT\* | 我們 |
  |---|---|---|
  | 搜尋方式 | 主方法逐層廣度優先；A\* 變體在附錄 | best-first，用 roadmap h |
  | 剪重複 | 格子量化，每格留一個 | db-A\* 的半徑去重，可更新舊節點，和序列版等價 |
  | 迴圈 | 每層一次 kernel（看起來由主機驅動） | 整個搜尋一個常駐 kernel |
  | 動作 | 固定的控制格點 | 依環境分佈生成的庫（貢獻一） |

  - 程式碼公開（github.com/croshank/DFTSearch），可以考慮當對照組。

## 貢獻清單的變化

| | 原本 | 改後 |
|---|---|---|
| 基元庫 | 貢獻一 R 偏 C | 貢獻一 R 偏 C（加上名額格挑選） |
| GPU | 貢獻二 C（分桶基元庫，已被推翻） | 貢獻二 **R**（全 GPU、和序列等價的 db-A\*） |
| 碰撞前截斷 | R | R（不分桶也有效，要在 δ0.6 N8000 重測） |
| 管線 | C（系統層級） | C（系統層級） |

C 少一個，換成一個 R。

## 來源

- Al Khansa et al., ICS 2026 — https://ielhajj.github.io/publications/paper/paper-astar-ics26.pdf （§3.1.3、§3.2.7、§6.3；全文讀過）
- Deshpande & How, DFT\* — https://arxiv.org/abs/2608.26314 （主文讀過，附錄沒讀）
- Gao, Lu, Kingston, PAKR — https://arxiv.org/html/2607.03987 （全文讀過）
- Blelloch, Fineman, Shun 2012 — https://arxiv.org/pdf/1202.3205 ；Shun et al. SODA 2015 — https://people.csail.mit.edu/guyan/paper/SODA15/soda2015-final.pdf
- Zhou & Zeng, GA\*, AAAI 2015 — https://ojs.aaai.org/index.php/AAAI/article/view/9367
- pRRTC — https://arxiv.org/abs/2503.06757 ；cpRRTC — https://arxiv.org/html/2505.06791v1
- PA\*SE / ePA\*SE / GePA\*SE（CPU 多執行緒）— https://pdf.arxiv.org/pdf/2305.04408
- 搜尋「GPU db-A\*」「discontinuity-bounded GPU」沒有找到 GPU 版：db-A\* https://arxiv.org/pdf/2203.11108 、iDb-A\* https://arxiv.org/pdf/2311.03553
