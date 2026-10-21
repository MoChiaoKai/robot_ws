# GPU 批次前沿節點展開 A* (Batch Frontier Expansion DB-A*) 架構與記憶體配置設計規範

> ## 與目前設計的差異（2026-10-21 更新）
>
> 本文件原為早期設計。目前的設計（見 `Architecture_Current.md`）有以下差異，下文已逐處修正：
>
> 1. **物理約束**：
>    - 翻覆極限（16.87 m/s²）在 Jackal 上永遠不會起作用，已改為側滑約束 |v·ω| ≤ μg = 5.886 m/s²。
>    - 新增 jerk 上限（2 m/s³ / 4 rad/s³）與禁止倒車。
> 2. **分桶容量**：
>    - 不再是「每桶約 127 條、均勻分佈」。
>    - 基元改為依環境分佈生成，分佈集中在低速區。
>    - 改用**混合式容量**：每桶保底 32 條，再依使用頻率加碼，皆為 32 的倍數，介於 32 與 320 條之間。
>    - 容量超過 128 的桶，由 block 迴圈處理多輪，或分給多個 block。
> 3. **展開流程**：
>    - 整桶基元先平行打分（往目標前進的距離），取前 K 條（窄處 32、開闊處 8）後，才做碰撞檢查。
>    - 原本是每條基元都做完整的推演與碰撞檢查。
> 4. **碰撞檢查**：
>    - 改用 Lipschitz SDF 跳躍式檢查：量到 SDF = d，就跳過 d − 車體半徑的路徑長；平均 5–9 次查詢，結果精確。
>    - 原本是每一步都查一次 SDF。
>    - 固定間隔檢查與預測式遮罩在窄迷宮會大量誤判，已放棄。
> 5. **後端**：搜尋之後接 MPPI（以 jerk 為控制量、安全濾波、終端控制器），最後做輸出前連續驗證。
> 6. **開發用 GPU**：目前為 GTX 1060（sm_61、CUDA 11.5）。本文件的 RTX 5080 數字是目標平台的規劃值，實際效能以實測為準。


本文件詳細記錄了針對 **Clearpath Jackal 輪型機器人** 在 **NVIDIA GeForce RTX 5080 (Blackwell 架構, Compute Capability 10.x)** 上實現端到端 GPU 運動規劃器（Kinodynamic DB-A*）之系統架構、延遲隱藏機制與記憶體分層配置方案。

---

## 1. 硬體規格與系統目標

* **運算平台**：NVIDIA GeForce RTX 5080 16GB
  * **架構**：Blackwell (旗艦級高效能運算微架構)
  * **Streaming Multiprocessors (SM)**：84 個實體 SM
  * **CUDA Cores**：約 10,752 核心 (每個 SM 128 核心)
  * **Warp Scheduler**：每個 SM 配備 4 個獨立 Warp 派發器
  * **Warp Size**：32 Threads
  * **顯存容量 (Global Memory)**：16 GB GDDR7 (頻寬突破 1,000 GB/s, 1 TB/s+)
  * **L2 快取 (L2 Cache)**：高達 **64 MB 以上**（★ 關鍵突破：整套 8000 軌跡庫與 SDF 完全常駐快取）
  * **共享記憶體 (Shared Memory)**：每個 SM 128 KB+ (可動態配置)
  * **常數記憶體 (Constant Memory)**：64 KB (具備專屬硬體廣播快取)
  * **現代硬體特性**：支援 `cuda::memcpy_async` 硬體非同步資料管線
* **機器人模型**：Jackal 二階單輪車模型 (2nd-order Unicycle)
  * 狀態空間 (5D)：$\mathbf{x} = [x, y, \theta, v, \omega]^T$
  * 控制輸入 (2D)：$\mathbf{u} = [a, \alpha]^T$ (線加速度、角加速度)
  * 物理約束：車身長寬、最大速度/加速度、側滑約束 ($a_c = |v \cdot \omega| \le \mu g = 5.886\text{ m/s}^2$，μ = 0.6)、jerk 上限 ($|\dot a| \le 2\text{ m/s}^3$、$|\dot\alpha| \le 4\text{ rad/s}^3$)、禁止倒車 ($v \ge 0$)
* **環境表徵**：BARN 2D 障礙物 Signed Distance Field (SDF)

---

## 2. 核心架構：批次前沿展開與延遲隱藏 (Latency Hiding)

### 為什麼 1 個 SM 不能只跑 1 個 Block？（神速廚師與叫外賣比喻）
* **硬體瓶頸在於記憶體延遲**：
  * GPU 核心做數學計算（乘加運算）只要 **1 個時脈週期**。
  * 但線程呼叫 `tex2D` 查 SDF 障礙物距離時，即使有快取，也需要等待 **20 ~ 50 個時脈週期**。
* **延遲隱藏機制**：
  * 若 1 個 SM 只跑 1 個 Block（128 線程），當這 128 個線程呼叫 `tex2D` 時，核心只能在原地發呆等資料。
  * **解決之道**：讓每個 SM 同時常駐 **2 ~ 3 個 Blocks**（即 256 ~ 384 個線程）。當 Block 0 在發呆等地圖資料時，SM 零成本瞬間切換去算 Block 1 的加減速，**讓核心一秒都不停歇，達成 100% 計算佔用率**！

### RTX 5080 批次展開規模設定
* **SM 數量**：84 個
* **每個 SM 常駐 Blocks 數**：2 ~ 3 個
* **批次展開節點數**：$K = 84 \times 3 \approx \mathbf{256 \text{ 個父節點}}$
* **每 Block 線程數**：128 個（4 個 Warps）。每桶容量為 32 的倍數（32–320 條），超過 128 條的桶由 block 迴圈處理多輪
* **單 Kernel 瞬間推演規模**：
  $$\text{總並行量} = 256 \text{ Blocks} \times 128 \text{ Threads} = \mathbf{32,768 \text{ 條軌跡同步推演！}}$$
* 在 RTX 5080 上，推演這 32,768 條軌跡連同 2D SDF 碰撞檢查，總耗時低於 **0.5 毫秒（ms）**。

---

## 3. 組織編制與硬體映射架構

| 階層架構 | 對應硬體實體 | RTX 5080 規模配置 | 負責任務 |
| :--- | :--- | :--- | :--- |
| **Grid** | 整張 RTX 5080 晶片 | 1 個 Kernel 調用 | 執行單一輪次的批次 A* 展開迴圈 |
| **Block** | SM 內的執行單位 | 256 個 Blocks ($k = 0 \dots 255$) | **Block $k$ 專職負責展開第 $k$ 個父節點** |
| **Warp** | SM 內的調度單元 | 每個 Block 內含 4 個 Warps | **32 個 Thread 步調完全一致**，同時推演 32 條相鄰的 Primitives |
| **Thread** | 單一 CUDA 核心 | 每個 Block 128 個 Threads | **負責單一條 Primitive 的打分；被選入前 K 條者再做 Lipschitz SDF 碰撞檢測與代價評估** |

---

## 4. 五大記憶體層級配置與角色劃分

```
+-------------------------------------------------------------------------+
|             Global Memory (GDDR7 16GB, >1,000 GB/s Bandwidth)           |
|  - 8,000 Primitives 完整軌跡庫 (SoA 佈局, 約 1.6 MB)                      |
|  - BARN 2D SDF 距離場地圖 (約 4 MB)                                     |
|  - Open List / Closed List 候選隊列 (連續記憶體緩衝區)                     |
|  - 5D 柵格剪枝 Hash 表 (atomicMin 無鎖互斥)                               |
+-------------------------------------------------------------------------+
          |
          v ★ 64 MB L2 Cache 奇蹟：8,000 條積木庫與 SDF 地圖完全常駐晶片快取！
+-------------------------+                 +-----------------------------+
| Texture Memory (1~5ns)  |                 | Constant Memory (64KB, 1ns) |
| - BARN 2D SDF 地圖       |                 | - Jackal 幾何長寬、物理極限  |
| - 硬體雙線性插值 (零運算)|                 | - 側滑上限 μg = 5.886 m/s²   |
+-------------------------+                 +-----------------------------+
          ^                                           ^
          +-------------------+   +-------------------+
                              |   |
                    +-----------------------+
                    | Block (Shared Memory) |  <- 每 SM 128KB+ (1~2ns)
                    | - 當前父節點 S_parent |  <- Thread 0 寫入後廣播
                    +-----------------------+
                                |
                    +-----------------------+
                    |  Thread (Registers)   |  <- 極速 (0.5ns)
                    | - 臨時座標 (x, y, θ)  |
                    | - 距離判斷、g, h, f   |
                    +-----------------------+
```

### (1) 全域記憶體 (Global Memory, 16GB GDDR7)
* **8,000 條 Primitives 軌跡庫（SoA 扁平排布）**：
  * 大小：$8000 \text{ 條} \times 10 \text{ 步} \times 5 \text{ 浮點數} \times 4 \text{ Bytes} \approx \mathbf{1.6 \text{ MB}}$。
  * **L2 快取優勢**：因為 RTX 5080 擁有 64 MB L2 Cache，這 1.6 MB 的積木庫在上線後會**被 100% 快取在晶片內**，存取延遲從 400 奈秒驟降到 20 奈秒！
* **5D 狀態空間剪枝 Hash 表**：
  * 將連續狀態空間離散為網格（$x, y$ 每 $0.1\text{ m}$、角度每 $5^\circ$、速度每 $0.1\text{ m/s}$）。
  * 儲存歷史最小代價 $g$。

### (2) 紋理記憶體 (Texture Memory / Surface Memory)
* **配置內容**：BARN 地圖之 2D Signed Distance Field (SDF) 浮點數網格（約 4 MB，同樣常駐 L2 Cache）。
* **核心優勢**：
  * 具備 2D 空間局部性硬體快取。
  * **硬體免費插值**：`tex2D<float>(sdfTex, u, v)` 直接由專屬紋理硬體完成雙線性插值（Bilinear Interpolation），完全不佔用 CUDA 核心算力。

### (3) 常數記憶體 (Constant Memory, 64KB)
* **配置內容**：Jackal 車輛物理常數：
  ```cpp
  struct JackalPhysicalParams {
      float length = 0.508f;       // 車長 (m)
      float width  = 0.430f;       // 車寬 (m)
      float v_min  = -2.0f, v_max = 2.0f;
      float w_max  = 4.0f;
      float a_max  = 4.905f;
      float alpha_max = 8.0f;
      float max_lateral_acc = 5.886f; // 側滑上限 mu*g (m/s^2), mu = 0.6
      float j_a_max = 2.0f;           // 線 jerk 上限 (m/s^3)
      float j_alpha_max = 4.0f;       // 角 jerk 上限 (rad/s^3)
  };
  __constant__ JackalPhysicalParams c_jackal;
  ```
* **硬體機制**：Warp 內 32 個線程同時讀取時觸發**單週期硬體廣播**，零頻寬開銷。

### (4) 共享記憶體 (Shared Memory, 每個 SM 128KB+)
* **配置內容**：
  ```cpp
  __shared__ float s_parent_node[5]; // x, y, theta, v, w
  ```
* **核心機制**：
  * 每個 Block 的 `threadIdx.x == 0` 將目前負責展開的父節點寫入 `s_parent_node`。
  * `__syncthreads()` 集合屏障後，該 Block 內的 128 個線程在 1 奈秒內同步抄下起點，省去 127 次重複顯存存取。

### (5) 暫存器 (Registers)
* **配置內容**：每個線程的私有變數（步數迴圈計數器、中繼點座標、碰撞布林旗標、代價 $g, h, f$）。

---

## 5. 實測關鍵發現：2D 動態狀態分桶 (Dynamic State Binning)

### (1) 為什麼淘汰「曲率分類 (Curvature Classification)」？（仍成立）
在 8,000 條積木庫實測中：
* **Fine ($\kappa > 2.0$)**：6,742 條 (84.3%)
* **Medium ($0.5 < \kappa \le 2.0$)**：1,249 條 (15.6%)
* **Coarse ($\kappa \le 0.5$)**：**僅 9 條 (0.1%)！**
* **致命後果**：若在開闊平原切換為 Coarse 庫，一個 128 線程的 Block 只有 9 個人有工作，**其餘 119 個線程都在發呆（閒置率 93%）**！且機器人將失去急轉彎脫困能力。

### (2) 2D 速度分桶實測表現（**早期均勻隨機庫的數據**；改用依環境分佈生成後，分佈集中在低速區，已改為混合式容量，見文首說明）：
* 線速度 $v \in [-2.0, 2.0] \text{ m/s}$（切 7 格）
* 角速度 $\omega \in [-4.0, 4.0] \text{ rad/s}$（切 9 格）
* 總桶數：$7 \times 9 = 63$ 桶
* **實測統計**：
  * **非空桶率**：$63 / 63$（**100% 滿載**）
  * **每桶積木數**：**最少 101 條，平均 127 條，最多 161 條**！
* **完美匹配**：**平均 127 條剛好對齊 1 個 Block（128 線程 = 4 Warps）**！展開時 $\mathcal{O}(1)$ 查表直接將整桶交給 1 個 Block 推演，**線程利用率 100%**。

---

## 6. 端到端執行流水線 (Execution Workflow)

```
[Open List (Global Memory)]
          |
          v (1) 提取 Top-256 個前沿候選節點
[啟動 Kernel <<<256 Blocks, 128 Threads>>> (共 32,768 線程)]
          |
          +---> Block k: 
          |       1. Thread 0 載入第 k 個父節點至 Shared Memory
          |       2. 根據 (v_k, ω_k) 計算 bin_id (0.5ns)
          |       3. 128 個線程同時推演該桶中的 128 條 Primitives
          |
          +---> 4 個 Warps 步調一致前進 (N=10 步):
          |       - 計算 (x_t, y_t, θ_t)
          |       - （新）先對整桶打分，只對前 K 條繼續
          |       - 呼叫 tex2D(sdfTex, x, y) 查障礙物距離（Lipschitz 跳躍，非每步都查）
          |       - 檢查側滑 (|v * ω| <= 5.886)
          |       - 碰撞或違規者: 標記 is_valid = false
          |
          +---> 存活節點於 Registers 評估代價:
          |       g = g_parent + cost(prim)
          |       h = Heuristic(end_pose, Goal)
          |       f = g + h
          |
          +---> 5D 柵格無鎖狀態去重剪枝 (Global Memory):
          |       cell_id = hash(end_pose)
          |       old_g = atomicMin(&d_hash_grid[cell_id], g)
          |       if (g > old_g) is_valid = false; // 剪枝淘汰
          |
          +---> 緊湊收集存活節點 (Stream Compaction):
          |       利用 atomicAdd 領取隊列號碼牌
          |       連續寫入 Open List 緩衝區 (Coalesced Write)
          v
[重複迭代，直至逼近終點或超時]
```

---

## 7. 並行同步瓶頸與延遲剖析 (Synchronization Issues & Latency Analysis)

在 RTX 5080 上以 32,768 個線程同時推演批次 A* 時，運算效率的瓶頸不再是單純的算力，而是底層硬體的**「同步互斥（Synchronization）」**與**「記憶體/調度延遲（Latency）」**。以下深入剖析系統中可能面臨的關鍵問題與相應的硬體應對方案：

### (1) 四大同步挑戰 (Synchronization Issues)

1. **5D Hash Grid 去重時的全域原子競爭 (Global Atomic Contention on `atomicMin`)**
   * **問題成因**：32,768 個線程在推演完各自的基元後，會將終點座標投影至 5D 柵格，並呼叫 `atomicMin(&d_hash_grid[cell_id], g)`。當多個線程（特別是朝向同一個障礙物出口或目標方向）落入同一個 5D 格子時，硬體顯存控制器無法平行處理同一個記憶體地址，會強制進行**硬體串行化排隊 (Serialization)**。
   * **性能衝擊**：觸發 Cache-line 鎖定等待，記憶體吞吐量出現斷崖式下跌。
   * **應對策略**：在 Block 內部（Shared Memory）先做一層局部空間快速初篩，同一個 Block 若有多條軌跡落入同一格，只讓成本最低的線程代表向 Global Memory 發送原子操作。

2. **存活節點寫入 Open List 的全域計數器瓶頸 (Global Counter Serialization on `atomicAdd`)**
   * **問題成因**：未碰撞的存活節點需緊湊寫入全域 Open List 緩衝區（Stream Compaction），若所有存活線程直接執行 `slot = atomicAdd(&d_open_list_size, 1)`，數千個線程同時競爭單一全域變數。
   * **性能衝擊**：造成全晶片顯存管線的大排長龍（Traffic Jam）。
   * **應對策略（階層式聚合 Hierarchical Aggregation）**：
     * **Warp 級**：利用 `__activemask()` 與 `__popc()` 於暫存器內完成 Warp 內存活計數，並用 `__ballot_sync()` 快速分配 Warp 內部的相對偏移量；
     * **Block 級**：由 4 個 Warps 將局部計數累加至 Shared Memory；
     * **Grid 級**：每個 Block 僅由 Thread 0 發出**唯一一次**全域 `atomicAdd(&d_open_list_size, block_alive_count)`，全域原子操作次數從數千次驟降至 256 次以內。

3. **Block 內部 `__syncthreads()` 的障壁傾斜與死鎖風險 (Barrier Skew & Deadlock)**
   * **問題成因**：Thread 0 將父節點寫入 Shared Memory 後必須呼叫 `__syncthreads()` 廣播給全 Block 128 個線程。
   * **性能與安全隱患**：
     * **死鎖禁忌**：`__syncthreads()` 絕對不可置於條件分支（如 `if (threadIdx.x == 0)`）內，否則未進入該分支的線程將永遠無法抵達屏障，造成 GPU 硬體死鎖（Hang）；
     * **時鐘偏斜 (Arrival Skew)**：Block 內執行較快的線程必須在屏障處原地停等最慢的線程。

4. **輪次間跨 Grid 全域同步與主機通訊阻斷 (Inter-Iteration Global Barrier & Zero CPU Ping-Pong)**
   * **問題成因**：單一輪次展開完後，需要決定下一輪展開的 Top-256 前沿父節點。若將存活節點複製回 CPU 排序選取，會產生高達 10 ~ 20 $\mu s$ 的 PCIe 雙向往返延遲。
   * **應對策略**：全面封閉於 GPU 晶片內部完成排序（利用 CUB 庫之 `cub::DeviceRadixSort` 或專屬 Top-K Selection Kernel），實現真正的端到端 Zero-Copy。

---

### (2) 五大核心延遲剖析 (Latencies Breakdown)

```
[暫存器 (Registers)]       0.5 ns (1 cycle)
        │
[共享記憶體 (Shared Mem)]   1 ~ 2 ns (5~10 cycles)
        │
[L2 快取命中 (L2 Cache)]    10 ~ 20 ns (40~60 cycles)  <--- 8,000 基元庫與 SDF 常駐於此
        │
[GDDR7 全域顯存 (Global)]   100 ~ 200 ns (300~500 cycles)  <--- 若 Cache Miss 或未合併存取
        │
[PCIe 主機通訊 (Host-Dev)]  10,000 ~ 20,000 ns (超大延遲！) <--- 必須絕對杜絕！
```

1. **Warp 分支發散遮罩延遲 (Warp Divergence Latency)**
   * **成因**：一個 Warp 內的 32 個線程在推演軌跡時，若某線程在第 2 步即檢測到碰撞（`is_valid = false`），而其他線程需一路推演滿 10 步。在 SIMT 架構下，碰撞線程會被硬體強制加上 Mask 關閉，並在原地發呆「陪跑」剩下的 8 步，造成運算單元利用率（ALU Utilization）下滑。

2. **記憶體未合併存取延遲 (Uncoalesced Memory Access Latency)**
   * **成因**：存活節點寫回 Open List 時，若目標地址跨越多個 128-Byte 快取行，原本單次交易即可完成的寫入會被拆解為多次，顯存頻寬大幅耗損。
   * **防範**：本架構全面落實 **SoA (Structure of Arrays) 扁平連續排布**，使 32 個線程同時寫入時完美觸發合併存取（Coalesced Access）。

3. **紋理快取抖動延遲 (Texture Cache Miss Latency)**
   * **成因**：雖然 4 MB 的 BARN SDF 地圖可完全鎖入 64 MB L2 快取，但當 256 個 Blocks 分散在整張地圖的不同極端角落查 `tex2D` 時，SM 局部的 L1 Texture Cache 會發生高頻替換（Thrashing），每次 L1 穿透至 L2 將產生約 40 ~ 60 個時脈週期的額外等待延遲。

4. **批次長尾負載不均延遲 (Tail Effect / Load Imbalance Latency)**
   * **成因**：身處死胡同的父節點，其展開的基元在 0.05 ms 內全數碰撞結束；但位於開闊走廊的父節點需算滿所有步驟，耗時 0.4 ms。由於 Kernel 必須等待最後一個 Block 執行完畢才算結束，提前結束的 SM 會處於空轉待命狀態。

5. **CPU-GPU 主機發射延遲 (Host Launch Overhead)**
   * **成因**：每次 CPU 呼叫 `kernel<<<256, 128>>>` 會伴隨 3 ~ 5 $\mu s$ 的驅動調度延遲。50 輪迭代累積下來將浪費 0.25 ms。
   * **防範**：建議採用 **CUDA Graphs（圖執行）** 將整套 50 輪迭代烘焙為單一靜態執行圖（Graph Executable），將主機啟動開銷壓制至接近 0。

---

## 8. 碩士論文第四章核心亮點

1. **極致硬體適配與延遲隱藏**：針對 RTX 5080 84 SM 特性，設計 256 Blocks $\times$ 128 Threads 架構，達成 32,768 線程巨量並行，徹底消滅記憶體等待發呆。
2. **L2 快取全命中架構**：善用 64 MB 巨量 L2 快取，將 1.6 MB 運動基元庫與 4 MB 障礙物場全數鎖入晶片快取，消除 GDDR7 顯存瓶頸。
3. **配合 warp 的混合式分桶 (Warp-aware Hybrid Binning)**：放棄引發線程飢餓的曲率過濾，改採 $7 \times 9$ 速度網格分桶；每桶保底 32 條、依使用頻率加碼，容量皆為 32 的倍數，兼顧線程利用率與常用狀態的動作多樣性。
4. **全晶片閉環 Zero-Copy**：端到端規劃運算全程封閉於 GPU 晶片內部，為智慧工廠 AMR 提供毫秒級動態規劃響應。
