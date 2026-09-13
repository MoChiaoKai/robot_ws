# dynoplan 機器人運動規劃完整指令與 Log 輸出指南

本指南包含 `dynoplan` 完整的四階段工作流程：**基元生成**、**基元優化**、**Anytime DB-A* 軌跡搜尋** 與 **軌跡連續優化**，並附帶 Log 紀錄、**多核心 (CPU Core) 平行獨立執行** 與批量實驗指令。

---

## 📁 目錄結構與環境準備

- **工作目錄**：`/home/mo/robot_ws/dynoplan`
- **編譯目錄**：`/home/mo/robot_ws/dynoplan/build`
- **動態庫加載**：`LD_LIBRARY_PATH=/opt/openrobots/lib`

---

## 1️⃣ 第一階段：生成原始運動基元 (Generate Raw Primitives)

使用 TrajOpt 與隨機採樣生成初始運動基元（存為 `.bin` 格式），並將詳細 Console 日誌記錄至 `.log` 檔案。

```bash
cd /home/mo/robot_ws/dynoplan/build

# 建立輸出目錄（若不存在）
mkdir -p /home/mo/robot_ws/dynoplan/dynobench/primitives/origin

# 執行基元生成並輸出 Log
LD_LIBRARY_PATH=/opt/openrobots/lib ./main_primitives \
  --mode_gen_id 0 \
  --dynamics jackal \
  --max_num_primitives 3000 \
  --models_base_path /home/mo/robot_ws/dynoplan/dynobench/models/ \
  --out_file /home/mo/robot_ws/dynoplan/dynobench/primitives/origin/jackal_primitives_3000.bin \
  --num_threads 4 \
  2>&1 | tee /home/mo/robot_ws/dynoplan/dynobench/primitives/origin/jackal_primitives_3000.log
```

---

## 2️⃣ 第二階段：優化/平滑運動基元 (Optimize Primitives)

使用 Crocoddyl (iLQR/SQP) 優化器優化每一條運動基元，使其符合連續動力學與平滑約束。

```bash
cd /home/mo/robot_ws/dynoplan/build

# 建立輸出目錄
mkdir -p /home/mo/robot_ws/dynoplan/dynobench/primitives/improved

# 執行基元優化並輸出 Log
LD_LIBRARY_PATH=/opt/openrobots/lib ./main_primitives \
  --mode_gen_id 1 \
  --dynamics jackal \
  --models_base_path /home/mo/robot_ws/dynoplan/dynobench/models/ \
  --in_file /home/mo/robot_ws/dynoplan/dynobench/primitives/origin/jackal_primitives_3000.bin \
  --out_file /home/mo/robot_ws/dynoplan/dynobench/primitives/improved/jackal_primitives_3000_im.bin \
  --solver_id 1 \
  --num_threads 4 \
  2>&1 | tee /home/mo/robot_ws/dynoplan/dynobench/primitives/improved/jackal_primitives_3000_im.log
```

---

## 第三階段：Anytime DB-A* 軌跡搜尋 (DB-A* Search with Jerk Penalty)

載入地圖環境與優化後的運動基元，執行具備 **Jerk 平滑懲罰** 與 **Anytime 搜尋** 的 DB-A* 算法。

```bash
cd /home/mo/robot_ws/dynoplan/build

# 建立暫存目錄
mkdir -p ../dynobench/result/Anytime_300/barn0

# 執行 Anytime DB-A* 搜尋並記錄完整 Log
LD_LIBRARY_PATH=/opt/openrobots/lib ./main_dbastar \
  --env_file /home/mo/robot_ws/dynoplan/dynobench/envs/jackal/barn_world_0.yaml \
  --motionsFile /home/mo/robot_ws/dynoplan/dynobench/primitives/improved/jackal_primitives_3000_im.bin \
  --models_base_path /home/mo/robot_ws/dynoplan/dynobench/models/ \
  --heuristic 1 \
  --search_timelimit 300000 \
  --delta 1.0 \
  --weight_jerk 0.1 \
  --anytime_search 1 \
  --outFile ../dynobench/result/Anytime_300/barn0/jackal_primitives_3000_im_barn0_trajectory.yaml \
  --results_file ../dynobench/result/Anytime_300/barn0/jackal_primitives_3000_im_barn0_result.yaml \
  2>&1 | tee ../dynobench/result/Anytime_300/barn0/log_3000.log
```
