#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)
# 12-04 降低加速度實驗: 對 acc10 / acc5 依序 調參 -> 10 次正式比較 -> 分析
cd ${ROBOT_WS}/wafer_planner/experiments
for R in acc10 acc5; do
  python3 paper_repro.py tune --robot $R --trials 3 > ../results/paper_repro_${R}_tune.log 2>&1
  python3 paper_repro.py run --robot $R > ../results/paper_repro_${R}.log 2>&1
  python3 paper_repro.py analyze --robot $R 2>&1 | grep -v -i warn
done
