#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)
# MBD 完整驗證 (2026-11-07): 公平 DDP (CPU 平行) -> MBD 新/舊預設 (GPU 依序) -> 用 DDP 時長的 MBD -> 彙整
set -e
cd ${ROBOT_WS}/wafer_planner/experiments
OLD='{"init_track": false, "th_select": false, "start_sigma": 0.2}'
${ROBOT_WS}/.venv_croc/bin/python mbd_barn_all.py ddp --cores 11
${ROBOT_WS}/.venv_gpu/bin/python mbd_barn_all.py mbd trk_s5 '{}' j16m10d4 "$OLD"
${ROBOT_WS}/.venv_gpu/bin/python mbd_barn_all.py matched trk_s5 '{}' j16m10d4 "$OLD"
python3 mbd_barn_all.py analyze trk_s5 j16m10d4 > ../results/analysis/mppi/mbd_barn_all/summary.txt 2>/dev/null
echo ALL_DONE
