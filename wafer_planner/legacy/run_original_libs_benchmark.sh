#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)
# 一鍵執行公平比對 benchmark (bench_v3)，跑完自動產生分析報告。
# 背景執行、可中斷後重跑 (已完成的 run 會自動跳過)。
#   bash ~/robot_ws/scripts/run_bench_v3.sh            # 完整 540 runs
#   bash ~/robot_ws/scripts/run_bench_v3.sh --smoke    # 先跑 2 個 run 確認環境 OK
#   tail -f ~/robot_ws/dynoplan/dynobench/result/bench_v3/run.log   # 看進度

set -e
WS=${ROBOT_WS}
OUT=${WS}/dynoplan/dynobench/result/bench_v3
mkdir -p ${OUT}

if [ "$1" == "--smoke" ]; then
    python3 ${WS}/scripts/run_benchmark_fair.py --reps 1 --maps barn5 --types long \
        --counts 500 --timelimit 60 --cores 2 --csv ${OUT}/smoke.csv
    cat ${OUT}/smoke.csv
    exit 0
fi

nohup bash -c "python3 ${WS}/scripts/run_benchmark_fair.py --reps 5 --timelimit 300 --cores 10 \
    && python3 ${WS}/scripts/analyze_benchmark_fair.py ${OUT}/results.csv" \
    > ${OUT}/run.log 2>&1 &
echo "started (pid $!). progress: tail -f ${OUT}/run.log"
