#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)

# 功用: 同時在 CPU Core 0 ~ 5 上平行執行 500, 1000, 3000, 5000, 8000, 10000 條基元的 DB-A* 搜尋與軌跡平滑優化

set -e

# 進入編譯目錄
cd ${ROBOT_WS}/third_party/dynoplan/build

MAP="barn0"
TYPE="mixed"
BUILD_DIR="${ROBOT_WS}/third_party/dynoplan/build"
MODELS_DIR="${ROBOT_WS}/third_party/dynoplan/dynobench/models/"
ENVS_DIR="${ROBOT_WS}/third_party/dynoplan/dynobench/envs/jackal"
PRIM_DIR="${ROBOT_WS}/third_party/dynoplan/dynobench/primitives/${TYPE}"
OUT_DIR="../dynobench/result/Anytime_300_${TYPE}/"
mkdir -p "${OUT_DIR}${MAP}"

PRIM_COUNTS=(500 1000 3000 5000 8000 10000)
CPU_CORES=(0 1 2 3 4 5)

# ==========================================================
# 流程開關控制：
# RUN_SEARCH: 是否執行第一階段 DB-A* 拼接搜尋 (若已搜尋完畢可設為 false)
# RUN_OPTIMIZE: 是否執行第二階段 Crocoddyl DDP 軌跡平滑優化
# ==========================================================
RUN_SEARCH=true
RUN_OPTIMIZE=true


# ==========================================================
# 階段 1: DB-A* 原語拼接搜尋 (平行執行)
# ==========================================================
if [ "$RUN_SEARCH" = true ]; then
    echo "=========================================================="
    echo "Starting Phase 1: DB-A* Search on Core 0~5..."
    echo "=========================================================="
    for i in "${!PRIM_COUNTS[@]}"; do
        N_PRIM="${PRIM_COUNTS[$i]}"
        CORE_ID="${CPU_CORES[$i]}"
        
        PRIM_FILE="${PRIM_DIR}/jackal_primitives_${N_PRIM}_${TYPE}.bin"
        LOG_FILE="${OUT_DIR}${MAP}/jackal_primitives_${N_PRIM}_${TYPE}_${MAP}.log"
        RESULT_FILE="${OUT_DIR}${MAP}/jackal_primitives_${N_PRIM}_${TYPE}_${MAP}_result.yaml"
        TRAJ_FILE="${OUT_DIR}${MAP}/jackal_primitives_${N_PRIM}_${TYPE}_${MAP}_trajectory.yaml"

        taskset -c ${CORE_ID} env LD_LIBRARY_PATH=/opt/openrobots/lib ${BUILD_DIR}/main_dbastar \
          --env_file ${ENVS_DIR}/${MAP}.yaml \
          --motionsFile ${PRIM_FILE} \
          --models_base_path ${MODELS_DIR} \
          --heuristic 1 \
          --search_timelimit 2400000 \
          --delta 0.8 \
          --weight_jerk 0.05 \
          --limit_branching_factor 1000000 \
          --anytime_search 1 \
          --outFile ${TRAJ_FILE} \
          --results_file ${RESULT_FILE} \
          > ${LOG_FILE} 2>&1 &
    done
    wait
    echo "Phase 1: All DB-A* search tasks finished!"
fi


# ==========================================================
# 階段 2: 軌跡優化平滑化 (Crocoddyl DDP 平行執行)
# ==========================================================
if [ "$RUN_OPTIMIZE" = true ]; then
    echo "=========================================================="
    echo "Starting Phase 2: Trajectory Optimization on Core 0~5..."
    echo "=========================================================="
    for i in "${!PRIM_COUNTS[@]}"; do
        N_PRIM="${PRIM_COUNTS[$i]}"
        CORE_ID="${CPU_CORES[$i]}"

        INIT_TRAJ_FILE="${OUT_DIR}${MAP}/jackal_primitives_${N_PRIM}_${TYPE}_${MAP}_trajectory.yaml"
        OPT_RESULT_FILE="${OUT_DIR}${MAP}/jackal_primitives_${N_PRIM}_${TYPE}_${MAP}_opt.yaml"
        OPT_LOG_FILE="${OUT_DIR}${MAP}/jackal_primitives_${N_PRIM}_${TYPE}_${MAP}_opt.log"

        taskset -c ${CORE_ID} env LD_LIBRARY_PATH=/opt/openrobots/lib:${ROBOT_WS}/third_party/crocoddyl_install/lib \
          ${BUILD_DIR}/main_optimization \
          --env_file ${ENVS_DIR}/${MAP}.yaml \
          --init_file ${INIT_TRAJ_FILE} \
          --models_base_path ${MODELS_DIR} \
          --results_file ${OPT_RESULT_FILE} \
          --max_iter 30 \
          --smooth_traj 1 \
          --solver_id 9 \
          --tsearch_min_rate 0.4 \
          --tsearch_max_rate 1.0 \
          --tsearch_num_check 10 \
          > ${OPT_LOG_FILE} 2>&1 &
    done
    wait
    echo "Phase 2: All trajectory optimization tasks finished!"
fi

echo "=========================================================="
echo "All tasks successfully completed!"
echo "Results saved in: ${OUT_DIR}${MAP}"
echo "=========================================================="
