#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)

# ==============================================================================
# 以側滑約束 (|v*w| <= mu*g) 重新生成 Long / Short / Mixed 三種基元庫
#   1. 每種類型以 NUM_CHUNKS 個核心平行生成 (mode 0) 並各自優化 (mode 1)
#   2. 合併成 10000 條的母庫，再取前 N 條作為各規模基元庫 (巢狀子集)
#   3. Mixed = Long 與 Short 交錯 (50-50)
# 輸出: wafer_planner/data/primitives/{long,short,mixed}/jackal_primitives_{N}_{type}.bin
# ==============================================================================

set -e

WS_DIR="${ROBOT_WS}"
BUILD_DIR="${WS_DIR}/third_party/dynoplan/build"
MODELS_DIR="${WS_DIR}/wafer_planner/data/models/"
OUT_ROOT="${WS_DIR}/wafer_planner/data/primitives"
TMP_DIR="${OUT_ROOT}/chunks"

TOTAL=10000
NUM_CHUNKS=10
PER_CHUNK=$((TOTAL / NUM_CHUNKS))
PRIM_COUNTS=(500 1000 3000 5000 8000 10000)

# 長基元: ref_time_steps=25, 全域隨機目標; 短基元: ref_time_steps=10, 局部隨機位移
declare -A REF_STEPS=([long]=25 [short]=10)
declare -A RAND_DISP=([long]=0 [short]=1)

export LD_LIBRARY_PATH=/opt/openrobots/lib:${WS_DIR}/third_party/crocoddyl_install/lib:${LD_LIBRARY_PATH}

mkdir -p "${TMP_DIR}" "${OUT_ROOT}/long" "${OUT_ROOT}/short" "${OUT_ROOT}/mixed"

# ------------------------------------------------------------------
# 階段 1: 平行生成 + 優化
# ------------------------------------------------------------------
for TYPE in long short; do
    echo "[$(date +%T)] Generating ${TYPE}: ${NUM_CHUNKS} x ${PER_CHUNK}"
    pids=()
    for ((c = 0; c < NUM_CHUNKS; c++)); do
        RAW="${TMP_DIR}/${TYPE}_c${c}.bin"
        IM="${TMP_DIR}/${TYPE}_c${c}_im.bin"
        (
            taskset -c ${c} ${BUILD_DIR}/main_primitives \
                --mode_gen_id 0 \
                --dynamics jackal \
                --models_base_path ${MODELS_DIR} \
                --ref_time_steps ${REF_STEPS[$TYPE]} \
                --use_random_displacemenet ${RAND_DISP[$TYPE]} \
                --max_num_primitives ${PER_CHUNK} \
                --time_limit -1 \
                --out_file ${RAW} \
                > ${RAW}.log 2>&1
            taskset -c ${c} ${BUILD_DIR}/main_primitives \
                --mode_gen_id 1 \
                --dynamics jackal \
                --models_base_path ${MODELS_DIR} \
                --in_file ${RAW} \
                --out_file ${IM} \
                --solver_id 1 \
                --num_threads 1 \
                --time_limit -1 \
                > ${IM}.log 2>&1
        ) &
        pids+=($!)
        sleep 1
    done
    for pid in "${pids[@]}"; do wait $pid; done
    echo "[$(date +%T)] ${TYPE} chunks done"
done

# ------------------------------------------------------------------
# 階段 2: 合併母庫並切出各規模子集
# ------------------------------------------------------------------
merge() {
    ${BUILD_DIR}/main_primitives --mode_gen_id 4 --dynamics jackal \
        --models_base_path ${MODELS_DIR} "$@" > /dev/null 2>&1
}

for TYPE in long short; do
    LIST=$(ls ${TMP_DIR}/${TYPE}_c*_im.bin | sort -V | paste -sd, -)
    merge --in_file "${LIST}" --max_num_primitives ${TOTAL} \
        --out_file ${TMP_DIR}/${TYPE}_all.bin
    for N in "${PRIM_COUNTS[@]}"; do
        merge --in_file ${TMP_DIR}/${TYPE}_all.bin --max_num_primitives ${N} \
            --out_file ${OUT_ROOT}/${TYPE}/jackal_primitives_${N}_${TYPE}.bin
    done
done

for N in "${PRIM_COUNTS[@]}"; do
    merge --in_file ${TMP_DIR}/long_all.bin --in_file2 ${TMP_DIR}/short_all.bin \
        --interleave 1 --max_num_primitives ${N} \
        --out_file ${OUT_ROOT}/mixed/jackal_primitives_${N}_mixed.bin
done

echo "[$(date +%T)] Done. Libraries in ${OUT_ROOT}"
ls -lh ${OUT_ROOT}/*/
