#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)

# ==============================================================================
# 平行多核心生成與優化短運動基元 (Parallel Short Motion Primitives Generator & Optimizer)
# 功用: 同時在 CPU Core 0 ~ 5 上獨立並行：
#       階段 1: 生成 500, 1000, 3000, 5000, 8000, 10000 條短原始基元 (_short.bin)
#       階段 2: 每個 Core 產完後直接調用 Crocoddyl 進行優化平滑 (_short_im.bin)
# ==============================================================================

set -e

# 路徑設定
WS_DIR="${ROBOT_WS}"
BUILD_DIR="${WS_DIR}/dynoplan/build"
MODELS_DIR="${WS_DIR}/dynoplan/dynobench/models/"
OUT_DIR="${WS_DIR}/dynoplan/dynobench/primitives/short"

mkdir -p "${OUT_DIR}"

# 數量與對應 CPU 核心配置
PRIM_COUNTS=(500 1000 3000 5000 8000 10000)
CPU_CORES=(0 1 2 3 4 5)

# 動態庫路徑
export LD_LIBRARY_PATH=/opt/openrobots/lib:${WS_DIR}/crocoddyl_install/lib:${LD_LIBRARY_PATH}

echo "=================================================================="
echo " Starting Parallel Short Primitives Generation & Optimization "
echo " CPU Allocation: Core 0 ~ 5 for ${PRIM_COUNTS[*]} Primitives"
echo " Output Directory: ${OUT_DIR}"
echo " Parameters: ref_time_steps=10, use_random_displacement=1 (Short Scale)"
echo "=================================================================="

pids=()

for i in "${!PRIM_COUNTS[@]}"; do
    N_PRIM="${PRIM_COUNTS[$i]}"
    CORE_ID="${CPU_CORES[$i]}"
    
    RAW_BIN="${OUT_DIR}/jackal_primitives_${N_PRIM}_short.bin"
    RAW_LOG="${OUT_DIR}/jackal_primitives_${N_PRIM}_short.log"
    
    IM_BIN="${OUT_DIR}/jackal_primitives_${N_PRIM}_short_im.bin"
    IM_LOG="${OUT_DIR}/jackal_primitives_${N_PRIM}_short_im.log"
    
    # 每個 Core 獨立在背景執行「生成 -> 直接優化」雙階段流水線
    (
        echo "[Core ${CORE_ID}] Stage 1/2: Generating ${N_PRIM} short primitives..."
        taskset -c ${CORE_ID} ${BUILD_DIR}/main_primitives \
            --mode_gen_id 0 \
            --dynamics jackal \
            --models_base_path ${MODELS_DIR} \
            --ref_time_steps 10 \
            --use_random_displacemenet 1 \
            --max_num_primitives ${N_PRIM} \
            --time_limit -1 \
            --out_file ${RAW_BIN} \
            > ${RAW_LOG} 2>&1
            
        echo "[Core ${CORE_ID}] Stage 2/2: Improving ${N_PRIM} primitives with Crocoddyl solver..."
        taskset -c ${CORE_ID} ${BUILD_DIR}/main_primitives \
            --mode_gen_id 1 \
            --dynamics jackal \
            --models_base_path ${MODELS_DIR} \
            --in_file ${RAW_BIN} \
            --out_file ${IM_BIN} \
            --solver_id 1 \
            --num_threads 1 \
            --time_limit -1 \
            > ${IM_LOG} 2>&1
            
        echo "[Core ${CORE_ID}] Finished both Generation & Optimization for ${N_PRIM} primitives!"
    ) &
    
    pids+=($!)
done

echo "=================================================================="
echo " All 6 worker pipelines have been dispatched in background!"
echo " PIDs: ${pids[*]}"
echo " Monitor raw generation: tail -f ${OUT_DIR}/*_short.log"
echo " Monitor optimization:   tail -f ${OUT_DIR}/*_short_im.log"
echo "=================================================================="

# 等待所有平行核心完成
for pid in "${pids[@]}"; do
    wait $pid
done

echo "=================================================================="
echo " All short primitives have been GENERATED and IMPROVED!"
echo " Final results in: ${OUT_DIR}"
ls -lh "${OUT_DIR}"
echo "=================================================================="
