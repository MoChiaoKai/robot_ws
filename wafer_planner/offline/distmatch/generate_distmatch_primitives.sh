#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)
# ==============================================================================
# 生成「分佈匹配」(distmatch) 基元庫 —— 不覆蓋現有 long / short / mixed
#
#   0. train_solutions.py : BARN 訓練地圖 (排除 barn0/4/5) 的 DB-A*+Crocoddyl 解
#   1. sample_pairs.py    : 起終點對 (錨點照訓練解經驗分佈取; 每一對用哪種來源依訓練解那一段的品質決定:
#                           靜止 -> static, 換檔 / jerk 超限 -> syn, 乾淨 -> seg, 見 sample_pairs.py;
#                           POLICY=random 為舊版固定比例 (以下比例是 random 的). 終點速度與位移
#                           同向, 15% 靜止起/終點, 40% 直接取自訓練解片段)
#   2. mode 0 (--start_goal_file) + mode 1 : 每個 chunk 一個核心平行優化
#   3. mode 4 合併 -> mode 2 split
#   4. canon -> (局部佔據網格碰撞過濾, 只用訓練地圖) -> mode 3 sort
#      (SE(2) 標準形式下排序, 前 N 條本身即是最分散的子集)
#   5. 每條轉到隨機起始 yaw (讓只有平移不變的規劃器也能用) -> 切出各規模前綴
#
# 輸出: wafer_planner/data/primitives/distmatch/jackal_primitives_{N}_distmatch.bin
# 中間檔: wafer_planner/data/primitives/chunks_distmatch/
#
# 可調環境變數: N_PAIRS (16000) NUM_CHUNKS (10) MIN_FREE (0.10, 0=不過濾)
#              MIN_CUT (6) MAX_CUT (40) MAX_SPLITS (3)
#              SKIP_GEN=1 只重跑步驟 4-5 (沿用已生成的 split.bin)
#              DM_TYPE (distmatch): 輸出名稱, 中間檔在 chunks_<DM_TYPE>/, 庫在 <DM_TYPE>/
#              POLICY (split): 三種來源怎麼選; split = 真實狀態 -> 狀態 (換檔點切開, 11-26 起為主), quality = 依訓練解那一段的品質, decision = 依新不新 (11-10, 較差),
#                       random = 舊版固定比例
#              DUP_R (0.3) MAX_TRY (6): decision 的重複判定半徑與變體重試次數
#              FRAC_SEG (0.40) FRAC_STATIC (0.15): random 時三種來源的比例, 合成 = 其餘 (見 sample_pairs.py)
#              TRAIN_DIR (data/training): 訓練解資料夾 (train_states.npz、runs/、envs/); 工廠庫用 data/training_fab
# ==============================================================================

set -e

WS_DIR="${ROBOT_WS}"
BUILD_DIR="${DM_BUILD:-${WS_DIR}/third_party/dynoplan/build}"      # 12-06: DM_BUILD / DM_MODELS 換執行檔、車型
MODELS_DIR="${DM_MODELS:-${WS_DIR}/wafer_planner/data/models/}"
OUT_ROOT="${WS_DIR}/wafer_planner/data/primitives"
TYPE=${DM_TYPE:-distmatch}
TMP_DIR="${OUT_ROOT}/chunks_${TYPE}"
DIST_DIR="${TRAIN_DIR:-${WS_DIR}/wafer_planner/data/training}"   # TRAIN_DIR: 換訓練解 (例如 data/training_fab)
PY_DIR="${WS_DIR}/wafer_planner/offline/distmatch"

TOTAL=10000
PRIM_COUNTS=(500 1000 3000 5000 8000 10000)
N_PAIRS=${N_PAIRS:-16000}
FRAC_SEG=${FRAC_SEG:-0.40}
FRAC_STATIC=${FRAC_STATIC:-0.15}
POLICY=${POLICY:-split}
DUP_R=${DUP_R:-0.3}
MAX_TRY=${MAX_TRY:-6}
NUM_CHUNKS=${NUM_CHUNKS:-10}
MIN_FREE=${MIN_FREE:-0.10}
MIN_CUT=${MIN_CUT:-6}
MAX_CUT=${MAX_CUT:-40}
MAX_SPLITS=${MAX_SPLITS:-3}

# crocoddyl_install 是對 pinocchio 3.9.0 編的; 系統已升到 4.1, 所以要先找 3.9.0
export LD_LIBRARY_PATH=${WS_DIR}/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:${WS_DIR}/third_party/crocoddyl_install/lib:${LD_LIBRARY_PATH}
mkdir -p "${TMP_DIR}" "${OUT_ROOT}/${TYPE}"

prim() {
    ${BUILD_DIR}/main_primitives --dynamics jackal --models_base_path ${MODELS_DIR} "$@"
}

# ------------------------------------------------------------------
# 0. 訓練地圖解 (已存在就跳過)
# ------------------------------------------------------------------
if [ ! -f "${DIST_DIR}/train_states.npz" ]; then
    echo "[$(date +%T)] training-world solutions"
    python3 ${PY_DIR}/train_solutions.py --num_worlds 40 --cores ${NUM_CHUNKS} --timelimit 60
fi

if [ "${SKIP_GEN:-0}" != "1" ]; then
# ------------------------------------------------------------------
# 1. 抽樣起終點對
# ------------------------------------------------------------------
echo "[$(date +%T)] sampling ${N_PAIRS} start/goal pairs"
python3 ${PY_DIR}/sample_pairs.py --n ${N_PAIRS} --chunks ${NUM_CHUNKS} --states ${DIST_DIR}/train_states.npz \
    --policy ${POLICY} --dup_r ${DUP_R} --max_try ${MAX_TRY} --frac_seg ${FRAC_SEG} --frac_static ${FRAC_STATIC} \
    --out_dir ${TMP_DIR}/pairs | tee ${TMP_DIR}/pairs.log

# ------------------------------------------------------------------
# 2. 平行生成 + 優化
# ------------------------------------------------------------------
echo "[$(date +%T)] generating: ${NUM_CHUNKS} chunks"
pids=()
for ((c = 0; c < NUM_CHUNKS; c++)); do
    RAW="${TMP_DIR}/c${c}.bin"
    IM="${TMP_DIR}/c${c}_im.bin"
    (
        taskset -c ${c} ${BUILD_DIR}/main_primitives --mode_gen_id 0 \
            --dynamics jackal --models_base_path ${MODELS_DIR} \
            --start_goal_file ${TMP_DIR}/pairs/pairs_c${c}.txt \
            --time_limit -1 --out_file ${RAW} > ${RAW}.log 2>&1
        taskset -c ${c} ${BUILD_DIR}/main_primitives --mode_gen_id 1 \
            --dynamics jackal --models_base_path ${MODELS_DIR} \
            --in_file ${RAW} --out_file ${IM} --solver_id 1 --num_threads 1 \
            --time_limit -1 > ${IM}.log 2>&1
    ) &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait $pid; done
echo "[$(date +%T)] chunks done"

# ------------------------------------------------------------------
# 3. 合併 + split
# ------------------------------------------------------------------
LIST=$(ls ${TMP_DIR}/c*_im.bin | sort -V | paste -sd, -)
prim --mode_gen_id 4 --in_file "${LIST}" --out_file ${TMP_DIR}/all_im.bin > ${TMP_DIR}/merge.log 2>&1
prim --mode_gen_id 2 --in_file ${TMP_DIR}/all_im.bin --out_file ${TMP_DIR}/split.bin \
    --min_length_cut ${MIN_CUT} --max_length_cut ${MAX_CUT} --max_splits ${MAX_SPLITS} \
    > ${TMP_DIR}/split.log 2>&1
grep -h "^merge:" ${TMP_DIR}/merge.log || true
fi

# ------------------------------------------------------------------
# 4. 標準形式 -> (碰撞過濾) -> sort
# ------------------------------------------------------------------
# bintoyaml 每 20000 條切一個檔 (.p0.yaml, .p1.yaml, ...): 全部串起來
rm -f ${TMP_DIR}/split.bin.p*.yaml
prim --mode_gen_id 11 --in_file ${TMP_DIR}/split.bin > /dev/null 2>&1
cat $(ls ${TMP_DIR}/split.bin.p*.yaml | sort -V) > ${TMP_DIR}/split_all.yaml
python3 ${PY_DIR}/postprocess.py canon ${TMP_DIR}/split_all.yaml ${TMP_DIR}/canon.yaml
SORT_IN=${TMP_DIR}/canon.yaml
if [ "${MIN_FREE}" != "0" ]; then
    python3 ${PY_DIR}/postprocess.py filter ${TMP_DIR}/canon.yaml ${TMP_DIR}/canon_free.yaml --train_dir ${DIST_DIR} \
        --min_free ${MIN_FREE}
    SORT_IN=${TMP_DIR}/canon_free.yaml
fi
prim --mode_gen_id 12 --in_file ${SORT_IN} --out_file ${TMP_DIR}/canon.bin > ${TMP_DIR}/yamltobin.log 2>&1
echo "[$(date +%T)] sorting"
prim --mode_gen_id 3 --in_file ${TMP_DIR}/canon.bin --out_file ${TMP_DIR}/sorted.bin \
    --max_num_primitives -1 > ${TMP_DIR}/sort.log 2>&1

# ------------------------------------------------------------------
# 5. 隨機起始 yaw + 前綴
# ------------------------------------------------------------------
prim --mode_gen_id 4 --in_file ${TMP_DIR}/sorted.bin --max_num_primitives ${TOTAL} \
    --out_file ${TMP_DIR}/sorted_top.bin > /dev/null 2>&1
rm -f ${TMP_DIR}/sorted_top.bin.p*.yaml
prim --mode_gen_id 11 --in_file ${TMP_DIR}/sorted_top.bin > /dev/null 2>&1
python3 ${PY_DIR}/postprocess.py rerotate ${TMP_DIR}/sorted_top.bin.p0.yaml ${TMP_DIR}/final.yaml
prim --mode_gen_id 12 --in_file ${TMP_DIR}/final.yaml --out_file ${TMP_DIR}/${TYPE}_all.bin > /dev/null 2>&1

for N in "${PRIM_COUNTS[@]}"; do
    prim --mode_gen_id 4 --in_file ${TMP_DIR}/${TYPE}_all.bin --max_num_primitives ${N} \
        --out_file ${OUT_ROOT}/${TYPE}/jackal_primitives_${N}_${TYPE}.bin > /dev/null 2>&1
done

echo "[$(date +%T)] Done. Libraries in ${OUT_ROOT}/${TYPE}"
ls -lh ${OUT_ROOT}/${TYPE}/
