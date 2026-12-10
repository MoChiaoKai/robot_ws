#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)
# ==============================================================================
# distmatch 消融實驗：用同一套後處理 (distmatch 的步驟 4-5) 建出拿掉某一項改動的庫
#
#   NAME      輸出類型名稱 -> primitives/ablation/NAME/jackal_primitives_{N}_NAME.bin
#   SRC       輸入 .bin (逗號分隔可多個, 會先合併)
#   DO_SPLIT  1 = 先做 mode 2 split (min 6, max 40, 最多 3 段); 0 = 不切
#   MIN_FREE  碰撞過濾門檻 (0 = 不過濾); 只用訓練地圖
#   MAX_SPLITS   split 每條最多幾段 (預設 3; 1 = 只保留從頭開始的那段)
#   RESAMPLE_K   >0 時, 過濾後依起點 (v,w) 分佈重新抽樣 K 條 (resample.py)
#
# 後處理與 distmatch 完全相同: canon -> (filter) -> mode 3 sort -> 前 10000
#                              -> 隨機起始 yaw (seed 0) -> 切出各規模前綴
# ==============================================================================
set -e

: "${NAME:?}" "${SRC:?}" "${DO_SPLIT:?}" "${MIN_FREE:?}"

WS_DIR="${ROBOT_WS}"
BUILD_DIR="${WS_DIR}/third_party/dynoplan/build"
MODELS_DIR="${WS_DIR}/wafer_planner/data/models/"
OUT_ROOT="${WS_DIR}/wafer_planner/data/primitives/ablation"
TMP="${OUT_ROOT}/tmp_${NAME}"
PY="${WS_DIR}/wafer_planner/offline/distmatch/postprocess.py"
TOTAL=10000
PRIM_COUNTS=(500 1000 3000 5000 8000 10000)

export LD_LIBRARY_PATH=/opt/openrobots/lib:${WS_DIR}/third_party/crocoddyl_install/lib:${LD_LIBRARY_PATH}
mkdir -p "${TMP}" "${OUT_ROOT}/${NAME}"
prim() { ${BUILD_DIR}/main_primitives --dynamics jackal --models_base_path ${MODELS_DIR} "$@"; }

echo "[$(date +%T)] ${NAME}: merge"
prim --mode_gen_id 4 --in_file "${SRC}" --out_file ${TMP}/in.bin > ${TMP}/merge.log 2>&1
grep -h "^merge:" ${TMP}/merge.log || true

if [ "${DO_SPLIT}" = "1" ]; then
    echo "[$(date +%T)] ${NAME}: split"
    prim --mode_gen_id 2 --in_file ${TMP}/in.bin --out_file ${TMP}/split.bin \
        --min_length_cut 6 --max_length_cut 40 --max_splits ${MAX_SPLITS:-3} > ${TMP}/split.log 2>&1
    STAGE=${TMP}/split.bin
else
    STAGE=${TMP}/in.bin
fi

rm -f ${STAGE}.p*.yaml
prim --mode_gen_id 11 --in_file ${STAGE} > /dev/null 2>&1
cat $(ls ${STAGE}.p*.yaml | sort -V) > ${TMP}/all.yaml
python3 ${PY} canon ${TMP}/all.yaml ${TMP}/canon.yaml
SORT_IN=${TMP}/canon.yaml
if [ "${MIN_FREE}" != "0" ]; then
    echo "[$(date +%T)] ${NAME}: filter"
    python3 ${PY} filter ${TMP}/canon.yaml ${TMP}/canon_free.yaml --min_free ${MIN_FREE}
    SORT_IN=${TMP}/canon_free.yaml
fi
if [ "${RESAMPLE_K:-0}" != "0" ]; then
    echo "[$(date +%T)] ${NAME}: resample ${RESAMPLE_K}"
    python3 ${WS_DIR}/wafer_planner/offline/ablation/resample.py ${SORT_IN} ${TMP}/resampled.yaml --k ${RESAMPLE_K}
    SORT_IN=${TMP}/resampled.yaml
fi
prim --mode_gen_id 12 --in_file ${SORT_IN} --out_file ${TMP}/canon.bin > ${TMP}/yamltobin.log 2>&1
echo "[$(date +%T)] ${NAME}: sort $(grep -c '^-$' ${SORT_IN}) primitives"
prim --mode_gen_id 3 --in_file ${TMP}/canon.bin --out_file ${TMP}/sorted.bin \
    --max_num_primitives -1 > ${TMP}/sort.log 2>&1

prim --mode_gen_id 4 --in_file ${TMP}/sorted.bin --max_num_primitives ${TOTAL} \
    --out_file ${TMP}/sorted_top.bin > /dev/null 2>&1
rm -f ${TMP}/sorted_top.bin.p*.yaml
prim --mode_gen_id 11 --in_file ${TMP}/sorted_top.bin > /dev/null 2>&1
python3 ${PY} rerotate ${TMP}/sorted_top.bin.p0.yaml ${TMP}/final.yaml
prim --mode_gen_id 12 --in_file ${TMP}/final.yaml --out_file ${TMP}/${NAME}_all.bin > /dev/null 2>&1
for N in "${PRIM_COUNTS[@]}"; do
    prim --mode_gen_id 4 --in_file ${TMP}/${NAME}_all.bin --max_num_primitives ${N} \
        --out_file ${OUT_ROOT}/${NAME}/jackal_primitives_${N}_${NAME}.bin > /dev/null 2>&1
done
echo "[$(date +%T)] ${NAME}: done ($(grep -c '^-$' ${TMP}/final.yaml) in final)"
