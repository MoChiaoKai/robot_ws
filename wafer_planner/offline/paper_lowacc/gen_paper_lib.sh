#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)
# ==============================================================================
# 12-04 降低加速度實驗: 用原論文流程, 給指定車型生成基元庫 (同 data/primitives/paper_split 的 Jackal 版做法)
#   1. 10 核心平行: mode 0 隨機起終點 + 最佳化 (ref_time_steps 25, 全域隨機目標) -> mode 1 改善 (free-time)
#   2. mode 4 合併成 10000 條 long_all
#   3. mode 2 隨機切段 (預設 min/max_length_cut 5/20, max_splits 10) -> mode 3 排序, 取前 10000 條
# 用法: gen_paper_lib.sh <models 資料夾名, 例如 models_acc10>
# 輸出: data/primitives/paper_<models 名去掉 models_>/jackal_primitives_10000_paper_split.bin
# ==============================================================================
set -e
WS=${ROBOT_WS}
B=${WS}/third_party/dynoplan/build_release
M=${WS}/wafer_planner/data/$1/
TAG=${1#models_}
OUT=${WS}/wafer_planner/data/primitives/paper_${TAG}
TMP=${OUT}/chunks
export LD_LIBRARY_PATH=$(cd ${WS}/wafer_planner/experiments && python3 -c "import run_benchmark as R; print(R.LD)")
mkdir -p ${TMP}
P() { ${B}/main_primitives --dynamics jackal --models_base_path ${M} "$@"; }

echo "[$(date +%T)] ${TAG}: generate 10 x 1000"
pids=()
for c in $(seq 0 9); do
  (
    [ -f ${TMP}/c${c}_im.bin ] && exit 0
    taskset -c ${c} ${B}/main_primitives --mode_gen_id 0 --dynamics jackal --models_base_path ${M} \
      --ref_time_steps 25 --use_random_displacemenet 0 --max_num_primitives 1000 --time_limit -1 \
      --out_file ${TMP}/c${c}.bin > ${TMP}/c${c}.bin.log 2>&1
    taskset -c ${c} ${B}/main_primitives --mode_gen_id 1 --dynamics jackal --models_base_path ${M} \
      --in_file ${TMP}/c${c}.bin --out_file ${TMP}/c${c}_im.bin --solver_id 1 --num_threads 1 --time_limit -1 \
      > ${TMP}/c${c}_im.bin.log 2>&1
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
echo "[$(date +%T)] ${TAG}: merge / split / sort"
LIST=$(ls ${TMP}/c*_im.bin | sort -V | paste -sd, -)
P --mode_gen_id 4 --in_file "${LIST}" --max_num_primitives 10000 --out_file ${TMP}/long_all.bin > ${TMP}/long_all.bin.log 2>&1
P --mode_gen_id 2 --in_file ${TMP}/long_all.bin --out_file ${OUT}/long_split.bin --max_num_primitives 1000000 \
  > ${OUT}/long_split.bin.log 2>&1
P --mode_gen_id 3 --in_file ${OUT}/long_split.bin --out_file ${OUT}/jackal_primitives_10000_paper.bin \
  --max_num_primitives 10000 > ${OUT}/jackal_primitives_10000_paper.bin.log 2>&1
ls -la ${OUT}
echo "[$(date +%T)] ${TAG}: done"
