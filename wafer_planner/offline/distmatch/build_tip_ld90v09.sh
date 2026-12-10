#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)
# 12-08 LD-90 速度上限 0.9 m/s 的 TIP 庫 (敏感度測試), 流程和 tip_ld90s (12-06) 完全相同, 只換車型 data/models_ld90v09
#   1. 原論文流程的庫 paper_ld90v09 取前 3000 條 (同 paper_ld90 的 3000)
#   2. train_solutions.py: 40 張訓練地圖 db-A* + DDP -> data/training_ld90v09
#   3. generate_distmatch_primitives.sh (POLICY split) -> 池 chunks_dmsplit_ld90v09
#   4. quota_library.py β0 r0.3 cap0.6 min_prog0.3, N4000, 選庫種子 0/1/2 -> tip_ld90v09{,_s1,_s2}
set -e
cd ${ROBOT_WS}/wafer_planner
export DM_MODELS=$PWD/data/models_ld90v09/ DM_BUILD=${ROBOT_WS}/third_party/dynoplan/build_release
P=$PWD/data/primitives
export LD_LIBRARY_PATH=${ROBOT_WS}/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:${ROBOT_WS}/third_party/crocoddyl_install/lib:${LD_LIBRARY_PATH}
(cd ${ROBOT_WS} && third_party/dynoplan/build_release/main_primitives --mode_gen_id 4 --dynamics jackal \
  --models_base_path wafer_planner/data/models_ld90v09/ --in_file wafer_planner/data/primitives/paper_ld90v09/jackal_primitives_10000_paper.bin \
  --max_num_primitives 3000 --out_file wafer_planner/data/primitives/paper_ld90v09/jackal_primitives_3000_paper.bin > /dev/null 2>&1)
echo "[$(date +%T)] train_solutions"
DM_TRAIN_OUT=$PWD/data/training_ld90v09 python3 offline/distmatch/train_solutions.py --num_worlds 40 --cores 10 --timelimit 60 \
  --library $P/paper_ld90v09/jackal_primitives_3000_paper.bin > data/training_ld90v09.log 2>&1
tail -1 data/training_ld90v09.log
echo "[$(date +%T)] generate pool"
DM_TYPE=dmsplit_ld90v09 TRAIN_DIR=$PWD/data/training_ld90v09 bash offline/distmatch/generate_distmatch_primitives.sh > $P/dmsplit_ld90v09_gen.log 2>&1
echo "[$(date +%T)] quota libraries"
cd offline/distmatch
for s in 0 1 2; do
  x=$([ $s = 0 ] && echo "" || echo "_s$s")
  python3 quota_library.py --pool chunks_dmsplit_ld90v09 --train ${ROBOT_WS}/wafer_planner/data/training_ld90v09/train_states.npz \
    --total 8000 --counts 4000 --r 0.3 --cap 0.6 --min_prog 0.3 --beta 0 --seed $s --name tip_ld90v09$x > $P/tip_ld90v09$x.log 2>&1 &
done
wait
grep -h n_pool $P/tip_ld90v09*.log
ls $P/tip_ld90v09*/
echo "[$(date +%T)] done"
