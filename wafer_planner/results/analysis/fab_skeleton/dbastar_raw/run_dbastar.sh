#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)
# 7 條工廠任務 x db-A* (distmatch_quota_b0 N=1000), 平行, 每條 120 s
S=/tmp/claude-1000/-home-mo-robot-ws/1432eb15-0516-4a5b-bae0-416b0b2176f8/scratchpad/fab
WS=${ROBOT_WS}
BUILD=$WS/third_party/dynoplan/build
LD=$WS/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:$WS/third_party/crocoddyl_install/lib
N=${N:-1000}; NS=${NS:-30000}; TAG=${TAG:-q$N}
PRIM=$WS/wafer_planner/data/primitives/distmatch_quota_b0/jackal_primitives_${N}_distmatch_quota_b0.bin
i=0
for f in ${ROBOT_WS}/wafer_planner/data/envs/fab/fab1_*.yaml; do
  t=$(basename $f .yaml)
  o=$S/dbastar/${t}_$TAG
  (cd $BUILD && /usr/bin/time -f "%e s %M KB" taskset -c $i env LD_LIBRARY_PATH=$LD timeout 900 ./main_dbastar --env_file $f \
     --motionsFile $PRIM --models_base_path $WS/wafer_planner/data/models/ --delta 0.8 --search_timelimit ${TL:-300}000 \
     --anytime_search 0 --outFile ${o}_traj.yaml --results_file ${o}_result.yaml --heuristic 1 --weight_jerk 0.05 \
     --limit_branching_factor 1000000 --fix_seed 1 --num_sample_trials $NS --max_size_heu_map ${MS:-8000} > ${o}.log 2>&1; echo "$t exit $?" >> $S/dbastar/done_$TAG.txt) &
  i=$((i+1))
done
wait
echo ALL >> $S/dbastar/done_$TAG.txt
