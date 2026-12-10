#!/bin/bash
ROBOT_WS="${ROBOT_WS:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)}"   # 工作區根目錄 (wafer_planner/ 的上一層)
# 主方法 (split 池) 的消融: 等 cmp_* 跑完 -> 建庫 -> GPU 搜尋 -> DDP. 依序跑, 不同時跑 (避免影響時間). 12-01
cd ${ROBOT_WS}/wafer_planner
B=results/benchmarks/gpu_dbastar
miss=0
until grep -q CMP_ALL_DONE $B/cmp_run.log; do
  if pgrep -f "gpu_dbastar_(bench|ddp).py --configs src_split_n4000" > /dev/null; then miss=0; else miss=$((miss + 1)); fi
  [ $miss -ge 3 ] && { echo "cmp 沒有正常結束"; exit 1; }
  sleep 20
done
Q="python3 offline/distmatch/quota_library.py --pool chunks_dmsplit --total 8000 --counts 500 1000 2000 4000 8000"
D6="--r 0.3 --cap 0.6 --min_prog 0.3"
python3 offline/distmatch/trace_pool_sources.py --pool chunks_dmsplit || exit 1
J=()
for s in 0 1 2; do
  x=""; [ $s -gt 0 ] && x="_s$s"
  for b in 0.25 0.5; do J+=("$Q $D6 --beta $b --seed $s --name dmsplit_quota_d0.6_b$b$x"); done
  J+=("$Q $D6 --beta 0 --seed $s --drop seg --name dmsplit_noDirect_quota_d0.6_b0$x")
  J+=("$Q $D6 --beta 0 --seed $s --drop split --name dmsplit_noCut_quota_d0.6_b0$x")
  J+=("$Q $D6 --beta 0 --seed $s --drop static --name dmsplit_noRest_quota_d0.6_b0$x")
  J+=("$Q $D6 --beta 0 --seed $s --random_yaw --name dmsplit_quota_ryaw_d0.6_b0$x")
done
J+=("$Q --r 0.4 --cap 0.8 --min_prog 0.4 --beta 0 --name dmsplit_quota_d0.8_b0")
J+=("$Q --r 0.35 --cap 0.7 --min_prog 0.35 --beta 0 --name dmsplit_quota_d0.7_b0")
J+=("$Q --r 0.25 --cap 0.5 --min_prog 0.25 --beta 0 --name dmsplit_quota_d0.5_b0")
J+=("$Q --r 0.2 --cap 0.4 --min_prog 0.2 --beta 0 --name dmsplit_quota_d0.4_b0")
J+=("$Q $D6 --beta 0 --se2 --name dmsplit_quota_se2_d0.6_b0")
printf '%s\n' "${J[@]}" | OMP_NUM_THREADS=1 xargs -P 8 -I{} bash -c '{}' || echo "有庫建失敗"
C=$(python3 - <<'P'
import sys
sys.path.insert(0, 'experiments')
import gpu_dbastar_bench as b
import os
ok = [k for k, c in b.CONFIGS.items() if k.startswith(('spb', 'spx', 'spyaw', 'spd', 'spse2', 'spc_'))
      and os.path.exists(f'{b.PRIMS}/{c["lib"]}/jackal_primitives_{c["n"]}_{c["lib"]}.bin')]
print(' '.join(ok))
P
)
echo "configs: $(echo $C | wc -w)"
cd experiments
python3 gpu_dbastar_bench.py --configs $C && python3 gpu_dbastar_ddp.py --configs $C && echo SPLIT_ALL_DONE
