#!/usr/bin/env python3
"""
同一條 DB-A* 粗略路線, 比較兩種精修:
  crocoddyl  bench 已存的 *_opt.yaml.trajopt.yaml (main_optimization 的結果)
  mppi       wafer_planner/online/mppi_refine.py (jerk 為控制量, CPU)
用 mppi_refine.metrics 計算同一套指標 (時長、曲折度、換檔、jerk、側滑、clearance)。

用法: python3 compare_mppi_crocoddyl.py --bench <bench dir> --out <csv> [--cores 10]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))


J_MAX = (5.0, 10.0)


def job(args):
    traj, opt, env, kind, N, j_max = args
    import torch
    torch.set_num_threads(1)
    from mppi_refine import Sdf, RefPath, Refiner, metrics, DEFAULT_W, refine_safe, verify_collision
    sdf = Sdf(env)
    rows = []
    # crocoddyl
    if opt and os.path.exists(opt):
        o = yaml.load(open(opt), Loader=yaml.CSafeLoader) or {}
        if o.get('states') and o.get('actions'):
            m = metrics(o['states'], o['actions'], sdf, sdf.goal)
            m.update(method='crocoddyl', feasible_flag=int(o.get('feasible', 0)),
                     collision_free_exact=verify_collision(o['states'], env)[0])
            rows.append(m)
    # mppi
    c = yaml.load(open(traj), Loader=yaml.CSafeLoader)
    X, U, info, _ = refine_safe(env, c, dict(DEFAULT_W), j_max=j_max)
    m = metrics(X, U, sdf, sdf.goal)
    m.update(info)
    m.update(method='mppi', j_max=f'{j_max[0]},{j_max[1]}',
             collision_free_exact=verify_collision(X, env)[0])
    # 粗略路線本身的指標 (動作是基元串接, 接點處 jerk 不連續)
    if c.get('states') and c.get('actions'):
        mc = metrics(c['states'], c['actions'], sdf, sdf.goal)
        mc.update(method='coarse', collision_free_exact=verify_collision(c['states'], env)[0])
        rows.append(mc)
    rows.append(m)
    for r in rows:
        r.update(map=env, type=kind, N=N, coarse=traj)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=f'{_WS}/wafer_planner/results/benchmarks/libs')
    ap.add_argument('--types', nargs='+', default=['distmatch', 'long', 'short', 'mixed'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--cores', type=int, default=10)
    ap.add_argument('--j_max', default='5,10')
    args = ap.parse_args()
    jobs = []
    for f in sorted(glob.glob(f'{args.bench}/dbastar/barn*/*_r0_traj.yaml')):
        m = re.search(r'/(barn\d+)/(\w+?)_(\d+)_r0_traj.yaml', f)
        env, kind, N = m.group(1), m.group(2), int(m.group(3))
        if kind not in args.types:
            continue
        jobs.append((f, f.replace('_traj.yaml', '_opt.yaml.trajopt.yaml'), env, kind, N,
                     tuple(float(v) for v in args.j_max.split(','))))
    print(f'{len(jobs)} coarse paths', flush=True)
    rows = []
    with ProcessPoolExecutor(args.cores) as ex:
        for r in ex.map(job, jobs):
            rows += r
            mp = [x for x in r if x['method'] == 'mppi'][0]
            print(json.dumps({k: mp.get(k) for k in ('map', 'type', 'N', 'verified', 'attempts', 'duration_s', 'jerk_lin_max', 'gear_changes')}), flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print('saved', args.out)


if __name__ == '__main__':
    main()
