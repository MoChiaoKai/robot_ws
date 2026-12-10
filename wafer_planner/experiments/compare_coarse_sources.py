#!/usr/bin/env python3
"""
MPPI 需要 db-A* 嗎? 同一個 MPPI (refine_safe), 換不同來源的粗略路線:
  straight     起點到終點的直線 (等於不給路線)
  grid         8 連通格點 A*, 只考慮幾何: 障礙物依車體內切半徑膨脹 (找不到就改用中心半徑)
  dbastar      db-A* (distmatch) 的粗略路線, 含動作 (當作 MPPI 的初始名目控制)
  dbastar_noU  同一條 db-A* 路線, 但不給動作 (只留幾何, 與 grid 公平比較)
straight / grid 每張圖一條路線, 用 --seeds 個 MPPI seed 取得變異;
dbastar 每張圖用 libs benchmark 裡各個 N 的路線 (seed 0).

用法: python3 compare_coarse_sources.py --out <csv> [--maps barn0 barn4 barn5]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import glob
import heapq
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))

J_MAX = (5.0, 10.0)
R_INSCRIBED = 0.215   # 車體內切半徑 (半寬)
R_CENTER = 0.18       # mppi_refine 的中心點半徑


def grid_astar(sdf, radius):
    """在 Sdf 的距離網格上做 8 連通 A*; 可通行 = 到障礙物距離 >= radius. 回傳 [(x, y), ...] 或 None."""
    D = sdf.D.numpy()
    nx, ny = D.shape
    res, lo = sdf.res, sdf.lo

    def cell(p):
        return (int(round((p[0] - lo[0]) / res)), int(round((p[1] - lo[1]) / res)))

    s, g = cell(sdf.start), cell(sdf.goal)
    free = D >= radius
    free[s], free[g] = True, True
    h = lambda c: math.hypot(c[0] - g[0], c[1] - g[1])
    nbr = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    gcost = {s: 0.0}
    parent = {s: None}
    pq = [(h(s), s)]
    while pq:
        _, c = heapq.heappop(pq)
        if c == g:
            path = []
            while c is not None:
                path.append((lo[0] + c[0] * res, lo[1] + c[1] * res))
                c = parent[c]
            return path[::-1]
        for dx, dy, w in nbr:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or not free[n]:
                continue
            ng = gcost[c] + w
            if ng < gcost.get(n, math.inf):
                gcost[n], parent[n] = ng, c
                heapq.heappush(pq, (ng + h(n), n))
    return None


def build_coarse(env, src, traj_file=None):
    """回傳 (coarse dict, 產生路線的時間 s, 備註)."""
    from mppi_refine import Sdf
    sdf = Sdf(env)
    if src == 'straight':
        return {'states': [list(sdf.start), list(sdf.goal)]}, 0.0, ''
    if src == 'grid':
        for r in (R_INSCRIBED, R_CENTER):
            t0 = time.time()
            path = grid_astar(sdf, r)
            t = time.time() - t0
            if path:
                return {'states': [[x, y, 0, 0, 0] for x, y in path]}, t, f'radius={r}'
        return None, 0.0, 'no grid path'
    with open(traj_file) as f:
        c = yaml.load(f, Loader=yaml.CSafeLoader)
    if src == 'dbastar_noU':
        c = {'states': c['states']}
    return c, None, ''


def job(args):
    env, src, tag, traj_file, seed, t_search = args
    import torch
    torch.set_num_threads(1)
    from mppi_refine import metrics, refine_safe, verify_collision
    coarse, t_build, note = build_coarse(env, src, traj_file)
    row = dict(map=env, source=src, tag=tag, seed=seed, note=note,
               t_coarse_s=t_search if t_build is None else round(t_build, 4))
    if coarse is None:
        row['verified'] = False
        return row
    X, U, info, sdf = refine_safe(env, coarse, j_max=J_MAX, seed=seed)
    row.update(metrics(X, U, sdf, sdf.goal))
    row.update(info)
    row['collision_free_exact'] = verify_collision(X, env)[0]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=f'{_WS}/wafer_planner/results/benchmarks/libs')
    ap.add_argument('--maps', nargs='+', default=['barn0', 'barn4', 'barn5'])
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cores', type=int, default=10)
    args = ap.parse_args()

    jobs = []
    for env in args.maps:
        for src in ('straight', 'grid'):
            for sd in range(args.seeds):
                jobs.append((env, src, '', None, sd, None))
        res = {}
        with open(f'{args.bench}/results.csv') as f:
            import csv
            for r in csv.DictReader(f):
                if r['alg'] == 'dbastar' and r['map'] == env and r['type'] == 'distmatch':
                    res[int(r['N'])] = r
        for tf in sorted(glob.glob(f'{args.bench}/dbastar/{env}/distmatch_*_r0_traj.yaml')):
            N = int(re.search(r'distmatch_(\d+)_r0', tf).group(1))
            t = res.get(N, {}).get('t_raw_first_s') or None
            t = float(t) if t else None
            for src in ('dbastar', 'dbastar_noU'):
                jobs.append((env, src, f'N={N}', tf, 0, t))
    print(f'{len(jobs)} runs', flush=True)

    rows = []
    with ProcessPoolExecutor(args.cores) as ex:
        for r in ex.map(job, jobs):
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ('map', 'source', 'tag', 'seed', 'verified',
                                                    'attempts', 'duration_s', 'note')}), flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print('saved', args.out)


if __name__ == '__main__':
    main()
