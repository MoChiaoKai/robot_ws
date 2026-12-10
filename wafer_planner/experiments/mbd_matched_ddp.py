#!/usr/bin/env python3
"""同時長比 jerk: 在公平 DDP 通過的 db-A* 路線上, MBD 用與 DDP 相同的總時長 (時域 = DDP 步數 - 1, settle 通常多 1 步).
(偏向 DDP: 時長是 DDP 自己的 rate 搜尋選的.) 結果寫到 results/analysis/mppi/mbd_smooth/matched_<cfg>.csv.

用法 (GPU venv):
  .venv_gpu/bin/python mbd_matched_ddp.py base '{}' trk_s5 '{"init_track": true, ...}'
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import json
import sys

WP = f'{_WS}/wafer_planner'
sys.path.insert(0, f'{WP}/online')
import numpy as np
import pandas as pd
import yaml

import mbd_refine as M
from mppi_refine import DT, metrics

R = f'{WP}/results/analysis/mppi'


def run_cfg(name, w):
    w = dict(w)
    seed = w.pop('seed', 0)
    d = pd.read_csv(f'{R}/ddp_fair.csv')
    d = d[(d.method == 'ddp_fair') & (d.source == 'dbastar') & (d.verified == True)]
    rows = []
    for _, q in d.iterrows():
        env, N = q['map'], int(q.N)
        c = yaml.load(open(f'{WP}/results/benchmarks/libs/dbastar/{env}/distmatch_{N}_r0_traj.yaml'), Loader=yaml.CSafeLoader)
        h = int(round(q.duration_s / DT)) - 1
        X, U, info, sdf = M.refine_mbd(env, c, j_max=(5., 10.), w=w, seed=seed, horizon=h)
        np.save(f'{R}/mbd_smooth/traj/matched_{name}_{env}_{N}.npy', X)
        r = dict(cfg=name, map=env, N=N, horizon=h, ddp_duration=q.duration_s, ddp_jerk_lin_rms=q.jerk_lin_rms,
                 ddp_jerk_ang_rms=q.jerk_ang_rms, ddp_min_clearance_m=q.min_clearance_m, **metrics(X[:, :5], U, sdf, sdf.goal))
        r.update({k: v for k, v in info.items() if k != 'tried'})
        r['bad'] = json.dumps(info['tried'][-1]['bad'])
        rows.append(r)
        pd.DataFrame(rows).to_csv(f'{R}/mbd_smooth/matched_{name}.csv', index=False)
        print(name, env, N, r['verified'], r['bad'], 'dur MBD %.1f DDP %.1f' % (r['duration_s'], q.duration_s),
              'jl %.2f/%.2f ja %.2f/%.2f' % (r['jerk_lin_rms'], q.jerk_lin_rms, r['jerk_ang_rms'], q.jerk_ang_rms), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    for name, w in zip(a[::2], a[1::2]):
        run_cfg(name, json.loads(w))
    print('done')
