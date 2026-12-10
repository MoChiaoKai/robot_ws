#!/usr/bin/env python3
"""MBD 平滑化調參: 每個設定在 18 條 db-A* 粗略路線 (libs benchmark, distmatch, barn0/4/5 x 6 個 N) 上跑 refine_mbd,
結果寫到 results/analysis/mppi/mbd_smooth/<cfg>.csv (軌跡存 traj/<cfg>_<map>_<N>.npy).

用法 (GPU venv):
  .venv_gpu/bin/python mbd_smooth_sweep.py base '{}' ks2 '{"noise_ks": 2}' ...
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import json
import os
import sys

WP = f'{_WS}/wafer_planner'
sys.path.insert(0, f'{WP}/online')
sys.path.insert(0, f'{WP}/experiments')
import numpy as np
import pandas as pd
import yaml

import mbd_refine as M
from compare_ddp_mppi import collect
from mppi_refine import metrics

OUT = f'{WP}/results/analysis/mppi/mbd_smooth'


def run_cfg(name, w):
    w = dict(w)
    seed = w.pop('seed', 0)                 # 取樣的隨機種子 (不是 MBD 權重)
    hfrom = w.pop('horizon_from', None)     # 固定時域 = 這個設定的軌跡步數 - 1 (不做 rate 搜尋; 同時長下比 jerk)
    os.makedirs(f'{OUT}/traj', exist_ok=True)
    paths = [(e, N, cf) for (e, s, N, cf, _) in collect(f'{WP}/results/benchmarks/libs', ['barn0', 'barn4', 'barn5'])
             if s == 'dbastar']
    rows = []
    for env, N, cf in paths:
        hz = None if hfrom is None else len(np.load(f'{OUT}/traj/{hfrom}_{env}_{N}.npy')) - 2
        X, U, info, sdf = M.refine_mbd(env, yaml.load(open(cf), Loader=yaml.CSafeLoader), j_max=(5., 10.), w=w, seed=seed,
                                       horizon=hz)
        np.save(f'{OUT}/traj/{name}_{env}_{N}.npy', X)
        r = dict(cfg=name, w=json.dumps(w), map=env, N=N, horizon=hz, **metrics(X[:, :5], U, sdf, sdf.goal))
        r.update({k: v for k, v in info.items() if k != 'tried'})
        r['bad'] = json.dumps(info['tried'][-1]['bad'])
        rows.append(r)
        pd.DataFrame(rows).to_csv(f'{OUT}/{name}.csv', index=False)
        print(name, env, N, r['verified'], r['rate'], r['duration_s'], r['jerk_lin_rms'], r['jerk_ang_rms'],
              r['wall_s'], flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    for name, w in zip(a[::2], a[1::2]):
        run_cfg(name, json.loads(w))
    print('done')
