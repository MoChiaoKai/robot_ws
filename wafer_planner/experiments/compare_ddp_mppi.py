#!/usr/bin/env python3
"""
公平的 DDP 對照組: 同一條粗略路線, 四種精修
  mppi        mppi_refine.refine_safe            (jerk 控制, 安全濾波, 終端控制器)
  ddp_fair    ddp_refine.refine_ddp              (同一個模型與約束, Crocoddyl BoxFDDP)
  croc_orig   dynoplan 原本的 Crocoddyl 輸出     (加速度控制, 沒有側滑/不倒車/jerk/安全距離; 只讀檔)
  mppi_ms     mppi_ms.refine_ms                  (多段射擊 MPPI, GPU; 用 .venv_gpu 執行, --methods mppi_ms --cores 3)
粗略路線來源 (libs benchmark, --libs 指定基元庫, 預設 distmatch)
  dbastar     db-A* 跑一次的路線
  idb_first   iDb-A* 第一輪 (iDb 內部用原版 Crocoddyl, 會把解加回基元庫)
  idb_best    iDb-A* 原版 Crocoddyl 後 cost 最低的那一輪
三種精修都用 ddp_refine.check 檢查 (終端靜止、側滑、不倒車、上限、jerk、精確連續碰撞).

用法 (需要 crocoddyl Python 介面):
  .venv_croc/bin/python compare_ddp_mppi.py --out <csv>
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

J_MAX = (5.0, 10.0)


def load(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.CSafeLoader)


def to7(states, actions):
    """5 維狀態 + 加速度動作 -> 7 維 (第 k 個狀態的 a = 第 k-1 步的動作, 起點為 0)."""
    X = np.asarray(states, float)
    A = np.vstack([[0.0, 0.0], np.asarray(actions, float)])[:len(X)]
    return np.c_[X, A]


def job(args):
    method, lib, env, src, N, coarse_file, orig_file, save_dir = args
    import torch
    torch.set_num_threads(1 if method != 'mppi_ms' else 2)
    from mppi_refine import Sdf, check, metrics, refine_safe
    row = dict(method=method, lib=lib, map=env, source=src, N=N)
    if method == 'croc_orig':
        if not orig_file or not os.path.exists(orig_file):
            return dict(row, verified=False, note='no file')
        o = load(orig_file) or {}
        if not o.get('states') or not o.get('actions'):
            return dict(row, verified=False, note='empty')
        sdf = Sdf(env)
        X = to7(o['states'], o['actions'])
        ok, res = check(X, env, sdf, J_MAX)
        row.update(metrics(X[:, :5], X[1:, 5:7], sdf, sdf.goal))
        row.update(res, verified=ok, croc_feasible_flag=int(o.get('feasible', 0)))
        return row
    coarse = load(coarse_file)
    if method == 'mppi':
        X, U, info, sdf = refine_safe(env, coarse, j_max=J_MAX)
        X7 = np.c_[X, np.vstack([[0.0, 0.0], U])]
        ok, res = check(X7, env, sdf, J_MAX)
        row.update(metrics(X, U, sdf, sdf.goal))
        row.update(res, mppi_verified=info['verified'], verified=ok, wall_s=info['wall_s'],
                   attempts=info['attempts'])
    else:
        if method == 'mppi_ms':
            from mppi_ms import refine_ms
            X, U, info, sdf = refine_ms(env, coarse, j_max=J_MAX)
        else:
            from ddp_refine import refine_ddp
            X, U, info, sdf = refine_ddp(env, coarse, j_max=J_MAX)
        row.update(metrics(X[:, :5], U, sdf, sdf.goal))
        row.update({k: v for k, v in info.items() if k != 'tried'})
        row['tried'] = json.dumps(info['tried'])
        if save_dir:
            np.save(f'{save_dir}/{method}_{lib}_{env}_{src}_{N}.npy', X)
    return row


def collect(bench, maps, lib='distmatch'):
    """回傳 [(env, src, N, coarse_file, orig_file)] (lib = 基元庫名稱, 檔名前綴)."""
    from compare_idb_iterations import pick_iterations
    out = []
    for env in maps:
        for tf in sorted(glob.glob(f'{bench}/dbastar/{env}/{lib}_*_r0_traj.yaml')):
            N = int(re.search(rf'{lib}_(\d+)_r0', tf).group(1))
            # 逾時沒解出時 db-A* 仍會寫出離終點最近的部分路線, 不算解
            if not (load(tf.replace('_traj.yaml', '_result.yaml')) or {}).get('solved'):
                continue
            out.append((env, 'dbastar', N, tf, tf.replace('_traj.yaml', '_opt.yaml.trajopt.yaml')))
        for rf in sorted(glob.glob(f'{bench}/idbastar/{env}/{lib}_*_r0_result.yaml')):
            N = int(re.search(rf'{lib}_(\d+)_r0', rf).group(1))
            its = pick_iterations(load(rf), 300 * 1000)
            for tag in ('first', 'best'):
                if tag in its:
                    k = its[tag]
                    out.append((env, f'idb_{tag}', N, f'{rf}.trajraw-{k}.yaml', f'{rf}.trajopt-{k}.yaml'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=f'{_WS}/wafer_planner/results/benchmarks/libs')
    ap.add_argument('--maps', nargs='+', default=['barn0', 'barn4', 'barn5'])
    ap.add_argument('--methods', nargs='+', default=['croc_orig', 'mppi', 'ddp_fair'])
    ap.add_argument('--libs', nargs='+', default=['distmatch'])
    ap.add_argument('--save_dir', default=None, help='存精修後的 7 維軌跡 (.npy)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cores', type=int, default=10)
    args = ap.parse_args()
    paths = [(lib, *p) for lib in args.libs for p in collect(args.bench, args.maps, lib)]
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    # DDP 最久, 先排
    order = {'ddp_fair': 0, 'mppi_ms': 0, 'mppi': 1, 'croc_orig': 2}
    jobs = [(m, *p, args.save_dir) for m in sorted(args.methods, key=order.get) for p in paths]
    print(f'{len(paths)} coarse paths, {len(jobs)} jobs', flush=True)
    rows = []
    import pandas as pd
    with ProcessPoolExecutor(args.cores) as ex:
        for r in ex.map(job, jobs):
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ('method', 'lib', 'map', 'source', 'N', 'verified',
                                                    'duration_s', 'jerk_lin_rms', 'wall_s')}), flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)   # 邊跑邊存
    print('saved', args.out)


if __name__ == '__main__':
    main()
