#!/usr/bin/env python3
"""
iDb-A* 的迭代在 MPPI 之後還有沒有用?
對 benchmark 裡每個 iDb-A* run, 取不同迭代的粗略路線 (trajraw-k) 丟給 MPPI 精修:
  first  第一輪的粗略路線 (= db-A* 跑一次)
  best   Crocoddyl 後 cost 最低的那一輪
  last   最後一輪
只取 time_stamp 在預算內的迭代. 每條路線用同一套 refine_safe 設定與指標.

用法: python3 compare_idb_iterations.py --bench <bench dir> --out <csv> [--types distmatch]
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

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))

J_MAX = (5.0, 10.0)


def load(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.CSafeLoader)


def pick_iterations(res, budget_ms):
    """回傳 {'first': k, 'best': k, 'last': k}, k 是 trajraw 的索引."""
    raws, opts = res.get('trajs_raw') or [], res.get('trajs_opt') or []
    infos = res.get('infos_raw') or []
    # 沒解出的回合也可能寫出 states (搜尋到離終點最近的部分路線), 不算解
    ok = [k for k, r in enumerate(raws) if r.get('states') and r['time_stamp'] <= budget_ms
          and (k >= len(infos) or infos[k].get('solved'))]
    if not ok:
        return {}
    feas = [k for k in ok if k < len(opts) and opts[k].get('feasible')]
    best = min(feas, key=lambda k: opts[k]['cost']) if feas else ok[-1]
    return {'first': ok[0], 'best': best, 'last': ok[-1]}


def job(args):
    res_file, env, kind, N, k, tags, t_raw_ms, croc_cost = args
    import torch
    torch.set_num_threads(1)
    from mppi_refine import metrics, refine_safe, verify_collision
    coarse = load(f'{res_file}.trajraw-{k}.yaml')
    X, U, info, sdf = refine_safe(env, coarse, j_max=J_MAX)
    m = metrics(X, U, sdf, sdf.goal)
    m.update(info)
    m.update(map=env, type=kind, N=N, iter=k, tags='+'.join(tags), t_raw_s=round(t_raw_ms / 1000, 3),
             coarse_cost=coarse.get('cost'), croc_cost=croc_cost,
             collision_free_exact=verify_collision(X, env)[0])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=f'{_WS}/wafer_planner/results/benchmarks/libs')
    ap.add_argument('--types', nargs='+', default=['distmatch'])
    ap.add_argument('--budget_s', type=float, default=300)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cores', type=int, default=10)
    args = ap.parse_args()

    jobs = []
    for f in sorted(glob.glob(f'{args.bench}/idbastar/barn*/*_r0_result.yaml')):
        m = re.search(r'/(barn\d+)/(\w+?)_(\d+)_r0_result.yaml', f)
        env, kind, N = m.group(1), m.group(2), int(m.group(3))
        if kind not in args.types:
            continue
        res = load(f)
        its = pick_iterations(res, args.budget_s * 1000)
        opts = res.get('trajs_opt') or []
        for k in sorted(set(its.values())):
            tags = [t for t, kk in its.items() if kk == k]
            croc = opts[k]['cost'] if k < len(opts) and opts[k].get('feasible') else None
            jobs.append((f, env, kind, N, k, tags, res['trajs_raw'][k]['time_stamp'], croc))
    print(f'{len(jobs)} coarse paths', flush=True)

    rows = []
    with ProcessPoolExecutor(args.cores) as ex:
        for r in ex.map(job, jobs):
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ('map', 'N', 'iter', 'tags', 'verified',
                                                    'duration_s', 'jerk_lin_rms')}), flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print('saved', args.out)


if __name__ == '__main__':
    main()
