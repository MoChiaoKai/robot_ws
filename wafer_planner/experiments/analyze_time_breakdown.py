#!/usr/bin/env python3
"""
計算時間花在哪 (results/benchmarks/libs, 只讀檔):
  A. db-A* 搜尋: 每個候選在各步驟的平均時間 (*_result.yaml 的 data.time_*), 以及由計時推算的
     「沒撞到的比例」(啟發式只對沒撞到的候選算) 與「新節點 / 沒撞到的候選」(加節點只對新節點做).
     推算前提: 每次算啟發式、每次加節點的成本與庫無關.
  B. dynoplan DDP (db-A* 之後): 總時間 = 試過的時間比例數 x 步數 x 迭代次數 x 每步每次迭代時間.
     *_opt.yaml 的 info (time_ddp_total = 全部比例, ddp_time = 最後選中的比例), *.trajopt.yaml 的 ddp_iterations.
  C. iDb-A*: 每一輪的 δ、可用基元數 (min(500·1.5^k, 庫大小)), 每個節點的候選數、展開數、搜尋時間、DDP 時間、成本;
     以及每次執行的搜尋 / DDP 時間總和.
用法: python3 analyze_time_breakdown.py
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import glob
import re

import numpy as np
import pandas as pd
import yaml

BENCH = f'{_WS}/wafer_planner/results/benchmarks/libs'
LIBS = ['distmatch', 'long', 'short', 'mixed']
L = yaml.CSafeLoader


def load(p):
    with open(p) as f:
        return yaml.load(f, Loader=L) or {}


def dbastar_search():
    rows = []
    for f in glob.glob(f'{BENCH}/dbastar/*/*_r0_result.yaml'):
        r = load(f)
        if not r.get('solved'):
            continue
        m = re.search(r'dbastar/(\w+)/(\w+)_(\d+)_r0', f)
        d = {k: float(v) for k, v in (r.get('data') or {}).items() if isinstance(v, (int, float))}
        c = d['num_col_motions']
        rows.append(dict(lib=m.group(2), map=m.group(1), N=int(m.group(3)), expands=d['expands'], cand_per_exp=c / d['expands'],
                         us_cand=r['time_search'] / c * 1000,
                         us_collision=d['time_collisions'] / c * 1000, us_transform=d['time_transform_primitive'] / c * 1000,
                         us_hfun=d['time_hfun'] / c * 1000, us_dedup=d['time_nearestNode_search'] / c * 1000,
                         us_add=d['time_nearestNode_add'] / c * 1000))
    x = pd.DataFrame(rows)
    x['new_per_valid_rel'] = x.us_add / x.us_hfun
    print('=== A. db-A* 搜尋: 每個候選的平均時間 [µs] (中位數)')
    print(x.groupby('lib')[['us_cand', 'us_collision', 'us_transform', 'us_hfun', 'us_dedup', 'us_add']].median()
          .reindex(LIBS).round(1).T.to_string())
    r = x.groupby('lib')[['us_hfun', 'new_per_valid_rel']].median().reindex(LIBS)
    print('\n推算 (相對於 long): 沒撞到的比例 ∝ 啟發式時間/候選; 新節點/沒撞到的候選 ∝ 加節點時間/啟發式時間')
    print((r / r.loc['long']).round(2).rename(columns={'us_hfun': '沒撞到的比例', 'new_per_valid_rel': '新節點/沒撞到'}).to_string())
    print('\n新節點/沒撞到 (未正規化) 隨 N:')
    print(x.pivot_table(index='lib', columns='N', values='new_per_valid_rel', aggfunc='median').reindex(LIBS).round(3).to_string())


def dbastar_ddp():
    rows = []
    for f in glob.glob(f'{BENCH}/dbastar/*/*_r0_opt.yaml'):
        if not load(f.replace('_opt.yaml', '_result.yaml')).get('solved'):
            continue
        m = re.search(r'dbastar/(\w+)/(\w+)_(\d+)_r0', f)
        o, t = load(f), load(f + '.trajopt.yaml')
        if not int(o.get('feasible') or 0):
            continue
        info = o.get('info') or {}
        it = re.search(r'ddp_iterations=(\d+)', str(t.get('info', '')))
        n0 = len(load(f.replace('_opt.yaml', '_traj.yaml'))['states']) - 1
        n1 = int(t['num_states']) - 1
        rows.append(dict(lib=m.group(2), N=int(m.group(3)), t_total=info['time_ddp_total'] / 1000, t_final=info['ddp_time'] / 1000,
                         n_coarse=n0, n_final=n1, iters=int(it.group(1)), ms_step_iter=info['ddp_time'] / (n1 * int(it.group(1)))))
    x = pd.DataFrame(rows)
    x['solves_est'] = x.t_total / x.t_final
    print('\n=== B. db-A* 之後的 dynoplan DDP (可行者中位數)')
    print(x.groupby('lib')[['t_total', 't_final', 'solves_est', 'n_coarse', 'n_final', 'iters', 'ms_step_iter']].median()
          .reindex(LIBS).round(2).T.to_string())


def idbastar():
    rows = []
    for f in sorted(glob.glob(f'{BENCH}/idbastar/*/*_r0_result.yaml')):
        r = load(f)
        m = re.search(r'idbastar/(\w+)/(\w+)_(\d+)_r0', f)
        raws, infos, opts, iopt = (r.get(k) or [] for k in ('trajs_raw', 'infos_raw', 'trajs_opt', 'infos_opt'))
        for k, inf in enumerate(infos):
            if k >= len(raws) or raws[k]['time_stamp'] > 300000:
                break
            row = dict(lib=m.group(2), map=m.group(1), N=int(m.group(3)), it=k, delta=inf.get('delta'),
                       usable=min(int(500 * 1.5 ** k), int(inf.get('num_primitives', 0))),
                       expands=inf.get('expands'), cand=inf.get('num_col_motions', 0) / max(inf.get('expands', 1), 1),
                       t_search=inf.get('time_search', 0) / 1000)
            if k < len(iopt):
                row.update(t_ddp=iopt[k].get('time_ddp_total', 0) / 1000,
                           cost=opts[k].get('cost') if k < len(opts) and opts[k].get('feasible') else np.nan)
            rows.append(row)
    d = pd.DataFrame(rows)
    g = d.groupby(['lib', 'map', 'N'])
    run = pd.DataFrame({'輪數': g.size(), '搜尋總時間 [s]': g.t_search.sum(), 'DDP 總時間 [s]': g.t_ddp.sum()})
    run['搜尋占比'] = run['搜尋總時間 [s]'] / (run['搜尋總時間 [s]'] + run['DDP 總時間 [s]'])
    print('\n=== C. iDb-A*: 每次執行 (300 s 內, 中位數)')
    print(run.groupby('lib').median().reindex(LIBS).round(2).T.to_string())
    print('\n每一輪 (中位數; 只列至少一半執行有跑到的輪)')
    k_max = int(d.groupby('lib').it.apply(lambda s: s.value_counts().loc[lambda c: c >= 9].index.max()).min())
    for col, name in (('delta', 'δ'), ('usable', '可用基元數'), ('cand', '每個節點的候選數'), ('expands', '展開數'),
                      ('t_search', '搜尋時間 [s]'), ('t_ddp', 'DDP 時間 [s]'), ('cost', 'DDP 後時長 [s]')):
        print(name)
        print(d[d.it <= k_max].pivot_table(index='lib', columns='it', values=col, aggfunc='median').reindex(LIBS).round(2).to_string())


if __name__ == '__main__':
    pd.set_option('display.width', 200)
    dbastar_search()
    dbastar_ddp()
    idbastar()
