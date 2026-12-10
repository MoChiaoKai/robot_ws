#!/usr/bin/env python3
"""
格點 A* 對 db-A* (主設定), 後端都是同一個 dynoplan DDP (main_optimization, tsearch 0.4-2.0), BARN 260 張 (12-03).
  grid     8 連通格點 A* (fab_skeleton_ablation.build_grid: 車體內切半徑膨脹、平滑、依曲率排速度曲線),
           只有幾何, 起終點航向不考慮. 動作 = 速度差分 / DT. 一張圖一條路線 (沒有隨機性).
  db-A*    主設定 tip_s{0,1,2} (= tipc_b15n1k64_s*: TIP N4000、時間下界、分桶 1.5 看 3x3、截斷 64/16), 3 個選庫種子.
步驟:
  python3 grid_vs_dbastar_barn.py build      # 產生 results/benchmarks/gpu_dbastar/grid_astar/<地圖>_{traj,result}.yaml
  python3 gpu_dbastar_ddp.py --configs grid_astar
  python3 grid_vs_dbastar_barn.py analyze    # results/analysis/grid_vs_dbastar/{runs.csv,tables.md}
iDb-A* (12-03): CPU dynoplan main_idbastar, TIP N4000 (種子 0), δ0 0.8 × 0.9 每輪, 最多 3 個解, 60 s, roadmap 啟發函數
  (barn_all/heu_maps), 內部 DDP 同上 (tsearch 0.4-2.0). 取第一個可行解 (first) 和最好的解 (best).
  python3 run_benchmark.py --algs idbastar --types dmsplit_quota_d0.6_b0 --counts 4000 --reps 1 --maps <260 張>
      --envs ../data/envs/barn_test --tsearch_max_rate 2.0 --timelimit 60 --out ../results/benchmarks/idb_barn260
      --bin_dir ../results/benchmarks/idb_barn260/cfg --cores 10
  python3 grid_vs_dbastar_barn.py idb        # results/analysis/grid_vs_dbastar/{idb_runs.csv,idb_tables.md}
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))

WP = f'{_WS}/wafer_planner'
G = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/grid_vs_dbastar'
MAPS = open(f'{WP}/data/envs/barn_test/maps.txt').read().split()
DT = 0.1
DB = [f'tipc_b15n1k64_s{s}' for s in (0, 1, 2)]


def build_one(m):
    import torch
    torch.set_num_threads(1)
    from fab_skeleton_ablation import build_grid
    d = f'{G}/grid_astar'
    t0 = time.time()
    c = build_grid(m)
    wall = time.time() - t0
    res = dict(solved=c is not None, status='SOLVED' if c else 'NO_PATH', cost=None,
               time_search=(c['t_astar_s'] if c else wall) * 1000, time_total_wall=wall,
               data=dict(expands=0, candidates=0))
    if c:
        S = np.asarray(c['states'], float)
        A = np.diff(S[:, 3:5], axis=0) / DT
        with open(f'{d}/{m}_traj.yaml', 'w') as f:
            yaml.safe_dump(dict(states=S.round(6).tolist(), actions=A.round(6).tolist()), f, default_flow_style=None)
        res.update(cost=round((len(S) - 1) * DT, 3), radius=c['radius'], sigma=c['sigma'], length_m=c['length_m'])
    with open(f'{d}/{m}_result.yaml', 'w') as f:
        yaml.safe_dump(res, f)
    return m, res['solved'], round(wall, 2)


def build():
    os.makedirs(f'{G}/grid_astar', exist_ok=True)
    with Pool(8) as p:
        for m, ok, w in p.imap_unordered(build_one, MAPS):
            print(m, ok, w, flush=True)


def analyze():
    from compare_split_vs_all import one
    os.makedirs(OUT, exist_ok=True)
    jobs = [('grid A*', 'grid_astar', 0, 0, m) for m in MAPS] + \
           [('db-A*', c, 4000, s, m) for s, c in enumerate(DB) for m in MAPS]
    with Pool(4) as p:
        D = pd.DataFrame(p.map(one, jobs, chunksize=20))
    D.to_csv(f'{OUT}/runs.csv', index=False)
    F = D[D.feasible == 1]
    rows = {}
    for l in ('grid A*', 'db-A*'):
        d, f = D[D.lib == l], F[F.lib == l]
        tot = (d.t_ms / 1000 + d.ddp_s)
        rows[l] = {'Coarse path found (%)': 100 * d.solved.mean(), 'DDP feasible (%)': 100 * d.feasible.mean(),
                   'Trajectory duration, median (s)': f.cost.median(), 'Trajectory duration, mean (s)': f.cost.mean(),
                   'Path length (m)': f.length.median(), 'Curvature (rad/m)': f.curv.median(),
                   'Jerk RMS, linear': f.jerk_lin.median(), 'Jerk RMS, angular': f.jerk_ang.median(),
                   'Dimensionless jerk': f.dimless.median(), 'Reversing (% of trajectories)': 100 * (f.reverse_m > 0.05).mean(),
                   'Coarse duration, median (s)': d.c_T.median(), 'Coarse search time, median (ms)': d.t_ms.median(),
                   'DDP time, median (s)': f.ddp_s.median(), 'Computation time, median (s)': tot[d.feasible == 1].median()}
    T = pd.DataFrame(rows)
    out = ['## grid A* vs db-A* (main config), same dynoplan DDP, BARN 260\n',
           'db-A*: 3 library seeds (780 runs); grid A*: 1 run per map (260).\n', T.round(3).to_markdown(), '']
    # 成對: 每個種子分開
    g = D[D.lib == 'grid A*'].set_index('map')
    pr = []
    for s, c in enumerate(DB):
        b = D[(D.lib == 'db-A*') & (D.seed == s)].set_index('map')
        both_f = (g.feasible == 1) & (b.feasible == 1)
        only_g, only_b = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
        r = dict(seed=s, both=int(both_f.sum()), only_grid=only_g, only_dbastar=only_b,
                 mcnemar_p=binomtest(only_g, only_g + only_b).pvalue if only_g + only_b else 1.0)
        for k in ('cost', 'jerk_lin', 'jerk_ang', 'dimless', 'length'):
            x, y = b.loc[both_f, k], g.loc[both_f, k]
            r[f'{k} ratio (db/grid, median)'] = float((x / y).median())
            r[f'{k} p'] = float(wilcoxon(x, y).pvalue)
        pr.append(r)
    out += ['## Paired by map (each db-A* seed vs grid A*)\n', pd.DataFrame(pr).round(4).to_markdown(index=False), '']
    open(f'{OUT}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


def quality(S, A):
    S, A = np.asarray(S, float), np.asarray(A, float)
    step = np.hypot(*np.diff(S[:, :2], axis=0).T)
    L = step.sum()
    dth = np.abs((np.diff(S[:, 2]) + np.pi) % (2 * np.pi) - np.pi)
    J = np.diff(A, axis=0) / DT
    v = S[:, 3]
    T = (len(S) - 1) * DT
    jl = np.sqrt((J[:, 0] ** 2).mean())
    return dict(cost=T, length=L, curv=dth.sum() / max(L, 1e-9), jerk_lin=jl, jerk_ang=np.sqrt((J[:, 1] ** 2).mean()),
                reverse_m=step[v[:-1] < -0.05].sum(), dimless=jl ** 2 * T ** 6 / L ** 2)


def idb_one(m):
    f = f'{G}/../idb_barn260/idbastar/{m}/dmsplit_quota_d0.6_b0_4000_r0_result.yaml'
    out = []
    d = yaml.load(open(f), Loader=yaml.CSafeLoader) if os.path.exists(f) else {}
    feas = [t for t in (d.get('trajs_opt') or []) if t.get('feasible') and t['time_stamp'] <= 60000]
    for kind in ('first', 'best'):
        r = dict(lib=f'iDb-A* ({kind})', map=m, feasible=int(bool(feas)))
        if feas:
            t = min(feas, key=lambda x: x['time_stamp']) if kind == 'first' else min(feas, key=lambda x: x['cost'])
            r.update(quality(t['states'], t['actions']), t_s=t['time_stamp'] / 1000, n_sol=len(feas))
        out.append(r)
    return out


def idb():
    with Pool(6) as p:
        I = pd.DataFrame([r for rs in p.map(idb_one, MAPS) for r in rs])
    I.to_csv(f'{OUT}/idb_runs.csv', index=False)
    D = pd.read_csv(f'{OUT}/runs.csv')
    D['t_s'] = D.t_ms / 1000 + D.ddp_s
    g = D[D.lib == 'grid A*'].set_index('map')
    rows = {}
    for l, d in [('grid A*', D[D.lib == 'grid A*']), ('iDb-A* (first)', I[I.lib == 'iDb-A* (first)']),
                 ('iDb-A* (best)', I[I.lib == 'iDb-A* (best)']), ('db-A* (main)', D[D.lib == 'db-A*'])]:
        f = d[d.feasible == 1]
        rows[l] = {'Feasible (%)': 100 * d.feasible.mean(), 'Trajectory duration, median (s)': f.cost.median(),
                   'Trajectory duration, mean (s)': f.cost.mean(), 'Path length (m)': f.length.median(),
                   'Curvature (rad/m)': f.curv.median(), 'Jerk RMS, linear': f.jerk_lin.median(),
                   'Jerk RMS, angular': f.jerk_ang.median(), 'Dimensionless jerk': f.dimless.median(),
                   'Reversing (% of trajectories)': 100 * (f.reverse_m > 0.05).mean(),
                   'Computation time, median (s)': f.t_s.median(), 'Computation time, p90 (s)': f.t_s.quantile(.9)}
    out = ['## grid A* vs iDb-A* (BARN 260, same dynoplan DDP settings)\n', pd.DataFrame(rows).round(3).to_markdown(), '']
    pr = []
    for kind in ('first', 'best'):
        b = I[I.lib == f'iDb-A* ({kind})'].set_index('map')
        both = (g.feasible == 1) & (b.feasible == 1)
        og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
        r = dict(idb=kind, both=int(both.sum()), only_grid=og, only_idb=ob,
                 mcnemar_p=binomtest(og, og + ob).pvalue if og + ob else 1.0)
        for k in ('cost', 'jerk_lin', 'jerk_ang', 'dimless', 'length'):
            x, y = b.loc[both, k], g.loc[both, k]
            r[f'{k} ratio med'] = float((x / y).median())
            r[f'{k} geo'] = float(np.exp(np.log(x / y).mean()))
            r[f'{k} p'] = float(wilcoxon(x, y).pvalue)
        rg, rb = (g.reverse_m > 0.05)[both], (b.reverse_m > 0.05)[both]
        r['rev only grid / only idb'] = f'{int((rg & ~rb).sum())} / {int((rb & ~rg).sum())}'
        pr.append(r)
    out += ['## Paired by map (iDb-A* / grid A*)\n', pd.DataFrame(pr).round(4).T.to_markdown(), '']
    open(f'{OUT}/idb_tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'build': build, 'analyze': analyze, 'idb': idb}[sys.argv[1]]()
