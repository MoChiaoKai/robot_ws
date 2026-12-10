#!/usr/bin/env python3
"""
原論文 (Ortiz-Haro et al., iDb-A*, T-RO) 設定下的 grid A* / db-A* / iDb-A*, 都接原論文的 DDP, BARN 260 張 (12-03).
設定來源: dynoplan benchmark/config/algs/{idbastar_v0,dbastar_v0_heu0}.yaml 的 unicycle2_v0 段 (二階獨輪車, 最接近 Jackal)
          + C++ 預設值 (include/dynoplan/*/options.hpp, idbastar.hpp) + 論文 IX-B/IX-C.
  基元庫  paper_split: long 庫 (隨機起終點 + 最佳化) 經 main_primitives split (mode 2) + sort (mode 3) 的前 10000 條,
          = 論文的 generate → improve → split → sort 流程 (data/primitives/paper_split/)
  DDP     main_optimization --solver_id 1 (free-time, 論文 "Free-dt"), 其餘預設 (max_iter 50, weight_goal 200, smooth_traj 1)
  db-A*   main_dbastar --delta 0.4 --max_motions 500 --heuristic 0 (Euclidean) --limit_branching_factor 1000,
          搜尋上限 30 s, weight_jerk 0 (預設), alpha 0.5
  iDb-A*  main_idbastar --delta_0 0.5 --num_primitives_0 200 (δ×0.9, 條數×1.5 為預設), heuristic 0,
          每輪搜尋上限 15 s, max_it 10, max_num_sol 5, 加回最佳化軌跡, 總時間 120 s, 內部 DDP 同上
  grid A*  沿用 results/benchmarks/gpu_dbastar/grid_astar/<地圖>_traj.yaml (grid_vs_dbastar_barn.py build)
用法: python3 paper_baselines_barn.py run [--algs dbastar grid idbastar] [--maps ...]
      python3 paper_baselines_barn.py analyze   -> results/analysis/paper_baselines/{runs.csv,tables.md}
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark as RB  # noqa: E402

WP = f'{_WS}/wafer_planner'
ENVS = f'{WP}/data/envs/barn_test'
OUT = f'{WP}/results/benchmarks/paper_baselines'
ANA = f'{WP}/results/analysis/paper_baselines'
LIB = f'{WP}/data/primitives/paper_split/jackal_primitives_10000_paper_split.bin'
GRID = f'{WP}/results/benchmarks/gpu_dbastar/grid_astar'
MAPS = open(f'{ENVS}/maps.txt').read().split()
DDP = ['--solver_id', '1']
DB = ['--delta', '0.4', '--max_motions', '500', '--heuristic', '0', '--limit_branching_factor', '1000',
      '--search_timelimit', '30000']
IDB = ['--delta_0', '0.5', '--num_primitives_0', '200', '--delta_rate', '0.9', '--num_primitives_rate', '1.5',
       '--max_motions_primitives', '10000', '--heuristic', '0', '--search_timelimit', '15000', '--max_it', '10',
       '--max_num_sol', '5', '--add_primitives_opt', '1', '--timelimit', '120'] + DDP
TL = 120.0


def opt(m, init, base, core):
    cmd = [f'{RB.BUILD}/main_optimization', '--env_file', f'{ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', RB.MODELS, '--results_file', base + '_opt.yaml'] + DDP
    return RB.run_cmd(cmd, base + '_opt.log', core, 600)


def job(a):
    alg, m, core = a
    d = f'{OUT}/{alg}'
    base = f'{d}/{m}'
    if alg == 'dbastar':
        if not os.path.exists(base + '_result.yaml'):
            cmd = [f'{RB.BUILD}/main_dbastar', '--env_file', f'{ENVS}/{m}.yaml', '--motionsFile', LIB,
                   '--models_base_path', RB.MODELS, '--outFile', base + '_traj.yaml',
                   '--results_file', base + '_result.yaml'] + DB
            RB.run_cmd(cmd, base + '.log', core, 120)
        r = RB.load_yaml(base + '_result.yaml') if os.path.exists(base + '_result.yaml') else {}
        if r.get('solved') and not os.path.exists(base + '_opt.yaml'):
            opt(m, base + '_traj.yaml', base, core)
    elif alg == 'grid':
        if os.path.exists(f'{GRID}/{m}_traj.yaml') and not os.path.exists(base + '_opt.yaml'):
            opt(m, f'{GRID}/{m}_traj.yaml', base, core)
    else:
        if not os.path.exists(base + '_result.yaml'):
            cmd = [f'{RB.BUILD}/main_idbastar', '--env_file', f'{ENVS}/{m}.yaml', '--motionsFile', LIB,
                   '--models_base_path', RB.MODELS, '--results_file', base + '_result.yaml'] + IDB
            RB.run_cmd(cmd, base + '.log', core, TL + 15 + 300)
    return alg, m


def run(algs, maps, cores):
    for a in algs:
        os.makedirs(f'{OUT}/{a}', exist_ok=True)
    jobs = [(a, m) for a in algs for m in maps]
    # 每個核心一個工作佇列, 避免兩個行程搶同一核心
    import queue
    q = queue.Queue()
    for j in jobs:
        q.put(j)

    def worker(core):
        n = 0
        while True:
            try:
                a, m = q.get_nowait()
            except queue.Empty:
                return n
            job((a, m, core))
            n += 1
            print(f'[core {core}] {a} {m} done ({q.qsize()} left)', flush=True)

    with ThreadPoolExecutor(cores) as ex:
        list(ex.map(worker, range(cores)))


def quality(S, A):
    from grid_vs_dbastar_barn import quality as q
    return q(S, A)


def opt_row(f):
    if not os.path.exists(f):
        return dict(feasible=0)
    o = RB.load_yaml(f)
    if not o.get('feasible'):
        return dict(feasible=0)
    R = o['result'][0] if o.get('result') else o
    r = dict(feasible=1, **quality(R['states'], R['actions']))
    r['ddp_s'] = float((o.get('info') or {}).get('time_ddp_total', np.nan)) / 1000 if isinstance(o.get('info'), dict) else np.nan
    return r


def analyze():
    os.makedirs(ANA, exist_ok=True)
    rows = []
    for m in MAPS:
        # grid
        g = RB.load_yaml(f'{GRID}/{m}_result.yaml')
        r = dict(alg='grid A*', map=m, coarse=int(bool(g['solved'])), **opt_row(f'{OUT}/grid/{m}_opt.yaml'))
        r['t_s'] = g['time_search'] / 1000 + r.get('ddp_s', np.nan)
        rows.append(r)
        # db-A*
        f = f'{OUT}/dbastar/{m}_result.yaml'
        d = RB.load_yaml(f) if os.path.exists(f) else {}
        r = dict(alg='db-A*', map=m, coarse=int(bool(d.get('solved'))), **opt_row(f'{OUT}/dbastar/{m}_opt.yaml'))
        r['t_s'] = d.get('time_search', np.nan) / 1000 + r.get('ddp_s', np.nan)
        rows.append(r)
        # iDb-A*
        f = f'{OUT}/idbastar/{m}_result.yaml'
        d = RB.load_yaml(f) if os.path.exists(f) else {}
        feas = [t for t in (d.get('trajs_opt') or []) if t.get('feasible') and t['time_stamp'] <= TL * 1000]
        for kind in ('first', 'best'):
            r = dict(alg=f'iDb-A* ({kind})', map=m, coarse=int(any(i.get('solved') for i in (d.get('infos_raw') or []))), feasible=int(bool(feas)))
            if feas:
                t = min(feas, key=lambda x: x['time_stamp']) if kind == 'first' else min(feas, key=lambda x: x['cost'])
                r.update(quality(t['states'], t['actions']), t_s=t['time_stamp'] / 1000, n_sol=len(feas))
            rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(f'{ANA}/runs.csv', index=False)
    T = {}
    for a, d in D.groupby('alg', sort=False):
        f = d[d.feasible == 1]
        T[a] = {'Coarse path found (%)': 100 * d.coarse.mean(), 'Feasible (%)': 100 * d.feasible.mean(),
                'Trajectory duration, median (s)': f.cost.median(), 'Trajectory duration, mean (s)': f.cost.mean(),
                'Path length (m)': f.length.median(), 'Curvature (rad/m)': f.curv.median(),
                'Jerk RMS, linear': f.jerk_lin.median(), 'Jerk RMS, angular': f.jerk_ang.median(),
                'Dimensionless jerk': f.dimless.median(), 'Reversing (% of trajectories)': 100 * (f.reverse_m > 0.05).mean(),
                'Computation time, median (s)': f.t_s.median(), 'Computation time, p90 (s)': f.t_s.quantile(.9)}
    out = ['## Paper settings: grid A* / db-A* / iDb-A*, same free-time DDP, BARN 260\n', pd.DataFrame(T).round(3).to_markdown(), '']
    from scipy.stats import binomtest, wilcoxon
    g = D[D.alg == 'grid A*'].set_index('map')
    pr = []
    for a in ('db-A*', 'iDb-A* (first)', 'iDb-A* (best)'):
        b = D[D.alg == a].set_index('map')
        both = (g.feasible == 1) & (b.feasible == 1)
        og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
        r = {'vs grid A*': a, 'both feasible': int(both.sum()), 'only grid': og, 'only this': ob,
             'McNemar p': binomtest(og, og + ob).pvalue if og + ob else 1.0}
        for k in ('cost', 'jerk_lin', 'jerk_ang', 'dimless', 'length'):
            x, y = b.loc[both, k], g.loc[both, k]
            r[f'{k} ratio, median'] = float((x / y).median())
            r[f'{k} ratio, geo-mean'] = float(np.exp(np.log(x / y).mean()))
            r[f'{k} p'] = float(wilcoxon(x, y).pvalue) if (x != y).any() else 1.0
        rg, rb = (g.reverse_m > 0.05)[both], (b.reverse_m > 0.05)[both]
        nr, ng_ = int((rb & ~rg).sum()), int((rg & ~rb).sum())
        r['reversing only grid / only this'] = f'{ng_} / {nr}'
        r['reversing p'] = binomtest(ng_, ng_ + nr).pvalue if ng_ + nr else 1.0
        pr.append(r)
    out += ['## Paired by map (this / grid A*)\n', pd.DataFrame(pr).set_index('vs grid A*').T.round(4).to_markdown(), '']
    open(f'{ANA}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--algs', nargs='+', default=['dbastar', 'grid', 'idbastar'])
    ap.add_argument('--maps', nargs='+', default=MAPS)
    ap.add_argument('--cores', type=int, default=10)
    a = ap.parse_args()
    if a.cmd == 'run':
        run(a.algs, a.maps, a.cores)
    else:
        analyze()
