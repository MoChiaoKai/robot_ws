#!/usr/bin/env python3
"""
統整比較 (12-07): grid A* / 原論文 db-A* / 原論文 iDb-A* / 我的方法 (TIP db-A*), Jackal 與 LD-90, BARN 260.
  同一個後端: C0 DDP (ddp_c0_main.py: build_release, 49 檔 + 接力 + noise 0), 車型 Jackal data/models, LD-90 data/models_ld90s.
  前端 (粗路線或起始軌跡)
    grid A*      Jackal gpu_dbastar/grid_astar, LD-90 paper_repro/barn_ld90s/grid90_coarse            (ddp_c0_main.py 已跑)
    TIP db-A*    我的方法, 有退路的截斷 tipfb_s* / tipld90s_fb_s*, 3 個選庫種子                       (ddp_c0_main.py 已跑)
    db-A*        原論文 db-A* (paper_repro/barn{,_ld90s}/dbastar/<地圖>_traj.yaml, 論文流程的庫, δ0.4 N2000)
    iDb-A*       原論文 iDb-A* 的最好解 (trajs_opt 中可行且 cost 最小, 已經過它自己的 free-time DDP), 再送 C0
  參考: 原論文完整流程 (iDb-A* 自己的 DDP; db-A*/grid + free-time DDP) 取自 results/analysis/paper_repro/barn{,_ld90s}_runs.csv.
  注意: 原論文 Jackal 的搜尋與 free-time DDP 用 data/models_jackal_bw (多 v/w 上下限懲罰), 這裡的 C0 一律用 data/models.
用法: python3 unified_compare.py run | analyze
輸出: results/benchmarks/ddp_c0/<車型>/{paper_db,paper_idb}/, results/analysis/unified/{runs.csv,tables.md}
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ddp_c0_main as C0  # noqa: E402
import tsearch_fine as TF  # noqa: E402

WP = TF.WP
PR = f'{WP}/results/benchmarks/paper_repro'
ANA = f'{WP}/results/analysis/unified'
PDIR = {'jackal': f'{PR}/barn', 'ld90': f'{PR}/barn_ld90s'}
PCSV = {'jackal': f'{WP}/results/analysis/paper_repro/barn_runs.csv', 'ld90': f'{WP}/results/analysis/paper_repro/barn_ld90s_runs.csv'}


def idb_best(rob, m):
    f = f'{PDIR[rob]}/idbastar/{m}_result.yaml'
    if not os.path.exists(f):
        return None
    d = yaml.load(open(f), Loader=yaml.CSafeLoader)
    feas = [t for t in (d.get('trajs_opt') or []) if t.get('feasible')]
    return min(feas, key=lambda t: t['cost']) if feas else None


def prep_idb(a):
    rob, m = a
    d = f'{C0.OUT}/{rob}/paper_idb_init'
    t = idb_best(rob, m)
    if t is not None:
        yaml.safe_dump(dict(states=t['states'], actions=t['actions']), open(f'{d}/{m}_traj.yaml', 'w'), default_flow_style=None)


def run():
    for rob in PDIR:
        for n in ('paper_db', 'paper_idb', 'paper_idb_init'):
            os.makedirs(f'{C0.OUT}/{rob}/{n}', exist_ok=True)
    with Pool(10) as p:
        p.map(prep_idb, [(r, m) for r in PDIR for m in TF.MAPS])
    jobs = [(rob, 'paper_db', f'{PDIR[rob]}/dbastar', m) for rob in PDIR for m in TF.MAPS] + \
           [(rob, 'paper_idb', f'{C0.OUT}/{rob}/paper_idb_init', m) for rob in PDIR for m in TF.MAPS]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(C0.run_one, jobs))


def front_time(rob, alg, m):
    """前端時間 (s): grid / TIP / db-A* = 搜尋時間; iDb-A* = 找到最好解的時間 (含它自己的 DDP)."""
    if alg == 'iDb-A*':
        t = idb_best(rob, m)
        return t['time_stamp'] / 1000 if t else np.nan
    f = {'grid A*': f'{TF.G}/grid_astar' if rob == 'jackal' else f'{PR}/barn_ld90s/grid90_coarse',
         'db-A*': f'{PDIR[rob]}/dbastar'}.get(alg)
    if f is None:
        s = int(alg[-2])
        f = f'{TF.G}/tipfb_s{s}' if rob == 'jackal' else f'{TF.G}/tipld90s_fb_s{s}'
    f += f'/{m}_result.yaml'
    if not os.path.exists(f):
        return np.nan
    d = yaml.load(open(f), Loader=yaml.CSafeLoader)
    return (d.get('time_search') or np.nan) / 1000


def row(a):
    rob, lab, name, coarse, m = a
    r = C0.row((rob, lab, name, coarse, m))
    if lab == 'db-A*':      # 沒解出來的 db-A* 也會留下半截路線 (libs-unsolved-partial-traj), 依 solved 旗標排除
        f = f'{PDIR[rob]}/dbastar/{m}_result.yaml'
        ok = os.path.exists(f) and bool(yaml.load(open(f), Loader=yaml.CSafeLoader).get('solved'))
        if not ok:
            r = dict(robot=rob, alg=lab, map=m, feasible=0, coarse=0, ddp_s=np.nan)
    r['front_s'] = front_time(rob, lab, m)
    return r


def analyze():
    from scipy.stats import binomtest, wilcoxon
    os.makedirs(ANA, exist_ok=True)
    src = []
    for rob in PDIR:
        grid = [s for s in TF.SRC if s[0] == rob and s[1] == 'grid A*'][0]
        src += [(rob, 'grid A*', grid[2], grid[3]), (rob, 'db-A*', 'paper_db', f'{PDIR[rob]}/dbastar'),
                (rob, 'iDb-A*', 'paper_idb', f'{C0.OUT}/{rob}/paper_idb_init')]
        src += [(rob, f'TIP db-A* (s{s})', n, c) for r_, l, n, c, _ in TF.SRC for s in range(3) if r_ == rob and l == f'TIP fallback (s{s})']
    with Pool(8) as p:
        D = pd.DataFrame(p.map(row, [s + (m,) for s in src for m in TF.MAPS], chunksize=40))
    D['total_s'] = D.front_s + D.ddp_s
    D.to_csv(f'{ANA}/runs.csv', index=False)
    out = ['# Unified comparison, BARN 260: all front ends through the same stable DDP (C0)\n',
           'C0 = time-search DDP, 49 rate steps + continuation + noise 0 (dynoplan build_release). '
           'iDb-A* row = its best solution (already optimized by its own free-time DDP) re-optimized with C0; '
           'its front-end time includes its own DDP. TIP db-A* = my method (TIP library + GPU db-A* with top-K fallback).\n']
    for rob in PDIR:
        R = D[D.robot == rob]
        T = {}
        for lab in R.alg.unique():
            d = R[R.alg == lab]
            f = d[d.feasible == 1]
            T[lab] = {'Coarse / initial path found (%)': 100 * d.coarse.mean(), 'Feasible (%)': 100 * d.feasible.mean(),
                      'Duration, median (s)': f.cost.median(), 'Duration, mean (s)': f.cost.mean(),
                      'Jerk RMS linear, median': f.jerk_lin.median(), 'Jerk RMS angular, median': f.jerk_ang.median(),
                      'Dimensionless jerk, median': f.dimless.median(), 'Reversing (% traj)': 100 * (f.reverse_m > 0.05).mean(),
                      'Front-end time, median (s)': d.front_s.median(), 'DDP time, median (s)': d.ddp_s.median(),
                      'Total time, median (s)': f.total_s.median(), 'Total time, p90 (s)': f.total_s.quantile(.9)}
        out += [f'## {rob}\n', pd.DataFrame(T).round(3).to_markdown(), '']
        g = R[R.alg == 'grid A*'].set_index('map')
        pr = []
        for lab in [a for a in R.alg.unique() if a != 'grid A*']:
            b = R[R.alg == lab].set_index('map')
            both = (g.feasible == 1) & (b.feasible == 1)
            og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
            r = {'pair': f'{lab} / grid', 'both feasible': int(both.sum()), 'only grid': og, 'only this': ob,
                 'McNemar p': binomtest(og, og + ob).pvalue if og + ob else 1.0}
            for q in ('cost', 'jerk_lin', 'jerk_ang', 'dimless'):
                x, y = b.loc[both, q], g.loc[both, q]
                r[f'{q} ratio, geo-mean'] = float(np.exp(np.log(x / y).mean()))
                r[f'{q} p'] = float(wilcoxon(x, y).pvalue) if (x != y).any() else 1.0
            pr.append(r)
        out += [f'### {rob}: paired by map (this / grid A*)\n', pd.DataFrame(pr).set_index('pair').T.round(4).to_markdown(), '']
        P = pd.read_csv(PCSV[rob])
        P = P[P.alg.isin(['grid A* (90% speed)', 'db-A*', 'iDb-A* (first)', 'iDb-A* (best)'] + (['grid A*'] if rob == 'jackal' else []))]
        T = {}
        for lab, d in P.groupby('alg', sort=False):
            f = d[d.feasible == 1]
            T[lab] = {'Feasible (%)': 100 * d.feasible.mean(), 'Duration, median (s)': f.cost.median(),
                      'Dimensionless jerk, median': f.dimless.median(), 'Reversing (% traj)': 100 * (f.reverse_m > 0.05).mean(),
                      'Total time, median (s)': f.t_s.median()}
        out += [f'### {rob}: reference, paper pipelines with their own free-time DDP (12-04/05)\n', pd.DataFrame(T).round(3).to_markdown(), '']
    open(f'{ANA}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'run': run, 'analyze': analyze}[sys.argv[1]]()
