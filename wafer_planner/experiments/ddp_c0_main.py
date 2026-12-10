#!/usr/bin/env python3
"""
正式重跑 (12-07): 主比較 (grid A* vs TIP db-A*) 改用穩定的 DDP 設定 C0, BARN 260, 兩個車型, 3 個選庫種子.
  C0 = dynoplan build_release main_optimization, 時間搜尋 49 檔 (0.4-2.0) + --tsearch_continuation 1 (接力) + --noise_level 0
       (ddp_stability.py: 逐張差異 Jackal 34%->13%, LD-90 23%->4%; noise 0 結果可重現). 其他同 tsearch_fine.py (max_iter 30 ...).
  粗路線同 tsearch_fine.SRC: Jackal grid_astar / tipc_b15n1k64_s* (top-K) / tipfb_s* (有退路), LD-90 grid90 / tipld90s_s* / tipld90s_fb_s*.
  兩個車型都用 build_release (Jackal 原本用 build -O0, 統計相同).
用法: python3 ddp_c0_main.py run | analyze
輸出: results/benchmarks/ddp_c0/<車型>/<名稱>/<地圖>_opt.yaml, results/analysis/ddp_c0/{runs.csv,tables.md}
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark as RB  # noqa: E402
import tsearch_fine as TF  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

OUT = f'{TF.WP}/results/benchmarks/ddp_c0'
ANA = f'{TF.WP}/results/analysis/ddp_c0'
BUILD = f'{_WS}/third_party/dynoplan/build_release'
ARGS = list(TF.T49) + ['--tsearch_continuation', '1', '--noise_level', '0']


def run_one(job):
    rob, name, coarse, m, core = job
    d = f'{OUT}/{rob}/{name}'
    init = f'{coarse}/{m}_traj.yaml'
    if not os.path.exists(init) or os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    cmd = [f'{BUILD}/main_optimization', '--env_file', f'{TF.ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', TF.ROBOT[rob]['models'], '--results_file', f'{d}/{m}_opt.yaml'] + ARGS
    wall, st = RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 900)
    open(f'{d}/{m}_ddp_wall.txt', 'w').write(f'{wall:.4f} {st}\n')


def run():
    jobs = []
    for rob, _, name, coarse, _ in TF.SRC:
        os.makedirs(f'{OUT}/{rob}/{name}', exist_ok=True)
        jobs += [(rob, name, coarse, m) for m in TF.MAPS]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        for i, _ in enumerate(ex.map(run_one, jobs)):
            if (i + 1) % 260 == 0:
                print(f'DDP {i + 1}/{len(jobs)}', flush=True)


def row(job):
    rob, lab, name, coarse, m = job
    r = dict(robot=rob, alg=lab, map=m, feasible=0, coarse=int(os.path.exists(f'{coarse}/{m}_traj.yaml')))
    o = f'{OUT}/{rob}/{name}/{m}_opt.yaml'
    if os.path.exists(o):
        d = yaml.load(open(o), Loader=yaml.CSafeLoader)
        if d.get('feasible'):
            X = d['result'][0] if d.get('result') else d
            r.update(feasible=1, **quality(X['states'], X['actions']))
    w = f'{OUT}/{rob}/{name}/{m}_ddp_wall.txt'
    r['ddp_s'] = float(open(w).read().split()[0]) if os.path.exists(w) else np.nan
    return r


def analyze():
    from scipy.stats import binomtest, wilcoxon
    os.makedirs(ANA, exist_ok=True)
    with Pool(8) as p:
        D = pd.DataFrame(p.map(row, [(rob, lab, name, coarse, m) for rob, lab, name, coarse, _ in TF.SRC for m in TF.MAPS], chunksize=40))
    D.to_csv(f'{ANA}/runs.csv', index=False)
    out = ['# Main comparison with stable DDP (C0: 49 rate steps + continuation + noise 0), BARN 260\n']
    for rob in TF.ROBOT:
        R = D[D.robot == rob]
        T = {}
        for lab in R.alg.unique():
            d = R[R.alg == lab]
            f = d[d.feasible == 1]
            T[lab] = {'Coarse path found (%)': 100 * d.coarse.mean(), 'Feasible (%)': 100 * d.feasible.mean(),
                      'Duration, median (s)': f.cost.median(), 'Duration, mean (s)': f.cost.mean(),
                      'Path length, median (m)': f.length.median(), 'Jerk RMS linear, median': f.jerk_lin.median(),
                      'Jerk RMS angular, median': f.jerk_ang.median(), 'Dimensionless jerk, median': f.dimless.median(),
                      'Reversing (% traj)': 100 * (f.reverse_m > 0.05).mean(),
                      'DDP time, median (s)': d.ddp_s.median(), 'DDP time, p90 (s)': d.ddp_s.quantile(.9)}
        out += [f'## {rob}\n', pd.DataFrame(T).round(3).to_markdown(), '']
        g = R[R.alg == 'grid A*'].set_index('map')
        pr = []
        for lab in [a for a in R.alg.unique() if a != 'grid A*']:
            b = R[R.alg == lab].set_index('map')
            both = (g.feasible == 1) & (b.feasible == 1)
            og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
            x = (b.cost / g.cost)[both]
            r = {'pair': f'{lab} / grid', 'both feasible': int(both.sum()), 'only grid': og, 'only TIP': ob,
                 'McNemar p': binomtest(og, og + ob).pvalue if og + ob else 1.0,
                 'duration TIP >5% slower / >5% faster': f'{int((x > 1.05).sum())} / {int((x < .95).sum())}'}
            for q in ('cost', 'jerk_lin', 'jerk_ang', 'dimless', 'length'):
                xx, yy = b.loc[both, q], g.loc[both, q]
                r[f'{q} ratio, median'] = float((xx / yy).median())
                r[f'{q} ratio, geo-mean'] = float(np.exp(np.log(xx / yy).mean()))
                r[f'{q} p'] = float(wilcoxon(xx, yy).pvalue) if (xx != yy).any() else 1.0
            pr.append(r)
        out += [f'### {rob}: paired by map (TIP / grid A*)\n', pd.DataFrame(pr).set_index('pair').T.round(4).to_markdown(), '']
    open(f'{ANA}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'run': run, 'analyze': analyze}[sys.argv[1]]()
