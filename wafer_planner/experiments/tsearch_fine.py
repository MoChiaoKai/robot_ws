#!/usr/bin/env python3
"""
DDP 時間搜尋改成 49 檔重跑 (12-06): 檢查 TIP db-A* 對 grid A* 的時長/jerk 差別是不是時間倍率檔位造成的.
  dynoplan time-search (solver 9): 最後時長 = 粗路線時長 x 第一個可行倍率, 倍率 = LinSpaced(num_check, 0.4, 2.0).
  原本 num_check 10 (每檔 0.178), 這裡 49 (每檔 0.033). 其他設定、執行檔、車型、粗路線都和原本相同.
  jackal  dynoplan/build + data/models, 粗路線 = gpu_dbastar/{grid_astar, tipc_b15n1k64_s*, tipfb_s*} (原 DDP 在同資料夾)
  ld90    dynoplan/build_release + data/models_ld90s, 粗路線 = grid90_coarse, gpu_dbastar/{tipld90s_s*, tipld90s_fb_s*}
          (原 DDP 在 results/benchmarks/ld90_main/<名稱>)
用法: python3 tsearch_fine.py run | analyze
輸出: results/benchmarks/tsearch49/<車型>/<名稱>/<地圖>_opt.yaml, results/analysis/tsearch49/{runs.csv,tables.md}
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
from gpu_dbastar_ddp import TRAJOPT  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

WP = f'{_WS}/wafer_planner'
DP = f'{_WS}/third_party/dynoplan'
G = f'{WP}/results/benchmarks/gpu_dbastar'
L9 = f'{WP}/results/benchmarks/ld90_main'
OUT = f'{WP}/results/benchmarks/tsearch49'
ANA = f'{WP}/results/analysis/tsearch49'
ENVS = f'{WP}/data/envs/barn_test'
MAPS = open(f'{ENVS}/maps.txt').read().split()
T49 = list(TRAJOPT)
T49[T49.index('--tsearch_num_check') + 1] = '49'
ROBOT = {'jackal': dict(build=f'{DP}/build', models=f'{WP}/data/models/'),
         'ld90': dict(build=f'{DP}/build_release', models=f'{WP}/data/models_ld90s/')}
# (車型, 標籤, 名稱, 粗路線資料夾, 原本 10 檔的 DDP 資料夾)
SRC = [('jackal', 'grid A*', 'grid', f'{G}/grid_astar', f'{G}/grid_astar')] + \
      [('jackal', f'TIP top-K (s{s})', f'tip_s{s}', f'{G}/tipc_b15n1k64_s{s}', f'{G}/tipc_b15n1k64_s{s}') for s in range(3)] + \
      [('jackal', f'TIP fallback (s{s})', f'tipfb_s{s}', f'{G}/tipfb_s{s}', f'{G}/tipfb_s{s}') for s in range(3)] + \
      [('ld90', 'grid A*', 'grid', f'{WP}/results/benchmarks/paper_repro/barn_ld90s/grid90_coarse', f'{L9}/grid')] + \
      [('ld90', f'TIP top-K (s{s})', f'tip_s{s}', f'{G}/tipld90s_s{s}', f'{L9}/tipld90s_s{s}') for s in range(3)] + \
      [('ld90', f'TIP fallback (s{s})', f'tipfb_s{s}', f'{G}/tipld90s_fb_s{s}', f'{L9}/tipld90s_fb_s{s}') for s in range(3)]


def run_one(job):
    rob, name, coarse, m, core = job
    d = f'{OUT}/{rob}/{name}'
    init = f'{coarse}/{m}_traj.yaml'
    if not os.path.exists(init) or os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    R = ROBOT[rob]
    cmd = [f'{R["build"]}/main_optimization', '--env_file', f'{ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', R['models'], '--results_file', f'{d}/{m}_opt.yaml'] + T49
    wall, st = RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 600)
    open(f'{d}/{m}_ddp_wall.txt', 'w').write(f'{wall:.4f} {st}\n')


def run():
    jobs = []
    for rob, _, name, coarse, _ in SRC:
        os.makedirs(f'{OUT}/{rob}/{name}', exist_ok=True)
        jobs += [(rob, name, coarse, m) for m in MAPS]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        for i, _ in enumerate(ex.map(run_one, jobs)):
            if (i + 1) % 260 == 0:
                print(f'DDP {i + 1}/{len(jobs)}', flush=True)


def row(job):
    rob, lab, name, coarse, old, steps, m = job
    o = f'{old}/{m}_opt.yaml' if steps == 10 else f'{OUT}/{rob}/{name}/{m}_opt.yaml'
    r = dict(robot=rob, alg=lab, steps=steps, map=m, feasible=0)
    t = f'{coarse}/{m}_traj.yaml'
    if os.path.exists(t):
        X = yaml.load(open(t), Loader=yaml.CSafeLoader)
        X = X if 'states' in X else X['result'][0]
        r['coarse_T'] = (len(X['states']) - 1) * 0.1
    if os.path.exists(o):
        d = yaml.load(open(o), Loader=yaml.CSafeLoader)
        if d.get('feasible'):
            X = d['result'][0] if d.get('result') else d
            r.update(feasible=1, **quality(X['states'], X['actions']))
            r['rate'] = r['cost'] / r['coarse_T']
    return r


def analyze():
    from scipy.stats import binomtest, wilcoxon
    os.makedirs(ANA, exist_ok=True)
    with Pool(8) as p:
        D = pd.DataFrame(p.map(row, [s + (k, m) for s in SRC for k in (10, 49) for m in MAPS], chunksize=40))
    D.to_csv(f'{ANA}/runs.csv', index=False)
    out = ['# DDP time-search with 10 vs 49 rate steps (BARN 260, same coarse paths, same DDP otherwise)\n']
    for rob in ROBOT:
        T = {}
        for k in (10, 49):
            for lab in D[D.robot == rob].alg.unique():
                d = D[(D.robot == rob) & (D.alg == lab) & (D.steps == k)]
                f = d[d.feasible == 1]
                T[f'{lab}, {k} steps'] = {'Feasible (%)': 100 * d.feasible.mean(), 'Duration, median (s)': f.cost.median(),
                                          'Duration, mean (s)': f.cost.mean(), 'Jerk RMS linear, median': f.jerk_lin.median(),
                                          'Jerk RMS angular, median': f.jerk_ang.median(), 'Dimensionless jerk, median': f.dimless.median(),
                                          'Coarse duration, median (s)': d.coarse_T.median(), 'Rate (final / coarse), median': f.rate.median()}
        out += [f'## {rob}\n', pd.DataFrame(T).T.round(3).to_markdown(), '']
        pr = []
        for k in (10, 49):
            g = D[(D.robot == rob) & (D.alg == 'grid A*') & (D.steps == k)].set_index('map')
            for lab in [a for a in D[D.robot == rob].alg.unique() if a != 'grid A*']:
                b = D[(D.robot == rob) & (D.alg == lab) & (D.steps == k)].set_index('map')
                both = (g.feasible == 1) & (b.feasible == 1)
                og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
                r = {'pair': f'{lab} / grid, {k} steps', 'both feasible': int(both.sum()), 'only grid': og, 'only TIP': ob,
                     'McNemar p': binomtest(og, og + ob).pvalue if og + ob else 1.0,
                     'duration TIP shorter / same / longer': f'{int((b.cost < g.cost)[both].sum())} / {int((b.cost == g.cost)[both].sum())} / '
                                                             f'{int((b.cost > g.cost)[both].sum())}'}
                for q in ('cost', 'jerk_lin', 'jerk_ang', 'dimless'):
                    x, y = b.loc[both, q], g.loc[both, q]
                    r[f'{q} ratio, median'] = float((x / y).median())
                    r[f'{q} ratio, geo-mean'] = float(np.exp(np.log(x / y).mean()))
                    r[f'{q} p'] = float(wilcoxon(x, y).pvalue) if (x != y).any() else 1.0
                pr.append(r)
        out += [f'### {rob}: paired by map (TIP / grid A*)\n', pd.DataFrame(pr).set_index('pair').T.round(4).to_markdown(), '']
    open(f'{ANA}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'run': run, 'analyze': analyze}[sys.argv[1]]()
