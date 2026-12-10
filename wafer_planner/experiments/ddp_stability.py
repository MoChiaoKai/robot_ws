#!/usr/bin/env python3
"""
DDP 穩定性 (12-07): TIP 和 grid 的最後時長逐張差很多 (同一路線 ±5–100%), 檢查是不是時間搜尋的方式造成的.
  基準  tsearch_fine.py 的 49 檔 (二分搜尋, max_iter 30)
  B     max_iter 30 -> 100 (二分搜尋)
  AB    --linear_search 1 (由小到大試, 取第一個可行) + max_iter 100
  12-07 C (接力, dynoplan 新參數 --tsearch_continuation 1, max_iter 30): 從倍率 1.0 往外找第一個可行的倍率,
        再用上一個可行解壓短一檔當起始, 逐檔往短的走, 連續 2 檔不可行就停. 只有 build_release 有這個參數,
        所以 Jackal 另外用 build_release 重跑基準 (base_r) 和 AB (AB_r); LD-90 的 base_r 用來檢查重新編譯後結果不變.
  12-07 發現 dynoplan 每次 DDP 前在起始路線加 noise_level 1e-5 的亂數 (main_optimization srand(time(0))), 同一輸入每次結果可能不同
        (LD-90 base vs base_r: grid 0 張不同, TIP 11 張時長不同、2 張可行性不同). noise_level 0 時可重現.
        所以另外跑 base0 / AB0 / C0 (= base_r / AB_r / C 加 --noise_level 0, 兩個車型都用 build_release).
  其他同 tsearch_fine.py (49 檔 0.4-2.0, 執行檔/車型/粗路線相同). 只跑 grid + TIP fallback 種子 0, 兩個車型.
  不穩定的指標: 同一張圖 TIP / grid 時長差超過 5% 的張數.
用法: python3 ddp_stability.py run AB | run B | analyze
輸出: results/benchmarks/ddp_stability/<變體>/<車型>/<名稱>/, results/analysis/ddp_stability/tables.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark as RB  # noqa: E402
import tsearch_fine as TF  # noqa: E402

OUT = f'{TF.WP}/results/benchmarks/ddp_stability'
ANA = f'{TF.WP}/results/analysis/ddp_stability'
SRC = [s for s in TF.SRC if s[1] in ('grid A*', 'TIP fallback (s0)')]


RELEASE = f'{_WS}/third_party/dynoplan/build_release'


def args_of(v):
    if v.endswith('0'):
        return args_of({'base0': 'base_r', 'AB0': 'AB_r', 'C0': 'C'}[v]) + ['--noise_level', '0']
    a = list(TF.T49)
    if v in ('B', 'AB', 'AB_r'):
        a[a.index('--max_iter') + 1] = '100'
    if v in ('AB', 'AB_r'):
        a += ['--linear_search', '1']
    if v == 'C':
        a += ['--tsearch_continuation', '1']
    return a


def build_of(v, rob):
    return RELEASE if v in ('C', 'base_r', 'AB_r', 'base0', 'AB0', 'C0') else TF.ROBOT[rob]['build']


def run_one(job):
    v, rob, name, coarse, m, core = job
    d = f'{OUT}/{v}/{rob}/{name}'
    init = f'{coarse}/{m}_traj.yaml'
    if not os.path.exists(init) or os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    R = TF.ROBOT[rob]
    cmd = [f'{build_of(v, rob)}/main_optimization', '--env_file', f'{TF.ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', R['models'], '--results_file', f'{d}/{m}_opt.yaml'] + args_of(v)
    wall, st = RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 900)
    open(f'{d}/{m}_ddp_wall.txt', 'w').write(f'{wall:.4f} {st}\n')


def run(v):
    jobs = []
    for rob, _, name, coarse, _ in SRC:
        if v == 'AB_r' and rob != 'jackal':
            continue
        os.makedirs(f'{OUT}/{v}/{rob}/{name}', exist_ok=True)
        jobs += [(v, rob, name, coarse, m) for m in TF.MAPS]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        for i, _ in enumerate(ex.map(run_one, jobs)):
            if (i + 1) % 130 == 0:
                print(f'{v} DDP {i + 1}/{len(jobs)}', flush=True)


def row(job):
    v, rob, lab, name, coarse, m = job
    r = TF.row((rob, lab, name, coarse, None, 49, m))
    if v != 'base':
        import yaml
        from grid_vs_dbastar_barn import quality
        r = dict(robot=rob, alg=lab, map=m, feasible=0, coarse_T=r.get('coarse_T'))
        o = f'{OUT}/{v}/{rob}/{name}/{m}_opt.yaml'
        if os.path.exists(o):
            d = yaml.load(open(o), Loader=yaml.CSafeLoader)
            if d.get('feasible'):
                X = d['result'][0] if d.get('result') else d
                r.update(feasible=1, **quality(X['states'], X['actions']))
    w = f'{TF.OUT}/{rob}/{name}/{m}_ddp_wall.txt' if v == 'base' else f'{OUT}/{v}/{rob}/{name}/{m}_ddp_wall.txt'
    r['ddp_wall_s'] = float(open(w).read().split()[0]) if os.path.exists(w) else np.nan
    r['variant'] = v
    return r


def analyze():
    from scipy.stats import wilcoxon
    os.makedirs(ANA, exist_ok=True)
    vs = ['base'] + [v for v in ('B', 'AB', 'base_r', 'AB_r', 'C', 'base0', 'AB0', 'C0') if os.path.isdir(f'{OUT}/{v}')]
    with Pool(8) as p:
        D = pd.DataFrame(p.map(row, [(v, rob, lab, name, coarse, m) for v in vs for rob, lab, name, coarse, _ in SRC
                                     for m in TF.MAPS], chunksize=40))
    D.to_csv(f'{ANA}/runs.csv', index=False)
    name = {'base': '49 steps, binary, max_iter 30', 'B': 'B: max_iter 100', 'AB': 'A+B: linear search + max_iter 100',
            'base_r': 'base, build_release', 'AB_r': 'A+B, build_release', 'C': 'C: continuation (build_release)',
            'base0': 'base, noise 0', 'AB0': 'A+B, noise 0', 'C0': 'C, noise 0'}
    out = ['# DDP time-search stability: grid A* vs TIP fallback (s0), BARN 260, 49 rate steps\n']
    for rob in TF.ROBOT:
        T = {}
        for v in vs:
            if not ((D.robot == rob) & (D.variant == v) & (D.feasible == 1)).any():
                continue
            g = D[(D.robot == rob) & (D.variant == v) & (D.alg == 'grid A*')].set_index('map')
            b = D[(D.robot == rob) & (D.variant == v) & (D.alg == 'TIP fallback (s0)')].set_index('map')
            ok = (g.feasible == 1) & (b.feasible == 1)
            x = (b.cost / g.cost)[ok]
            T[name[v]] = {'feasible grid / TIP (%)': f'{100 * g.feasible.mean():.1f} / {100 * b.feasible.mean():.1f}',
                          'duration median grid / TIP (s)': f'{g.cost[ok].median():.2f} / {b.cost[ok].median():.2f}',
                          'duration mean grid / TIP (s)': f'{g.cost[ok].mean():.2f} / {b.cost[ok].mean():.2f}',
                          'both feasible': int(ok.sum()),
                          'maps |TIP/grid - 1| > 5%': f'{int((abs(x - 1) > .05).sum())} ({100 * (abs(x - 1) > .05).mean():.0f}%)',
                          'TIP >5% slower / >5% faster': f'{int((x > 1.05).sum())} / {int((x < .95).sum())}',
                          'maps |TIP/grid - 1| > 20%': int((abs(x - 1) > .2).sum()),
                          'duration TIP/grid geo-mean': round(float(np.exp(np.log(x).mean())), 3),
                          'duration p': f'{wilcoxon(b.cost[ok], g.cost[ok]).pvalue:.2g}',
                          'dimless jerk TIP/grid geo-mean': round(float(np.exp(np.log(b.dimless[ok] / g.dimless[ok]).mean())), 3),
                          'DDP wall median grid / TIP (s)': f'{g.ddp_wall_s.median():.2f} / {b.ddp_wall_s.median():.2f}',
                          'DDP wall p90 grid / TIP (s)': f'{g.ddp_wall_s.quantile(.9):.2f} / {b.ddp_wall_s.quantile(.9):.2f}'}
        out += [f'## {rob}\n', pd.DataFrame(T).to_markdown(), '']
    open(f'{ANA}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'run': lambda: run(sys.argv[2]), 'analyze': analyze}[sys.argv[1]]()
