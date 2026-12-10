#!/usr/bin/env python3
"""
有退路的截斷 (gpu_dbastar --topk_fallback 1, 12-06) 在 Jackal 主設定上: tip_s* (= tipc_b15n1k64_s*) vs tipfb_s*, BARN 260, 3 個種子.
  有退路: 截斷過的節點放回 open, 下次取出時不截斷 (全部撞到 -> 馬上; 其餘延後到一般 open 用完). 關掉時結果逐張相同 (已檢查 260 張).
  DDP 同主設定 (gpu_dbastar_ddp.py, dynoplan build, data/models, tsearch 0.4-2.0); grid A* = grid_vs_dbastar_barn.py 的 grid_astar.
步驟: python3 gpu_dbastar_bench.py --configs tipfb_s0 tipfb_s1 tipfb_s2; python3 gpu_dbastar_ddp.py --configs tipfb_s0 tipfb_s1 tipfb_s2
      python3 topk_fallback_jackal.py   -> results/analysis/topk_fallback/{jackal_runs.csv,jackal_tables.md}
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_split_vs_all import one  # noqa: E402

WP = f'{_WS}/wafer_planner'
G = f'{WP}/results/benchmarks/gpu_dbastar'
ANA = f'{WP}/results/analysis/topk_fallback'
MAPS = open(f'{WP}/data/envs/barn_test/maps.txt').read().split()
RUNS = [('grid A*', 'grid_astar', 0)] + [('TIP top-K', f'tipc_b15n1k64_s{s}', s) for s in range(3)] + \
       [('TIP top-K fallback', f'tipfb_s{s}', s) for s in range(3)]


def extra(cfg, m):
    f = f'{G}/{cfg}/{m}_result.yaml'
    if not os.path.exists(f):
        return {}
    d = yaml.load(open(f), Loader=yaml.CSafeLoader)['data']
    return dict(fallbacks=d.get('topk_fallbacks', 0), deferred=d.get('topk_deferred', 0))


def main():
    os.makedirs(ANA, exist_ok=True)
    with Pool(4) as p:
        D = pd.DataFrame(p.map(one, [(l, c, 4000, s, m) for l, c, s in RUNS for m in MAPS], chunksize=20))
    D = D.join(pd.DataFrame([extra(c, m) for _, c, _ in RUNS for m in MAPS]))
    D['t_s'] = D.t_ms / 1000 + D.ddp_s
    D.to_csv(f'{ANA}/jackal_runs.csv', index=False)
    T = {}
    for l, _, s in RUNS:
        d = D[(D.lib == l) & (D.seed == s)]
        f = d[d.feasible == 1]
        key = l if l == 'grid A*' else f'{l} (s{s})'
        T[key] = {'Coarse path found (%)': 100 * d.solved.mean(), 'Feasible (%)': 100 * d.feasible.mean(),
                  'Duration, median (s)': f.cost.median(), 'Duration, mean (s)': f.cost.mean(),
                  'Jerk RMS linear, median': f.jerk_lin.median(), 'Jerk RMS angular, median': f.jerk_ang.median(),
                  'Dimensionless jerk, median': f.dimless.median(),
                  'Search time, median (ms)': d.t_ms[d.solved == 1].median(), 'Search time, p90 (ms)': d.t_ms[d.solved == 1].quantile(.9),
                  'Maps with fallback': int((d.fallbacks.fillna(0) > 0).sum()), 'Maps with deferred expansion': int((d.deferred.fillna(0) > 0).sum())}
    out = ['## Jackal main config: top-K vs top-K with fallback, BARN 260, same DDP\n', pd.DataFrame(T).round(3).to_markdown(), '']
    pr = []
    for refl, a in (('TIP top-K', 'TIP top-K fallback'), ('grid A*', 'TIP top-K'), ('grid A*', 'TIP top-K fallback')):
        for s in range(3):
            g = D[(D.lib == refl) & (D.seed == (0 if refl == 'grid A*' else s))].set_index('map')
            b = D[(D.lib == a) & (D.seed == s)].set_index('map')
            both = (g.feasible == 1) & (b.feasible == 1)
            og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
            r = {'pair': f'{a} / {refl} (s{s})', 'both feasible': int(both.sum()), 'only ref': og, 'only this': ob,
                 'McNemar p': binomtest(og, og + ob).pvalue if og + ob else 1.0,
                 'identical coarse cost (maps)': int((g.c_T == b.c_T).sum()) if 'c_T' in g else np.nan}
            for k in ('cost', 'jerk_lin', 'jerk_ang', 'dimless'):
                x, y = b.loc[both, k], g.loc[both, k]
                r[f'{k} ratio, median'] = float((x / y).median())
                r[f'{k} ratio, geo-mean'] = float(np.exp(np.log(x / y).mean()))
                r[f'{k} p'] = float(wilcoxon(x, y).pvalue) if (x != y).any() else 1.0
            pr.append(r)
    out += ['## Paired by map\n', pd.DataFrame(pr).set_index('pair').T.round(4).to_markdown(), '']
    open(f'{ANA}/jackal_tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
