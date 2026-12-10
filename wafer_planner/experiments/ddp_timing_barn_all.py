#!/usr/bin/env python3
"""
全部 BARN 測試地圖 (results/benchmarks/barn_all) 的時間拆解: 粗略搜尋 / DDP 第一次平滑成功 / DDP 平滑完成.
main_optimization 的時間縮放搜尋 (tsearch): 把粗略軌跡的時長乘上 0.4～2.0 的 10 種倍率, 用二分搜尋
(從 1.29 開始) 一個倍率跑一次 DDP, 可行就往短的試、不行就往長的試, 最後取可行裡最短的那個.
從 *_opt.log 讀每次嘗試的 (倍率, 累計 DDP 時間 time_ddp_total, 可行與否, 可行時的時長):
  t_search      粗略搜尋時間 (db-A* time_search)
  t_ddp_first   DDP 第一次得到可行軌跡時的累計 DDP 時間 = 「這條粗略軌跡可以被 DDP 平滑」的時間點
  t_ddp_total   DDP 全部跑完 (時間縮放搜尋結束) 的時間 = 基準測試的 t_feas_first 用的就是 t_search + 這個
  cost_ddp_first / cost_ddp_final   第一次可行 / 最後選中的軌跡時長
時間都是規劃器內部計時 (載入檔案不算), 單位 s. 只算粗略解有解出的 (有跑 DDP).
用法: python3 ddp_timing_barn_all.py [--jobs 10]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_primitive_libs import fmt_p  # noqa: E402
from compare_barn_all import LIBS, NAME  # noqa: E402

BENCH = f'{_WS}/wafer_planner/results/benchmarks/barn_all'
OUT = f'{_WS}/wafer_planner/results/analysis/barn_all'
BUDGET = 120.0
RE_T = re.compile(r'^time_ddp_total: (\S+)')
RE_C = re.compile(r'^if feasible -- COST(\S+)')
RE_F = re.compile(r'^feasibility of rate: (\S+) is (\d)')


def parse(job):
    lib, m, n, t_search = job
    tries, t, cost = [], np.nan, np.nan
    with open(f'{BENCH}/dbastar/{m}/{lib}_{n}_r0_opt.log', errors='replace') as f:
        for line in f:
            if r := RE_T.match(line):
                t = float(r[1]) / 1000
            elif r := RE_C.match(line):
                cost = float(r[1])
            elif r := RE_F.match(line):
                tries.append((float(r[1]), t, int(r[2]), cost if r[2] == '1' else np.nan))
                cost = np.nan
    ok = [x for x in tries if x[2]]
    d = dict(lib=lib, map=m, N=n, t_search=t_search, n_tries=len(tries), ddp_ok=int(bool(ok)),
             t_ddp_total=tries[-1][1] if tries else np.nan)
    if ok:
        best = min(ok, key=lambda x: x[0])
        d.update(t_ddp_first=ok[0][1], rate_first=ok[0][0], cost_ddp_first=ok[0][3],
                 rate_final=best[0], cost_ddp_final=best[3])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=10)
    args = ap.parse_args()
    pd.set_option('display.width', 220)
    res = pd.read_csv(f'{BENCH}/results.csv')
    res = res[(res.alg == 'dbastar') & (res.solved_raw == 1)]
    with Pool(args.jobs) as p:
        d = pd.DataFrame(p.map(parse, list(zip(res.type, res['map'], res.N, res.t_raw_first_s)), chunksize=20))
    d = d.merge(res.rename(columns={'type': 'lib'})[['lib', 'map', 'N', 'feasible', 'status']], on=['lib', 'map', 'N'])
    d['t_first_total'] = d.t_search + d.t_ddp_first                  # 從開始到「有一條平滑過的可行軌跡」
    d['t_final_total'] = d.t_search + d.t_ddp_total
    # 粗略軌跡時長 (cost) 由 coarse_barn_all.py 算好
    d = d.merge(pd.read_csv(f'{OUT}/coarse.csv')[['lib', 'map', 'N', 'T']].rename(columns={'T': 'cost_coarse'}),
                on=['lib', 'map', 'N'], how='left')
    d.to_csv(f'{OUT}/ddp_timing.csv', index=False)
    ok = d[d.ddp_ok == 1]
    for title, tc, cc in (('粗略搜尋時間 / 粗略軌跡 cost', 't_search', 'cost_coarse'),
                          ('DDP 第一次平滑成功的時間 (只算 DDP) / 那條軌跡的 cost', 't_ddp_first', 'cost_ddp_first'),
                          ('DDP 平滑完成的時間 (只算 DDP) / 最後軌跡的 cost', 't_ddp_total', 'cost_ddp_final'),
                          ('開始到 DDP 第一次成功 / cost', 't_first_total', 'cost_ddp_first'),
                          ('開始到 DDP 完成 / cost', 't_final_total', 'cost_ddp_final')):
        g = ok.groupby(['N', 'lib'])
        t = (g[tc].median().map('{:.2f}'.format) + ' / ' + g[cc].median().map('{:.1f}'.format)).unstack('lib')[LIBS]
        print(f'\n=== {title} (DDP 成功的, 時間與 cost 各自取中位數, s)')
        print(t.rename(columns=NAME).to_string())
    bad = d[(d.ddp_ok == 1) != (d.status.isin(['ok', 'over_budget']))]
    print(f'有跑 DDP 的 {len(d)} 次; log 與 results.csv 可行性不一致的: {len(bad)}')
    cols = ['t_search', 't_ddp_first', 't_ddp_total', 't_first_total', 't_final_total', 'n_tries',
            'rate_first', 'rate_final', 'cost_ddp_first', 'cost_ddp_final']
    for n in sorted(d.N.unique()):
        x = d[d.N == n]
        g = x.groupby('lib')
        t = pd.DataFrame({'有粗略解': g.size(), 'DDP 成功率': g.ddp_ok.mean().round(3)})
        ok = x[x.ddp_ok == 1].groupby('lib')
        t['t_search(全部)'] = g.t_search.median()
        for c in cols:
            t[c] = ok[c].median()
        t['t_ddp_total(失敗的)'] = x[x.ddp_ok == 0].groupby('lib').t_ddp_total.median()
        t = t.reindex(LIBS)
        t.index = [NAME[i] for i in t.index]
        print(f'\n=== N = {n} (中位數 s; t_search(全部) 含 DDP 失敗的, 其餘只算 DDP 成功的)')
        print(t.T.round(3).to_string())
        for ref in ('long', 'distmatch_quota_b0'):
            a = x[x.lib == ref].set_index('map')
            print(f'\n  對 {NAME[ref]} 成對 (兩邊 DDP 都成功; 基準中位數 -> 另一組; 另一組較小的地圖比例; p):')
            for lib in LIBS:
                if lib == ref:
                    continue
                b = x[x.lib == lib].set_index('map')
                out = []
                for c in ('t_search', 't_ddp_first', 't_ddp_total', 't_first_total', 't_final_total'):
                    j = pd.concat([a[c].where(a.ddp_ok == 1), b[c].where(b.ddp_ok == 1)], axis=1, keys=['a', 'b']).dropna()
                    p = wilcoxon(j.a, j.b).pvalue if len(j) and (j.a != j.b).any() else 1.0
                    out.append(f'{c} {j.a.median():.3g}->{j.b.median():.3g} ({(j.b < j.a).mean():.0%}, p={fmt_p(p)})')
                print(f'    {NAME[lib]} (n={len(j)}): ' + '; '.join(out))


if __name__ == '__main__':
    main()
