#!/usr/bin/env python3
"""
BARN 全部測試地圖 (results/benchmarks/barn_all: 300 張扣掉 40 張生成基元用的訓練地圖 = 260 張) 的基元庫比較, db-A* + dynoplan DDP.
7 組庫: distmatch_quota β = 0 / 0.25 / 0.5, 原版 distmatch, long, short, mixed; 每組剛好 N 條 (N = 500～4000).
每次 120 s, --fix_seed 1, 每張地圖一份共用 roadmap (make_heu_maps.py).
指標同 summarize_primitive_libs.py; 沒解出的時間記成 120 s. 時長 / 長度只用解出的.
成對檢定 (同地圖、同 N): 每組庫對同大小的 long, 以及對 β = 0. 數值用 Wilcoxon (時長只比兩邊都可行的地圖), 成功率用 McNemar 精確檢定.
可以在實驗還沒跑完時執行 (只用已完成的 N).
用法: python3 compare_barn_all.py [--refs long distmatch_quota_b0]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import sys

import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_primitive_libs as A  # noqa: E402
import summarize_primitive_libs as S  # noqa: E402
from analyze_primitive_libs import fmt_p  # noqa: E402

BENCH = f'{_WS}/wafer_planner/results/benchmarks/barn_all'
OUT = f'{_WS}/wafer_planner/results/analysis/barn_all'
LIBS = ['distmatch_quota_b0', 'distmatch_quota_b0.25', 'distmatch_quota_b0.5', 'distmatch', 'long', 'short', 'mixed']
NAME = {'distmatch_quota_b0': 'β=0', 'distmatch_quota_b0.25': 'β=0.25', 'distmatch_quota_b0.5': 'β=0.5',
        'distmatch': '原版 distmatch', 'long': 'long', 'short': 'short', 'mixed': 'mixed'}
VALS = ['t_raw_first', 't_feas_first', 'coarse_cost', 'ddp_cost', 'ddp_length', 'cand_per_exp', 'expands']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refs', nargs='+', default=['long', 'distmatch_quota_b0'])
    args = ap.parse_args()
    S.BUDGET = 120
    A.ENVS = f'{_WS}/wafer_planner/data/envs/barn_test'   # coarse_metrics 讀目標點
    pd.set_option('display.width', 220)
    os.makedirs(OUT, exist_ok=True)
    d = S.rows(BENCH)
    d = d[d.alg == 'dbastar']
    d.to_csv(f'{OUT}/summary.csv', index=False)
    ns = sorted(d.N.unique())
    print(f'地圖 {d["map"].nunique()} 張, N = {ns}, 共 {len(d)} 次')
    for n in ns:
        x = d[d.N == n]
        g = x.groupby('lib')
        t = pd.DataFrame({'粗略解成功': g.solved_raw.mean().round(3), 'DDP 後可行': g.feasible.mean().round(3)})
        for c in VALS:
            t[c] = g[c].median().round(2)
        t['t_feas_mean'] = g.t_feas_first.mean().round(2)
        t = t.reindex(LIBS)
        t.index = [NAME[i] for i in t.index]
        print(f'\n=== N = {n} (中位數; 成功率為比例; t_feas_mean = 平均, 失敗記 120 s)')
        print(t.T.to_string())
        for ref in args.refs:
            a = x[x.lib == ref].set_index('map')
            print(f'\n  對 {NAME[ref]} 成對 (同地圖):')
            for lib in LIBS:
                if lib == ref:
                    continue
                b = x[x.lib == lib].set_index('map')
                out = []
                for k in ('solved_raw', 'feasible'):
                    n10, n01 = int(((a[k] == 1) & (b[k] == 0)).sum()), int(((a[k] == 0) & (b[k] == 1)).sum())
                    out.append(f'{k} 只有{NAME[ref]}:只有它 {n10}:{n01} p={fmt_p(binomtest(n10, n10 + n01).pvalue) if n10 + n01 else "1"}')
                for c in ('t_feas_first', 'ddp_cost', 'coarse_cost'):
                    j = pd.concat([a[c], b[c]], axis=1, keys=['a', 'b']).dropna()
                    p = wilcoxon(j.a, j.b).pvalue if len(j) and (j.a != j.b).any() else 1.0
                    out.append(f'{c} {j.a.median():.2f}->{j.b.median():.2f} (n={len(j)}, 它較小 {(j.b < j.a).mean():.0%}, p={fmt_p(p)})')
                print(f'    {NAME[lib]}: ' + '; '.join(out))


if __name__ == '__main__':
    main()
