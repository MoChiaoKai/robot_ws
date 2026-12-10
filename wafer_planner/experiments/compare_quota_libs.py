#!/usr/bin/env python3
"""
起點區域限額 + 航向分層排序的基元庫 (offline/distmatch/quota_library.py, β = 1 / 0.5 / 0) 與實驗 2 (equal_count) 的庫比較, db-A*.
兩組設定相同: 每個庫剛好 N 條 (500～4000), barn0/4/5, 1 次, --fix_seed 1 + 共用 roadmap (equal_count/heu_maps), 300 s.
指標同 summarize_primitive_libs.py (成功率、第一個粗略解 / DDP 解的時間、時長、長度、基元數, 搜尋統計);
成對檢定以 --ref 為基準 (同一個 (地圖, N)), Wilcoxon / McNemar 精確檢定, 沒解出的時間記成 300 s.
用法: python3 compare_quota_libs.py [--ref distmatch_uniq]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import sys

import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_primitive_libs import fmt_p  # noqa: E402
from summarize_primitive_libs import COLS, rows  # noqa: E402

B = f'{_WS}/wafer_planner/results/benchmarks'
LIBS = ['distmatch_quota_b1', 'distmatch_quota_b0.5', 'distmatch_quota_b0.25', 'distmatch_quota_b0', 'distmatch_uniq',
        'distmatch', 'long']
STATS = ['expands', 'cand_per_exp', 'ms_per_exp']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default='distmatch_uniq')
    ap.add_argument('--out', default=f'{_WS}/wafer_planner/results/analysis/primitive_quota/summary.csv')
    args = ap.parse_args()
    pd.set_option('display.width', 220)
    d = pd.concat([rows(f'{B}/equal_count'), rows(f'{B}/quota')], ignore_index=True)
    d = d[(d.alg == 'dbastar') & d.lib.isin(LIBS)]
    d.to_csv(args.out, index=False)
    g = d.groupby('lib')
    t = pd.DataFrame({k: g[k].sum().astype(int).astype(str) + '/' + g[k].size().astype(str) for k in ('solved_raw', 'feasible')})
    for c in COLS + STATS:
        t[c] = g[c].median().round(2)
    print('=== db-A* (中位數)')
    print(t.reindex(LIBS).T.to_string())
    for c in ('t_feas_first', 'ddp_cost', 'cand_per_exp'):
        print(f'\n{c} 隨 N (3 張圖中位數)')
        print(d.pivot_table(index='lib', columns='N', values=c, aggfunc='median').reindex(LIBS).round(2).to_string())
    a = d[d.lib == args.ref].set_index(['map', 'N'])
    for lib in LIBS:
        if lib == args.ref:
            continue
        b = d[d.lib == lib].set_index(['map', 'N'])
        out = []
        for k in ('solved_raw', 'feasible'):
            n10, n01 = int(((a[k] == 1) & (b[k] == 0)).sum()), int(((a[k] == 0) & (b[k] == 1)).sum())
            out.append(f'{k} {n10}:{n01} p={fmt_p(binomtest(n10, n10 + n01).pvalue) if n10 + n01 else "1"}')
        for c in COLS + STATS:
            j = pd.concat([a[c], b[c]], axis=1, keys=['a', 'b']).dropna()
            p = wilcoxon(j.a, j.b).pvalue if len(j) and (j.a != j.b).any() else 1.0
            out.append(f'{c} {j.a.median():.2f}->{j.b.median():.2f} (n={len(j)}, p={fmt_p(p)})')
        print(f'\n{args.ref} vs {lib}:\n  ' + '\n  '.join(out))


if __name__ == '__main__':
    main()
