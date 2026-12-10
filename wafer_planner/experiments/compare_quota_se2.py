#!/usr/bin/env python3
"""
旋轉版限額庫 (quota_library.py --se2, 規劃器開 rotation_invariance, data/models_se2) 與只平移版比較, db-A*.
旋轉版 (results/benchmarks/quota_se2): distmatch_quota_se2_b0 / _b0.5 與原版 distmatch 前綴 (= 旋轉但不限額), N = 50～400.
只平移版 (results/benchmarks/quota, equal_count): distmatch_quota_b0 / distmatch_uniq / long, N = 500～4000.
同一個庫開旋轉後每個節點的候選約多 10 倍 (analysis/primitive_coverage.py --se2), 所以旋轉版 N 對應只平移版 10 x N 成對
(同地圖, 第 k 個大小). 其他設定相同 (--fix_seed 1, 共用 roadmap, 300 s, dynoplan DDP).
用法: python3 compare_quota_se2.py [--ref distmatch_quota_b0]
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
from compare_quota_libs import STATS  # noqa: E402
from summarize_primitive_libs import COLS, rows  # noqa: E402

B = f'{_WS}/wafer_planner/results/benchmarks'
LIBS = ['se2_quota_b0', 'se2_quota_b0.5', 'se2_distmatch', 'distmatch_quota_b0', 'distmatch_uniq', 'long']
SE2_NAME = {'distmatch_quota_se2_b0': 'se2_quota_b0', 'distmatch_quota_se2_b0.5': 'se2_quota_b0.5', 'distmatch': 'se2_distmatch'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default='distmatch_quota_b0')
    ap.add_argument('--out', default=f'{_WS}/wafer_planner/results/analysis/primitive_quota/summary_se2.csv')
    args = ap.parse_args()
    pd.set_option('display.width', 220)
    s = rows(f'{B}/quota_se2')
    s['lib'] = s.lib.map(SE2_NAME)
    s['level'] = s.N * 10
    t = pd.concat([rows(f'{B}/equal_count'), rows(f'{B}/quota')], ignore_index=True)
    t['level'] = t.N
    d = pd.concat([s, t], ignore_index=True)
    d = d[(d.alg == 'dbastar') & d.lib.isin(LIBS)]
    d.to_csv(args.out, index=False)
    g = d.groupby('lib')
    tab = pd.DataFrame({k: g[k].sum().astype(int).astype(str) + '/' + g[k].size().astype(str) for k in ('solved_raw', 'feasible')})
    for c in COLS + STATS:
        tab[c] = g[c].median().round(2)
    print('=== db-A* (中位數; 旋轉版 N = 50～400, 只平移版 N = 500～4000)')
    print(tab.reindex(LIBS).T.to_string())
    for c in ('t_feas_first', 'ddp_cost', 'cand_per_exp'):
        print(f'\n{c} 隨大小 (只平移版的 N; 旋轉版是它的 1/10)')
        print(d.pivot_table(index='lib', columns='level', values=c, aggfunc='median').reindex(LIBS).round(2).to_string())
    a = d[d.lib == args.ref].set_index(['map', 'level'])
    for lib in LIBS:
        if lib == args.ref:
            continue
        b = d[d.lib == lib].set_index(['map', 'level'])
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
