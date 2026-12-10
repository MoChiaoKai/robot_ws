#!/usr/bin/env python3
"""
db-A* 到達門檻 (delta_factor_goal) 的影響: 粗略解的最後一個節點與目標的加權距離 < factor x δ 就算到達.
factor 1 (預設) 時粗略解可以停在離目標 δ = 0.8 (位置最多 0.8 m) 的地方, 剩下的由 DDP 自己補, 可能因此撞到障礙.
比較 equal_count (factor 1) 與 goal_factor/f0.5, f0.25: 同樣 5 個庫、N = 500～4000、barn0/4/5、--fix_seed 1 + 共用 roadmap.
指標 (summarize_primitive_libs.rows): 成功率、第一個粗略解 / DDP 解的時間、DDP 後時長; 另加
  goal_xy / goal_w   粗略解終點與目標的位置距離 [m] / 加權距離 (1.0|Δxy| + 0.5|Δθ| + 0.2|Δv| + 0.2|Δω|)
  ddp_fail           有粗略解但 DDP 不可行的原因 (所有試過的時間比例中, 哪一項檢查沒過: col / goal / bounds / traj)
factor 1 為成對比較的基準 (Wilcoxon / McNemar 精確檢定), 沒解出的時間記成 300 s.
用法: python3 compare_goal_factor.py
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_primitive_libs import fmt_p  # noqa: E402
from summarize_primitive_libs import rows  # noqa: E402

B = f'{_WS}/wafer_planner/results/benchmarks'
ENVS = f'{_WS}/wafer_planner/data/envs/jackal'
BENCHES = {1.0: f'{B}/equal_count', 0.5: f'{B}/goal_factor/f0.5', 0.25: f'{B}/goal_factor/f0.25'}
LIBS = ['distmatch_uniq', 'distmatch', 'long', 'short', 'mixed']
COLS = ['t_raw_first', 't_feas_first', 'coarse_cost', 'ddp_cost', 'goal_xy', 'goal_w']
L = yaml.CSafeLoader


def wdist(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dth = abs(np.arctan2(np.sin(a[2] - b[2]), np.cos(a[2] - b[2])))
    dxy = float(np.hypot(*(a[:2] - b[:2])))
    return dxy, dxy + 0.5 * dth + 0.2 * abs(a[3] - b[3]) + 0.2 * abs(a[4] - b[4])


def ddp_fail(log):
    """有粗略解但 DDP 不可行: 各時間比例最後檢查中沒過的項目."""
    txt = open(log).read()
    bad = set()
    for blk in txt.split('checking rate ')[1:]:
        for k in ('col', 'goal', 'x_bounds', 'traj'):
            if re.findall(rf'\n{k}_feas: (\d)', blk)[-1:] == ['0']:
                bad.add(k)
    return '+'.join(sorted(bad)) or '?'


def load(factor, bench):
    d = rows(bench)
    d = d[(d.alg == 'dbastar') & d.lib.isin(LIBS)].copy()
    d['factor'] = factor
    goals = {m: yaml.load(open(f'{ENVS}/{m}.yaml'), Loader=L)['robots'][0]['goal'] for m in d['map'].unique()}
    for i, r in d[d.solved_raw == 1].iterrows():
        base = f"{bench}/dbastar/{r['map']}/{r.lib}_{r.N}_r0"
        t = yaml.load(open(base + '_traj.yaml'), Loader=L)
        d.loc[i, ['goal_xy', 'goal_w']] = wdist(t['states'][-1], goals[r['map']])
        if not r.feasible:
            d.loc[i, 'ddp_fail'] = ddp_fail(base + '_opt.log')
    return d


def main():
    pd.set_option('display.width', 200)
    d = pd.concat([load(f, b) for f, b in BENCHES.items()], ignore_index=True)
    d.to_csv(f'{B}/goal_factor/summary.csv', index=False)
    g = d.groupby('factor')
    t = pd.DataFrame({k: g[k].sum().astype(int).astype(str) + '/' + g[k].size().astype(str) for k in ('solved_raw', 'feasible')})
    for c in COLS:
        t[c] = g[c].median().round(2)
    print('=== 全部 5 個庫 (中位數)')
    print(t.T.to_string())
    a = d[d.factor == 1.0].set_index(['map', 'lib', 'N'])
    for f in (0.5, 0.25):
        b = d[d.factor == f].set_index(['map', 'lib', 'N'])
        out = []
        for k in ('solved_raw', 'feasible'):
            n10, n01 = int(((a[k] == 1) & (b[k] == 0)).sum()), int(((a[k] == 0) & (b[k] == 1)).sum())
            out.append(f'{k} 只有1成功:只有{f}成功 = {n10}:{n01} p={fmt_p(binomtest(n10, n10 + n01).pvalue) if n10 + n01 else "1"}')
        for c in COLS:
            j = pd.concat([a[c], b[c]], axis=1, keys=['a', 'b']).dropna()
            p = wilcoxon(j.a, j.b).pvalue if len(j) and (j.a != j.b).any() else 1.0
            out.append(f'{c} n={len(j)} {j.a.median():.2f}->{j.b.median():.2f} p={fmt_p(p)}')
        print(f'\nfactor 1 vs {f}:\n  ' + '\n  '.join(out))
    print('\n=== 各庫 (中位數; 成功率為 次數/15)')
    for c in ('feasible', 't_feas_first', 'ddp_cost', 'goal_xy'):
        p = d.pivot_table(index='lib', columns='factor', values=c, aggfunc='sum' if c == 'feasible' else 'median')
        print(f'\n{c}')
        print(p.reindex(LIBS).round(2).to_string())
    print('\n=== DDP 不可行的原因 (有粗略解但 DDP 失敗)')
    print(d[d.ddp_fail.notna()].groupby(['factor', 'ddp_fail']).size().to_string())
    print(d[d.ddp_fail.notna()][['factor', 'map', 'lib', 'N', 'goal_xy', 'goal_w', 'ddp_fail']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
