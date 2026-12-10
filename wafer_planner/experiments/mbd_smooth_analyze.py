#!/usr/bin/env python3
"""彙整 mbd_smooth/*.csv: 每個設定的通過數、中位數指標, 以及與基準設定 (--ref=名稱, 預設 base) / 公平 DDP 的成對比較 (Wilcoxon).
無因次 jerk = ∫j² dt · T⁵ / L² (線) — 不同時長的軌跡也能比 (時間越長 RMS 越被稀釋)."""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import glob
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = f'{_WS}/wafer_planner/results/analysis/mppi'
K = ['map', 'N']
COLS = ['duration_s', 'jerk_lin_rms', 'jerk_ang_rms', 'jerk_lin_max', 'jerk_ang_max', 'dimless_lin', 'min_clearance_m']


def add(d):
    d = d.copy()
    d['dimless_lin'] = d.jerk_lin_rms ** 2 * d.duration_s ** 6 / d.length_m ** 2
    return d


def p(a, b):
    try:
        return wilcoxon(a, b).pvalue
    except ValueError:
        return np.nan


def main(names, ref='base'):
    S = {n: add(pd.read_csv(f'{R}/mbd_smooth/{n}.csv')) for n in dict.fromkeys([ref] + names) if n}
    d = pd.read_csv(f'{R}/ddp_fair.csv')
    d = add(d[(d.method == 'ddp_fair') & (d.source == 'dbastar')])
    base = S.get(ref)
    dv = d[d.verified == True]
    print('%-10s %5s ' % ('cfg', 'ver') + ' '.join('%12s' % c[:12] for c in COLS) + '   wall')
    print('%-10s %2d/%2d ' % ('DDP', len(dv), len(d)) + ' '.join('%12.3f' % dv[c].median() for c in COLS))
    for n, g in S.items():
        v = g[g.verified == True]
        print('%-10s %2d/%2d ' % (n, len(v), len(g)) + ' '.join('%12.3f' % v[c].median() for c in COLS)
              + '  %5.1f' % g.wall_s.median())
        if base is not None and n != ref:
            m = g.merge(base, on=K, suffixes=('', '_b'))
            m = m[(m.verified == True) & (m.verified_b == True)]
            print('%-10s  vs %s n=%d: ' % ('', ref, len(m)) + ' '.join(
                '%s %+.0f%% (p=%.3f)' % (c[:10], 100 * (m[c].median() / m[c + '_b'].median() - 1), p(m[c], m[c + '_b']))
                for c in COLS[:3] + ['dimless_lin', 'min_clearance_m']))
        m = g.merge(d, on=K, suffixes=('', '_d'))
        m = m[(m.verified == True) & (m.verified_d == True)]
        print('%-10s  vs DDP  n=%d: ' % ('', len(m)) + ' '.join(
            '%s %.2f/%.2f (p=%.3f)' % (c[:10], m[c].median(), m[c + '_d'].median(), p(m[c], m[c + '_d']))
            for c in COLS[:3] + ['dimless_lin']))


if __name__ == '__main__':
    a = sys.argv[1:]
    ref = a.pop(0)[6:] if a and a[0].startswith('--ref=') else 'base'      # 成對比較的基準設定
    names = a or [f.split('/')[-1][:-4] for f in sorted(glob.glob(f'{R}/mbd_smooth/*.csv'))]
    main(names, ref)
