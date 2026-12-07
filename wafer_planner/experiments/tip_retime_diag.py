#!/usr/bin/env python3
"""
診斷 (12-07): TIP db-A* 比 grid A* 慢, 是路線幾何還是粗路線的速度/時間造成的?
  做法: 取 TIP 粗路線 (tipfb_s0 / tipld90s_fb_s0) 的 xy, 不平滑, 用 grid A* 同一個速度排程 (fab_skeleton_ablation.speed_states,
        同 grid 的 V/W/A 設定) 重新排時間, 再跑同一個 DDP (49 檔, 同 tsearch_fine.py).
  若重排後 ≈ grid -> 差別來自 TIP 粗路線的時間 (接縫跳動、到終點不減速、速度偏低), 不是幾何.
  倒車的粗路線 (v < -0.05) 不重排 (xy 排速度會把倒車變前進), 另外記數.
用法: python3 tip_retime_diag.py run | analyze
輸出: results/benchmarks/tsearch49/<車型>/tipfb_s0_retime/, results/analysis/tsearch49/retime.md
"""
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))
import tsearch_fine as TF  # noqa: E402

WP = TF.WP
SRC = {'jackal': f'{TF.G}/tipfb_s0', 'ld90': f'{TF.G}/tipld90s_fb_s0'}
LIM = {'jackal': (2.0, 4.0, 1.0), 'ld90': (0.9 * 1.35, 0.9 * 3.1416, 0.9 * 1.0)}   # 同各自 grid A* 的 V, W, A_LIM
DT = 0.1


def retime_one(a):
    rob, m = a
    import mppi_refine
    import fab_skeleton_ablation as FS
    mppi_refine.V_MAX, mppi_refine.W_MAX, FS.A_LIM = LIM[rob]
    f = f'{SRC[rob]}/{m}_traj.yaml'
    d = f'{TF.OUT}/{rob}/tipfb_s0_retime_coarse'
    if not os.path.exists(f):
        return m, 'none'
    X = yaml.load(open(f), Loader=yaml.CSafeLoader)
    X = X if 'states' in X else X['result'][0]
    S0 = np.array(X['states'])
    if (S0[:, 3] < -0.05).any():
        return m, 'reverse'
    P = S0[:, :2]
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]
    P = FS.resample(P[keep], 0.05)
    S, _ = FS.speed_states(P, 0.05, S0[0, 2])
    S[0, 2] = S0[0, 2]
    A = np.diff(S[:, 3:5], axis=0) / DT
    yaml.safe_dump(dict(states=S.round(6).tolist(), actions=A.round(6).tolist()), open(f'{d}/{m}_traj.yaml', 'w'),
                   default_flow_style=None)
    return m, 'ok'


def run():
    for rob in SRC:
        os.makedirs(f'{TF.OUT}/{rob}/tipfb_s0_retime_coarse', exist_ok=True)
        os.makedirs(f'{TF.OUT}/{rob}/tipfb_s0_retime', exist_ok=True)
    with Pool(10) as p:
        R = p.map(retime_one, [(r, m) for r in SRC for m in TF.MAPS])
    print(pd.Series([s for _, s in R]).value_counts().to_dict())
    jobs = [(rob, 'tipfb_s0_retime', f'{TF.OUT}/{rob}/tipfb_s0_retime_coarse', m) for rob in SRC for m in TF.MAPS]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(TF.run_one, jobs))


def analyze():
    from scipy.stats import wilcoxon
    S = [s for s in TF.SRC if s[1] in ('grid A*', 'TIP fallback (s0)')]
    S += [(rob, 'TIP s0 re-timed', 'tipfb_s0_retime', f'{TF.OUT}/{rob}/tipfb_s0_retime_coarse', None) for rob in SRC]
    with Pool(8) as p:
        D = pd.DataFrame(p.map(TF.row, [s + (49, m) for s in S for m in TF.MAPS], chunksize=40))
    out = ['# TIP coarse path re-timed with the grid A* speed profile, same DDP (49 rate steps), BARN 260\n']
    for rob in SRC:
        g = D[(D.robot == rob) & (D.alg == 'grid A*')].set_index('map')
        t = D[(D.robot == rob) & (D.alg == 'TIP fallback (s0)')].set_index('map')
        r = D[(D.robot == rob) & (D.alg == 'TIP s0 re-timed')].set_index('map')
        ok = (g.feasible == 1) & (t.feasible == 1) & (r.feasible == 1)
        rows = {}
        for lab, b in (('TIP s0', t), ('TIP s0 re-timed', r), ('grid A*', g)):
            rows[lab] = {'feasible (%)': 100 * b.feasible.mean(), 'coarse duration median': b.coarse_T.median(),
                         'duration median (all 3 feasible)': b.cost[ok].median(), 'duration mean (all 3 feasible)': b.cost[ok].mean()}
            if lab != 'grid A*':
                x, y = b.cost[ok], g.cost[ok]
                rows[lab].update({'duration / grid, geo-mean': float(np.exp(np.log(x / y).mean())), 'p vs grid': float(wilcoxon(x, y).pvalue),
                                  '>5% slower / >5% faster than grid': f'{int((x / y > 1.05).sum())} / {int((x / y < 0.95).sum())}'})
                for q in ('jerk_lin', 'dimless'):
                    rows[lab][f'{q} / grid, geo-mean'] = float(np.exp(np.log(b[q][ok] / g[q][ok]).mean()))
        out += [f'## {rob} (maps where all three are feasible: {int(ok.sum())}; reversing TIP coarse paths not re-timed)\n',
                pd.DataFrame(rows).round(3).to_markdown(), '']
    open(f'{TF.ANA}/retime.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'run': run, 'analyze': analyze}[sys.argv[1]]()
