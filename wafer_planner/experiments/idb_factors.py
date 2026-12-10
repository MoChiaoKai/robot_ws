#!/usr/bin/env python3
"""
iDb-A* 對 grid A* 的優勢為什麼這麼小? 三個因素 (12-05), BARN 260, 都是原論文的 iDb-A* + free-time DDP:
  1. homotopy  兩者的最終軌跡是不是從障礙物的同一側繞過去 (只分析現有結果, 不重跑)
               兩條軌跡接成封閉迴圈 (A + 反向 B), 有障礙格中心的環繞數 != 0 -> 不同繞法
  2. delta     iDb-A* δ0 0.5 (原論文 unicycle2 值) vs 1.0 (Jackal 調參結果)   -> barn_jackal_d05
  3. reverse   倒車上限 -0.5 (重生成的庫 paper_rev05bw, iDb + grid90)       -> barn_rev05
用法: python3 idb_factors.py homotopy | analyze
輸出: results/analysis/paper_repro/idb_factors.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark as RB  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

WP = f'{_WS}/wafer_planner'
ENVS = f'{WP}/data/envs/barn_test'
MAPS = open(f'{ENVS}/maps.txt').read().split()
B = f'{WP}/results/benchmarks/paper_repro'
ANA = f'{WP}/results/analysis/paper_repro'
TL = 120


def idb_traj(d, m, kind):
    f = f'{d}/idbastar/{m}_result.yaml'
    if not os.path.exists(f):
        return None
    r = RB.load_yaml(f)
    feas = [t for t in (r.get('trajs_opt') or []) if t.get('feasible') and t['time_stamp'] <= TL * 1000]
    if not feas:
        return None
    t = min(feas, key=lambda x: x['time_stamp']) if kind == 'first' else min(feas, key=lambda x: x['cost'])
    return np.array(t['states'], float), np.array(t['actions'], float), t['time_stamp'] / 1000


def opt_traj(f):
    if not os.path.exists(f):
        return None
    o = RB.load_yaml(f)
    if not o.get('feasible'):
        return None
    X = o['result'][0] if o.get('result') else o
    return np.array(X['states'], float), np.array(X['actions'], float)


def winding(loop, pts):
    """封閉多邊形 loop (n,2) 對每個點的環繞數."""
    a = loop[None, :, :] - pts[:, None, :]
    b = np.roll(loop, -1, axis=0)[None, :, :] - pts[:, None, :]
    ang = np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1))
    return ang.sum(1) / (2 * np.pi)


def same_side(A, Bp, obs):
    loop = np.r_[A[:, :2], Bp[::-1, :2]]
    w = winding(loop, obs)
    return int((np.abs(w) > 0.5).sum())


def mean_gap(A, Bp):
    d = np.hypot(A[:, None, 0] - Bp[None, :, 0], A[:, None, 1] - Bp[None, :, 1])
    return float(d.min(1).mean())


def homotopy():
    rows = []
    for lvl, d in (('acc1', f'{B}/barn'), ('acc10', f'{B}/barn_acc10')):
        for m in MAPS:
            e = yaml.safe_load(open(f'{ENVS}/{m}.yaml'))
            obs = np.array([o['center'] for o in e['environment']['obstacles']], float)
            g = opt_traj(f'{d}/g90/grid/{m}_opt.yaml')
            for kind in ('first', 'best'):
                t = idb_traj(d, m, kind)
                r = dict(level=lvl, map=m, idb=kind, grid_ok=g is not None, idb_ok=t is not None)
                if g is not None and t is not None:
                    r.update(enclosed_obstacles=same_side(t[0], g[0], obs), gap_m=mean_gap(t[0], g[0]),
                             cost_idb=(len(t[0]) - 1) * 0.1, cost_grid=(len(g[0]) - 1) * 0.1,
                             rev_idb=quality(t[0], t[1])['reverse_m'], rev_grid=quality(g[0], g[1])['reverse_m'])
                rows.append(r)
    D = pd.DataFrame(rows)
    D['same_homotopy'] = D.enclosed_obstacles == 0
    os.makedirs(ANA, exist_ok=True)
    D.to_csv(f'{ANA}/idb_homotopy.csv', index=False)
    out = ['## 1. Do iDb-A* and grid A* end up going around obstacles the same way? (BARN 260, both feasible)\n']
    T = []
    for (lvl, kind), d in D[D.grid_ok & D.idb_ok].groupby(['level', 'idb']):
        s, x = d[d.same_homotopy], d[~d.same_homotopy]
        T.append({'level': lvl, 'iDb-A*': kind, 'maps': len(d), 'same side (%)': 100 * len(s) / len(d),
                  'mean gap, same side (m)': s.gap_m.median(), 'iDb/grid duration, same side': (s.cost_idb / s.cost_grid).median(),
                  'iDb/grid duration, different side': (x.cost_idb / x.cost_grid).median() if len(x) else np.nan,
                  'different side: iDb shorter (%)': 100 * (x.cost_idb < x.cost_grid).mean() if len(x) else np.nan})
    out += [pd.DataFrame(T).round(3).to_markdown(index=False), '']
    open(f'{ANA}/idb_homotopy.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


def factor_rows(tag, d, grid_dir):
    rows = []
    for m in MAPS:
        for kind in ('first', 'best'):
            t = idb_traj(d, m, kind)
            r = dict(setting=tag, alg=f'iDb-A* ({kind})', map=m, feasible=int(t is not None))
            if t is not None:
                r.update(quality(t[0], t[1]), t_s=t[2])
            rows.append(r)
        if grid_dir:
            g = opt_traj(f'{grid_dir}/{m}_opt.yaml')
            r = dict(setting=tag, alg='grid A* (90%)', map=m, feasible=int(g is not None))
            if g is not None:
                r.update(quality(g[0], g[1]))
            rows.append(r)
    return rows


def analyze():
    from scipy.stats import wilcoxon
    rows = factor_rows('Jackal, delta0 1.0 (tuned)', f'{B}/barn', f'{B}/barn/g90/grid') + \
        factor_rows('Jackal, delta0 0.5 (paper)', f'{B}/barn_jackal_d05', None) + \
        factor_rows('reverse <= 0.5 m/s, delta0 1.0', f'{B}/barn_rev05', f'{B}/barn_rev05/g90/grid')
    D = pd.DataFrame(rows)
    D.to_csv(f'{ANA}/idb_factors_runs.csv', index=False)
    T = []
    for (st, a), d in D.groupby(['setting', 'alg'], sort=False):
        f = d[d.feasible == 1]
        T.append({'setting': st, 'method': a, 'feasible (%)': 100 * d.feasible.mean(), 'duration median (s)': f.cost.median(),
                  'dimless jerk median': f.dimless.median(), 'reversing (% traj)': 100 * (f.reverse_m > 0.05).mean(),
                  'reversing mean (m)': f.reverse_m.mean(), 'time to solution median (s)': f.t_s.median() if 't_s' in f else np.nan})
    out = ['## 2-3. iDb-A* with smaller delta0 / with reverse speed limit (BARN 260, free-time DDP)\n',
           pd.DataFrame(T).round(3).to_markdown(index=False), '']
    # 配對: 每個設定的 iDb (best) / 同設定的 grid (沒有 grid 的用 Jackal grid)
    P = []
    ref = {'Jackal, delta0 1.0 (tuned)': 'Jackal, delta0 1.0 (tuned)', 'Jackal, delta0 0.5 (paper)': 'Jackal, delta0 1.0 (tuned)',
           'reverse <= 0.5 m/s, delta0 1.0': 'reverse <= 0.5 m/s, delta0 1.0'}
    for st, rs in ref.items():
        g = D[(D.setting == rs) & (D.alg == 'grid A* (90%)')].set_index('map')
        for kind in ('first', 'best'):
            b = D[(D.setting == st) & (D.alg == f'iDb-A* ({kind})')].set_index('map')
            both = (g.feasible == 1) & (b.feasible == 1)
            r = {'setting': st, 'iDb-A*': kind, 'both feasible': int(both.sum()),
                 'only iDb': int(((b.feasible == 1) & (g.feasible == 0)).sum()), 'only grid': int(((b.feasible == 0) & (g.feasible == 1)).sum())}
            for k in ('cost', 'dimless'):
                x, y = b.loc[both, k], g.loc[both, k]
                r[f'{k} ratio median'] = float((x / y).median())
                r[f'{k} ratio geo-mean'] = float(np.exp(np.log(x / y).mean()))
                r[f'{k} p'] = float(wilcoxon(x, y).pvalue) if (x != y).any() else 1.0
            P.append(r)
    out += ['### paired, iDb-A* / grid A* of the same robot (delta0 0.5 uses the Jackal grid)\n', pd.DataFrame(P).round(4).to_markdown(index=False), '']
    # δ: 同一張圖 δ0 0.5 / 1.0
    a1 = D[(D.setting == 'Jackal, delta0 1.0 (tuned)') & (D.alg == 'iDb-A* (best)')].set_index('map')
    a5 = D[(D.setting == 'Jackal, delta0 0.5 (paper)') & (D.alg == 'iDb-A* (best)')].set_index('map')
    both = (a1.feasible == 1) & (a5.feasible == 1)
    out.append(f'delta0 0.5 / 1.0 (iDb best, {int(both.sum())} maps): duration median ratio {(a5.cost / a1.cost)[both].median():.3f}, '
               f'p {wilcoxon(a5.cost[both], a1.cost[both]).pvalue:.3g}')
    open(f'{ANA}/idb_factors.md', 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    {'homotopy': homotopy, 'analyze': analyze}[sys.argv[1]]()
