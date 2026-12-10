#!/usr/bin/env python3
"""
四種方法的最終軌跡畫在地圖上 (12-09): grid A* / 原論文 db-A* / 原論文 iDb-A* / 我的方法 (TIP db-A*), 都是經過同一個 C0 DDP 之後的結果.
  BARN    results/benchmarks/ddp_c0/<車型>/{grid, paper_db, paper_idb, tipfb_s0}/ (unified_compare.py)
          挑 3 張: 四種方法都可行的地圖裡, grid A* 時長的 25 / 50 / 90 百分位 (由易到難)
  論文地圖 results/benchmarks/ddp_c0_paper/<車型>/{grid, db/r<k>, idb/r<k>, tip/s0}/ (paper_maps_unified.py)
  SMAT    results/benchmarks/smat/<車型>/{grid, db_r<k>, idb_r<k>, tip_s0}/ (smat_compare.py + smat_paper.py)
          每類 (aisle / adjacent / corridor) 挑一個: 可行方法最多的任務裡 grid A* 時長的中位數那個
  每列一個地圖, 每欄一個方法; 紅色路段 = 倒車, 細框 = 每 1 s 的車身. 原論文方法有多次: 取可行的那幾次裡時長是中位數的那次.
用法: python3 plot_method_compare.py [車型 (預設 ld90)] [barn paper smat ...]
輸出: results/analysis/method_compare/<車型>_{barn,paper,smat}.png
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks'
ANA = f'{WP}/results/analysis'
OUT = f'{ANA}/method_compare'
SIZE = {'ld90': (0.698, 0.50), 'jackal': (0.508, 0.43)}
STYLE = [('grid A*', dict(color='0.15', ls='--', lw=1.6)),
         ('db-A* (paper)', dict(color='tab:orange', ls='-', lw=1.6)),
         ('iDb-A* (paper)', dict(color='tab:purple', ls='-', lw=1.6)),
         ('TIP db-A* (mine)', dict(color='tab:blue', ls='-', lw=2.4))]
L = yaml.CSafeLoader


def final(f):
    if not os.path.exists(f):
        return None
    d = yaml.load(open(f), Loader=L)
    if not d.get('feasible'):
        return None
    X = d['result'][0] if d.get('result') else d
    return np.asarray(X['states'], float)


def pick_median(files):
    """多次裡可行的、時長中位數的那次"""
    T = [(len(S), S) for S in (final(f) for f in files) if S is not None]
    if not T:
        return None
    T.sort(key=lambda t: t[0])
    return T[(len(T) - 1) // 2][1]


def car(ax, s, size, **kw):
    L_, W_ = size
    c, si = np.cos(s[2]), np.sin(s[2])
    P = np.array([[L_ / 2, W_ / 2], [-L_ / 2, W_ / 2], [-L_ / 2, -W_ / 2], [L_ / 2, -W_ / 2]])
    ax.add_patch(Polygon(P @ np.array([[c, si], [-si, c]]) + s[:2], closed=True, **kw))


def draw_map(ax, env, rob):
    e = yaml.load(open(env), Loader=L)
    E = e['environment']
    for o in E['obstacles']:
        cx, cy = o['center']
        sx, sy = o['size']
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color='0.75', lw=0))
    lo, hi = E['min'], E['max']
    ax.add_patch(Rectangle(lo, hi[0] - lo[0], hi[1] - lo[1], fill=False, ec='0.4', lw=0.8))
    r = e['robots'][0]
    car(ax, np.array(r['start'][:3]), SIZE[rob], fc='tab:green', alpha=0.45, ec='g')
    car(ax, np.array(r['goal'][:3]), SIZE[rob], fc='none', ec='tab:red', lw=1.4)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])


def panel(axs, env, trajs, rob, title):
    """一列: 每個方法一格. 路徑顏色 = 方法, 倒車的路段 = 紅色; 每 1 s 畫一個車身外框."""
    for j, (ax, (lab, st), S) in enumerate(zip(axs, STYLE, trajs)):
        draw_map(ax, env, rob)
        if S is None:
            ax.text(0.5, 0.5, 'no feasible\ntrajectory', transform=ax.transAxes, ha='center', va='center', fontsize=11, color='tab:red')
            txt = 'fail'
        else:
            st = dict(st, ls='-')
            ax.plot(S[:, 0], S[:, 1], **st)
            rev = S[:, 3] < -0.05
            if rev.any():
                R = np.where(rev[:, None], S[:, :2], np.nan)
                ax.plot(R[:, 0], R[:, 1], color='red', lw=st['lw'] + 0.6)
            for k in range(0, len(S), 10):
                car(ax, S[k, :3], SIZE[rob], fc='none', ec=st['color'], lw=0.5, alpha=0.6)
            rv = float(np.sum(np.hypot(*np.diff(S[:, :2], axis=0).T)[rev[1:]]))
            txt = f'{(len(S) - 1) * 0.1:.1f} s' + (f', reverse {rv:.1f} m' if rv > 0.05 else '')
        ax.set_title(f'{lab}: {txt}', fontsize=9, color=st['color'] if S is not None else 'tab:red')
        if j == 0:
            ax.set_ylabel(title, fontsize=9)


def barn(rob):
    D = pd.read_csv(f'{ANA}/unified/runs.csv')
    D = D[D.robot == rob]
    algs = ['grid A*', 'db-A*', 'iDb-A*', 'TIP db-A* (s0)']
    ok = D[D.alg.isin(algs)].pivot_table(index='map', columns='alg', values='feasible').dropna()
    ok = ok[(ok[algs] == 1).all(axis=1)].index
    g = D[(D.alg == 'grid A*') & D['map'].isin(ok)].set_index('map').cost.sort_values()
    maps = [g.index[int(q * (len(g) - 1))] for q in (0.25, 0.5, 0.9)]
    d = f'{B}/ddp_c0/{rob}'
    fig, axs = plt.subplots(3, 4, figsize=(14, 11))
    for row, m, q in zip(axs, maps, ('easy (25th pct)', 'median', 'hard (90th pct)')):
        trajs = [final(f'{d}/{n}/{m}_opt.yaml') for n in ('grid', 'paper_db', 'paper_idb', 'tipfb_s0')]
        panel(row, f'{WP}/data/envs/barn_test/{m}.yaml', trajs, rob, f'{m} — {q}')
    fig.suptitle(f'BARN ({rob.upper()}): final trajectories after the same DDP', fontsize=12)
    return fig


def paper(rob):
    d = f'{B}/ddp_c0_paper/{rob}'
    fig, axs = plt.subplots(3, 4, figsize=(15, 12), gridspec_kw=dict(height_ratios=[1, 1, 0.55]))
    for ax, m in zip(axs, ('bugtrap_0', 'kink_0', 'parallelpark_0')):
        trajs = [final(f'{d}/grid/{m}_opt.yaml'),
                 pick_median([f'{d}/db/r{k}/{m}_opt.yaml' for k in range(10)]),
                 pick_median([f'{d}/idb/r{k}/{m}_opt.yaml' for k in range(10)]),
                 final(f'{d}/tip/s0/{m}_opt.yaml')]
        panel(ax, f'{WP}/data/envs/paper_maps/{m}.yaml', trajs, rob, m.replace('_0', ''))
    fig.suptitle(f'Paper maps ({rob.upper()}): final trajectories after the same DDP', fontsize=12)
    return fig


def smat(rob):
    d = f'{B}/smat/{rob}'
    maps = open(f'{WP}/data/envs/smat/maps.txt').read().split()

    def get(m):
        return [final(f'{d}/grid/{m}_opt.yaml'), pick_median([f'{d}/db_r{k}/{m}_opt.yaml' for k in range(3)]),
                pick_median([f'{d}/idb_r{k}/{m}_opt.yaml' for k in range(3)]), final(f'{d}/tip_s0/{m}_opt.yaml')]

    fig, axs = plt.subplots(3, 4, figsize=(18, 12))
    for ax, cat in zip(axs, ('aisle', 'adjacent', 'corridor')):
        cand = []
        for m in (m for m in maps if m.split('_')[1] == cat):
            T = get(m)
            if T[0] is not None:
                cand.append((sum(t is not None for t in T), len(T[0]), m, T))
        best = max(c[0] for c in cand)
        cand = sorted([c for c in cand if c[0] == best], key=lambda c: c[1])
        _, _, m, T = cand[(len(cand) - 1) // 2]
        panel(ax, f'{WP}/data/envs/smat/{m}.yaml', T, rob, f'{m} ({cat})')
    fig.suptitle(f'SMAT2022 fab docking tasks ({rob.upper()}): final trajectories after the same DDP', fontsize=12)
    return fig


def main():
    rob = sys.argv[1] if len(sys.argv) > 1 else 'ld90'
    which = sys.argv[2:] or ['barn', 'paper', 'smat']
    os.makedirs(OUT, exist_ok=True)
    for w in which:
        fig = {'barn': barn, 'paper': paper, 'smat': smat}[w](rob)
        fig.tight_layout()
        f = f'{OUT}/{rob}_{w}.png'
        fig.savefig(f, dpi=130)
        plt.close(fig)
        print(f)


if __name__ == '__main__':
    main()
