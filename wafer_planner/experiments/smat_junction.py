#!/usr/bin/env python3
"""
接頭 jerk (12-08): GPU db-A* 搜尋代價加上基元接頭的 jerk (--jerk_junction 1: weight_jerk * |u_first(子) - u_last(父)|² / dt),
SMAT2022 40 個停靠任務, LD-90, 3 個選庫種子, 和 grid A* 比.
  變體    w0.05 j0  = 原本的主設定 (weight_jerk 0.05, 只算基元內部) = smat_compare.py 的 tip_s* (直接沿用)
          w{0.05, 0.2, 0.5} j1 = 加上接頭 jerk, weight_jerk 0.05 / 0.2 / 0.5
  搜尋    gpu_dbastar_bench.py tipld90s_fb_s* --extra_args "--weight_jerk w --jerk_junction 1", tag _smat_w<w>_j1
  DDP     C0 (smat_compare.ddp_one), grid A* 用 smat_compare 已跑好的 (不補旋轉).
  比較    (1) 粗路線本身的 jerk 與時長 (搜尋輸出)
          (2) C0 之後: 可行、時長、jerk
          (3) 同時長: TIP 與 grid 都從自己的 C0 輸出在 T* = max(T_grid, T_TIP) 重新最佳化一次 (同 smat_compare.matched)
用法: python3 smat_junction.py search | ddp | matched | analyze
輸出: results/benchmarks/smat/ld90/tip_w<w>j1_s*/, results/benchmarks/smat_matched/ld90/..., results/analysis/smat/junction.md
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smat_compare as SC  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

ROB = 'ld90'
W = ['0.05', '0.2', '0.5']
L = yaml.CSafeLoader


def variants():
    """(標籤, 輸出名稱, 粗路線資料夾)"""
    for s in range(3):
        yield f'w0.05 j0 (s{s})', f'tip_s{s}', f'{SC.G}/tipld90s_fb_s{s}_smat'
    for w in W:
        for s in range(3):
            yield f'w{w} j1 (s{s})', f'tip_w{w}j1_s{s}', f'{SC.G}/tipld90s_fb_s{s}_smat_w{w}_j1'


def search():
    for w in W:
        subprocess.run([sys.executable, 'gpu_dbastar_bench.py', '--configs', *[f'tipld90s_fb_s{s}' for s in range(3)],
                        '--envs', SC.ENVS, '--tag', f'_smat_w{w}_j1', '--timelimit', '60',
                        '--extra_args', f'--weight_jerk {w} --jerk_junction 1'], check=True,
                       cwd=os.path.dirname(os.path.abspath(__file__)))


def ddp():
    jobs = []
    for _, name, coarse in variants():
        os.makedirs(f'{SC.OUT}/{ROB}/{name}', exist_ok=True)
        jobs += [(ROB, name, coarse, m) for m in SC.maps()]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(SC.ddp_one, jobs))


def m_jobs():
    for _, name, _ in variants():
        for m in SC.maps():
            g, t = SC.final(ROB, 'grid', m), SC.final(ROB, name, m)
            if g is None or t is None:
                continue
            n = max(len(g['actions']), len(t['actions']))
            for who, X in ((name, t), ('grid', g)):
                yield ROB, name, who, m, X, (n - 0.01) / len(X['actions'])


def matched():
    J = [j + (i % 10,) for i, j in enumerate(m_jobs())]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(SC.m_one, J))


def analyze():
    from scipy.stats import wilcoxon
    rows = []
    for lab, name, coarse in variants():
        for m in SC.maps():
            r = dict(var=lab.split(' (')[0], seed=lab[-3:-1], map=m, coarse=0, feasible=0, matched=0)
            f = f'{coarse}/{m}_result.yaml'
            if os.path.exists(f):
                c = yaml.load(open(f), Loader=L)
                r['search_s'] = (c.get('time_search') or np.nan) / 1000
                if c.get('solved'):
                    t = yaml.load(open(f'{coarse}/{m}_traj.yaml'), Loader=L)
                    r.update(coarse=1, **{f'c_{k}': v for k, v in quality(t['states'], t['actions']).items()})
            X, g = SC.final(ROB, name, m), SC.final(ROB, 'grid', m)
            if r['coarse'] and X is not None:
                r.update(feasible=1, **{f'd_{k}': v for k, v in quality(X['states'], X['actions']).items()})
                if g is not None:
                    r.update({f'dg_{k}': v for k, v in quality(g['states'], g['actions']).items()})
                    M = {}
                    for who in (name, 'grid'):
                        o = f'{SC.MOUT}/{ROB}/{name}/{who}/{m}_opt.yaml'
                        d = yaml.load(open(o), Loader=L) if os.path.exists(o) else {}
                        if d.get('feasible'):
                            M[who] = d['result'][0] if d.get('result') else d
                    if len(M) == 2:
                        r['matched'] = 1
                        r.update({f'mt_{k}': v for k, v in quality(M[name]['states'], M[name]['actions']).items()})
                        r.update({f'mg_{k}': v for k, v in quality(M['grid']['states'], M['grid']['actions']).items()})
            rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(f'{SC.ANA}/junction_runs.csv', index=False)
    gm = lambda x, y: float(np.exp(np.log(x / y).mean()))
    out = ['# Junction jerk in the search cost, LD-90, SMAT2022 40 docking tasks, 3 library seeds pooled\n',
           'w = weight_jerk, j1 = junction jerk counted (|Δu|²/dt between consecutive primitives). '
           'Ratios are geo-means over tasks (paired); p = Wilcoxon.\n']
    T = {}
    for v, d in D.groupby('var', sort=False):
        c, f, k = d[d.coarse == 1], d[d.feasible == 1], d[d.matched == 1]
        r = {'coarse found': f'{len(c)}/{len(d)}', 'search time, median (s)': d.search_s.median(),
             'coarse duration, median (s)': c.c_cost.median(), 'coarse jerk lin, median': c.c_jerk_lin.median(),
             'coarse jerk ang, median': c.c_jerk_ang.median(),
             'feasible after C0': f'{len(f)}/{len(d)}', 'C0 duration / grid': gm(f.d_cost, f.dg_cost),
             'C0 dimless jerk / grid': gm(f.d_dimless, f.dg_dimless), 'C0 reversing, median (m)': f.d_reverse_m.median(),
             'matched tasks': len(k)}
        for q in ('jerk_lin', 'jerk_ang', 'dimless'):
            r[f'matched {q} / grid'] = gm(k[f'mt_{q}'], k[f'mg_{q}'])
            r[f'matched {q} p'] = float(wilcoxon(k[f'mt_{q}'], k[f'mg_{q}']).pvalue) if len(k) > 5 else np.nan
        T[v] = r
    out += [pd.DataFrame(T).round(4).to_markdown(), '']
    # 和原設定 (w0.05 j0) 配對: 同一個種子、同一個任務
    base = D[D['var'] == 'w0.05 j0'].set_index(['seed', 'map'])
    P = {}
    for v, d in D[D['var'] != 'w0.05 j0'].groupby('var', sort=False):
        d = d.set_index(['seed', 'map'])
        both = (d.matched == 1) & (base.matched == 1)
        P[v] = {'pairs (both matched)': int(both.sum())}
        for q in ('jerk_lin', 'jerk_ang', 'dimless'):
            a, b = d.loc[both, f'mt_{q}'] / d.loc[both, f'mg_{q}'], base.loc[both, f'mt_{q}'] / base.loc[both, f'mg_{q}']
            P[v][f'matched {q} ratio, this / j0'] = gm(a, b)
            P[v][f'p'] = P[v].get('p', '') + f'{q} {wilcoxon(a, b).pvalue:.3g}; ' if both.sum() > 5 else ''
    out += ['## vs current setting (w0.05 j0), ratio of the matched TIP/grid ratios\n', pd.DataFrame(P).round(4).to_markdown(), '']
    open(f'{SC.ANA}/junction.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'search': search, 'ddp': ddp, 'matched': matched, 'analyze': analyze}[sys.argv[1]]()
