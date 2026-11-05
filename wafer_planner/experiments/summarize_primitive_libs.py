#!/usr/bin/env python3
"""
基元庫比較的精簡指標 (results/analysis/primitive_libs/README.md):
  成功率          solved_raw (300 s 內有粗略解) / feasible (300 s 內有 DDP 後可行解)
  第一個粗略解    t_raw_first (時間), coarse_cost (時長 = (狀態數 - 1) x 0.1 s), coarse_length (路徑長), n_prims (基元數)
  第一個 DDP 可行解 t_feas_first (時間), ddp_cost (時長), ddp_length (路徑長)
  iDb-A* 最佳解     t_best (找到的時刻), best_cost (時長), best_length (路徑長): 300 s 內 DDP 後可行解中時長最短的
db-A* 只有一個粗略解與一個 DDP 結果; iDb-A* 取最早解出的那一輪的粗略解, 與最早的 DDP 後可行解.
時間: 沒解出的記成 300 s (時間上限). 時長、長度、基元數: 只用解出的.
distmatch 對其他庫: 同一個 (地圖, N) 成對, Wilcoxon (數值) / McNemar 精確檢定 (成功率).
db-A* 另外記錄搜尋統計 (結果檔 data): expands (展開數), cand_per_exp (每次展開的候選數), ms_per_exp (每次展開的時間).
用法: python3 summarize_primitive_libs.py [--bench <dir>] [--libs distmatch long ...] [--algs dbastar idbastar] [--out <csv>]
     第一個庫當比較基準 (其他庫都和它成對比較)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_primitive_libs import BENCH, BUDGET, LIBS, OUT, coarse_metrics, fmt_p, load  # noqa: E402
from compare_idb_iterations import pick_iterations  # noqa: E402

DT = 0.1
COLS = ['t_raw_first', 'coarse_cost', 'coarse_length', 'n_prims', 't_feas_first', 'ddp_cost', 'ddp_length']
BEST = ['t_best', 'best_cost', 'best_length']


def length(states):
    S = np.asarray(states, float)
    return float(np.linalg.norm(np.diff(S[:, :2], axis=0), axis=1).sum())


def rows(bench=BENCH):
    res = pd.read_csv(f'{bench}/results.csv')
    out = []
    for _, r in res.iterrows():
        base = f"{bench}/{r.alg}/{r['map']}/{r.type}_{r.N}_r0"
        d = dict(alg=r.alg, lib=r.type, map=r['map'], N=r.N, solved_raw=int(r.solved_raw), feasible=int(r.feasible),
                 t_raw_first=r.t_raw_first_s if r.solved_raw else BUDGET,
                 t_feas_first=r.t_feas_first_s if r.feasible else BUDGET)
        coarse, ddp = None, None
        if r.alg == 'dbastar':
            if r.solved_raw:
                coarse = load(base + '_traj.yaml')
            if r.feasible:
                ddp = load(base + '_opt.yaml.trajopt.yaml')
            if os.path.exists(base + '_result.yaml'):
                dd = load(base + '_result.yaml').get('data') or {}
                if r.solved_raw and float(dd.get('expands', 0)) > 0:
                    e = float(dd['expands'])
                    d.update(expands=e, cand_per_exp=float(dd['num_col_motions']) / e,
                             ms_per_exp=float(dd['time_search']) / e if 'time_search' in dd else r.t_raw_first_s * 1000 / e)
        elif os.path.exists(base + '_result.yaml'):
            y = load(base + '_result.yaml')
            its = pick_iterations(y, BUDGET * 1000)
            if 'first' in its:
                coarse = y['trajs_raw'][its['first']]
            feas = [t for t in (y.get('trajs_opt') or []) if t.get('feasible') and t['time_stamp'] <= BUDGET * 1000]
            if r.feasible and feas:
                ddp = min(feas, key=lambda t: t['time_stamp'])
                best = min(feas, key=lambda t: (t['cost'], t['time_stamp']))
                d.update(t_best=best['time_stamp'] / 1000, best_cost=(len(best['states']) - 1) * DT,
                         best_length=length(best['states']))
            else:
                d.update(t_best=BUDGET)
        if coarse:
            m = coarse_metrics(coarse, r['map'])
            d.update(coarse_cost=m['T_coarse'], coarse_length=m['length_coarse'], n_prims=m['n_prims'])
        if ddp:
            d.update(ddp_cost=(len(ddp['states']) - 1) * DT, ddp_length=length(ddp['states']))
        out.append(d)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=BENCH)
    ap.add_argument('--libs', nargs='+', default=LIBS)
    ap.add_argument('--algs', nargs='+', default=['dbastar', 'idbastar'])
    ap.add_argument('--out', default=f'{OUT}/summary.csv')
    args = ap.parse_args()
    libs = args.libs
    pd.set_option('display.width', 200)
    d = rows(args.bench)
    d.to_csv(args.out, index=False)
    for alg in args.algs:
        x = d[d.alg == alg]
        g = x.groupby('lib')
        t = pd.DataFrame({k: g[k].sum().astype(str) + '/' + g[k].size().astype(str) for k in ('solved_raw', 'feasible')})
        cols = COLS + (BEST if alg == 'idbastar' else ['expands', 'cand_per_exp', 'ms_per_exp'])
        for c in cols:
            t[c] = g[c].median().round(2)
        print(f'\n=== {alg}')
        print(t.reindex(libs).T.to_string())
        a = x[x.lib == libs[0]].set_index(['map', 'N'])
        for lib in libs[1:]:
            b = x[x.lib == lib].set_index(['map', 'N'])
            out = []
            for k in ('solved_raw', 'feasible'):
                n10, n01 = int(((a[k] == 1) & (b[k] == 0)).sum()), int(((a[k] == 0) & (b[k] == 1)).sum())
                out.append(f'{k} {n10}:{n01} p={fmt_p(binomtest(n10, n10 + n01).pvalue) if n10 + n01 else "1"}')
            for c in cols:
                j = pd.concat([a[c], b[c]], axis=1, keys=['a', 'b']).dropna()
                p = wilcoxon(j.a, j.b).pvalue if len(j) and (j.a != j.b).any() else 1.0
                out.append(f'{c} n={len(j)} p={fmt_p(p)}')
            print(f'  {libs[0]} vs {lib}: ' + ', '.join(out))


if __name__ == '__main__':
    main()
