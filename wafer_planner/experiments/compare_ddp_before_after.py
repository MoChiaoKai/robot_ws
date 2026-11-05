#!/usr/bin/env python3
"""
dynoplan DDP 前後的比較: 同一條路線, 同一套指標, 分別量
  前 = 離散搜尋的粗略解      db-A*: *_traj.yaml           iDb-A*: *.trajraw-k.yaml
  後 = dynoplan Crocoddyl 的輸出  db-A*: *_opt.yaml.trajopt.yaml   iDb-A*: *.trajopt-k.yaml
路線來源與 compare_ddp_mppi.collect 相同 (只取解出的): dbastar, idb_first, idb_best.
指標: mppi_refine.metrics / check (與精修比較相同), 基元接點的跳躍 (analyze_primitive_libs.coarse_metrics 同法),
     無因次 jerk, dynoplan 自己的可行性旗標 (兩個檔案都有).
前後用 Wilcoxon 符號等級檢定 (同一條路線成對); 旗標用 McNemar 精確檢定.

用法 (需要 torch; .venv_croc 或 .venv_gpu 皆可)
  python compare_ddp_before_after.py [--out <dir>] [--cores 10]
"""
import argparse
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'online'))
sys.path.insert(0, HERE)
from analyze_primitive_libs import BENCH, LIBS, OUT, fmt_p, load  # noqa: E402
from compare_ddp_mppi import collect, to7  # noqa: E402

J_MAX = (5.0, 10.0)
DT = 0.1
FLAGS = ['feasible', 'traj_feas', 'start_feas', 'goal_feas', 'col_feas', 'x_bounds_feas', 'u_bounds_feas']
CHECKS = ['term_ok', 'slip_ok_all', 'no_reverse', 'bounds_ok', 'jerk_ok', 'collision_free_exact']


def junctions(X5, U):
    """基元接點: 動力學殘差 > 1e-4 的步 (航向差做 ±π 包裹). 回傳 (接點數, max|Δv|, max|Δω|)."""
    S = X5
    nxt = np.c_[S[:-1, 0] + DT * S[:-1, 3] * np.cos(S[:-1, 2]), S[:-1, 1] + DT * S[:-1, 3] * np.sin(S[:-1, 2]),
                S[:-1, 2] + DT * S[:-1, 4], S[:-1, 3] + DT * U[:, 0], S[:-1, 4] + DT * U[:, 1]]
    G = S[1:] - nxt
    G[:, 2] = np.arctan2(np.sin(G[:, 2]), np.cos(G[:, 2]))
    return int((np.abs(G).max(1) > 1e-4).sum()), float(np.abs(G[:, 3]).max()), float(np.abs(G[:, 4]).max())


def measure(y, env, sdf):
    from mppi_refine import check, metrics
    out = {f: int(y.get(f, 0) or 0) for f in FLAGS}
    out.update(dyn_max_jump=y.get('max_jump'), dyn_goal_distance=y.get('goal_distance'),
               dyn_start_distance=y.get('start_distance'))
    X = to7(y['states'], y['actions'])
    U = np.asarray(y['actions'], float)
    out.update(metrics(X[:, :5], X[1:, 5:7], sdf, sdf.goal))
    ok, res = check(X, env, sdf, J_MAX)
    out.update(res, verified=ok)
    nj, gv, gw = junctions(X[:, :5], U)
    out.update(n_junctions=nj, gap_v_max=round(gv, 3), gap_w_max=round(gw, 3))
    ijl, ija = out['jerk_lin_rms'] ** 2 * out['duration_s'], out['jerk_ang_rms'] ** 2 * out['duration_s']
    out.update(ijl=ijl, ija=ija, dj_lin=ijl * out['duration_s'] ** 5 / max(out['length_m'], 1e-6) ** 2,
               dj_ang=ija * out['duration_s'] ** 5 / max(out['abs_turn_rad'], 0.1) ** 2)
    return out


def ddp_time(src, opt_file):
    """DDP 的計算時間 [s] (時間搜尋中所有比例的 DDP 加總)."""
    if src == 'dbastar':
        o = load(opt_file.replace('.trajopt.yaml', '')) or {}
        return float((o.get('info') or {}).get('time_ddp_total', math.nan)) / 1000
    k = int(re.search(r'trajopt-(\d+)\.yaml$', opt_file).group(1))
    infos = (load(re.sub(r'\.trajopt-\d+\.yaml$', '', opt_file)) or {}).get('infos_opt') or []
    return float(infos[k].get('time_ddp_total', math.nan)) / 1000 if k < len(infos) else math.nan


def job(a):
    lib, env, src, N, coarse_file, opt_file = a
    import torch
    torch.set_num_threads(1)
    from mppi_refine import Sdf
    sdf = Sdf(env)
    rows = []
    for stage, f in (('before', coarse_file), ('after', opt_file)):
        y = load(f) if f and os.path.exists(f) else None
        r = dict(lib=lib, map=env, source=src, N=N, stage=stage, available=bool(y and y.get('states')))
        if r['available']:
            r.update(measure(y, env, sdf))
        rows.append(r)
    rows[1]['ddp_time_s'] = ddp_time(src, opt_file)
    if rows[0]['available'] and rows[1]['available']:
        rows[1]['rate'] = round(rows[1]['duration_s'] / rows[0]['duration_s'], 3)   # DDP 的時間縮放比例
    return rows


COLS = ['duration_s', 'length_m', 'tortuosity', 'abs_turn_rad', 'gear_changes', 'reverse_dist_m', 'n_junctions',
        'gap_v_max', 'gap_w_max', 'jerk_lin_rms', 'jerk_ang_rms', 'jerk_lin_max', 'jerk_ang_max', 'ijl', 'ija',
        'dj_lin', 'dj_ang', 'max_vw']


def report(d):
    pd.set_option('display.width', 250)
    for c in FLAGS + CHECKS + ['verified', 'available']:
        if c in d:
            d[c] = d[c].astype(str).str.lower().isin(['true', '1', '1.0'])
    from scipy.stats import binomtest, wilcoxon
    for src in ('dbastar', 'idb_first', 'idb_best'):
        print(f'\n================ {src}: DDP 前 -> 後 (中位數; 只用 DDP 後 dynoplan 判定可行的路線, 成對)')
        y = d[d.source == src]
        a = y[y.stage == 'before'].set_index(['lib', 'map', 'N'])
        b = y[y.stage == 'after'].set_index(['lib', 'map', 'N'])
        keep = b.index[b.available & b.feasible]
        a, b = a.loc[keep], b.loc[keep]
        n_all = y[y.stage == 'before'].groupby('lib').size()
        rows = {}
        for lib in LIBS:
            if lib not in a.index.get_level_values(0):
                continue
            A, B = a.loc[lib], b.loc[lib]
            col = {'路線數 (可行/全部)': f'{len(A)}/{n_all.get(lib, 0)}',
                   'DDP 時間 [s]': f"{B.ddp_time_s.median():.2f}", '時間縮放比例': f"{B.rate.median():.2f}"}
            for c in FLAGS[1:] + CHECKS:
                col[c] = f'{int(A[c].sum())} -> {int(B[c].sum())}'
            for c in COLS:
                p = wilcoxon(A[c], B[c]).pvalue if (A[c] != B[c]).any() else 1.0
                col[c] = f'{A[c].median():.2f} -> {B[c].median():.2f} (p={fmt_p(p)})'
            rows[lib] = col
        print(pd.DataFrame(rows).to_string())
        # 旗標的 McNemar (全部庫合併): 前不過 -> 後過 vs 前過 -> 後不過
        print('  旗標/檢查 前後變化 (四個庫合併, McNemar): ' + '  '.join(
            f'{c}: 變過 {int((~a[c] & b[c]).sum())} / 變不過 {int((a[c] & ~b[c]).sum())} '
            f'p={fmt_p(binomtest(int((~a[c] & b[c]).sum()), int((~a[c] & b[c]).sum() + (a[c] & ~b[c]).sum())).pvalue) if (a[c] != b[c]).any() else "-"}'
            for c in FLAGS[1:] + CHECKS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--cores', type=int, default=10)
    ap.add_argument('--reuse', action='store_true', help='直接讀 ddp_before_after.csv')
    args = ap.parse_args()
    csv = f'{args.out}/ddp_before_after.csv'
    if not args.reuse:
        paths = [(lib, *p) for lib in LIBS for p in collect(BENCH, ['barn0', 'barn4', 'barn5'], lib)]
        with ProcessPoolExecutor(args.cores) as ex:
            rows = [r for rs in ex.map(job, paths) for r in rs]
        pd.DataFrame(rows).to_csv(csv, index=False)
    report(pd.read_csv(csv))


if __name__ == '__main__':
    main()
