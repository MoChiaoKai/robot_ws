#!/usr/bin/env python3
"""
基元庫比較 (distmatch vs long / short / mixed), 在 db-A* 與 iDb-A* 下:
  A. 粗略搜尋   results/benchmarks/libs/results.csv (run_benchmark.py) + 直接從粗略軌跡算的指標
  B. DDP 精修   dynoplan 原本的 Crocoddyl (main_optimization, 跑基準測試時就已產生) 的輸出軌跡,
                由 compare_ddp_mppi.py --methods croc_orig --libs ... 讀檔、算指標與檢查 (dynoplan_ddp.csv)
每張圖 (barn0/4/5) x 每個 N (500 ... 10000) 跑一次, 所以同一個 (地圖, N) 的四個庫可以成對比較:
distmatch 對其他每個庫做 Wilcoxon 符號等級檢定 (只用兩邊都有值的配對); 成功率用 McNemar 精確檢定.
時間類指標: 沒解出的記成 300 s (= 時間上限), 讓失敗也被算進比較 (設限資料).

用法
  python3 analyze_primitive_libs.py [--ddp <dynoplan_ddp.csv>] [--out <dir>]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import glob
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_idb_iterations import pick_iterations

BENCH = f'{_WS}/wafer_planner/results/benchmarks/libs'
ENVS = f'{_WS}/wafer_planner/data/envs/jackal'
OUT = f'{_WS}/wafer_planner/results/analysis/primitive_libs'
LIBS = ['distmatch', 'long', 'short', 'mixed']
BUDGET = 300.0
DT = 0.1
MU_G = 0.6 * 9.81


def load(p):
    with open(p) as f:
        return yaml.load(f, Loader=yaml.CSafeLoader)


def coarse_metrics(t, env):
    """粗略 (離散搜尋) 軌跡本身的指標. 狀態 [x, y, yaw, v, w], 動作 = [a, alpha] (加速度)."""
    S, A = np.asarray(t['states'], float), np.asarray(t['actions'], float)
    g = np.asarray(load(f'{ENVS}/{env}.yaml')['robots'][0]['goal'], float)
    # 動力學殘差 (與 dynobench 相同的離散模型: 位置用舊的 v, 速度用這一步的加速度);
    # 同一條基元內 ~1e-6, 基元接點才有 (db-A* 允許 δ 公差內的不連續)
    nxt = np.c_[S[:-1, 0] + DT * S[:-1, 3] * np.cos(S[:-1, 2]), S[:-1, 1] + DT * S[:-1, 3] * np.sin(S[:-1, 2]),
                S[:-1, 2] + DT * S[:-1, 4], S[:-1, 3] + DT * A[:, 0], S[:-1, 4] + DT * A[:, 1]]
    G = S[1:] - nxt
    G[:, 2] = np.arctan2(np.sin(G[:, 2]), np.cos(G[:, 2]))
    junc = np.abs(G).max(1) > 1e-4
    seg = np.linalg.norm(np.diff(S[:, :2], axis=0), axis=1)
    v = S[:, 3]
    sg = np.sign(v[np.abs(v) > 0.05])
    return dict(T_coarse=round((len(S) - 1) * DT, 2), length_coarse=round(seg.sum(), 3),
                tort_coarse=round(seg.sum() / np.linalg.norm(S[-1, :2] - S[0, :2]), 3),
                n_prims=int(junc.sum()) + 1, gap_v_max=round(float(np.abs(G[:, 3]).max()), 3),
                gap_w_max=round(float(np.abs(G[:, 4]).max()), 3), gap_pos_max=round(float(np.hypot(G[:, 0], G[:, 1]).max()), 4),
                gear_coarse=int(np.sum(sg[1:] != sg[:-1])) if len(sg) > 1 else 0,
                rev_frac_coarse=round(float(np.mean(v < -0.05)), 3),
                vw_coarse=round(float(np.abs(S[:, 3] * S[:, 4]).max()), 3),
                end_goal_m=round(float(np.linalg.norm(S[-1, :2] - g[:2])), 3))


def coarse_table():
    df = pd.read_csv(f'{BENCH}/results.csv')
    rows = []
    for _, r in df.iterrows():
        d = r.to_dict()
        base = f"{BENCH}/{r.alg}/{r['map']}/{r.type}_{r.N}_r0"
        tf = None
        if r.alg == 'dbastar' and r.solved_raw == 1:
            tf = base + '_traj.yaml'
        elif r.alg == 'idbastar' and os.path.exists(base + '_result.yaml'):
            its = pick_iterations(load(base + '_result.yaml'), BUDGET * 1000)
            if 'first' in its:
                tf = f"{base}_result.yaml.trajraw-{its['first']}.yaml"
        if tf:
            d.update(coarse_metrics(load(tf), r['map']))
        rows.append(d)
    c = pd.DataFrame(rows)
    for k in ('t_raw_first_s', 't_feas_first_s'):          # 沒解出 = 時間上限 (設限)
        c[k + '_c'] = c[k].fillna(BUDGET)
    return c


def paired(df, col, key=('map', 'N'), ref='distmatch', by='lib'):
    """ref 對其他每個 lib 的成對比較 -> {lib: (n, ref 中位數, lib 中位數, ref 較低比例, p)}."""
    out = {}
    a = df[df[by] == ref].set_index(list(key))[col]
    for lib in LIBS:
        if lib == ref:
            continue
        b = df[df[by] == lib].set_index(list(key))[col]
        j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
        if len(j) == 0:
            out[lib] = (0, np.nan, np.nan, np.nan, np.nan)
            continue
        p = wilcoxon(j.a, j.b).pvalue if (j.a != j.b).any() else 1.0
        out[lib] = (len(j), j.a.median(), j.b.median(), float(np.mean(j.a < j.b)), p)
    return out


def mcnemar(df, col, key=('map', 'N'), ref='distmatch', by='lib'):
    a = df[df[by] == ref].set_index(list(key))[col].astype(bool)
    out = {}
    for lib in LIBS:
        if lib == ref:
            continue
        b = df[df[by] == lib].set_index(list(key))[col].astype(bool)
        j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna().astype(bool)   # 缺格會讓欄位變 object, ~True = -2
        n01, n10 = int((~j.a & j.b).sum()), int((j.a & ~j.b).sum())
        out[lib] = (n10, n01, binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0)
    return out


def fmt_p(p):
    return '-' if p is None or (isinstance(p, float) and math.isnan(p)) else (f'{p:.2g}' if p >= 1e-3 else '<0.001')


def summarize(df, group, cols, succ):
    g = df.groupby(group)
    t = pd.DataFrame({k: g[k].sum().astype(int).astype(str) + '/' + g[k].size().astype(str) for k in succ})
    for c in cols:
        t[c] = g[c].median().round(2)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ddp', default=f'{OUT}/dynoplan_ddp.csv')
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option('display.width', 250)

    # ---------------------------------------------------------------- A. 粗略搜尋
    c = coarse_table().rename(columns={'type': 'lib'})
    c.to_csv(f'{args.out}/coarse_libs.csv', index=False)
    cols = ['t_raw_first_s_c', 't_feas_first_s_c', 'cost_first', 'cost_best', 'n_sol', 'T_coarse', 'n_prims',
            'gap_v_max', 'gap_w_max', 'gear_coarse', 'tort_coarse', 'vw_coarse', 'length_m', 'tortuosity', 'max_vw']
    print('=== A. 粗略搜尋 (中位數; 時間沒解出記 300 s)')
    for alg in ('dbastar', 'idbastar'):
        x = c[c.alg == alg]
        print(f'\n--- {alg}')
        print(summarize(x, 'lib', cols, ['solved_raw', 'feasible']).reindex(LIBS).T.to_string())
        print(f'  distmatch vs 其他 (成對, 每張圖 x 每個 N): ')
        for k in ('solved_raw', 'feasible'):
            m = mcnemar(x, k)
            print(f'    {k:16s} ' + '  '.join(f'{lib}: 只有dm成功 {a} / 只有{lib}成功 {b} p={fmt_p(p)}' for lib, (a, b, p) in m.items()))
        for col in cols:
            r = paired(x, col)
            print(f'    {col:16s} ' + '  '.join(f'{lib}: n={n} dm {a:.2f} vs {b:.2f} dm較低 {f:.2f} p={fmt_p(p)}'
                                              for lib, (n, a, b, f, p) in r.items()))
        print('  各圖中位數 (t_feas_first_s_c / cost_first):')
        print(x.groupby(['map', 'lib'])[['t_feas_first_s_c', 'cost_first']].median().unstack('lib').round(1).to_string())

    # ---------------------------------------------------------------- B. dynoplan DDP 精修後
    if not os.path.exists(args.ddp):
        return
    d = pd.read_csv(args.ddp)
    d = d[d.method == 'croc_orig'].copy()
    d['feasible'] = d.croc_feasible_flag.fillna(0).astype(int) == 1     # dynoplan 自己的可行性檢查
    d['ijl'] = d.jerk_lin_rms ** 2 * d.duration_s              # 積分 jerk² (不會被長時間的慢速收尾稀釋)
    d['ija'] = d.jerk_ang_rms ** 2 * d.duration_s
    # 無因次 jerk (Hogan & Sternad 2009): ∫ jerk² dt · T⁵ / L²; 同一條路徑時間縮放 (跑快/跑慢) 時不變,
    # 用來比「形狀」的平順度, 不受各庫解的時長不同影響. 角向用總轉角 Θ (abs_turn_rad) 當 L
    d['dj_lin'] = d.ijl * d.duration_s ** 5 / d.length_m ** 2
    d['dj_ang'] = d.ija * d.duration_s ** 5 / d.abs_turn_rad.clip(lower=0.1) ** 2
    cols = ['duration_s', 'length_m', 'tortuosity', 'abs_turn_rad', 'gear_changes', 'reverse_dist_m',
            'jerk_lin_rms', 'jerk_ang_rms', 'jerk_lin_max', 'jerk_ang_max', 'ijl', 'ija', 'dj_lin', 'dj_ang',
            'max_vw', 'min_clearance_m']
    checks = ['term_ok', 'slip_ok_all', 'no_reverse', 'bounds_ok', 'jerk_ok', 'collision_free_exact', 'verified']
    for k in checks:
        d[k] = d[k].astype(str).str.lower() == 'true'
    for src in ('dbastar', 'idb_first', 'idb_best'):
        y = d[d.source == src]
        print(f'\n=== B. dynoplan DDP / {src} (指標 = dynoplan 可行者的中位數; 檢查 = 可行者中通過的條數)')
        t = summarize(y, 'lib', [], ['feasible'])
        v = y[y.feasible]
        for col in cols:
            t[col] = v.groupby('lib')[col].median().round(2)
        for k in checks:
            t['過:' + k] = v.groupby('lib')[k].sum().astype(int).astype(str) + '/' + v.groupby('lib').size().astype(str)
        print(t.reindex(LIBS).T.to_string())
        m = mcnemar(y, 'feasible')
        print('    feasible         ' + '  '.join(f'{lib}: 只有dm可行 {a} / 只有{lib}可行 {b} p={fmt_p(p)}' for lib, (a, b, p) in m.items()))
        for col in cols:
            r = paired(v, col)
            print(f'    {col:16s} ' + '  '.join(f'{lib}: n={n} dm {a:.2f} vs {b:.2f} dm較低 {f:.2f} p={fmt_p(p)}'
                                              for lib, (n, a, b, f, p) in r.items()))

if __name__ == '__main__':
    main()
