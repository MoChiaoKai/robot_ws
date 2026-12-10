#!/usr/bin/env python3
"""
診斷: 為什麼 Jackal 加速度降到 1/10 後, grid A* + DDP 在 BARN 260 的可行率從 95.8% 掉到 80.4% (12-05).
所有變體用同一條初始路線 = barn_acc10/grid90_coarse (v, ω 排到上限 90%, 線加速度 0.44), 同一個 free-time DDP
(build_release main_optimization --solver_id 1), 只改一項:
  acc1         Jackal 原值 (a 4.905, α 8)                         -> 同初始路線下原車型的基準
  a_only       只降線加速度 (a 0.491, α 8)
  alpha_only   只降角加速度 (a 4.905, α 0.8)
  acc10        兩者都降 (= paper_repro_barn acc10 的 grid90 結果, 直接沿用)
  acc10_retime 同一條幾何路線, 速度重新排到符合 a、α、v、ω 上限的 90% (路線形狀不變, 只改時間)
  acc10_iter   同 acc10, DDP max_iter 50 -> 200
另外 locate: acc10 失敗的圖, 碰撞位置離「初始路線 α 超限的地方」多遠.
用法: python3 diagnose_lowacc.py models | retime | run | analyze
輸出: results/benchmarks/paper_repro/diag/<變體>/, results/analysis/paper_repro/diag_lowacc.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))
import run_benchmark as RB  # noqa: E402

WP = f'{_WS}/wafer_planner'
BUILD = f'{_WS}/third_party/dynoplan/build_release'
ENVS = f'{WP}/data/envs/barn_test'
MAPS = open(f'{ENVS}/maps.txt').read().split()
B = f'{WP}/results/benchmarks/paper_repro'
INIT = f'{B}/barn_acc10/grid90_coarse'
RETIME = f'{B}/diag/retime_coarse'
OUT = f'{B}/diag'
ANA = f'{WP}/results/analysis/paper_repro'
DT = 0.1
A0, AL0 = 4.905, 8.0
VARIANTS = {   # 名稱: (車型資料夾, 初始路線資料夾, 額外 DDP 參數)
    'acc1': ('models_jackal_bw', INIT, []),
    'a_only': ('models_diag_a', INIT, []),
    'alpha_only': ('models_diag_alpha', INIT, []),
    'acc10_retime': ('models_acc10', RETIME, []),
    'acc10_iter': ('models_acc10', INIT, ['--max_iter', '200']),
}


def models():
    src = open(f'{WP}/data/models_jackal_bw/jackal.yaml').read()
    for name, a, al in (('models_diag_a', A0 / 10, AL0), ('models_diag_alpha', A0, AL0 / 10)):
        os.makedirs(f'{WP}/data/{name}', exist_ok=True)
        s = src.replace('max_acc_abs: 4.905', f'max_acc_abs: {a:.3f}').replace('max_angular_acc_abs: 8.0', f'max_angular_acc_abs: {al:.3f}')
        assert s != src
        open(f'{WP}/data/{name}/jackal.yaml', 'w').write(f'# 12-05 診斷: a {a:.3f}, α {al:.3f}\n' + s)


def derivs(T, X, Y, TH):
    dt = np.diff(T)
    ds = np.hypot(np.diff(X), np.diff(Y))
    v = ds / dt
    w = np.diff(TH) / dt
    tm = (T[1:] + T[:-1]) / 2
    a = np.diff(v) / np.diff(tm)
    al = np.diff(w) / np.diff(tm)
    return dt, v, w, a, al


def retime_one(m, vlim=0.9 * 2.0, wlim=0.9 * 4.0, alim=0.9 * A0 / 10, allim=0.9 * AL0 / 10):
    """路線 (x, y, yaw) 不變, 只調每段的時間, 直到 v, ω, a, α 都在上限的 90% 內, 再以 0.1 s 重新取樣."""
    c = yaml.safe_load(open(f'{INIT}/{m}_traj.yaml'))
    S = np.asarray(c['states'], float)
    X, Y, TH = S[:, 0], S[:, 1], np.unwrap(S[:, 2])
    T = np.arange(len(S)) * DT
    for _ in range(400):
        dt, v, w, a, al = derivs(T, X, Y, TH)
        f = np.maximum.reduce([np.ones_like(dt), v / vlim, np.abs(w) / wlim])
        g = np.ones_like(dt)
        r = np.sqrt(np.maximum(np.abs(a) / alim, np.abs(al) / allim))      # 時間拉長 k 倍 -> 加速度 / k²
        g[:-1] = np.maximum(g[:-1], r)
        g[1:] = np.maximum(g[1:], r)
        k = np.maximum(f, g)
        if k.max() < 1.005:
            break
        T = np.r_[0, np.cumsum(dt * (1 + 0.5 * (k - 1)))]
    tt = np.arange(0, T[-1] + 1e-9, DT)
    if tt[-1] < T[-1] - 1e-9:
        tt = np.r_[tt, tt[-1] + DT]
    x, y, th = np.interp(tt, T, X), np.interp(tt, T, Y), np.interp(tt, T, TH)
    vv = np.r_[np.hypot(np.diff(x), np.diff(y)) / DT, 0.0]
    ww = np.r_[np.diff(th) / DT, 0.0]
    vv[0] = ww[0] = 0.0
    th = np.clip((th + np.pi) % (2 * np.pi) - np.pi, -np.pi + 1e-5, np.pi - 1e-5)
    St = np.c_[x, y, th, vv, ww]
    A = np.diff(St[:, 3:5], axis=0) / DT
    yaml.safe_dump(dict(states=St.round(6).tolist(), actions=A.round(6).tolist()), open(f'{RETIME}/{m}_traj.yaml', 'w'),
                   default_flow_style=None)
    return m, len(S), len(St), float(np.abs(A[:, 0]).max()), float(np.abs(A[:, 1]).max())


def retime():
    os.makedirs(RETIME, exist_ok=True)
    R = pd.DataFrame([retime_one(m) for m in MAPS if os.path.exists(f'{INIT}/{m}_traj.yaml')],
                     columns=['map', 'n_in', 'n_out', 'a_max', 'alpha_max'])
    R.to_csv(f'{RETIME}/summary.csv', index=False)
    print(R.describe().round(3).to_string())


def ddp_one(job):
    v, m, core = job
    mod, init, extra = VARIANTS[v]
    d = f'{OUT}/{v}'
    if not os.path.exists(f'{init}/{m}_traj.yaml') or os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    cmd = [f'{BUILD}/main_optimization', '--env_file', f'{ENVS}/{m}.yaml', '--init_file', f'{init}/{m}_traj.yaml',
           '--models_base_path', f'{WP}/data/{mod}/', '--results_file', f'{d}/{m}_opt.yaml', '--solver_id', '1'] + extra
    RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 600)


def run():
    for v in VARIANTS:
        os.makedirs(f'{OUT}/{v}', exist_ok=True)
    jobs = [(v, m) for v in VARIANTS for m in MAPS]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(ddp_one, jobs))


def reason(log, yml):
    import re
    if not os.path.exists(yml):
        return 'crash / no output'
    o = yaml.load(open(yml), Loader=yaml.CSafeLoader)
    if o.get('feasible'):
        return 'feasible'
    last = open(log).read().split(' -- Checking trajectory -- ')[-1]
    g = lambda k: (lambda r: float(r[0]) if r else 0.0)(re.findall(k + r': ([-0-9.e+]+)', last))
    col, xb, ub, gd = g('max_collision'), g('x_bound_distance'), g('u_bound_distance'), g('goal_distance')
    if col > 1e-3:
        return 'collision' + (' + x bounds' if xb > 1e-3 else '')
    if xb > 1e-3:
        return 'x bounds'
    if ub > 1e-3:
        return 'u bounds'
    if gd > 0.05:
        return 'goal not reached'
    return 'other'


def locate():
    """acc10 失敗 (碰撞) 的圖: DDP 輸出最貼牆的點, 和初始路線上 α 超限最嚴重的點之間的距離."""
    import torch
    import mppi_refine
    mppi_refine.env_file = lambda e: f'{ENVS}/{e}.yaml'
    rows = []
    d10 = f'{B}/barn_acc10/g90/grid'
    for m in MAPS:
        if reason(f'{d10}/{m}_opt.log', f'{d10}/{m}_opt.yaml') not in ('collision', 'collision + x bounds'):
            continue
        sdf = mppi_refine.Sdf(m)
        o = yaml.load(open(f'{d10}/{m}_opt.yaml'), Loader=yaml.CSafeLoader)
        X = np.array((o['result'][0] if o.get('result') else o)['states'], float)
        S = np.array(yaml.safe_load(open(f'{INIT}/{m}_traj.yaml'))['states'], float)
        dx = sdf(torch.tensor(X[:, :2], dtype=torch.float32)).numpy()
        i = int(np.argmin(dx))
        al = np.abs(np.diff(S[:, 4])) / DT
        j = np.where(al > 0.8)[0]                       # 初始路線 α 超過 1/10 上限的步
        dist = np.hypot(S[j, 0] - X[i, 0], S[j, 1] - X[i, 1]).min() if len(j) else np.nan
        # 對照: 初始路線上隨機一點到碰撞點的距離 (中位數)
        base = np.median(np.hypot(S[:, 0] - X[i, 0], S[:, 1] - X[i, 1]))
        rows.append(dict(map=m, clearance=float(dx[i]), v_at_collision=float(abs(X[i, 3])),
                         dist_to_alpha_violation=float(dist), median_dist_to_path_point=float(base),
                         alpha_violation_steps=int(len(j)), steps=len(S) - 1))
    return pd.DataFrame(rows)


def analyze():
    rows = []
    srcs = dict(acc10=f'{B}/barn_acc10/g90/grid', **{v: f'{OUT}/{v}' for v in VARIANTS})
    for v, d in srcs.items():
        for m in MAPS:
            rows.append(dict(variant=v, map=m, reason=reason(f'{d}/{m}_opt.log', f'{d}/{m}_opt.yaml')))
    D = pd.DataFrame(rows)
    D['feasible'] = (D.reason == 'feasible').astype(int)
    order = ['acc1', 'a_only', 'alpha_only', 'acc10', 'acc10_retime', 'acc10_iter']
    T = D.pivot_table(index='reason', columns='variant', values='map', aggfunc='count', fill_value=0)[order]
    F = D.groupby('variant').feasible.mean()[order] * 100
    L = locate()
    out = ['## Why grid A* + DDP fails at 1/10 acceleration (BARN 260, same initial path, same free-time DDP)\n',
           '| variant | a (m/s²) | α (rad/s²) | initial path | DDP | feasible (%) |', '|---|---|---|---|---|---|']
    desc = {'acc1': (4.905, 8.0, 'acc10 grid', 'max_iter 50'), 'a_only': (0.491, 8.0, 'acc10 grid', 'max_iter 50'),
            'alpha_only': (4.905, 0.8, 'acc10 grid', 'max_iter 50'), 'acc10': (0.491, 0.8, 'acc10 grid', 'max_iter 50'),
            'acc10_retime': (0.491, 0.8, 'same geometry, retimed to a/α limits', 'max_iter 50'),
            'acc10_iter': (0.491, 0.8, 'acc10 grid', 'max_iter 200')}
    for v in order:
        a, al, ini, ddp = desc[v]
        out.append(f'| {v} | {a} | {al} | {ini} | {ddp} | {F[v]:.1f} |')
    out += ['', '### Failure reasons (map counts)\n', T.to_markdown(), '']
    if len(L):
        out += [f'### acc10 collisions ({len(L)} maps): where does the DDP output hit the wall?\n',
                L.describe().round(3).to_markdown(), '',
                f'collision point within 0.5 m of an initial-path α violation: {(L.dist_to_alpha_violation < 0.5).mean() * 100:.0f}% of maps '
                f'(median distance {L.dist_to_alpha_violation.median():.2f} m vs median distance to any path point {L.median_dist_to_path_point.median():.2f} m)', '']
    R = pd.read_csv(f'{RETIME}/summary.csv')
    out += [f'retimed initial paths: duration median {R.n_out.median() * DT:.1f} s (was {R.n_in.median() * DT:.1f} s), '
            f'max |a| {R.a_max.max():.3f}, max |α| {R.alpha_max.max():.3f} (limits 0.491 / 0.8)', '']
    os.makedirs(ANA, exist_ok=True)
    D.to_csv(f'{ANA}/diag_lowacc_runs.csv', index=False)
    L.to_csv(f'{ANA}/diag_lowacc_locate.csv', index=False)
    open(f'{ANA}/diag_lowacc.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'models': models, 'retime': retime, 'run': run, 'analyze': analyze}[sys.argv[1]]()
