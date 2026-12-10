#!/usr/bin/env python3
"""db-A* 有沒有用? 工廠平面圖 (data/envs/fab, tools/floorplan_to_env.py) 上的骨架消融 (2026-11-08).
同一個後端 (公平 DDP / MBD), 只換粗略路線的來源:
  dbastar  db-A* (distmatch_quota_b0) 的輸出, 含它自己的時間
  grid     8 連通格點 A* (只看幾何) -> 平滑 -> 依曲率與加速度上限排速度 (時間由速度曲線而來)
兩者都做各自的 rate 搜尋 (rate × 粗略時長). 結果在 results/analysis/fab_skeleton/.

用法:
  python3 fab_skeleton_ablation.py grid                                   # 建 grid 粗略路線
  .venv_croc/bin/python fab_skeleton_ablation.py ddp --cores 7
  .venv_gpu/bin/python fab_skeleton_ablation.py mbd
  python3 fab_skeleton_ablation.py analyze
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import glob
import heapq
import json
import math
import os
import sys

WP = f'{_WS}/wafer_planner'
sys.path.insert(0, f'{WP}/online')
import numpy as np
import pandas as pd
import yaml

OUT = f'{WP}/results/analysis/fab_skeleton'
ENVS = f'{WP}/data/envs/fab'
SRCS = ('dbastar', 'grid')
J_MAX = (5.0, 10.0)
R_INSCRIBED, R_CENTER = 0.215, 0.18     # 與 compare_coarse_sources 相同: 先用車體內切半徑, 找不到才用中心半徑
GRID_STRIDE = 3                         # A* 用 Sdf 網格每 3 格取 1 (0.06 m)
A_LIM = 1.0                             # grid 速度曲線的加減速上限 (m/s²); 絕對值不重要, rate 搜尋會縮放時間


def load(f):
    with open(f) as fh:
        return yaml.load(fh, Loader=yaml.CSafeLoader)


def tasks():
    return sorted(os.path.basename(f)[:-5] for f in glob.glob(f'{ENVS}/fab1_*.yaml'))


def coarse_file(src, env):
    return f'{OUT}/coarse/{src}_{env}_traj.yaml'


# ---------------------------------------------------------------- grid A* 骨架
def grid_astar(D, res, lo, start, goal, radius):
    """8 連通 A*; 可通行 = 到障礙物距離 >= radius. 回傳 (n, 2) 或 None."""
    nx, ny = D.shape
    cell = lambda p: (int(round((p[0] - lo[0]) / res)), int(round((p[1] - lo[1]) / res)))  # noqa: E731
    s, g = cell(start), cell(goal)
    free = D >= radius
    free[s], free[g] = True, True
    h = lambda c: math.hypot(c[0] - g[0], c[1] - g[1])  # noqa: E731
    nbr = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    gcost, parent, pq = {s: 0.0}, {s: None}, [(h(s), s)]
    while pq:
        _, c = heapq.heappop(pq)
        if c == g:
            path = []
            while c is not None:
                path.append((lo[0] + c[0] * res, lo[1] + c[1] * res))
                c = parent[c]
            return np.array(path[::-1])
        for dx, dy, w in nbr:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or not free[n]:
                continue
            ng = gcost[c] + w
            if ng < gcost.get(n, math.inf):
                gcost[n], parent[n] = ng, c
                heapq.heappush(pq, (ng + h(n), n))
    return None


def resample(P, ds):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, L[-1], max(2, int(math.ceil(L[-1] / ds)) + 1))
    return np.c_[np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1])]


def smooth(P, sigma, ds):
    """高斯平滑 (端點固定)."""
    k = int(3 * sigma / ds)
    if k < 1:
        return P
    x = np.arange(-k, k + 1) * ds
    w = np.exp(-0.5 * (x / sigma) ** 2)
    w /= w.sum()
    Q = np.vstack([np.repeat(P[:1], k, 0), P, np.repeat(P[-1:], k, 0)])
    out = np.c_[np.convolve(Q[:, 0], w, 'valid'), np.convolve(Q[:, 1], w, 'valid')]
    out[0], out[-1] = P[0], P[-1]
    return out


def speed_states(P, ds, start_yaw):
    """路徑 -> 依曲率 (打滑 |v·ω| ≤ μg、|ω| ≤ W_MAX) 與 A_LIM 排速度, 起終點靜止, 取樣成 DT 的狀態 [x, y, yaw, v, w]."""
    from mppi_refine import DT, MU_G, V_MAX, W_MAX
    d = np.diff(P, axis=0)
    yaw = np.unwrap(np.r_[np.arctan2(d[:, 1], d[:, 0]), math.atan2(d[-1, 1], d[-1, 0])])
    kap = np.abs(np.gradient(yaw, ds))
    vlim = np.minimum.reduce([np.full_like(kap, V_MAX), np.sqrt(MU_G / np.maximum(kap, 1e-6)),
                              W_MAX / np.maximum(kap, 1e-6)])
    v = vlim.copy()
    v[0] = v[-1] = 0.0
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * A_LIM * ds))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * A_LIM * ds))
    vm = np.maximum((v[1:] + v[:-1]) / 2, 1e-3)
    t = np.r_[0, np.cumsum(ds / vm)]
    tt = np.arange(0, t[-1] + 1e-9, DT)
    if tt[-1] < t[-1] - 1e-9:
        tt = np.r_[tt, tt[-1] + DT]
    s = np.r_[0, np.cumsum(np.full(len(P) - 1, ds))]
    S = np.c_[np.interp(tt, t, P[:, 0]), np.interp(tt, t, P[:, 1]), np.interp(tt, t, yaw),
              np.interp(tt, t, v), np.zeros_like(tt)]
    S[:, 4] = np.gradient(S[:, 2], DT)
    S[0, 2] = start_yaw + math.atan2(math.sin(S[0, 2] - start_yaw), math.cos(S[0, 2] - start_yaw))
    return S, float(s[-1])


def build_grid(env):
    import time
    from mppi_refine import Sdf
    sdf = Sdf(env)
    D = sdf.D.numpy()[::GRID_STRIDE, ::GRID_STRIDE]
    res = sdf.res * GRID_STRIDE
    t0 = time.time()
    for r in (R_INSCRIBED, R_CENTER):
        P = grid_astar(D, res, sdf.lo, sdf.start, sdf.goal, r)
        if P is not None:
            break
    t_astar = time.time() - t0
    if P is None:
        return None
    P[0], P[-1] = sdf.start[:2], sdf.goal[:2]
    ds = 0.05
    P = resample(P, ds)
    for sigma in (0.3, 0.15, 0.0):              # 平滑後不能比 A* 的半徑更貼牆 (退到中心半徑)
        Q = smooth(P, sigma, ds) if sigma else P
        import torch
        if float(sdf(torch.tensor(Q, dtype=torch.float32)).min()) >= R_CENTER or not sigma:
            break
    S, L = speed_states(Q, ds, sdf.start[2])
    return dict(states=S.round(5).tolist(), radius=r, sigma=sigma, length_m=round(L, 3), t_astar_s=round(t_astar, 3))


def run_grid():
    os.makedirs(f'{OUT}/coarse', exist_ok=True)
    for env in tasks():
        c = build_grid(env)
        if c is None:
            print(env, 'grid A* 無解')
            continue
        with open(coarse_file('grid', env), 'w') as f:
            yaml.safe_dump(c, f, default_flow_style=None)
        print(env, f"r={c['radius']} σ={c['sigma']} L={c['length_m']} m T={(len(c['states']) - 1) * 0.1:.1f} s "
              f"A* {c['t_astar_s']} s", flush=True)


# ---------------------------------------------------------------- 精修
def row_of(method, src, env, coarse, X, U, info, sdf):
    from mppi_refine import DT, metrics
    r = dict(method=method, src=src, map=env, coarse_s=round((len(coarse['states']) - 1) * DT, 2),
             **metrics(X[:, :5], U, sdf, sdf.goal))
    r.update({k: v for k, v in info.items() if k != 'tried'})
    r['bad'] = json.dumps([k for k, v in info.items() if isinstance(v, (bool, np.bool_)) and not v and k != 'verified'])
    r['tried'] = json.dumps([{k: v for k, v in t.items() if k != 'log'} for t in info['tried']], default=float)
    return r


def jobs():
    return [(src, env) for env in tasks() for src in SRCS if os.path.exists(coarse_file(src, env))]


def ddp_job(a):
    src, env = a
    import torch
    torch.set_num_threads(1)
    from ddp_refine import refine_ddp
    c = load(coarse_file(src, env))
    X, U, info, sdf = refine_ddp(env, c, j_max=J_MAX)
    np.save(f'{OUT}/traj/ddp_{src}_{env}.npy', X)
    return row_of('ddp', src, env, c, X, U, info, sdf)


def run(method, cores=7):
    csv = f'{OUT}/{method}.csv'
    rows = pd.read_csv(csv).to_dict('records') if os.path.exists(csv) else []
    done = {(r['src'], r['map']) for r in rows}
    todo = [j for j in jobs() if j not in done]
    if method == 'ddp':
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(cores) as ex:
            it = (f.result() for f in as_completed([ex.submit(ddp_job, j) for j in todo]))
            for r in it:
                rows.append(r)
                pd.DataFrame(rows).to_csv(csv, index=False)
                print(method, r['src'], r['map'], r['verified'], r['rate'], r['duration_s'], r['jerk_lin_rms'],
                      r['jerk_ang_rms'], r['wall_s'], flush=True)
        return
    import mbd_refine as M
    for src, env in todo:
        c = load(coarse_file(src, env))
        X, U, info, sdf = M.refine_mbd(env, c, j_max=J_MAX, seed=0)
        np.save(f'{OUT}/traj/mbd_{src}_{env}.npy', X)
        r = row_of('mbd', src, env, c, X, U, info, sdf)
        rows.append(r)
        pd.DataFrame(rows).to_csv(csv, index=False)
        print(method, src, env, r['verified'], r['rate'], r['duration_s'], r['jerk_lin_rms'], r['jerk_ang_rms'],
              r['min_clearance_m'], r['wall_s'], flush=True)


# ---------------------------------------------------------------- 彙整
COLS = ['coarse_s', 'duration_s', 'length_m', 'jerk_lin_rms', 'jerk_ang_rms', 'jerk_lin_max', 'jerk_ang_max',
        'min_clearance_m', 'reverse_dist_m', 'wall_s']


def analyze():
    for method in ('ddp', 'mbd'):
        f = f'{OUT}/{method}.csv'
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        print(f'\n== {method}')
        P = d.pivot(index='map', columns='src')
        for c in ['verified', 'rate'] + COLS:
            print(f'{c:16s}', '  '.join(f"{m[5:]:>12s} {P.loc[m, (c, 'dbastar')]!s:>6.6s}/{P.loc[m, (c, 'grid')]!s:<6.6s}"
                                          for m in P.index))
        both = P[(P[('verified', 'dbastar')] == True) & (P[('verified', 'grid')] == True)]  # noqa: E712
        print(f'通過: db-A* {int((P.verified.dbastar == True).sum())}/{len(P)}, grid {int((P.verified.grid == True).sum())}/{len(P)}; '  # noqa: E712
              f'兩者都通過 {len(both)}')
        for c in COLS:
            a, b = both[(c, 'dbastar')].astype(float), both[(c, 'grid')].astype(float)
            if len(both):
                print(f'  {c:16s} 中位數 db-A* {a.median():8.3f}  grid {b.median():8.3f}   db-A* 較低 {int((a < b).sum())}/{len(both)}')


if __name__ == '__main__':
    a = sys.argv[1:]
    os.makedirs(f'{OUT}/traj', exist_ok=True)
    if a[0] == 'grid':
        run_grid()
    elif a[0] in ('ddp', 'mbd'):
        run(a[0], int(a[2]) if len(a) > 2 and a[1] == '--cores' else 7)
    elif a[0] == 'analyze':
        analyze()
    print('done')
