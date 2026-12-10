#!/usr/bin/env python3
"""
原論文 (Ortiz-Haro et al., iDb-A*) 的 unicycle2_v0 測試地圖, 換成 Jackal 車型, 比較 grid A* 和 db-A* (12-03).
  地圖    dynobench envs/unicycle2_v0/{bugtrap_0,kink_0,parallelpark_0}.yaml, 障礙物和起終點不變, 只把 type 改成 jackal
          -> data/envs/paper_maps/
  A 組 (我們的流程, 時間倍率搜尋 DDP tsearch 0.4-2.0)
          grid A*   fab_skeleton_ablation.build_grid (只對起點航向, 終點航向交給 DDP) -> gpu_dbastar/grid_astar_paper/
          db-A*     主設定 tip_s{0,1,2} (GPU) -> gpu_dbastar/tip_s*_paper/
  B 組 (原論文設定, free-time DDP): paper_baselines_barn.py 的 db-A* / iDb-A* / grid, 輸出 results/benchmarks/paper_baselines_maps/
  iDb-A* 有隨機性, 每張圖跑 REPS 次.
用法: python3 paper_maps_compare.py envs | grid | run | analyze
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))
import paper_baselines_barn as PB  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

WP = f'{_WS}/wafer_planner'
SRC = '/tmp/claude-1000/-home-mo-robot-ws/4fbace01-fcac-4508-ba8a-0d5d8b0b80c3/scratchpad/paperenv'
ENVS = f'{WP}/data/envs/paper_maps'
G = f'{WP}/results/benchmarks/gpu_dbastar'
ANA = f'{WP}/results/analysis/paper_maps'
MAPS = ['bugtrap_0', 'kink_0', 'parallelpark_0']
TIP = [f'tip_s{s}' for s in (0, 1, 2)]
REPS = 5
PY = sys.executable


def envs():
    os.makedirs(ENVS, exist_ok=True)
    for m in MAPS:
        e = yaml.safe_load(open(f'{SRC}/{m}.yaml'))
        e['name'] = f'jackal-paper-{m}'
        e['robots'][0]['type'] = 'jackal'
        with open(f'{ENVS}/{m}.yaml', 'w') as f:
            f.write(f'# dynobench envs/unicycle2_v0/{m}.yaml (Ortiz-Haro iDb-A* benchmark), robot type -> jackal\n')
            yaml.safe_dump(e, f, default_flow_style=None, sort_keys=False)
    open(f'{ENVS}/maps.txt', 'w').write('\n'.join(MAPS) + '\n')


def turn(y0, y1, x, y, W=1.5, AL=2.0, DT=0.1):
    """原地從 y0 轉到 y1 (已決定方向, 連續值), 三角/梯形 ω 曲線, 回傳狀態 (不含起點)."""
    d = y1 - y0
    if abs(d) < 1e-3:
        return np.zeros((0, 5))
    tw = min(W / AL, np.sqrt(abs(d) / AL))
    wp = AL * tw
    T = 2 * tw + (abs(d) - AL * tw ** 2) / wp
    n = int(np.ceil(T / DT))
    t = np.linspace(0, T, n + 1)[1:]
    th = np.array([AL * min(s, tw) ** 2 / 2 + wp * max(0, min(s, T - tw) - tw) +
                   (wp * (s - (T - tw)) - AL * (s - (T - tw)) ** 2 / 2 if s > T - tw else 0) for s in t])
    th *= abs(d) / th[-1]
    w = np.gradient(np.r_[0, th], DT)[1:]
    return np.c_[np.full(n, x), np.full(n, y), y0 + np.sign(d) * th, np.zeros(n), np.sign(d) * w]


def add_turns(S, start_yaw, goal_yaw):
    """格點路線頭尾各補一段原地旋轉, 起終點航向對上規定值; 航向連續, 整條平移 2kπ 放進 [-π, π].
    轉向方向 (左/右) 兩種都試, 選超出 [-π, π] 最少、其次轉角最小的."""
    th0 = np.unwrap(S[:, 2])
    best = None
    for a in (-1, 0, 1):
        th = th0 - th0[0] + start_yaw + np.angle(np.exp(1j * (th0[0] - start_yaw))) + 2 * np.pi * a
        for b in (-1, 0, 1):
            g = th[-1] + np.angle(np.exp(1j * (goal_yaw - th[-1]))) + 2 * np.pi * b
            P = S.copy()
            P[:, 2] = th
            P[:, 4] = np.gradient(th, 0.1)
            P[0, 4] = 0
            Q = np.r_[P[:1] * [1, 1, 0, 1, 1] + [0, 0, start_yaw, 0, 0], turn(start_yaw, th[0], *P[0, :2]), P[1:],
                      turn(th[-1], g, *P[-1, :2])]
            for k in range(-3, 4):
                out = np.clip(np.abs(Q[:, 2] + 2 * np.pi * k) - np.pi, 0, None).sum()
                key = (round(out, 6), abs(th[0] - start_yaw) + abs(g - th[-1]))
                if best is None or key < best[0]:
                    R = Q.copy()
                    R[:, 2] += 2 * np.pi * k
                    best = (key, R)
    R = best[1]
    R[:, 2] = np.clip(R[:, 2], -np.pi + 1e-5, np.pi - 1e-5)   # yaml 四捨五入後不能超出 [-π, π]
    return R


def grid_head():
    """grid A* + 頭尾原地旋轉 -> gpu_dbastar/grid_head_paper/ (由 grid_astar_paper 的路線產生)."""
    d, src = f'{G}/grid_head_paper', f'{G}/grid_astar_paper'
    os.makedirs(d, exist_ok=True)
    import mppi_refine
    mppi_refine.env_file = lambda e: f'{ENVS}/{e}.yaml'
    from fab_skeleton_ablation import build_grid
    for m in MAPS:
        e = yaml.safe_load(open(f'{ENVS}/{m}.yaml'))['robots'][0]
        c = build_grid(m)
        S = add_turns(np.asarray(c['states'], float), e['start'][2], e['goal'][2])
        A = np.diff(S[:, 3:5], axis=0) / 0.1
        yaml.safe_dump(dict(states=S.round(6).tolist(), actions=A.round(6).tolist()), open(f'{d}/{m}_traj.yaml', 'w'),
                       default_flow_style=None)
        yaml.safe_dump(dict(solved=True, cost=round((len(S) - 1) * 0.1, 3), time_search=c['t_astar_s'] * 1000,
                            data=dict(expands=0, candidates=0)), open(f'{d}/{m}_result.yaml', 'w'))
        print(m, 'grid+turns T', round((len(S) - 1) * 0.1, 1), 'yaw range', S[:, 2].min().round(2), S[:, 2].max().round(2),
              'start/goal yaw', S[0, 2].round(2), S[-1, 2].round(2), flush=True)


def grid():
    import mppi_refine
    mppi_refine.env_file = lambda e: f'{ENVS}/{e}.yaml'
    from fab_skeleton_ablation import build_grid
    d = f'{G}/grid_astar_paper'
    os.makedirs(d, exist_ok=True)
    for m in MAPS:
        c = build_grid(m)
        res = dict(solved=c is not None, time_search=(c['t_astar_s'] * 1000 if c else np.nan), data=dict(expands=0, candidates=0))
        if c:
            S = np.asarray(c['states'], float)
            # dynoplan 要求航向在 [-π, π]; 保持連續, 整條平移 2kπ 讓超出的部分最少 (bugtrap 繞一圈會超過)
            th = np.unwrap(S[:, 2])
            k = min(range(-3, 4), key=lambda k: np.clip(np.abs(th + 2 * np.pi * k) - np.pi, 0, None).sum())
            S[:, 2] = th + 2 * np.pi * k
            out = np.abs(S[:, 2]) > np.pi
            S[out, 2] = (S[out, 2] + np.pi) % (2 * np.pi) - np.pi
            S[:, 2] = np.clip(S[:, 2], -np.pi + 1e-5, np.pi - 1e-5)
            A = np.diff(S[:, 3:5], axis=0) / 0.1
            yaml.safe_dump(dict(states=S.round(6).tolist(), actions=A.round(6).tolist()), open(f'{d}/{m}_traj.yaml', 'w'),
                           default_flow_style=None)
            res.update(cost=round((len(S) - 1) * 0.1, 3), length_m=c['length_m'])
        yaml.safe_dump(res, open(f'{d}/{m}_result.yaml', 'w'))
        print(m, 'grid', res, flush=True)


def run():
    sh = lambda *a: subprocess.run([PY, *a], check=True, cwd=os.path.dirname(os.path.abspath(__file__)))
    # A 組
    sh('gpu_dbastar_bench.py', '--configs', *TIP, '--envs', ENVS, '--tag', '_paper', '--timelimit', '60')
    sh('gpu_dbastar_ddp.py', '--configs', *TIP, 'grid_astar', '--envs', ENVS, '--tag', '_paper', '--cores', '4')
    # B 組: 原論文設定
    PB.ENVS, PB.GRID = ENVS, f'{G}/grid_astar_paper'
    jobs = []
    for r in range(REPS):
        PB.OUT = f'{WP}/results/benchmarks/paper_baselines_maps/r{r}'
        algs = ['dbastar', 'idbastar'] + (['grid'] if r == 0 else [])
        PB.run(algs, MAPS, 9)


def opt_row(f):
    if not os.path.exists(f):
        return dict(feasible=0)
    o = yaml.load(open(f), Loader=yaml.CSafeLoader)
    if not o.get('feasible'):
        return dict(feasible=0)
    R = o['result'][0] if o.get('result') else o
    return dict(feasible=1, **quality(R['states'], R['actions']))


def analyze():
    os.makedirs(ANA, exist_ok=True)
    rows = []
    for m in MAPS:
        g = yaml.safe_load(open(f'{G}/grid_astar_paper/{m}_result.yaml'))
        rows.append(dict(group='ours (time-search DDP)', alg='grid A*', map=m, rep=0, coarse=int(g['solved']),
                         **opt_row(f'{G}/grid_astar_paper/{m}_opt.yaml')))
        rows.append(dict(group='ours (time-search DDP)', alg='grid A* + turns', map=m, rep=0, coarse=1,
                         **opt_row(f'{G}/grid_head_paper/{m}_opt.yaml')))
        for s, c in enumerate(TIP):
            f = f'{G}/{c}_paper/{m}_result.yaml'
            d = yaml.safe_load(open(f)) if os.path.exists(f) else {}
            rows.append(dict(group='ours (time-search DDP)', alg='db-A* (main)', map=m, rep=s, coarse=int(bool(d.get('solved'))),
                             search_ms=d.get('time_search'), **opt_row(f'{G}/{c}_paper/{m}_opt.yaml')))
        B = f'{WP}/results/benchmarks/paper_baselines_maps'
        rows.append(dict(group='paper (free-time DDP)', alg='grid A*', map=m, rep=0, coarse=int(g['solved']),
                         **opt_row(f'{B}/r0/grid/{m}_opt.yaml')))
        for r in range(REPS):
            f = f'{B}/r{r}/dbastar/{m}_result.yaml'
            d = yaml.safe_load(open(f)) if os.path.exists(f) else {}
            rows.append(dict(group='paper (free-time DDP)', alg='db-A*', map=m, rep=r, coarse=int(bool(d.get('solved'))),
                             **opt_row(f'{B}/r{r}/dbastar/{m}_opt.yaml')))
            f = f'{B}/r{r}/idbastar/{m}_result.yaml'
            d = yaml.load(open(f), Loader=yaml.CSafeLoader) if os.path.exists(f) else {}
            feas = [t for t in (d.get('trajs_opt') or []) if t.get('feasible') and t['time_stamp'] <= PB.TL * 1000]
            for kind in ('first', 'best'):
                row = dict(group='paper (free-time DDP)', alg=f'iDb-A* ({kind})', map=m, rep=r,
                           coarse=int(any(i.get('solved') for i in (d.get('infos_raw') or []))), feasible=int(bool(feas)))
                if feas:
                    t = min(feas, key=lambda x: x['time_stamp']) if kind == 'first' else min(feas, key=lambda x: x['cost'])
                    row.update(quality(t['states'], t['actions']), t_s=t['time_stamp'] / 1000)
                rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(f'{ANA}/runs.csv', index=False)
    agg = D.groupby(['group', 'alg', 'map'], sort=False).agg(
        runs=('feasible', 'size'), feasible=('feasible', 'sum'), duration=('cost', 'median'), length=('length', 'median'),
        dimless_jerk=('dimless', 'median'), reverse_m=('reverse_m', 'median')).round(2)
    out = '## Paper maps (unicycle2_v0 geometry, Jackal robot)\n\nmedian over feasible runs\n\n' + agg.to_markdown()
    open(f'{ANA}/tables.md', 'w').write(out)
    print(out)


if __name__ == '__main__':
    {'envs': envs, 'grid': grid, 'grid_head': grid_head, 'run': run, 'analyze': analyze}[sys.argv[1]]()
