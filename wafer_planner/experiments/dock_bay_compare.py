#!/usr/bin/env python3
"""
窄停靠格任務: grid A* vs db-A* (主設定), 同一個時間倍率搜尋 DDP, Jackal 原車型 (可原地轉) (12-03).
  任務來源  data/envs/fabmaps/test 的停靠點到停靠點任務 (公開倉庫/房間地圖, 終點車頭朝向最近的障礙物面).
            終點停靠點 13 個 (navwh g0 是斜的, 方塊牆做不出來, 排除) x 起點 s0 + 前 7 個停靠點 x 起點 s2 = 20 個任務.
  停靠格    終點兩側各加一道牆 (厚 0.1 m), 從障礙物面一路延伸到車尾後 0.15 m; 內寬 0.63 m (車寬 0.43 + 兩側各 0.1 m),
            < 原地轉需要的直徑 0.667 m, 所以車進格子後不能轉身.
  兩種版本  rev: 終點航向朝外 (= 原航向 + π), 必須倒車進格 (主要比較)
            fwd: 終點航向朝內 (原航向), 正向開進去 (對照)
  方法      grid A* (fab_skeleton_ablation.build_grid, 只對幾何) / grid A* + 頭尾原地旋轉 (paper_maps_compare.add_turns)
            / db-A* 主設定 tip_s{0,1,2} (GPU, TIP N4000)
  DDP       gpu_dbastar_ddp.py (main_optimization, tsearch 0.4-2.0, data/models)
用法: python3 dock_bay_compare.py envs | grid | run | analyze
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

WP = f'{_WS}/wafer_planner'
SRC = f'{WP}/data/envs/fabmaps/test'
SRC_TRAIN = f'{WP}/data/envs/fabmaps/train'   # 主設定的 TIP 庫是 BARN 訓練的, 沒用到這些地圖
N_TASKS = 20
ENVS = f'{WP}/data/envs/dock_bay'
G = f'{WP}/results/benchmarks/gpu_dbastar'
ANA = f'{WP}/results/analysis/dock_bay'
TIP = [f'tip_s{s}' for s in (0, 1, 2)]
HALF_W, LEN_HALF = 0.215, 0.254          # 車寬/2, 車長/2
GAP, THICK, BACK = 0.10, 0.10, 0.15      # 兩側餘隙、牆厚、牆延伸到車尾後


def docks(src):
    out = []
    for f in sorted(os.listdir(src)):
        if f.endswith('s0.yaml'):
            e = yaml.safe_load(open(f'{src}/{f}'))
            y = e['robots'][0]['goal'][2]
            if abs(np.sin(2 * y)) < 1e-3:                    # 只留和座標軸對齊的停靠點
                out.append(f[:-7])                            # fm_<map>_g<k>
    return out


def candidates():
    """依序: test 停靠點 x s0, test 前 7 個停靠點 x s2, train 停靠點 x s0. (任務, 來源資料夾)"""
    D, T = docks(SRC), docks(SRC_TRAIN)
    return [(d + 's0', SRC) for d in D] + [(d + 's2', SRC) for d in D[:7]] + [(d + 's0', SRC_TRAIN) for d in T]


def face_dist(sdf, p, u):
    import torch
    for t in np.arange(0.2, 2.0, 0.01):
        if float(sdf(torch.tensor([p + t * u], dtype=torch.float32))[0]) < 1e-3:
            return t
    return None


def envs():
    """依候選順序產生停靠格任務; 只留幾何上到得了的 (grid A* 以車體內切半徑找得到路, 兩種版本同一個幾何),
    湊滿 N_TASKS 個. 到不了的通常是兩側牆橫跨 1 m 走道, 把停靠格入口堵住."""
    import mppi_refine
    from fab_skeleton_ablation import build_grid
    os.makedirs(ENVS, exist_ok=True)
    names, skipped = [], []
    for t, src in candidates():
        if len(names) == 2 * N_TASKS:
            break
        e = yaml.safe_load(open(f'{src}/{t}.yaml'))
        gx, gy, gyaw = e['robots'][0]['goal'][:3]
        u = np.array([np.cos(gyaw), np.sin(gyaw)]).round(6)
        n = np.array([-u[1], u[0]])
        mppi_refine.env_file = lambda x, src=src: f'{src}/{x}.yaml'
        sdf = mppi_refine.Sdf(t)
        d = face_dist(sdf, np.array([gx, gy]), u)
        assert d is not None and d < 1.0, (t, d)
        a0, a1 = -(LEN_HALF + BACK), d + 0.05                 # 沿車軸, 從車尾後到障礙物面裡面一點
        off = HALF_W + GAP + THICK / 2
        walls = []
        for s in (-1, 1):
            c = np.array([gx, gy]) + (a0 + a1) / 2 * u + s * off * n
            size = np.abs((a1 - a0) * u) + np.abs(THICK * n)
            walls.append(dict(type='box', center=c.round(4).tolist(), size=size.round(4).tolist()))
        for kind, yaw in (('rev', gyaw + np.pi), ('fwd', gyaw)):
            f = dict(e)
            f['environment'] = dict(e['environment'], obstacles=e['environment']['obstacles'] + walls)
            yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
            yaw = float(np.clip(yaw, -np.pi + 1e-5, np.pi - 1e-5))
            f['robots'] = [dict(e['robots'][0], goal=[gx, gy, round(yaw, 5), 0.0, 0.0])]
            f['name'] = f'jackal-dock-{t}-{kind}'
            with open(f'{ENVS}/{t}_{kind}.yaml', 'w') as fh:
                fh.write(f'# {t} ({src}) + 停靠格兩側牆 (內寬 {2 * (HALF_W + GAP):.2f} m), 終點航向 {kind}\n')
                yaml.safe_dump(f, fh, default_flow_style=None, sort_keys=False)
        mppi_refine.env_file = lambda x: f'{ENVS}/{x}.yaml'
        ok = build_grid(f'{t}_rev') is not None
        print(t, 'face dist', round(d, 3), '到得了' if ok else '到不了, 跳過', flush=True)
        if ok:
            names += [f'{t}_rev', f'{t}_fwd']
        else:
            skipped.append(t)
            for kind in ('rev', 'fwd'):
                os.remove(f'{ENVS}/{t}_{kind}.yaml')
    open(f'{ENVS}/maps.txt', 'w').write('\n'.join(names) + '\n')
    open(f'{ENVS}/skipped.txt', 'w').write('\n'.join(skipped) + '\n')
    print(len(names) // 2, 'tasks; skipped', skipped)


def maps():
    return open(f'{ENVS}/maps.txt').read().split()


def grid():
    import mppi_refine
    mppi_refine.env_file = lambda e: f'{ENVS}/{e}.yaml'
    from fab_skeleton_ablation import build_grid
    from paper_maps_compare import add_turns
    for v in ('grid_astar_dock', 'grid_head_dock'):
        os.makedirs(f'{G}/{v}', exist_ok=True)
    for m in maps():
        e = yaml.safe_load(open(f'{ENVS}/{m}.yaml'))['robots'][0]
        c = build_grid(m)
        for v in ('grid_astar_dock', 'grid_head_dock'):
            res = dict(solved=c is not None, time_search=(c['t_astar_s'] * 1000 if c else np.nan), data=dict(expands=0, candidates=0))
            if c:
                S = np.asarray(c['states'], float)
                if v == 'grid_head_dock':
                    S = add_turns(S, e['start'][2], e['goal'][2])
                else:
                    th = np.unwrap(S[:, 2])
                    k = min(range(-3, 4), key=lambda k: np.clip(np.abs(th + 2 * np.pi * k) - np.pi, 0, None).sum())
                    S[:, 2] = np.clip((th + 2 * np.pi * k + np.pi) % (2 * np.pi) - np.pi if np.abs(th + 2 * np.pi * k).max() > np.pi
                                      else th + 2 * np.pi * k, -np.pi + 1e-5, np.pi - 1e-5)
                A = np.diff(S[:, 3:5], axis=0) / 0.1
                yaml.safe_dump(dict(states=S.round(6).tolist(), actions=A.round(6).tolist()), open(f'{G}/{v}/{m}_traj.yaml', 'w'),
                               default_flow_style=None)
                res.update(cost=round((len(S) - 1) * 0.1, 3))
            yaml.safe_dump(res, open(f'{G}/{v}/{m}_result.yaml', 'w'))
        print(m, 'grid', c is not None, flush=True)


def run():
    sh = lambda *a: subprocess.run([sys.executable, *a], check=True, cwd=os.path.dirname(os.path.abspath(__file__)))
    sh('gpu_dbastar_bench.py', '--configs', *TIP, '--envs', ENVS, '--tag', '_dock', '--timelimit', '60')
    sh('gpu_dbastar_ddp.py', '--configs', *TIP, '--envs', ENVS, '--tag', '_dock')
    for v in ('grid_astar', 'grid_head'):
        sh('gpu_dbastar_ddp.py', '--configs', v, '--envs', ENVS, '--tag', '_dock')


def analyze():
    from grid_vs_dbastar_barn import quality
    os.makedirs(ANA, exist_ok=True)
    rows = []
    for lab, src in [('grid A*', 'grid_astar_dock'), ('grid A* + turns', 'grid_head_dock')] + \
                    [(f'db-A* (s{s})', f'{c}_dock') for s, c in enumerate(TIP)]:
        for m in maps():
            r = dict(alg=lab, task=m[:-4], kind=m[-3:], coarse=0, feasible=0)
            f = f'{G}/{src}/{m}_result.yaml'
            if os.path.exists(f):
                c = yaml.load(open(f), Loader=yaml.CSafeLoader)
                r.update(coarse=int(bool(c.get('solved'))), search_ms=c.get('time_search'))
            f = f'{G}/{src}/{m}_opt.yaml'
            if os.path.exists(f):
                o = yaml.load(open(f), Loader=yaml.CSafeLoader)
                if o.get('feasible'):
                    X = o['result'][0] if o.get('result') else o
                    r.update(feasible=1, **quality(X['states'], X['actions']))
            rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(f'{ANA}/runs.csv', index=False)
    out = ['## Narrow dock bay (inner width 0.63 m), Jackal, same time-search DDP\n']
    for kind, title in (('rev', 'reverse-in (goal heading points out of the bay)'), ('fwd', 'forward-in (control)')):
        T = {}
        for lab, d in D[D.kind == kind].groupby('alg', sort=False):
            f = d[d.feasible == 1]
            T[lab] = {'Coarse path found': f'{d.coarse.sum()}/{len(d)}', 'Feasible': f'{d.feasible.sum()}/{len(d)}',
                      'Trajectory duration, median (s)': f.cost.median(), 'Path length, median (m)': f.length.median(),
                      'Dimensionless jerk, median': f.dimless.median(), 'Reversing distance, median (m)': f.reverse_m.median(),
                      'Search time, median (ms)': d.search_ms.median()}
        out += [f'### {title}, {len(D[(D.kind == kind)].task.unique())} tasks\n', pd.DataFrame(T).round(2).to_markdown(), '']
    open(f'{ANA}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'envs': envs, 'grid': grid, 'run': run, 'analyze': analyze}[sys.argv[1]]()
