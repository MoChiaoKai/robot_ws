#!/usr/bin/env python3
"""
原論文地圖 (bugtrap_0 / kink_0 / parallelpark_0) 的統整比較 (12-07), Jackal 與 LD-90, 同一個 C0 DDP.
  C0 = build_release main_optimization 時間搜尋 49 檔 + --tsearch_continuation 1 + --noise_level 0 (ddp_c0_main.ARGS)
  前端
    grid A*    paper_repro.py grid (90% 規則 + 頭尾原地旋轉): Jackal paper_repro/acc1/grid, LD-90 paper_repro/ld90s/grid
    db-A*      原論文 db-A* 10 次 (paper_repro/{acc1,ld90s}/dbastar/r*/, 只取 solved)
    iDb-A*     原論文 iDb-A* 10 次, 每次取最好解 (已過它自己的 free-time DDP), 再送 C0; 前端時間 = 最好解的時間戳 (含它的 DDP)
    TIP db-A*  我的方法 (有退路的截斷), gpu_dbastar/{tipfb_s*,tipld90s_fb_s*}_paper/, 3 個選庫種子
  車型: Jackal data/models (同 BARN 的 C0), LD-90 data/models_ld90s. 原論文的 Jackal 搜尋用 models_jackal_bw.
用法: python3 paper_maps_unified.py run | analyze
輸出: results/benchmarks/ddp_c0_paper/<車型>/<來源>/, results/analysis/unified/paper_maps.md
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
import run_benchmark as RB  # noqa: E402
import ddp_c0_main as C0  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

WP = f'{_WS}/wafer_planner'
ENVS = f'{WP}/data/envs/paper_maps'
MAPS = ['bugtrap_0', 'kink_0', 'parallelpark_0']
PR = f'{WP}/results/benchmarks/paper_repro'
G = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/benchmarks/ddp_c0_paper'
ANA = f'{WP}/results/analysis/unified'
ROB = {'jackal': dict(pr='acc1', models=f'{WP}/data/models/', tip='tipfb_s{}_paper'),
       'ld90': dict(pr='ld90s', models=f'{WP}/data/models_ld90s/', tip='tipld90s_fb_s{}_paper')}
L = yaml.CSafeLoader


def idb_best(f):
    if not os.path.exists(f):
        return None
    d = yaml.load(open(f), Loader=L)
    feas = [t for t in (d.get('trajs_opt') or []) if t.get('feasible')]
    return min(feas, key=lambda t: t['cost']) if feas else None


def sources(rob):
    """(方法, 標籤 (種子/次數), 起始軌跡檔或 None, 前端時間 s, 輸出名稱) 每張圖."""
    R = ROB[rob]
    p = f'{PR}/{R["pr"]}'
    for m in MAPS:
        r = yaml.load(open(f'{p}/grid/{m}_result.yaml'), Loader=L)
        yield m, 'grid A*', 0, f'{p}/grid/{m}_traj.yaml' if r.get('solved') else None, (r.get('time_search') or np.nan) / 1000, 'grid'
        for k in range(10):
            f = f'{p}/dbastar/r{k}/{m}_result.yaml'
            r = yaml.load(open(f), Loader=L) if os.path.exists(f) else {}
            yield m, 'db-A*', k, f'{p}/dbastar/r{k}/{m}_traj.yaml' if r.get('solved') else None, \
                (r.get('time_search') or np.nan) / 1000, f'db/r{k}'
            t = idb_best(f'{p}/idbastar/r{k}/{m}_result.yaml')
            init = None
            if t is not None:
                init = f'{OUT}/{rob}/idb_init/r{k}/{m}_traj.yaml'
                os.makedirs(os.path.dirname(init), exist_ok=True)
                if not os.path.exists(init):
                    yaml.safe_dump(dict(states=t['states'], actions=t['actions']), open(init, 'w'), default_flow_style=None)
            yield m, 'iDb-A*', k, init, t['time_stamp'] / 1000 if t else np.nan, f'idb/r{k}'
        for s in range(3):
            d = f'{G}/{R["tip"].format(s)}'
            r = yaml.load(open(f'{d}/{m}_result.yaml'), Loader=L)
            yield m, 'TIP db-A*', s, f'{d}/{m}_traj.yaml' if r.get('solved') else None, r['time_search'] / 1000, f'tip/s{s}'


def run_one(a):
    rob, m, init, name, core = a
    d = f'{OUT}/{rob}/{name}'
    os.makedirs(d, exist_ok=True)
    if init is None or os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    cmd = [f'{C0.BUILD}/main_optimization', '--env_file', f'{ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', ROB[rob]['models'], '--results_file', f'{d}/{m}_opt.yaml'] + C0.ARGS
    wall, st = RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 900)
    open(f'{d}/{m}_ddp_wall.txt', 'w').write(f'{wall:.4f} {st}\n')


def run():
    jobs = [(rob, m, init, name) for rob in ROB for m, _, _, init, _, name in sources(rob)]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(run_one, jobs))


def analyze():
    rows = []
    for rob in ROB:
        for m, alg, k, init, ft, name in sources(rob):
            r = dict(robot=rob, map=m, alg=alg, k=k, front_s=ft, found=int(init is not None), feasible=0)
            o = f'{OUT}/{rob}/{name}/{m}_opt.yaml'
            if init is not None and os.path.exists(o):
                d = yaml.load(open(o), Loader=L)
                w = f'{OUT}/{rob}/{name}/{m}_ddp_wall.txt'
                r['ddp_s'] = float(open(w).read().split()[0]) if os.path.exists(w) else np.nan
                if d.get('feasible'):
                    X = d['result'][0] if d.get('result') else d
                    r.update(feasible=1, **quality(X['states'], X['actions']))
            rows.append(r)
    D = pd.DataFrame(rows)
    D['total_s'] = D.front_s + D.ddp_s
    os.makedirs(ANA, exist_ok=True)
    D.to_csv(f'{ANA}/paper_maps_runs.csv', index=False)
    out = ['# Paper maps (bugtrap / kink / parallelpark), all front ends through the same C0 DDP\n',
           'grid A*: 1 deterministic path; db-A* / iDb-A*: 10 trials of the paper methods; TIP db-A* (mine): 3 library seeds. '
           'Values = median over successful runs; success = feasible after C0.\n']
    for rob in ROB:
        T = {}
        for (m, alg), d in D[D.robot == rob].groupby(['map', 'alg'], sort=False):
            f = d[d.feasible == 1]
            T[(m, alg)] = {'success': f'{len(f)}/{len(d)}', 'duration (s)': f.cost.median(), 'length (m)': f.length.median(),
                           'jerk lin': f.jerk_lin.median(), 'jerk ang': f.jerk_ang.median(), 'dimless jerk': f.dimless.median(),
                           'reversing (m)': f.reverse_m.median(), 'front-end (s)': d.front_s.median(), 'total (s)': f.total_s.median()}
        t = pd.DataFrame(T).T
        t.index = [f'{a} | {b}' for a, b in t.index]
        out += [f'## {rob}\n', t.round(3).to_markdown(), '']
    open(f'{ANA}/paper_maps.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'run': run, 'analyze': analyze}[sys.argv[1]]()
