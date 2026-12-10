#!/usr/bin/env python3
"""
不能原地轉的 Jackal (最小迴轉半徑 R = 0.5 m, |ω| ≤ |v| / R): grid A* vs db-A*, 同一個 DDP (12-03).
  車型    data/models_turn05/jackal.yaml (min_turn_radius 0.5). dynoplan 12-03 改動: 可行性檢查 (check_x_bounds) 加上
          |ω| - |v|/R, DDP 加懲罰項 Turn_radius_cost = w·max(0, (1.05R ω)² - v²), w = 300
          (環境變數 DYNO_TURN_WEIGHT; 30 張試 100/300/1000/3000, 可行數差 ≤ 2 張, 300 兩邊都最好); R = 0 時和舊版完全一樣 (抽查 20 張相同).
  基元庫  tip_tr05(_s1/_s2): TIP 池 (chunks_dmsplit) 只留全程 |ω|·R ≤ |v| 的基元 (11530 / 22370) -> chunks_dmsplit_tr05,
          同 TIP 的挑選 (quota_library.py β0, r0.3, cap0.6, min_prog0.3), N4000, 3 個種子
  db-A*   GPU 主設定 (tip_s* 的搜尋參數) -> gpu_dbastar/tiptr05_s*[ _paper]/
  grid    沿用 grid_astar (BARN) / grid_astar_paper (原論文地圖) 的路線 (只有幾何, 轉角處 ω 很大, 交給 DDP)
  另外    db-A* 用原本 (可原地轉) 的 TIP 庫 tip_s0 的路線, 看庫不配合車型時 DDP 能不能補
  DDP     main_optimization 時間倍率搜尋 (同 gpu_dbastar_ddp.py), models_turn05 -> results/benchmarks/turn_radius/<cfg>/
用法: python3 turn_radius_compare.py search | ddp | analyze
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark as RB  # noqa: E402
from gpu_dbastar_ddp import TRAJOPT  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

WP = f'{_WS}/wafer_planner'
G = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/benchmarks/turn_radius'
ANA = f'{WP}/results/analysis/turn_radius'
MODELS = f'{WP}/data/models_turn05/'
R = 0.5
SETS = {'barn': (f'{WP}/data/envs/barn_test', ''), 'paper': (f'{WP}/data/envs/paper_maps', '_paper')}
TR = [f'tiptr05_s{s}' for s in (0, 1, 2)]
# (標籤, 粗路線資料夾 (不含 tag))
RUNS = [('grid A*', 'grid_astar')] + [(f'db-A* (s{s})', c) for s, c in enumerate(TR)] + [('db-A* (in-place lib)', 'tipc_b15n1k64_s0')]


def maps(st):
    return open(f'{SETS[st][0]}/maps.txt').read().split()


def search():
    for st, (envs, tag) in SETS.items():
        subprocess.run([sys.executable, 'gpu_dbastar_bench.py', '--configs', *TR, '--envs', envs, '--tag', tag,
                        '--timelimit', '60'], check=True, cwd=os.path.dirname(os.path.abspath(__file__)))


def ddp_one(job):
    st, src, m, core = job
    envs, tag = SETS[st]
    init = f'{G}/{src}{tag}/{m}_traj.yaml'
    d = f'{OUT}/{src}{tag}'
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(init) or os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    cmd = [f'{RB.BUILD}/main_optimization', '--env_file', f'{envs}/{m}.yaml', '--init_file', init,
           '--models_base_path', MODELS, '--results_file', f'{d}/{m}_opt.yaml'] + TRAJOPT
    RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 300)


def ddp():
    os.environ['DYNO_TURN_WEIGHT'] = '300'
    jobs = [(st, src, m) for st in SETS for _, src in RUNS for m in maps(st)]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        for i, _ in enumerate(ex.map(ddp_one, jobs)):
            if (i + 1) % 200 == 0:
                print(f'DDP {i + 1}/{len(jobs)}', flush=True)


def row(st, lab, src, m):
    tag = SETS[st][1]
    r = dict(set=st, alg=lab, map=m, coarse=0, feasible=0)
    f = f'{G}/{src}{tag}/{m}_result.yaml'
    if os.path.exists(f):
        c = yaml.load(open(f), Loader=yaml.CSafeLoader)
        r.update(coarse=int(bool(c.get('solved'))), search_ms=c.get('time_search'))
    t = f'{G}/{src}{tag}/{m}_traj.yaml'
    if r['coarse'] and os.path.exists(t):
        S = np.array(yaml.load(open(t), Loader=yaml.CSafeLoader)['states'], float)
        r['coarse_turn_viol'] = float(np.max(np.abs(S[:, 4]) - np.abs(S[:, 3]) / R))
    f = f'{OUT}/{src}{tag}/{m}_opt.yaml'
    if os.path.exists(f):
        o = yaml.load(open(f), Loader=yaml.CSafeLoader)
        if o.get('feasible'):
            X = o['result'][0] if o.get('result') else o
            S = np.array(X['states'], float)
            r.update(feasible=1, **quality(X['states'], X['actions']),
                     turn_viol=float(np.max(np.abs(S[:, 4]) - np.abs(S[:, 3]) / R)),
                     ddp_s=float((o.get('info') or {}).get('time_ddp_total', np.nan)) / 1000)
    return r


def analyze():
    from scipy.stats import binomtest, wilcoxon
    os.makedirs(ANA, exist_ok=True)
    D = pd.DataFrame([row(st, lab, src, m) for st in SETS for lab, src in RUNS for m in maps(st)])
    D.to_csv(f'{ANA}/runs.csv', index=False)
    out = [f'## Jackal without turning in place (|w| <= |v| / {R}), same time-search DDP\n']
    for st in SETS:
        d0 = D[D.set == st]
        T = {}
        for lab, _ in RUNS:
            d = d0[d0.alg == lab]
            f = d[d.feasible == 1]
            T[lab] = {'Coarse path found (%)': 100 * d.coarse.mean(), 'Feasible (%)': 100 * d.feasible.mean(),
                      'Trajectory duration, median (s)': f.cost.median(), 'Trajectory duration, mean (s)': f.cost.mean(),
                      'Path length (m)': f.length.median(), 'Dimensionless jerk': f.dimless.median(),
                      'Reversing (% of trajectories)': 100 * (f.reverse_m > 0.05).mean(),
                      'Max turn violation of output (rad/s)': f.turn_viol.max(),
                      'Coarse paths violating turn limit (%)': 100 * (d.coarse_turn_viol > 0.01).mean(),
                      'DDP time, median (s)': f.ddp_s.median()}
        out += [f'### {st} ({len(maps(st))} maps)\n', pd.DataFrame(T).round(3).to_markdown(), '']
        if st == 'barn':
            g = d0[d0.alg == 'grid A*'].set_index('map')
            pr = []
            for lab, _ in RUNS[1:]:
                b = d0[d0.alg == lab].set_index('map')
                both = (g.feasible == 1) & (b.feasible == 1)
                og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
                r = {'vs grid A*': lab, 'both feasible': int(both.sum()), 'only grid': og, 'only this': ob,
                     'McNemar p': binomtest(og, og + ob).pvalue if og + ob else 1.0}
                for k in ('cost', 'dimless', 'length'):
                    x, y = b.loc[both, k], g.loc[both, k]
                    r[f'{k} ratio, median'] = float((x / y).median())
                    r[f'{k} p'] = float(wilcoxon(x, y).pvalue) if (x != y).any() else 1.0
                pr.append(r)
            out += ['### barn, paired by map (this / grid A*)\n', pd.DataFrame(pr).set_index('vs grid A*').T.round(4).to_markdown(), '']
    open(f'{ANA}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'search': search, 'ddp': ddp, 'analyze': analyze}[sys.argv[1]]()
