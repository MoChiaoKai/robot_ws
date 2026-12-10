#!/usr/bin/env python3
"""
BARN 260 重跑 12-03 的原論文基準 (paper_baselines_barn.py), 改用修好的 dynoplan (12-04).
  和 12-03 的差別
    執行檔  third_party/dynoplan/build_release (-O3; 12-03 用的 build 是 -O0)
    車型    data/models_jackal_bw (Jackal 原車型 + DDP 的 v, ω 上下限懲罰 bound_weight 200; 12-03 沒有懲罰)
            dynobench jackal 的航向範圍檢查拿掉 (同 upstream), 不會再因 -π-ε 中止
    參數    db-A* δ0.4 N2000, iDb-A* δ0 1.0 N0 200 = 12-04 在 3 張原論文地圖上依論文方法重調的 Jackal 值
            (paper_repro.py tune), 其餘同 12-03 (heuristic 0, free-time DDP solver_id 1, iDb 120 s, db 30 s)
  方法      db-A* / iDb-A* (paper_split 10000 條, 論文流程的 Jackal 庫) / grid A* + 同一個 free-time DDP
            grid 兩種: grid_astar (12-03 的路線, 速度排到 v, ω 上限) 與 grid90 (速度排到上限的 90%;
            原論文 bugtrap 上 100% 的路線差 0.023 超出上限而失敗)
用法: python3 paper_repro_barn.py grid90 | run | analyze [jackal|acc10]
輸出: results/benchmarks/paper_repro/barn/{dbastar,idbastar,grid,grid90}, results/analysis/paper_repro/barn_tables.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))
import run_benchmark as RB  # noqa: E402
import paper_baselines_barn as PB  # noqa: E402
from paper_repro import set_arg  # noqa: E402

WP = f'{_WS}/wafer_planner'
# 車型: 第二個參數, jackal (預設, 12-04 第一次重跑) 或 acc10 (12-05, 加速度/角加速度 1/10, 其餘同)
ROBOT = sys.argv[2] if len(sys.argv) > 2 else 'jackal'
import paper_repro as PR  # noqa: E402
RB.BUILD = f'{_WS}/third_party/dynoplan/build_release'
RB.MODELS = PR.ROBOTS[ROBOT]['models']
PB.LIB = PR.ROBOTS[ROBOT]['lib']
PB.DB = PR.db_args(ROBOT)
PB.IDB = PR.idb_args(ROBOT)
ACC = PR.ROBOTS[ROBOT].get('acc', 1)
SUF = '' if ROBOT == 'jackal' else f'_{ROBOT}'
OUT = f'{WP}/results/benchmarks/paper_repro/barn{SUF}'
G90 = f'{OUT}/grid90_coarse'
ANA = f'{WP}/results/analysis/paper_repro'


def g90_one(m):
    import torch
    torch.set_num_threads(1)
    import mppi_refine
    from fab_skeleton_ablation import build_grid
    import fab_skeleton_ablation as FS
    mppi_refine.V_MAX, mppi_refine.W_MAX = 0.9 * 2.0, 0.9 * 4.0
    if 'r_grid' in PR.ROBOTS[ROBOT]:                       # ld90s: 車體較大的 grid 半徑
        FS.R_INSCRIBED, FS.R_CENTER = PR.ROBOTS[ROBOT]['r_grid']
    L = PR.ROBOTS[ROBOT].get('lim')
    if L:                                                   # 12-05 ld90: 速度、角速度、加速度都排到該車型上限的 90%
        mppi_refine.V_MAX, mppi_refine.W_MAX, FS.A_LIM = 0.9 * L['v'], 0.9 * L['w'], 0.9 * L['a']
    elif ACC != 1:                                            # 低加速度車型: 速度曲線加速度也排到上限的 90%
        FS.A_LIM = 0.9 * 4.905 / ACC
    c = build_grid(m)
    res = dict(solved=c is not None, time_search=(c['t_astar_s'] * 1000 if c else np.nan))
    if c:
        S = np.asarray(c['states'], float)
        A = np.diff(S[:, 3:5], axis=0) / 0.1
        yaml.safe_dump(dict(states=S.round(6).tolist(), actions=A.round(6).tolist()), open(f'{G90}/{m}_traj.yaml', 'w'),
                       default_flow_style=None)
    yaml.safe_dump(res, open(f'{G90}/{m}_result.yaml', 'w'))
    return m, res['solved']


def grid90():
    os.makedirs(G90, exist_ok=True)
    with Pool(10) as p:
        n = sum(ok for _, ok in p.imap_unordered(g90_one, PB.MAPS))
    print('grid90 coarse', n, '/', len(PB.MAPS))


def run():
    PB.OUT = OUT
    # 12-05 因素實驗只跑 iDb-A* (jackal_d05) 或 iDb-A* + grid90 (rev05)
    algs = {'jackal': ['idbastar', 'dbastar', 'grid'], 'jackal_d05': ['idbastar'], 'rev05': ['idbastar']}.get(ROBOT, ['idbastar', 'dbastar'])
    PB.run(algs, PB.MAPS, 10)
    if ROBOT == 'jackal_d05':
        return
    PB.OUT, PB.GRID = f'{OUT}/g90', G90                     # grid90 的 DDP 放在 g90/grid/
    PB.run(['grid'], PB.MAPS, 10)


def analyze():
    from scipy.stats import binomtest, wilcoxon
    PB.OUT, PB.ANA = OUT, f'{ANA}/barn{SUF}'
    if ROBOT != 'jackal':                                  # 沒有 100% grid: 讓 PB.analyze 的 grid 列指向 grid90
        PB.GRID = G90
        os.makedirs(f'{OUT}/grid', exist_ok=True)
        for m in PB.MAPS:
            f = f'{OUT}/g90/grid/{m}_opt.yaml'
            if os.path.exists(f) and not os.path.exists(f'{OUT}/grid/{m}_opt.yaml'):
                os.symlink(f, f'{OUT}/grid/{m}_opt.yaml')
    PB.analyze()
    # grid90 + 和 iDb-A* (best) / grid90 的配對
    D = pd.read_csv(f'{ANA}/barn{SUF}/runs.csv')
    if ROBOT != 'jackal':
        D = D[D.alg != 'grid A*']
    rows = []
    for m in PB.MAPS:
        g = RB.load_yaml(f'{G90}/{m}_result.yaml')
        r = dict(alg='grid A* (90% speed)', map=m, coarse=int(bool(g['solved'])), **PB.opt_row(f'{OUT}/g90/grid/{m}_opt.yaml'))
        r['t_s'] = g['time_search'] / 1000 + r.get('ddp_s', np.nan)
        rows.append(r)
    D = pd.concat([D, pd.DataFrame(rows)], ignore_index=True)
    D.to_csv(f'{ANA}/barn{SUF}_runs.csv', index=False)
    T = {}
    for a, d in D.groupby('alg', sort=False):
        f = d[d.feasible == 1]
        T[a] = {'Coarse path found (%)': 100 * d.coarse.mean(), 'Feasible (%)': 100 * d.feasible.mean(),
                'Trajectory duration, median (s)': f.cost.median(), 'Trajectory duration, mean (s)': f.cost.mean(),
                'Dimensionless jerk, median': f.dimless.median(), 'Reversing (% of trajectories)': 100 * (f.reverse_m > 0.05).mean(),
                'Reversing distance, mean (m)': f.reverse_m.mean(),
                'Computation time, median (s)': f.t_s.median(), 'Computation time, p90 (s)': f.t_s.quantile(.9)}
    out = [f'## BARN 260, robot {ROBOT} (acc / {ACC}), paper baselines with fixed dynoplan (-O3, v/w bound penalty, no yaw abort),',
           f'tuned db-A* {PR.tuned(ROBOT, "dbastar")} / iDb-A* {PR.tuned(ROBOT, "idbastar")} (delta, N), same free-time DDP\n',
           pd.DataFrame(T).round(3).to_markdown(), '']
    pr = []
    for ref in (('grid A*', 'grid A* (90% speed)') if ROBOT == 'jackal' else ('grid A* (90% speed)',)):
        g = D[D.alg == ref].set_index('map')
        for a in ('db-A*', 'iDb-A* (first)', 'iDb-A* (best)'):
            b = D[D.alg == a].set_index('map')
            both = (g.feasible == 1) & (b.feasible == 1)
            og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
            r = {'pair': f'{a} / {ref}', 'both feasible': int(both.sum()), f'only {ref}': og, 'only this': ob,
                 'McNemar p': binomtest(og, og + ob).pvalue if og + ob else 1.0}
            for k in ('cost', 'dimless'):
                x, y = b.loc[both, k], g.loc[both, k]
                r[f'{k} ratio, median'] = float((x / y).median())
                r[f'{k} ratio, geo-mean'] = float(np.exp(np.log(x / y).mean()))
                r[f'{k} p'] = float(wilcoxon(x, y).pvalue) if (x != y).any() else 1.0
            rg, rb = (g.reverse_m > 0.05)[both], (b.reverse_m > 0.05)[both]
            r['reversing only ref / only this'] = f'{int((rg & ~rb).sum())} / {int((rb & ~rg).sum())}'
            r = {('only ref' if k.startswith('only grid') else k): v for k, v in r.items()}
            pr.append(r)
    out += ['## Paired by map (this / reference)\n', pd.DataFrame(pr).set_index('pair').T.round(4).to_markdown(), '']
    open(f'{ANA}/barn{SUF}_tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'grid90': grid90, 'run': run, 'analyze': analyze}[sys.argv[1]]()
