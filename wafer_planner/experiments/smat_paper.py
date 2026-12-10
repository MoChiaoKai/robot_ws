#!/usr/bin/env python3
"""
SMAT2022 晶圓廠停靠任務 (40 個): 補上原論文的 db-A* / iDb-A* (12-09), 和 grid A* / 我的方法 (smat_compare.py) 用同一個 C0 DDP 比.
  前端    原論文設定, 同 paper_repro.py (已重現論文數字; Jackal 重調過 δ, N, LD-90 沿用):
            db-A*   δ 0.4, 2000 條, heuristic 0, branching 1000, 搜尋 30 s; 只取粗略路線 (沒解出的不算)
            iDb-A*  δ0 1.0, 200 條, 每輪 15 s, 最多 10 輪 / 5 個解, 總時間 120 s, 自己的 free-time DDP; 取最好的可行解
  車型    jackal = paper_repro 'acc1' (搜尋用 models_jackal_bw), ld90 = 'ld90s' (LD-90 外形與上限); 原論文流程的基元庫
  C0      ddp_c0_main.ARGS (build_release, 49 檔 + 接力 + noise 0), 模型同 smat_compare (data/models / data/models_ld90s)
  次數    每個任務 3 次 (原論文地圖是 10 次; SMAT 地圖 20–35 m, iDb-A* 每次可能用滿 120 s)
  表      grid A* / grid A* + turns / TIP db-A* (3 個選庫種子) 取自 results/analysis/smat/runs.csv (smat_compare.py analyze)
用法: python3 smat_paper.py search | ddp | analyze
輸出: results/benchmarks/smat_paper/<車型>/{dbastar,idbastar}/r<k>/, C0 結果 results/benchmarks/smat/<車型>/{db,idb}_r<k>/,
      表 results/analysis/smat/paper_methods.md, 每次的數字 paper_methods_runs.csv
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import queue
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))
import run_benchmark as RB  # noqa: E402
import ddp_c0_main as C0  # noqa: E402
import paper_repro as PR  # noqa: E402
import smat_compare as SC  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

WP = f'{_WS}/wafer_planner'
ENVS = SC.ENVS
OUT = f'{WP}/results/benchmarks/smat_paper'
C0OUT = SC.OUT
ANA = SC.ANA
TRIALS = 3
ROB = {'jackal': 'acc1', 'ld90': 'ld90s'}        # 本檔車型 -> paper_repro 的車型 (搜尋參數、基元庫)
L = yaml.CSafeLoader


def idb_best(f):
    if not os.path.exists(f):
        return None
    d = yaml.load(open(f), Loader=L)
    feas = [t for t in (d.get('trajs_opt') or []) if t.get('feasible')]
    return min(feas, key=lambda t: t['cost']) if feas else None


def search_one(rob, alg, m, k, core):
    R = PR.ROBOTS[ROB[rob]]
    d = f'{OUT}/{rob}/{alg}/r{k}'
    os.makedirs(d, exist_ok=True)
    base, env = f'{d}/{m}', f'{ENVS}/{m}.yaml'
    if os.path.exists(base + '_result.yaml'):
        return
    if alg == 'idbastar':
        cmd = [f'{PR.BUILD}/main_idbastar', '--env_file', env, '--motionsFile', R['lib'], '--models_base_path', R['models'],
               '--results_file', base + '_result.yaml'] + PR.idb_args(ROB[rob])
        RB.run_cmd(cmd, base + '.log', core, PR.TL + 300)
    else:
        cmd = [f'{PR.BUILD}/main_dbastar', '--env_file', env, '--motionsFile', R['lib'], '--models_base_path', R['models'],
               '--outFile', base + '_traj.yaml', '--results_file', base + '_result.yaml'] + PR.db_args(ROB[rob])
        RB.run_cmd(cmd, base + '.log', core, 120)


def search():
    q = queue.Queue()
    for alg in ('idbastar', 'dbastar'):                 # 久的先排
        for k in range(TRIALS):
            for rob in ROB:
                for m in SC.maps():
                    q.put((rob, alg, m, k))

    def worker(core):
        while True:
            try:
                a = q.get_nowait()
            except queue.Empty:
                return
            search_one(*a, core)
            print(f'[core {core}] {a} ({q.qsize()} left)', flush=True)

    with ThreadPoolExecutor(10) as ex:
        list(ex.map(worker, range(10)))


def sources(rob):
    """(方法, 次數, 任務, 起始軌跡或 None, 前端時間 s, C0 輸出名稱)"""
    for k in range(TRIALS):
        for m in SC.maps():
            f = f'{OUT}/{rob}/dbastar/r{k}/{m}_result.yaml'
            r = yaml.load(open(f), Loader=L) if os.path.exists(f) else {}
            yield 'db-A*', k, m, f'{OUT}/{rob}/dbastar/r{k}/{m}_traj.yaml' if r.get('solved') else None, \
                (r.get('time_search') or np.nan) / 1000, f'db_r{k}'
            t = idb_best(f'{OUT}/{rob}/idbastar/r{k}/{m}_result.yaml')
            init = None
            if t is not None:
                init = f'{OUT}/{rob}/idb_init/r{k}/{m}_traj.yaml'
                os.makedirs(os.path.dirname(init), exist_ok=True)
                if not os.path.exists(init):
                    yaml.safe_dump(dict(states=t['states'], actions=t['actions']), open(init, 'w'), default_flow_style=None)
            yield 'iDb-A*', k, m, init, t['time_stamp'] / 1000 if t else np.nan, f'idb_r{k}'


def ddp_one(a):
    rob, m, init, name, core = a
    d = f'{C0OUT}/{rob}/{name}'
    os.makedirs(d, exist_ok=True)
    if init is None or os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    cmd = [f'{C0.BUILD}/main_optimization', '--env_file', f'{ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', SC.ROB[rob]['models'], '--results_file', f'{d}/{m}_opt.yaml'] + C0.ARGS
    wall, st = RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 900)
    open(f'{d}/{m}_ddp_wall.txt', 'w').write(f'{wall:.4f} {st}\n')


def ddp():
    jobs = [(rob, m, init, name) for rob in ROB for _, _, m, init, _, name in sources(rob)]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(ddp_one, jobs))


def analyze():
    from scipy.stats import wilcoxon
    rows = []
    for rob in ROB:
        for alg, k, m, init, ft, name in sources(rob):
            r = dict(robot=rob, alg=alg, k=k, map=m, cat=m.split('_')[1], coarse=int(init is not None), feasible=0, search_s=ft)
            o = f'{C0OUT}/{rob}/{name}/{m}_opt.yaml'
            if init is not None and os.path.exists(o):
                d = yaml.load(open(o), Loader=L)
                w = f'{C0OUT}/{rob}/{name}/{m}_ddp_wall.txt'
                r['ddp_s'] = float(open(w).read().split()[0]) if os.path.exists(w) else np.nan
                if d.get('feasible'):
                    X = d['result'][0] if d.get('result') else d
                    r.update(feasible=1, **quality(X['states'], X['actions']))
            rows.append(r)
    P = pd.DataFrame(rows)
    P['total_s'] = P.search_s + P.ddp_s
    os.makedirs(ANA, exist_ok=True)
    P.to_csv(f'{ANA}/paper_methods_runs.csv', index=False)
    S = pd.read_csv(f'{ANA}/runs.csv')                         # grid / TIP (smat_compare.py analyze)
    S['k'] = 0
    S.loc[S.alg.str.startswith('TIP'), 'k'] = S.alg.str.extract(r's(\d)')[0].astype(float)
    S.loc[S.alg.str.startswith('TIP'), 'alg'] = 'TIP db-A* (mine)'
    D = pd.concat([S, P], ignore_index=True)
    order = ['grid A*', 'grid A* + turns', 'db-A*', 'iDb-A*', 'TIP db-A* (mine)']
    out = [f'# SMAT2022 fab docking tasks (40), grid A* / paper db-A* / paper iDb-A* / my method, same C0 DDP\n',
           f'db-A* / iDb-A*: paper settings (paper_repro.py), {TRIALS} trials per task; TIP: 3 library seeds; grid: deterministic. '
           'Success = feasible after C0, over all runs. Medians over feasible runs. Paired ratios = this / grid A* on tasks where both are '
           'feasible (each run paired with the grid result of the same task), geo-mean.\n']
    for rob in ROB:
        R = D[D.robot == rob]
        g = R[R.alg == 'grid A*'].set_index('map')
        T = {}
        for alg in order:
            d = R[R.alg == alg]
            f = d[d.feasible == 1]
            row = {'runs': len(d), 'success (%)': 100 * d.feasible.mean(),
                   'tasks solved ≥1 run': f'{d.groupby("map").feasible.max().sum()}/40',
                   'duration (s)': f.cost.median(), 'length (m)': f.length.median(), 'jerk lin': f.jerk_lin.median(),
                   'jerk ang': f.jerk_ang.median(), 'dimless jerk': f.dimless.median(),
                   'reversing > 0.05 m (%)': 100 * (f.reverse_m > 0.05).mean(),
                   'front-end (s)': d.search_s.median(), 'total (s)': f.total_s.median()}
            if alg != 'grid A*':
                j = f.join(g[g.feasible == 1][['cost', 'dimless', 'jerk_lin', 'jerk_ang']], on='map', rsuffix='_g', how='inner')
                for q in ('cost', 'dimless'):
                    row[f'{q} / grid'] = float(np.exp(np.log(j[q] / j[q + '_g']).mean())) if len(j) else np.nan
                row['p (cost)'] = float(wilcoxon(j.cost, j.cost_g).pvalue) if len(j) > 5 and (j.cost != j.cost_g).any() else np.nan
            T[alg] = row
        out += [f'## {rob}\n', pd.DataFrame(T).round(3).to_markdown(), '']
    open(f'{ANA}/paper_methods.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'search': search, 'ddp': ddp, 'analyze': analyze}[sys.argv[1]]()
