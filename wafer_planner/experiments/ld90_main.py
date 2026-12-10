#!/usr/bin/env python3
"""
我的方法 (TIP + GPU db-A* + 時間搜尋 DDP) 換成 Omron LD-90 車型, BARN 260 (12-06).
  車型    data/models_ld90s (LD-90 外形 0.698 x 0.50, v -0.21..1.35, ω 3.14, a 1.0, α 6.28, bound_weight 200)
  基元庫  TIP 整套用 LD-90 重做: 訓練地圖解 (offline/distmatch/train_solutions.py, DM_MODELS=models_ld90s,
          db-A* 用 paper_ld90 庫前 3000 條) -> data/training_ld90s (32/40 可行)
          -> generate_distmatch_primitives.sh (DM_TYPE=dmsplit_ld90s, POLICY split) -> quota_library.py β0 r0.3 cap0.6 min_prog0.3
          -> tip_ld90s(_s1/_s2), N4000
  db-A*   GPU 主設定 (gpu_dbastar_bench.py tipld90s_s*), 3 個選庫種子
  grid    paper_repro/barn_ld90s/grid90_coarse (LD-90 半徑膨脹, 速度排到 LD-90 上限的 90%)
  DDP     兩者相同: dynoplan build_release main_optimization 時間倍率搜尋 (tsearch 0.4-2.0, 同 gpu_dbastar_ddp.py)
  參考    原論文 iDb-A* / db-A* / grid + free-time DDP (results/analysis/paper_repro/barn_ld90s_runs.csv)
  12-06    有退路的截斷 tipld90s_fb_s* (原本 top-K 在 LD-90 起點全部撞到 -> EMPTY_QUEUE)
用法: python3 ld90_main.py search | ddp | analyze
輸出: results/benchmarks/ld90_main/<來源>/, results/analysis/ld90_main/{runs.csv,tables.md}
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
RB.BUILD = f'{_WS}/third_party/dynoplan/build_release'
G = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/benchmarks/ld90_main'
ANA = f'{WP}/results/analysis/ld90_main'
ENVS = f'{WP}/data/envs/barn_test'
MAPS = open(f'{ENVS}/maps.txt').read().split()
MODELS = f'{WP}/data/models_ld90s/'
TIP = [f'tipld90s_s{s}' for s in (0, 1, 2)]
GRID = f'{WP}/results/benchmarks/paper_repro/barn_ld90s/grid90_coarse'
# (標籤, 輸出資料夾名, 粗路線資料夾)
TIPFB = [f'tipld90s_fb_s{s}' for s in (0, 1, 2)]   # 12-06 有退路的截斷 (--topk_fallback 1)
SRC = [('grid A*', 'grid', GRID)] + [(f'TIP db-A* (s{s})', c, f'{G}/{c}') for s, c in enumerate(TIP)] + \
      [(f'TIP db-A* fallback (s{s})', c, f'{G}/{c}') for s, c in enumerate(TIPFB)]


def search():
    subprocess.run([sys.executable, 'gpu_dbastar_bench.py', '--configs', *TIP, *TIPFB, '--envs', ENVS],
                   check=True, cwd=os.path.dirname(os.path.abspath(__file__)))


def ddp_one(job):
    name, coarse, m, core = job
    d = f'{OUT}/{name}'
    init = f'{coarse}/{m}_traj.yaml'
    if not os.path.exists(init) or os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    cmd = [f'{RB.BUILD}/main_optimization', '--env_file', f'{ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', MODELS, '--results_file', f'{d}/{m}_opt.yaml'] + TRAJOPT
    wall, st = RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 300)
    open(f'{d}/{m}_ddp_wall.txt', 'w').write(f'{wall:.4f} {st}\n')


def ddp():
    for _, name, _ in SRC:
        os.makedirs(f'{OUT}/{name}', exist_ok=True)
    jobs = [(name, c, m) for _, name, c in SRC for m in MAPS]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        for i, _ in enumerate(ex.map(ddp_one, jobs)):
            if (i + 1) % 200 == 0:
                print(f'DDP {i + 1}/{len(jobs)}', flush=True)


def row(lab, name, coarse, m):
    r = dict(alg=lab, map=m, coarse=0, feasible=0)
    f = f'{coarse}/{m}_result.yaml'
    if os.path.exists(f):
        c = yaml.load(open(f), Loader=yaml.CSafeLoader)
        r.update(coarse=int(bool(c.get('solved'))), search_s=(c.get('time_search') or np.nan) / 1000)
    o = f'{OUT}/{name}/{m}_opt.yaml'
    if os.path.exists(o):
        w = f'{OUT}/{name}/{m}_ddp_wall.txt'
        r['ddp_s'] = float(open(w).read().split()[0]) if os.path.exists(w) else np.nan
        d = yaml.load(open(o), Loader=yaml.CSafeLoader)
        if d.get('feasible'):
            X = d['result'][0] if d.get('result') else d
            r.update(feasible=1, **quality(X['states'], X['actions']))
    r['t_s'] = r.get('search_s', np.nan) + r.get('ddp_s', np.nan)
    return r


def analyze():
    from scipy.stats import binomtest, wilcoxon
    os.makedirs(ANA, exist_ok=True)
    D = pd.DataFrame([row(lab, name, c, m) for lab, name, c in SRC for m in MAPS])
    P = pd.read_csv(f'{WP}/results/analysis/paper_repro/barn_ld90s_runs.csv')     # 原論文方法 + free-time DDP
    P['alg'] = P.alg.map({'iDb-A* (first)': 'paper iDb-A* (first), free-time DDP', 'iDb-A* (best)': 'paper iDb-A* (best), free-time DDP',
                          'db-A*': 'paper db-A*, free-time DDP', 'grid A* (90% speed)': 'grid A*, free-time DDP'})
    D = pd.concat([D, P[P.alg.notna()]], ignore_index=True)
    D.to_csv(f'{ANA}/runs.csv', index=False)
    order = ['grid A*'] + [f'TIP db-A* (s{s})' for s in range(3)] + [f'TIP db-A* fallback (s{s})' for s in range(3)] + \
            ['grid A*, free-time DDP', 'paper db-A*, free-time DDP', 'paper iDb-A* (first), free-time DDP', 'paper iDb-A* (best), free-time DDP']
    T = {}
    for a in order:
        d = D[D.alg == a]
        f = d[d.feasible == 1]
        T[a] = {'Coarse path found (%)': 100 * d.coarse.mean(), 'Feasible (%)': 100 * d.feasible.mean(),
                'Duration, median (s)': f.cost.median(), 'Duration, mean (s)': f.cost.mean(),
                'Path length, median (m)': f.length.median(), 'Jerk RMS linear, median': f.jerk_lin.median(),
                'Jerk RMS angular, median': f.jerk_ang.median(), 'Dimensionless jerk, median': f.dimless.median(),
                'Reversing (% traj)': 100 * (f.reverse_m > 0.05).mean(),
                'Computation time, median (s)': f.t_s.median(), 'Computation time, p90 (s)': f.t_s.quantile(.9)}
    out = ['## Omron LD-90 (0.698 x 0.50 m, v -0.21..1.35, ω 3.14, a 1.0, α 6.28), BARN 260\n',
           'grid A* and TIP db-A* (my method) share the same time-search DDP (tsearch 0.4-2.0); '
           'last four columns = 12-05 paper-baseline runs with free-time DDP (reference).\n',
           pd.DataFrame(T).round(3).to_markdown(), '']
    pr = []
    for ref in ('grid A*', 'paper iDb-A* (best), free-time DDP', 'grid A*, free-time DDP'):
        g = D[D.alg == ref].set_index('map')
        for a in [f'TIP db-A* (s{s})' for s in range(3)] + [f'TIP db-A* fallback (s{s})' for s in range(3)]:
            b = D[D.alg == a].set_index('map')
            both = (g.feasible == 1) & (b.feasible == 1)
            og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
            r = {'pair': f'{a} / {ref}', 'both feasible': int(both.sum()), 'only ref': og, 'only TIP': ob,
                 'McNemar p': binomtest(og, og + ob).pvalue if og + ob else 1.0}
            for k in ('cost', 'jerk_lin', 'jerk_ang', 'dimless', 'length'):
                x, y = b.loc[both, k], g.loc[both, k]
                r[f'{k} ratio, median'] = float((x / y).median())
                r[f'{k} ratio, geo-mean'] = float(np.exp(np.log(x / y).mean()))
                r[f'{k} p'] = float(wilcoxon(x, y).pvalue) if (x != y).any() else 1.0
            rg, rb = (g.reverse_m > 0.05)[both], (b.reverse_m > 0.05)[both]
            r['reversing only ref / only TIP'] = f'{int((rg & ~rb).sum())} / {int((rb & ~rg).sum())}'
            pr.append(r)
    out += ['## Paired by map (TIP db-A* seed / reference)\n', pd.DataFrame(pr).set_index('pair').T.round(4).to_markdown(), '']
    open(f'{ANA}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'search': search, 'ddp': ddp, 'analyze': analyze}[sys.argv[1]]()
