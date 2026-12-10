#!/usr/bin/env python3
"""
SMAT2022 fab 停靠任務: grid A* vs 我的方法 (TIP db-A*), Jackal 與 LD-90, 同一個 C0 DDP (12-07).
  地圖    tools/smat_to_env.py: SMAT2022 HVLM 機台佈局, 照原資料不加牆; load port 到 load port, 三類
          (aisle 同走道 / adjacent 相鄰走道 / corridor 跨主走廊). 每類從候選池依序挑 grid A* 兩台車都有路的前幾個:
          aisle 14 + adjacent 13 + corridor 13 = 40 個任務 -> data/envs/smat/<任務>.yaml, maps.txt.
  grid    fab_skeleton_ablation.build_grid, 速度/角速度/加速度排到該車上限的 90% (同 paper_repro 的 grid90 規則).
            grid        路線本身 (BARN 主比較的做法), 頭尾航向由 DDP 自己對上
            grid+turns  頭尾補原地旋轉, 起終點航向對上停靠方向 (paper_maps_compare.add_turns; 原論文地圖的做法)
          LD-90 用自己的半徑 (0.25 / 0.21) 與上限 (v 1.35, ω 3.14, a 1.0, α 6.28).
          注意: paper_repro.grid('ld90s') 走的是 'acc' 分支, 用了 Jackal 的半徑和速度 (原論文地圖 LD-90 的 grid 列受影響); 這裡改正.
  TIP     gpu_dbastar_bench.py tipfb_s{0,1,2} (Jackal) / tipld90s_fb_s{0,1,2} (LD-90), 搜尋上限 60 s, 基元庫都是 BARN 訓練的.
  DDP     C0 = ddp_c0_main.ARGS (build_release, 49 檔 + 接力 + noise 0), 模型 data/models / data/models_ld90s.
  matched 同時長比 jerk (同 matched_duration.py sym2): 每個任務 TIP 與 grid A* (不補旋轉) 都可行時, T* = max(T_grid, T_TIP),
          兩者都從自己的 C0 輸出在 T* 重新最佳化一次 (倍率 (n-0.01)/N, 只試一個倍率, noise 0), 再比 jerk.
用法: python3 smat_compare.py envs | grid [車型 ...] | search [車型 ...] | ddp | analyze | matched run|analyze
輸出: results/benchmarks/smat/<車型>/<來源>/, results/analysis/smat/{runs.csv,tables.md}
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))
import run_benchmark as RB  # noqa: E402
import ddp_c0_main as C0  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

WP = f'{_WS}/wafer_planner'
ENVS = f'{WP}/data/envs/smat'
POOL = f'{ENVS}/pool'
N_CAT = {'aisle': 14, 'adjacent': 13, 'corridor': 13}
G = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/benchmarks/smat'
ANA = f'{WP}/results/analysis/smat'
ROB = {'jackal': dict(models=f'{WP}/data/models/', r=None, lim=dict(v=2.0, w=4.0, a=4.905, aw=8.0), turn_w=1.5,
                      tip='tipfb_s{}'),
       'ld90': dict(models=f'{WP}/data/models_ld90s/', r=(0.25, 0.21), lim=dict(v=1.35, w=3.1416, a=1.0, aw=6.2832), turn_w=1.5,
                    tip='tipld90s_fb_s{}'),
       # 12-08 速度上限 0.9 m/s 敏感度測試 (只用在 ddp_jerk.py --bench smat_v09; analyze 不含)
       'ld90v09': dict(models=f'{WP}/data/models_ld90v09/', r=(0.25, 0.21), lim=dict(v=0.9, w=3.1416, a=1.0, aw=6.2832), turn_w=1.5,
                       tip='tipld90v09_fb_s{}')}
MAIN_ROB = ('jackal', 'ld90')
L = yaml.CSafeLoader


def maps():
    return open(f'{ENVS}/maps.txt').read().split()


def setup(rob, envs):
    """build_grid 的全域設定: 該車的半徑與 90% 上限."""
    import torch
    torch.set_num_threads(1)
    import fab_skeleton_ablation as FS
    import mppi_refine
    import paper_maps_compare as PM
    R = ROB[rob]
    if R['r']:
        FS.R_INSCRIBED, FS.R_CENTER = R['r']
    m = R['lim']
    mppi_refine.V_MAX, mppi_refine.W_MAX, FS.A_LIM = 0.9 * m['v'], 0.9 * m['w'], 0.9 * m['a']
    PM.turn.__defaults__ = (min(R['turn_w'], 0.9 * m['w']), 0.9 * m['aw'], 0.1)
    mppi_refine.env_file = lambda e: f'{envs}/{e}.yaml'


def reach(a):
    rob, m = a
    setup(rob, POOL)
    from fab_skeleton_ablation import build_grid
    return m, build_grid(m) is not None


def envs():
    idx = pd.read_csv(f'{POOL}/index.csv')
    with Pool(10) as p:
        ok = dict(p.map(reach, [('ld90', m) for m in idx['map']]))
    names = []
    for cat, n in N_CAT.items():
        c = [m for m in idx[idx.cat == cat]['map'] if ok[m]][:n]
        print(cat, len(c), '/', n, 'unreachable skipped:', [m for m in idx[idx.cat == cat]['map'] if not ok[m]])
        names += c
    for m in names:
        shutil.copy(f'{POOL}/{m}.yaml', f'{ENVS}/{m}.yaml')
    open(f'{ENVS}/maps.txt', 'w').write('\n'.join(names) + '\n')
    print(len(names), 'tasks')


def grid_one(a):
    rob, m = a
    import time
    setup(rob, ENVS)
    from fab_skeleton_ablation import build_grid
    from paper_maps_compare import add_turns
    e = yaml.safe_load(open(f'{ENVS}/{m}.yaml'))['robots'][0]
    t0 = time.time()
    c = build_grid(m)
    t = (time.time() - t0) * 1000
    for v in ('grid', 'grid_turns'):
        d = f'{OUT}/{rob}/{v}_coarse'
        res = dict(solved=c is not None, time_search=t if c else np.nan)
        if c:
            S = np.asarray(c['states'], float)
            if v == 'grid_turns':
                S = add_turns(S, e['start'][2], e['goal'][2])
            else:                                  # 航向連續, 整條平移 2kπ 放進 [-π, π] (同 dock_bay_compare.grid)
                th = np.unwrap(S[:, 2])
                k = min(range(-3, 4), key=lambda k: np.clip(np.abs(th + 2 * np.pi * k) - np.pi, 0, None).sum())
                S[:, 2] = np.clip(th + 2 * np.pi * k, -np.pi + 1e-5, np.pi - 1e-5)
            A = np.diff(S[:, 3:5], axis=0) / 0.1
            yaml.safe_dump(dict(states=S.round(6).tolist(), actions=A.round(6).tolist()), open(f'{d}/{m}_traj.yaml', 'w'),
                           default_flow_style=None)
        yaml.safe_dump(res, open(f'{d}/{m}_result.yaml', 'w'))
    return rob, m, c is not None


def grid():
    robs = sys.argv[2:] or MAIN_ROB
    for rob in robs:
        for v in ('grid', 'grid_turns'):
            os.makedirs(f'{OUT}/{rob}/{v}_coarse', exist_ok=True)
    with Pool(10) as p:
        R = p.map(grid_one, [(rob, m) for rob in robs for m in maps()])
    print({rob: sum(ok for r, _, ok in R if r == rob) for rob in robs}, '/', len(maps()))


def search():
    cfgs = [ROB[r]['tip'].format(s) for r in (sys.argv[2:] or MAIN_ROB) for s in range(3)]
    subprocess.run([sys.executable, 'gpu_dbastar_bench.py', '--configs', *cfgs, '--envs', ENVS, '--tag', '_smat',
                    '--timelimit', '60'], check=True, cwd=os.path.dirname(os.path.abspath(__file__)))


def sources(rob):
    """(標籤, 輸出名稱, 粗路線資料夾)"""
    yield 'grid A*', 'grid', f'{OUT}/{rob}/grid_coarse'
    yield 'grid A* + turns', 'grid_turns', f'{OUT}/{rob}/grid_turns_coarse'
    for s in range(3):
        yield f'TIP db-A* (s{s})', f'tip_s{s}', f'{G}/{ROB[rob]["tip"].format(s)}_smat'


def ddp_one(a):
    rob, name, coarse, m, core = a
    d = f'{OUT}/{rob}/{name}'
    init = f'{coarse}/{m}_traj.yaml'
    r = f'{coarse}/{m}_result.yaml'
    if not os.path.exists(init) or os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    if os.path.exists(r) and not yaml.load(open(r), Loader=L).get('solved'):     # 沒解出來的搜尋也會留下半截路線
        return
    cmd = [f'{C0.BUILD}/main_optimization', '--env_file', f'{ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', ROB[rob]['models'], '--results_file', f'{d}/{m}_opt.yaml'] + C0.ARGS
    wall, st = RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 900)
    open(f'{d}/{m}_ddp_wall.txt', 'w').write(f'{wall:.4f} {st}\n')


def ddp():
    jobs = []
    for rob in MAIN_ROB:
        for _, name, coarse in sources(rob):
            os.makedirs(f'{OUT}/{rob}/{name}', exist_ok=True)
            jobs += [(rob, name, coarse, m) for m in maps()]
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(ddp_one, jobs))


def row(a):
    rob, lab, name, coarse, m = a
    r = dict(robot=rob, alg=lab, map=m, cat=m.split('_')[1], coarse=0, feasible=0)
    f = f'{coarse}/{m}_result.yaml'
    if os.path.exists(f):
        c = yaml.load(open(f), Loader=L)
        r.update(coarse=int(bool(c.get('solved'))), search_s=(c.get('time_search') or np.nan) / 1000)
    o = f'{OUT}/{rob}/{name}/{m}_opt.yaml'
    if r['coarse'] and os.path.exists(o):
        d = yaml.load(open(o), Loader=L)
        if d.get('feasible'):
            X = d['result'][0] if d.get('result') else d
            r.update(feasible=1, **quality(X['states'], X['actions']))
    w = f'{OUT}/{rob}/{name}/{m}_ddp_wall.txt'
    r['ddp_s'] = float(open(w).read().split()[0]) if os.path.exists(w) and r['coarse'] else np.nan
    return r


def analyze():
    from scipy.stats import binomtest, wilcoxon
    os.makedirs(ANA, exist_ok=True)
    with Pool(8) as p:
        D = pd.DataFrame(p.map(row, [(rob, lab, name, coarse, m) for rob in MAIN_ROB for lab, name, coarse in sources(rob) for m in maps()]))
    D['total_s'] = D.search_s + D.ddp_s
    D.to_csv(f'{ANA}/runs.csv', index=False)
    out = [f'# SMAT2022 fab docking tasks ({len(maps())}: ' + ', '.join(f'{c} {n}' for c, n in N_CAT.items()) +
           '), all front ends through the same C0 DDP\n']
    for rob in MAIN_ROB:
        R = D[D.robot == rob]
        T = {}
        for lab in R.alg.unique():
            d = R[R.alg == lab]
            f = d[d.feasible == 1]
            T[lab] = {'Coarse path found': f'{d.coarse.sum()}/{len(d)}', 'Feasible': f'{d.feasible.sum()}/{len(d)}',
                      **{f'Feasible, {c}': f'{d[d.cat == c].feasible.sum()}/{(d.cat == c).sum()}' for c in N_CAT},
                      'Duration, median (s)': f.cost.median(), 'Length, median (m)': f.length.median(),
                      'Jerk RMS linear, median': f.jerk_lin.median(), 'Jerk RMS angular, median': f.jerk_ang.median(),
                      'Dimensionless jerk, median': f.dimless.median(), 'Reversing > 0.05 m (% traj)': 100 * (f.reverse_m > 0.05).mean(),
                      'Reversing, median (m)': f.reverse_m.median(),
                      'Front-end time, median (s)': d.search_s.median(), 'DDP time, median (s)': d.ddp_s.median(),
                      'Total time, median (s)': f.total_s.median()}
        out += [f'## {rob}\n', pd.DataFrame(T).round(3).to_markdown(), '']
        pr = []
        for base in ('grid A*', 'grid A* + turns'):
            g = R[R.alg == base].set_index('map')
            for lab in [a for a in R.alg.unique() if a.startswith('TIP')]:
                b = R[R.alg == lab].set_index('map')
                both = (g.feasible == 1) & (b.feasible == 1)
                og, ob = int(((g.feasible == 1) & (b.feasible == 0)).sum()), int(((g.feasible == 0) & (b.feasible == 1)).sum())
                r = {'pair': f'{lab} / {base}', 'both feasible': int(both.sum()), 'only grid': og, 'only TIP': ob,
                     'McNemar p': binomtest(og, og + ob).pvalue if og + ob else 1.0}
                for q in ('cost', 'jerk_lin', 'jerk_ang', 'dimless'):
                    x, y = b.loc[both, q], g.loc[both, q]
                    r[f'{q} ratio, geo-mean'] = float(np.exp(np.log(x / y).mean())) if both.any() else np.nan
                    r[f'{q} p'] = float(wilcoxon(x, y).pvalue) if both.sum() > 5 and (x != y).any() else np.nan
                pr.append(r)
        out += [f'### {rob}: paired by task (TIP / grid)\n', pd.DataFrame(pr).set_index('pair').T.round(4).to_markdown(), '']
    open(f'{ANA}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


MOUT = f'{OUT}_matched'


def final(rob, name, m):
    o = f'{OUT}/{rob}/{name}/{m}_opt.yaml'
    if not os.path.exists(o):
        return None
    d = yaml.load(open(o), Loader=L)
    return (d['result'][0] if d.get('result') else d) if d.get('feasible') else None


def m_jobs():
    for rob in MAIN_ROB:
        for s in range(3):
            for m in maps():
                g, t = final(rob, 'grid', m), final(rob, f'tip_s{s}', m)
                if g is None or t is None:
                    continue
                n = max(len(g['actions']), len(t['actions']))
                for who, X in ((f'tip_s{s}', t), ('grid', g)):
                    yield rob, f'tip_s{s}', who, m, X, (n - 0.01) / len(X['actions'])


def m_one(a):
    rob, pair, who, m, X, rate, core = a
    d = f'{MOUT}/{rob}/{pair}/{who}'
    os.makedirs(d, exist_ok=True)
    if os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    init = f'{d}/{m}_init.yaml'
    yaml.safe_dump(dict(states=X['states'], actions=X['actions']), open(init, 'w'), default_flow_style=None)
    args = list(C0.ARGS)
    for k, v in (('--tsearch_min_rate', f'{rate:.9f}'), ('--tsearch_max_rate', f'{rate:.9f}'), ('--tsearch_num_check', '1')):
        args[args.index(k) + 1] = v
    cmd = [f'{C0.BUILD}/main_optimization', '--env_file', f'{ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', ROB[rob]['models'], '--results_file', f'{d}/{m}_opt.yaml'] + args
    RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 600)


def matched():
    from scipy.stats import wilcoxon
    if sys.argv[2] == 'run':
        J = [j + (i % 10,) for i, j in enumerate(m_jobs())]
        with ThreadPoolExecutor(10) as ex:
            list(ex.map(m_one, J))
        return
    rows = []
    for rob in MAIN_ROB:
        for s in range(3):
            for m in maps():
                g0, t0 = final(rob, 'grid', m), final(rob, f'tip_s{s}', m)
                if g0 is None or t0 is None:
                    continue
                r = dict(robot=rob, alg=f'TIP db-A* (s{s})', map=m, cat=m.split('_')[1], ok=1)
                X = {}
                for who in (f'tip_s{s}', 'grid'):
                    o = f'{MOUT}/{rob}/tip_s{s}/{who}/{m}_opt.yaml'
                    d = yaml.load(open(o), Loader=L) if os.path.exists(o) else {}
                    if not d.get('feasible'):
                        r['ok'] = 0
                        break
                    X[who] = d['result'][0] if d.get('result') else d
                if r['ok']:
                    for k, v in quality(X[f'tip_s{s}']['states'], X[f'tip_s{s}']['actions']).items():
                        r[f't_{k}'] = v
                    for k, v in quality(X['grid']['states'], X['grid']['actions']).items():
                        r[f'g_{k}'] = v
                rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(f'{ANA}/matched_runs.csv', index=False)
    out = ['# SMAT2022: jerk at matched duration (both re-optimized once at T* = max(T_grid, T_TIP)), TIP / grid A*\n']
    T = {}
    for (rob, lab), d in D.groupby(['robot', 'alg'], sort=False):
        k = d[d.ok == 1]
        r = {'tasks compared': len(k), 'stretch infeasible (excluded)': int((d.ok == 0).sum()),
             'duration diff (max, s)': float(np.abs(k.t_cost - k.g_cost).max())}
        for q in ('jerk_lin', 'jerk_ang', 'dimless', 'reverse_m'):
            x, y = k[f't_{q}'], k[f'g_{q}']
            if q == 'reverse_m':
                r['reversing median (m), TIP / grid'] = f'{x.median():.2f} / {y.median():.2f}'
                continue
            r[f'{q} geo-mean'] = float(np.exp(np.log(x / y).mean()))
            r[f'{q} median'] = float((x / y).median())
            r[f'{q} p'] = float(wilcoxon(x, y).pvalue) if (x != y).any() else 1.0
        T[f'{rob} {lab}'] = r
    out += [pd.DataFrame(T).round(4).to_markdown(), '']
    open(f'{ANA}/matched.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'envs': envs, 'grid': grid, 'search': search, 'ddp': ddp, 'analyze': analyze, 'matched': matched}[sys.argv[1]]()
