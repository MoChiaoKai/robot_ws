#!/usr/bin/env python3
"""
DDP 直接懲罰 jerk (12-08): dynobench 新車型 jackal_jerk (三階: 狀態加 a, alpha, 控制 = jerk, 代價 (0.3 jerk)^2),
LD-90 限制 (data/models_ld90s_jerk). 加速度上下限變成狀態上下限 (bound_weight 200 懲罰 + 可行性檢查).
  轉換    環境: 起終點補 (a, alpha) = (0, 0) (起點靜止、終點停好, 寫到 OUT/envs/)
          起始軌跡: 二階 (states 5 維, actions = 加速度) -> 狀態補上當步加速度 (最後一個狀態補 0), 動作 = 相鄰加速度差 / dt
          輸出: 狀態前 5 維, 動作 = 狀態的 (a, alpha) (二階 Euler 軌跡完全一致), 指標同其他實驗 (grid_vs_dbastar_barn.quality)
  時長    階段 1 (tmin): C0 同樣的時間搜尋 (49 檔 + 接力 + noise 0), 找最短可行時長 T_min (此時 jerk 已在代價裡)
          階段 2 (slack): 每個任務 T_ref = max(T_min_grid, T_min_TIP); 兩者都從自己的階段 1 解, 在 T_ref (1 + s) 重新最佳化一次,
                  s = 0, 0.1, 0.2, 0.3 -> 同時長下比 jerk, 畫 jerk-時長取捨曲線.
  來源    SMAT 40 任務, LD-90: grid A* (不補旋轉) 與 TIP db-A* s0/s1/s2 (smat_compare 的粗路線).
  12-08 --bench barn: BARN 260, LD-90, grid = paper_repro/barn_ld90s/grid90_coarse, TIP = gpu_dbastar/tipld90s_fb_s*,
        二階 C0 對照 = ddp_c0/ld90/{grid, tipfb_s*}.
用法: python3 ddp_jerk.py tmin | slack | analyze [--bench smat|barn] [--maps m1 m2 ...]
輸出: results/benchmarks/{smat_jerk, barn_jerk}/<來源>/, results/analysis/smat/jerk_ddp.md, results/analysis/ddp_c0/jerk_ddp_barn.md
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark as RB  # noqa: E402
import smat_compare as SC  # noqa: E402
import tsearch_fine as TF  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

WP = SC.WP
MODELS = f'{WP}/data/models_ld90s_jerk/'
def c0_barn(name, m):
    o = f'{SC.C0.OUT}/ld90/{"grid" if name == "grid" else "tipfb_" + name[4:]}/{m}_opt.yaml'
    if not os.path.exists(o):
        return None
    d = yaml.load(open(o), Loader=yaml.CSafeLoader)
    return (d['result'][0] if d.get('result') else d) if d.get('feasible') else None


BENCH = {
    'smat': dict(envs=SC.ENVS, maps=SC.maps, out=f'{WP}/results/benchmarks/smat_jerk', grid=f'{SC.OUT}/ld90/grid_coarse',
                 tip=lambda s: f'{SC.G}/tipld90s_fb_s{s}_smat', c0=lambda name, m: SC.final('ld90', name, m),
                 ana=f'{SC.ANA}/jerk_ddp.md', title='SMAT'),
    'barn': dict(envs=TF.ENVS, maps=lambda: TF.MAPS, out=f'{WP}/results/benchmarks/barn_jerk',
                 grid=f'{WP}/results/benchmarks/paper_repro/barn_ld90s/grid90_coarse', tip=lambda s: f'{TF.G}/tipld90s_fb_s{s}',
                 c0=lambda name, m: c0_barn(name, m), ana=f'{WP}/results/analysis/ddp_c0/jerk_ddp_barn.md', title='BARN'),
    # 12-08 速度上限 0.9 m/s 敏感度測試 (沒有二階 C0 對照)
    'smat_v09': dict(envs=SC.ENVS, maps=SC.maps, out=f'{WP}/results/benchmarks/smat_jerk_v09', grid=f'{SC.OUT}/ld90v09/grid_coarse',
                     tip=lambda s: f'{SC.G}/tipld90v09_fb_s{s}_smat', c0=lambda name, m: None, models=f'{WP}/data/models_ld90v09_jerk/',
                     ana=f'{SC.ANA}/jerk_ddp_v09.md', title='SMAT, v_max 0.9'),
    'barn_v09': dict(envs=TF.ENVS, maps=lambda: TF.MAPS, out=f'{WP}/results/benchmarks/barn_jerk_v09',
                     grid=f'{WP}/results/benchmarks/paper_repro/barn_ld90v09/grid90_coarse', tip=lambda s: f'{TF.G}/tipld90v09_fb_s{s}',
                     c0=lambda name, m: None, models=f'{WP}/data/models_ld90v09_jerk/',
                     ana=f'{WP}/results/analysis/ddp_c0/jerk_ddp_barn_v09.md', title='BARN, v_max 0.9'),
}
B = BENCH[sys.argv[sys.argv.index('--bench') + 1] if '--bench' in sys.argv else 'smat']
MODELS = B.get('models', MODELS)
OUT = B['out']
SLACK = [0.0, 0.1, 0.2, 0.3]
DT = 0.1
L = yaml.CSafeLoader


def sources():
    yield 'grid A*', 'grid', B['grid']
    for s in range(3):
        yield f'TIP db-A* (s{s})', f'tip_s{s}', B['tip'](s)


def env7(m):
    f = f'{OUT}/envs/{m}.yaml'
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        e = yaml.safe_load(open(f'{B["envs"]}/{m}.yaml'))
        r = e['robots'][0]
        r['start'] = list(r['start'][:5]) + [0.0, 0.0]
        r['goal'] = list(r['goal'][:5]) + [0.0, 0.0]
        yaml.safe_dump(e, open(f, 'w'), default_flow_style=None, sort_keys=False)
    return f


def to7(states, actions):
    S, A = np.asarray(states, float), np.asarray(actions, float)
    acc = np.vstack([A, np.zeros((1, 2))])
    X = np.hstack([S, acc])
    U = np.diff(acc, axis=0) / DT
    return X, U


def to5(d):
    X = np.asarray(d['states'], float)
    return X[:, :5], X[:-1, 5:7]


def load_opt(f):
    if not os.path.exists(f):
        return None
    d = yaml.load(open(f), Loader=L)
    return (d['result'][0] if d.get('result') else d) if d.get('feasible') else None


def run_ddp(m, X, U, out, core, rate=None):
    if os.path.exists(f'{out}_opt.yaml'):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    yaml.safe_dump(dict(states=np.round(X, 6).tolist(), actions=np.round(U, 6).tolist()), open(f'{out}_init.yaml', 'w'),
                   default_flow_style=None)
    args = list(SC.C0.ARGS)
    if rate is not None:
        for k, v in (('--tsearch_min_rate', f'{rate:.9f}'), ('--tsearch_max_rate', f'{rate:.9f}'), ('--tsearch_num_check', '1')):
            args[args.index(k) + 1] = v
    cmd = [f'{SC.C0.BUILD}/main_optimization', '--env_file', env7(m), '--init_file', f'{out}_init.yaml',
           '--models_base_path', MODELS, '--results_file', f'{out}_opt.yaml'] + args
    wall, st = RB.run_cmd(cmd, f'{out}_opt.log', core, 900)
    open(f'{out}_wall.txt', 'w').write(f'{wall:.4f} {st}\n')


def tmin_one(a):
    name, coarse, m, core = a
    r = f'{coarse}/{m}_result.yaml'
    if not os.path.exists(f'{coarse}/{m}_traj.yaml') or not yaml.load(open(r), Loader=L).get('solved'):
        return
    t = yaml.load(open(f'{coarse}/{m}_traj.yaml'), Loader=L)
    X, U = to7(t['states'], t['actions'])
    run_ddp(m, X, U, f'{OUT}/{name}/tmin/{m}', core)


def slack_jobs(maps):
    for _, name, _ in sources():
        if name == 'grid':
            continue
        for m in maps:
            g, t = load_opt(f'{OUT}/grid/tmin/{m}_opt.yaml'), load_opt(f'{OUT}/{name}/tmin/{m}_opt.yaml')
            if g is None or t is None:
                continue
            n_ref = max(len(g['actions']), len(t['actions']))
            for s in SLACK:
                n = int(round(n_ref * (1 + s)))
                for who, X in ((name, t), ('grid', g)):
                    try:
                        XS, XA = np.asarray(X['states'], float), np.asarray(X['actions'], float)
                    except (ValueError, TypeError):      # 12-08: 少數輸出有 "-nan" 字串 -> 當作不可行, 跳過
                        print('bad numbers in', name if who != 'grid' else 'grid', m, flush=True)
                        continue
                    yield m, XS, XA, f'{OUT}/pair_{name}/s{s:g}/{who}/{m}', \
                        (n - 0.01) / len(X['actions'])


def run(fn, jobs):
    jobs = [j + (i % 10,) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(fn, jobs))


def analyze(maps):
    from scipy.stats import wilcoxon
    rows = []
    for lab, name, _ in sources():
        for m in maps:
            X = load_opt(f'{OUT}/{name}/tmin/{m}_opt.yaml')
            r = dict(alg=lab, map=m, stage='tmin', s=np.nan, feasible=int(X is not None))
            if X is not None:
                r.update(quality(*to5(X)))
            # 二階 C0 的結果 (smat_compare) 對照
            Y = B['c0'](name, m)
            if Y is not None:
                r.update({f'c0_{k}': v for k, v in quality(Y['states'], Y['actions']).items()})
            rows.append(r)
    for _, name, _ in sources():
        if name == 'grid':
            continue
        for m in maps:
            for s in SLACK:
                Q = {}
                for who in (name, 'grid'):
                    Z = load_opt(f'{OUT}/pair_{name}/s{s:g}/{who}/{m}_opt.yaml')
                    if Z is not None:
                        Q[who] = quality(*to5(Z))
                ok = len(Q) == 2
                r = dict(alg=name, map=m, stage='slack', s=s, feasible=int(ok))
                if ok:
                    r.update({f't_{k}': v for k, v in Q[name].items()}, **{f'g_{k}': v for k, v in Q['grid'].items()})
                rows.append(r)
    D = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(B['ana']), exist_ok=True)
    D.to_csv(B['ana'].replace('.md', '_runs.csv'), index=False)
    gm = lambda x, y: float(np.exp(np.log(x / y).mean()))
    out = [f'# DDP with a jerk cost (third-order model jackal_jerk, cost (0.3 jerk)^2), LD-90, {B["title"]} {len(maps)} tasks\n',
           '## Stage 1: time search to the shortest feasible duration (same C0 search), compared with the 2nd-order C0 result\n']
    T = {}
    for lab, d in D[D.stage == 'tmin'].groupby('alg', sort=False):
        f = d[d.feasible == 1]
        b = f.dropna(subset=['c0_cost']) if 'c0_cost' in f else f.iloc[:0].assign(c0_cost=[], c0_jerk_lin=[], c0_jerk_ang=[], c0_dimless=[])
        T[lab] = {'feasible': f'{len(f)}/{len(d)}', 'duration, median (s)': f.cost.median(),
                  'duration / 2nd-order C0 (geo)': gm(b.cost, b.c0_cost),
                  'jerk lin, median': f.jerk_lin.median(), 'jerk lin / 2nd-order C0 (geo)': gm(b.jerk_lin, b.c0_jerk_lin),
                  'jerk ang, median': f.jerk_ang.median(), 'jerk ang / 2nd-order C0 (geo)': gm(b.jerk_ang, b.c0_jerk_ang),
                  'dimless / 2nd-order C0 (geo)': gm(b.dimless, b.c0_dimless)}
    out += [pd.DataFrame(T).round(4).to_markdown(), '',
            '## Stage 2: both re-optimized at T = T_ref (1 + s), T_ref = max(T_min grid, T_min TIP); TIP / grid at equal duration\n']
    T = {}
    S = D[D.stage == 'slack']
    for (name, s), d in S.groupby(['alg', 's'], sort=False):
        k = d[d.feasible == 1]
        r = {'pairs feasible': f'{len(k)}/{len(d)}'}
        for q in ('jerk_lin', 'jerk_ang', 'dimless') if len(k) else ():
            r[f'{q} TIP/grid'] = gm(k[f't_{q}'], k[f'g_{q}'])
            r[f'{q} p'] = float(wilcoxon(k[f't_{q}'], k[f'g_{q}']).pvalue) if len(k) > 5 else np.nan
        if len(k):
            r['grid jerk lin, median'] = k.g_jerk_lin.median()
            r['grid jerk ang, median'] = k.g_jerk_ang.median()
        T[f'{name} s={s:g}'] = r
    out += [pd.DataFrame(T).round(4).to_markdown(), '']
    open(B['ana'], 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--maps', nargs='+', default=None)
    ap.add_argument('--bench', default='smat')
    a = ap.parse_args()
    maps = a.maps or B['maps']()
    if a.cmd == 'tmin':
        run(tmin_one, [(name, coarse, m) for _, name, coarse in sources() for m in maps])
    elif a.cmd == 'slack':
        run(lambda j: run_ddp(j[0], j[1], j[2], j[3], j[5], rate=j[4]), list(slack_jobs(maps)))
    else:
        analyze(maps)
