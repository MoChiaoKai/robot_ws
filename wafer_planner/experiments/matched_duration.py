#!/usr/bin/env python3
"""
同時長比較 jerk (12-07): C0 的時間搜尋會把時間壓到可行極限, 速度曲線接近梯形, 時長差一檔 (0.1 s) jerk 就差 1.5-2 倍.
  LD-90 診斷: TIP 和 grid 時長相同的圖 jerk 比值 1.00; TIP 較短的圖 jerk ×1.6-2.2; 較長的圖 ×0.5-0.8 -> 是時間換 jerk.
  做法: 每張圖 (兩者都可行), T* = max(T_grid, T_TIP). 比較快的那個, 用它自己的 C0 輸出當起始, 時間拉長到 T*
        (時間搜尋只給一個倍率 T*/T_fast, 不接力, noise 0), 重新最佳化一次; 比較慢的那個保留原 C0 輸出. 然後在相同時長下比 jerk.
  若拉長後不可行 (少見), 該圖排除並記數.
  sym (12-07): 上面只有快的那個多做一次 DDP, 可能偏向它. sym 版兩個都從自己的 C0 輸出, 在 T* 再最佳化一次
        (慢的倍率 1, 快的 T*/T), 時長相同的圖兩個都用倍率 1. 輸出 ddp_c0_matched_sym/, matched_sym.md.
用法: python3 matched_duration.py run | analyze | run sym | analyze sym
輸出: results/benchmarks/ddp_c0_matched/<車型>/<名稱>/, results/analysis/ddp_c0/matched.md
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark as RB  # noqa: E402
import ddp_c0_main as C0  # noqa: E402
import tsearch_fine as TF  # noqa: E402
from grid_vs_dbastar_barn import quality  # noqa: E402

OUT = f'{TF.WP}/results/benchmarks/ddp_c0_matched'
L = yaml.CSafeLoader
PAIRS = [(rob, f'TIP fallback (s{s})', n) for rob, lab, n, _, _ in TF.SRC for s in range(3) if lab == f'TIP fallback (s{s})']
GRIDN = 'grid'


def final(rob, name, m):
    o = f'{C0.OUT}/{rob}/{name}/{m}_opt.yaml'
    if not os.path.exists(o):
        return None
    d = yaml.load(open(o), Loader=L)
    if not d.get('feasible'):
        return None
    return d['result'][0] if d.get('result') else d


SYM = len(sys.argv) > 2 and sys.argv[2] == 'sym'
if SYM:
    OUT += '_sym2'   # _sym (第一版) 的倍率印到小數 6 位, ceil(rate*N) 常多出一步 (0.1 s), 偏向 TIP; _sym2 修正


def jobs():
    for rob, lab, name in PAIRS:
        for m in TF.MAPS:
            g, t = final(rob, GRIDN, m), final(rob, name, m)
            if g is None or t is None:
                continue
            Tg, Tt = len(g['actions']), len(t['actions'])
            if SYM:
                n = max(Tg, Tt)
                yield rob, name, name, m, t, (n - 0.01) / Tt     # dynoplan 取 ceil(rate*N): 減 0.01 步, 結果剛好 n 步
                yield rob, name, GRIDN, m, g, (n - 0.01) / Tg
                continue
            if Tg == Tt:
                continue
            fast, X, n_fast, n_slow = (name, t, Tt, Tg) if Tt < Tg else (GRIDN, g, Tg, Tt)
            yield rob, name, fast, m, X, (n_slow - 0.01) / n_fast


def run_one(a):
    rob, pair, fast, m, X, rate, core = a
    d = f'{OUT}/{rob}/{pair}/{fast}'
    os.makedirs(d, exist_ok=True)
    if os.path.exists(f'{d}/{m}_opt.yaml'):
        return
    init = f'{d}/{m}_init.yaml'
    yaml.safe_dump(dict(states=X['states'], actions=X['actions']), open(init, 'w'), default_flow_style=None)
    args = list(TF.T49)
    for k, v in (('--tsearch_min_rate', rate), ('--tsearch_max_rate', rate), ('--tsearch_num_check', 1)):
        args[args.index(k) + 1] = f'{v:.9f}' if k != '--tsearch_num_check' else '1'
    cmd = [f'{C0.BUILD}/main_optimization', '--env_file', f'{TF.ENVS}/{m}.yaml', '--init_file', init,
           '--models_base_path', TF.ROBOT[rob]['models'], '--results_file', f'{d}/{m}_opt.yaml'] + args + ['--noise_level', '0']
    RB.run_cmd(cmd, f'{d}/{m}_opt.log', core, 600)


def run():
    J = [j + (i % 10,) for i, j in enumerate(jobs())]
    print(len(J), 'stretch jobs')
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(run_one, J))


def row(a):
    rob, lab, name, m = a
    g, t = final(rob, GRIDN, m), final(rob, name, m)
    if g is None or t is None:
        return None
    Tg, Tt = len(g['actions']), len(t['actions'])
    r = dict(robot=rob, alg=lab, map=m, case='same' if Tg == Tt else ('TIP shorter' if Tt < Tg else 'TIP longer'), stretched_ok=1)
    if SYM:
        for who in (name, GRIDN):
            o = f'{OUT}/{rob}/{name}/{who}/{m}_opt.yaml'
            d = yaml.load(open(o), Loader=L) if os.path.exists(o) else {}
            if not d.get('feasible'):
                r['stretched_ok'] = 0
                return r
            X = d['result'][0] if d.get('result') else d
            if who == name:
                t = X
            else:
                g = X
    elif Tg != Tt:
        fast = name if Tt < Tg else GRIDN
        o = f'{OUT}/{rob}/{name}/{fast}/{m}_opt.yaml'
        d = yaml.load(open(o), Loader=L) if os.path.exists(o) else {}
        if not d.get('feasible'):
            r['stretched_ok'] = 0
            return r
        X = d['result'][0] if d.get('result') else d
        if fast == name:
            t = X
        else:
            g = X
    qg, qt = quality(g['states'], g['actions']), quality(t['states'], t['actions'])
    r.update({f'g_{k}': v for k, v in qg.items()}, **{f't_{k}': v for k, v in qt.items()})
    return r


def analyze():
    from scipy.stats import wilcoxon
    with Pool(8) as p:
        D = pd.DataFrame([r for r in p.map(row, [(rob, lab, n, m) for rob, lab, n in PAIRS for m in TF.MAPS], chunksize=40) if r])
    D.to_csv(f'{TF.WP}/results/analysis/ddp_c0/matched{"_sym2" if SYM else ""}_runs.csv', index=False)
    out = ['# Jerk at matched duration (C0): ' + ('BOTH trajectories re-optimized once at T* = max(T_grid, T_TIP)' if SYM else 'the faster trajectory re-optimized at the slower one\'s duration') + ', BARN 260\n']
    rows = {}
    for (rob, lab), d in D.groupby(['robot', 'alg'], sort=False):
        k = d[d.stretched_ok == 1]
        r = {'maps compared': len(k), 'stretch infeasible (excluded)': int((d.stretched_ok == 0).sum()),
             'duration diff after matching (max, s)': float(np.abs(k.t_cost - k.g_cost).max())}
        for q in ('jerk_lin', 'jerk_ang', 'dimless'):
            x, y = k[f't_{q}'], k[f'g_{q}']
            r[f'{q} TIP/grid geo-mean'] = float(np.exp(np.log(x / y).mean()))
            r[f'{q} TIP/grid median'] = float((x / y).median())
            r[f'{q} p'] = float(wilcoxon(x, y).pvalue)
            r[f'{q} TIP lower / higher (>5%)'] = f'{int((x / y < .95).sum())} / {int((x / y > 1.05).sum())}'
        rows[f'{rob} {lab}'] = r
    out += [pd.DataFrame(rows).round(4).to_markdown(), '']
    open(f'{TF.WP}/results/analysis/ddp_c0/matched{"_sym2" if SYM else ""}.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    {'run': run, 'analyze': analyze}[sys.argv[1]]()
