#!/usr/bin/env python3
"""
long / short / mixed / 原版 distmatch / distmatch 限額 β=0 / split 主庫, 全部整理在同一張表 (只讀既有結果, 不跑規劃).
指標用同一套程式 (compare_split_policy.traj_quality) 從 DDP 輸出軌跡計算, DDP 的設定全部相同 (main_optimization, tsearch 0.4-2.0).
兩個設定的搜尋不同, 不能直接比時間:
  A: results/benchmarks/barn_all   CPU dynoplan db-A* (-O0), δ0.8, 單顆節點展開, 1 次
  B: results/benchmarks/gpu_dbastar GPU db-A*, batch 32 (主庫和限額庫用 3 個 quota 種子, 共 780 次)
    dl_t0.8_n*  = B 裡 δ0.8 的 distmatch 限額 β=0, 和 A 的 distmatch_quota_b0 是同一個庫 -> 兩個設定之間的橋
輸出: results/analysis/all_libs/{summary.csv, tables.md}
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest, wilcoxon
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_split_policy import traj_quality  # noqa: E402

WP = f'{_WS}/wafer_planner'
A, G = f'{WP}/results/benchmarks/barn_all', f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/all_libs'
MAPS = open(f'{WP}/data/envs/barn_test/maps.txt').read().split()
RE_F = re.compile(r'^feasibility of rate: (\S+) is (\d)')

# 名稱: (設定, 檔名模板清單 (每個種子一個))
LIBS = {
    'long': ('A', ['long']), 'short': ('A', ['short']), 'mixed': ('A', ['mixed']),
    'distmatch 原版': ('A', ['distmatch']), 'distmatch 限額 β=0': ('A', ['distmatch_quota_b0']),
    'distmatch 限額 β=0 ': ('B8', ['dl_t0.8_n{n}']),
    'distmatch 限額 β=0  ': ('B6', ['dl_t0.6_n{n}', 'seed_rnd1_n{n}', 'seed_rnd2_n{n}']),
    'split（主庫）': ('B6', ['src_split_n{n}', 'seed_split1_n{n}', 'seed_split2_n{n}']),
}


def rate(log):
    best = None
    if os.path.exists(log):
        for l in open(log, errors='replace'):
            m = RE_F.match(l)
            if m and m[2] == '1':
                best = float(m[1]) if best is None else min(best, float(m[1]))
    return best


def one(job):
    lib, kind, tpl, n, m, seed = job
    r = dict(lib=lib, N=n, map=m, seed=seed, solved=0, feasible=0)
    if kind == 'A':
        b = f'{A}/dbastar/{m}/{tpl}_{n}_r0'
        res, opt, log = b + '_result.yaml', b + '_opt.yaml', b + '_opt.log'
    else:
        b = f'{G}/{tpl.format(n=n)}/{m}'
        res, opt, log = b + '_result.yaml', b + '_opt.yaml', b + '_opt.log'
    if os.path.exists(res):
        d = yaml.load(open(res), Loader=yaml.CSafeLoader)
        r['solved'] = int(d.get('solved', 0)); dd = d.get('data') or {}
        r['expands'] = float(dd.get('expands', np.nan))
        if kind != 'A':
            r['cand'] = float(dd.get('candidates', np.nan)) / max(r['expands'], 1)
        if r['solved']:
            r['coarse_cost'] = d.get('cost')
    q = traj_quality(opt)
    if q and r['solved']:
        r['feasible'] = 1; r['cost'] = float(yaml.load(open(opt), Loader=yaml.CSafeLoader)['cost']); r.update(q)
        rr = rate(log); r['floor'] = int(rr is not None and rr <= 0.41)
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for lib, (k, ts) in LIBS.items():
        for n in [500, 1000, 2000, 4000, 8000]:
            for s, t in enumerate(ts):
                src = f'{G}/{t.format(n=n)}' if k != 'A' else f'{A}/dbastar/{MAPS[0]}/{t}_{n}_r0_result.yaml'
                if os.path.exists(src):
                    jobs += [(lib, k, t, n, m, s) for m in MAPS]
    print(len(jobs), 'jobs')
    with Pool(8) as p:
        D = pd.DataFrame(p.map(one, jobs, chunksize=50))
    sm = pd.read_csv(f'{WP}/results/analysis/barn_all/summary.csv').rename(columns={'lib': 'l', 'cand_per_exp': 'c'})
    key = {v[1][0]: k for k, v in LIBS.items() if v[0] == 'A'}
    sm['lib'] = sm.l.map(key)
    R = pd.read_csv(f'{A}/results.csv'); R['lib'] = R.type.map(key)     # A 的可行依基準測試的判定 (120 s 內, 含 DDP)
    ok = set(map(tuple, R[R.feasible == 1][['lib', 'map', 'N']].values.tolist()))
    isA = D.lib.map(lambda x: LIBS[x][0] == 'A')
    bad = isA & ~D.apply(lambda r: (r.lib, r['map'], r.N) in ok, axis=1)
    print('A: DDP 可行但超過 120 s 而不算的', int((bad & (D.feasible == 1)).sum()))
    D.loc[bad, 'feasible'] = 0
    D['dimless_jlin'] = D.jerk_lin ** 2 * D.cost ** 6 / D.length ** 2          # 約 ∫jerk² dt T⁵ / L²
    D = D.merge(sm[['lib', 'map', 'N', 'c']], on=['lib', 'map', 'N'], how='left')
    D['cand'] = D.cand.fillna(D.c); D = D.drop(columns='c')
    D['set'] = D.lib.map({k: v[0] for k, v in LIBS.items()})
    D.to_csv(f'{OUT}/summary.csv', index=False)
    lines = []
    for n in [500, 1000, 2000, 4000, 8000]:
        rows = []
        for lib, (k, _) in LIBS.items():
            d = D[(D.lib == lib) & (D.N == n)]
            if d.empty:
                continue
            f = d[d.feasible == 1]
            rows.append({'設定': k, '庫': lib.strip(), '粗略解': f'{int(d.solved.sum())}/{len(d)}',
                         'DDP 可行': f'{f.shape[0]}/{len(d)} ({f.shape[0]/len(d):.1%})',
                         '時長 s': f.cost.median(), '長度 m': f.length.median(), '曲率 rad/m': f.curv.median(),
                         '線 jerk': f.jerk_lin.median(), '角 jerk': f.jerk_ang.median(),
                         '倒車 m(平均)': f.reverse_m.mean(), '換檔(平均)': f.gears.mean(),
                         '無因次線jerk': f.dimless_jlin.median(), '有倒車': f'{(f.reverse_m > 0.05).mean():.0%}', '候選/展開': d.cand.median(), '展開數': d.expands.median(),
                         '粗略時長': d.coarse_cost.median(), '停在倍率下限': f'{f.floor.mean():.0%}'})
        lines += [f'\n### N = {n}\n', pd.DataFrame(rows).to_markdown(index=False, floatfmt='.3g')]
    # 成對: 每個庫 vs 參考 (都是同一張圖都可行的; 多種子先取每張圖平均)
    def per_map(lib, n, col):
        d = D[(D.lib == lib) & (D.N == n) & (D.feasible == 1)]
        return d.groupby('map')[col].mean()
    lines.append('\n\n### 成對比值 (同圖都 DDP 可行, 種子先平均; 比值 = 中位數, < 1 = 前者較好)\n')
    rows = []
    QB = 'distmatch 限額 β=0'
    pairs = [(l, QB) for l in ['long', 'short', 'mixed', 'distmatch 原版']] + [
        ('split（主庫）', 'distmatch 限額 β=0  '), ('distmatch 限額 β=0 ', QB),
        ('split（主庫）', QB), ('long', 'split（主庫）'), ('short', 'split（主庫）'),
        ('mixed', 'split（主庫）'), ('distmatch 原版', 'split（主庫）')]
    for n in [1000, 2000, 8000]:
        for a, b in pairs:
            r = {'N': n, '前者 / 後者': f'{a.strip()}[{LIBS[a][0]}] / {b.strip()}[{LIBS[b][0]}]'}
            x, y = per_map(a, n, 'cost'), per_map(b, n, 'cost')
            if x.empty or y.empty:
                continue
            for col in ['cost', 'length', 'curv', 'jerk_lin', 'jerk_ang', 'dimless_jlin']:
                j = pd.concat([per_map(a, n, col).rename('a'), per_map(b, n, col).rename('b')], axis=1).dropna()
                j = j[(j.a > 0) & (j.b > 0)]
                r[col] = f'{(j.a/j.b).median():.3g}(p {wilcoxon(j.a, j.b).pvalue:.1g})'
                r['n'] = len(j)
            rows.append(r)
    lines.append(pd.DataFrame(rows).to_markdown(index=False))
    # 所有庫都可行的圖 (N=1000): 同一批圖上的中位數
    for n in [1000, 2000]:
        libs = [l for l in LIBS if not D[(D.lib == l) & (D.N == n)].empty]
        common = set(MAPS)
        for l in libs:
            common &= set(per_map(l, n, 'cost').index)
        rows = []
        for l in libs:
            rows.append({'設定': LIBS[l][0], '庫': l.strip(), **{c: per_map(l, n, c).loc[list(common)].median() for c in
                         ['cost', 'length', 'curv', 'jerk_lin', 'jerk_ang']}, 'rev_mean': per_map(l, n, 'reverse_m').loc[list(common)].mean(),
                         'gears': per_map(l, n, 'gears').loc[list(common)].mean()})
        lines += [f'\n\n### 共同可行的 {len(common)} 張, N = {n}\n', pd.DataFrame(rows).to_markdown(index=False, floatfmt='.3g')]
    open(f'{OUT}/tables.md', 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
