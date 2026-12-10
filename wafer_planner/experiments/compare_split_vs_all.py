#!/usr/bin/env python3
"""
split 主庫 vs long / short / mixed / distmatch 原版 / distmatch 限額 β=0, 全部在 split 的設定下 (B6):
GPU db-A* (平移、δ0.6、batch 32, cpu preset), 之後接 dynoplan DDP (tsearch 0.4-2.0), BARN 260 張. 只差基元庫.
  long / short / mixed / distmatch 原版: cmp_<庫>_n<N>  (1 次; 這些庫沒有選庫種子)
  split: src_split_n<N> + seed_split{1,2}_n<N>;  distmatch 限額: dl_t0.6_n<N> + seed_rnd{1,2}_n<N>  (N = 4000 只有種子 0)
品質指標: compare_split_policy.traj_quality (DDP 輸出). 成對: 每個種子分開對同一張圖比 (不先平均種子), 報三個種子的範圍.
輸出: results/analysis/all_libs/{b6.csv, b6_tables.md}
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_all_libs import rate  # noqa: E402
from compare_split_policy import traj_quality  # noqa: E402

WP = f'{_WS}/wafer_planner'
G, OUT = f'{WP}/results/benchmarks/gpu_dbastar', f'{WP}/results/analysis/all_libs'
MAPS = open(f'{WP}/data/envs/barn_test/maps.txt').read().split()
DT = 0.1
LIBS = {'long': ['cmp_long_n{n}'], 'short': ['cmp_short_n{n}'], 'mixed': ['cmp_mixed_n{n}'],
        'distmatch 原版': ['cmp_distmatch_n{n}'],
        'distmatch 限額': ['dl_t0.6_n{n}', 'seed_rnd1_n{n}', 'seed_rnd2_n{n}'],
        'split': ['src_split_n{n}', 'seed_split1_n{n}', 'seed_split2_n{n}']}


def coarse(path):
    t = yaml.load(open(path), Loader=yaml.CSafeLoader)
    S, A = np.asarray(t['states'], float), np.asarray(t['actions'], float)
    nxt = np.c_[S[:-1, 0] + DT * S[:-1, 3] * np.cos(S[:-1, 2]), S[:-1, 1] + DT * S[:-1, 3] * np.sin(S[:-1, 2]),
                S[:-1, 2] + DT * S[:-1, 4], S[:-1, 3] + DT * A[:, 0], S[:-1, 4] + DT * A[:, 1]]
    g = S[1:] - nxt
    g[:, 2] = np.arctan2(np.sin(g[:, 2]), np.cos(g[:, 2]))
    L = np.linalg.norm(np.diff(S[:, :2], axis=0), axis=1).sum()
    v = S[:, 3]
    sg = np.sign(v[np.abs(v) > 0.05])
    J = np.diff(A, axis=0) / DT
    return dict(c_T=(len(S) - 1) * DT, c_len=L, c_v=L / ((len(S) - 1) * DT),
                c_tort=L / max(np.linalg.norm(S[-1, :2] - S[0, :2]), 1e-6),
                c_prims=int((np.abs(g).max(1) > 1e-4).sum()) + 1, c_gear=int((sg[1:] != sg[:-1]).sum()),
                c_rev=float((v < -0.05).any()), c_jl=float(np.sqrt((J[:, 0] ** 2).mean())),
                c_ja=float(np.sqrt((J[:, 1] ** 2).mean())))


def one(job):
    lib, cfg, n, seed, m = job
    b = f'{G}/{cfg}/{m}'
    r = dict(lib=lib, N=n, seed=seed, map=m, solved=0, feasible=0)
    if os.path.exists(b + '_result.yaml'):
        d = yaml.load(open(b + '_result.yaml'), Loader=yaml.CSafeLoader)
        dd = d['data']
        r.update(solved=int(d['solved']), expands=dd['expands'], cand=dd['candidates'] / max(dd['expands'], 1),
                 t_ms=d['time_search'], status=d['status'])
        if r['solved'] and os.path.exists(b + '_traj.yaml'):
            r.update(coarse(b + '_traj.yaml'))
    if r['solved']:
        q = traj_quality(b + '_opt.yaml')
        if q:
            o = yaml.load(open(b + '_opt.yaml'), Loader=yaml.CSafeLoader)
            rr = rate(b + '_opt.log')
            r.update(feasible=1, cost=float(o['cost']), floor=int(rr is not None and rr <= 0.41), **q,
                     dimless=q['jerk_lin'] ** 2 * float(o['cost']) ** 6 / q['length'] ** 2)
            i = o.get('info') or {}
            r['ddp_s'] = float(i.get('time_ddp_total', np.nan)) / 1000
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(l, t.format(n=n), n, s, m) for l, ts in LIBS.items() for n in (1000, 2000, 4000, 8000)
            for s, t in enumerate(ts) if os.path.exists(f'{G}/{t.format(n=n)}_ddp.csv') for m in MAPS]
    with Pool(3) as p:
        D = pd.DataFrame(p.map(one, jobs, chunksize=30))
    D.to_csv(f'{OUT}/b6.csv', index=False)
    F, out = D[D.feasible == 1], []
    for n in (1000, 2000, 4000, 8000):
        T = {}
        for l in LIBS:
            d, f = D[(D.lib == l) & (D.N == n)], F[(F.lib == l) & (F.N == n)]
            if d.empty:
                continue
            t = d.t_ms.where(d.solved == 1, 120000)
            s = d[d.solved == 1]
            T[l] = {'粗略解': f'{int(d.solved.sum())}/{len(d)}', 'DDP 可行': f'{len(f)}/{len(d)} ({len(f) / len(d):.1%})',
                    '時長': f.cost.median(), '時長平均': f.cost.mean(), '長度': f.length.median(), '曲率': f.curv.median(),
                    '線 jerk': f.jerk_lin.median(), '角 jerk': f.jerk_ang.median(), '無因次線 jerk': f.dimless.median(),
                    '倒車 m 平均': f.reverse_m.mean(), '有倒車': f'{(f.reverse_m > 0.05).mean():.0%}', '換檔平均': f.gears.mean(),
                    '停在倍率下限': f'{f.floor.mean():.0%}', '搜尋 ms 中位': t.median(), '搜尋 ms p90': t.quantile(.9), 'DDP s 中位': f.ddp_s.median(),
                    '候選/展開': d.cand.median(), '展開數': d.expands.median(), '逾時/失敗': int((d.solved == 0).sum()),
                    '粗略時長': s.c_T.median(), '粗略長度': s.c_len.median(), '粗略速度': s.c_v.median(), '粗略彎曲': s.c_tort.median(),
                    '粗略基元數': s.c_prims.median(), '粗略換檔': s.c_gear.median(), '粗略有倒車': f'{s.c_rev.mean():.0%}',
                    '粗略線jerk': s.c_jl.median(), '粗略角jerk': s.c_ja.median()}
        out += [f'\n### N = {n}\n', pd.DataFrame(T).to_markdown(floatfmt='.3g')]
    out.append('\n\n### 成對: 其他庫 ÷ split (同圖都 DDP 可行; 每個 split 種子分開; 中位數比的範圍; > 1 = split 較好; p = 三個種子最大的 Wilcoxon p)\n')
    rows = []
    for n in (1000, 2000, 4000, 8000):
        for l in LIBS:
            if l == 'split' or D[(D.lib == l) & (D.N == n)].empty:
                continue
            r = {'N': n, '庫': l}
            for c in ('cost', 'length', 'curv', 'jerk_lin', 'jerk_ang', 'dimless', 't_ms'):
                rs, ps, ms, cnt = [], [], [], []
                for s in sorted(D[(D.lib == 'split') & (D.N == n)].seed.unique()):
                    ks = s if l == 'distmatch 限額' else 0
                    src = D[D.solved == 1] if c == 't_ms' else F
                    a = src[(src.lib == l) & (src.N == n) & (src.seed == ks)].set_index('map')[c]
                    b = src[(src.lib == 'split') & (src.N == n) & (src.seed == s)].set_index('map')[c]
                    j = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna()
                    j = j[(j.a > 0) & (j.b > 0)]
                    rs.append((j.a / j.b).median()); ms.append(j.a.mean() / j.b.mean()); cnt.append(len(j))
                    ps.append(wilcoxon(j.a, j.b).pvalue if (j.a != j.b).any() else 1.0)
                r[c] = f'{min(rs):.3g}~{max(rs):.3g} (平均比 {min(ms):.3g}~{max(ms):.3g}, p≤{max(ps):.1g})'
                r['n(時長)'] = r.get('n(時長)') or f'{min(cnt)}~{max(cnt)}'
            # 可行 (McNemar): 用 split 種子 0
            a = D[(D.lib == l) & (D.N == n) & (D.seed == 0)].set_index('map').feasible
            b = D[(D.lib == 'split') & (D.N == n) & (D.seed == 0)].set_index('map').feasible.reindex(a.index)
            x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            r['可行: 只有它/只有split'] = f'{x}/{y} (p {binomtest(min(x, y), x + y).pvalue if x + y else 1:.2g})'
            rows.append(r)
    out.append(pd.DataFrame(rows).to_markdown(index=False))
    open(f'{OUT}/b6_tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
