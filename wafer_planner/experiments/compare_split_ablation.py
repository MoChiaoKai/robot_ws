#!/usr/bin/env python3
"""
主方法 (split 池, 平移 δ0.6 β=0 限額庫, GPU db-A* batch 32 + DDP, BARN 260) 的消融分析. 12-02
  基準 split: src_split_n<N> (種子 0) / seed_split{1,2}_n<N>
  庫的消融 (β、來源、航向; 3 個選庫種子): 版本的每個種子 ÷ 基準的每個種子 = 9 種組合, 報「同圖成對平均比」的範圍.
     範圍不含 1 才算方向一致; 種子雜訊 = 基準自己的種子互比 (6 種).
  δ / SE(2) (1 個種子): 版本 ÷ 基準 3 個種子.
  搜尋元件 (1 個種子, 同一個庫): 版本 ÷ 基準種子 0, Wilcoxon.
輸出: results/analysis/split_ablation/{runs.csv, tables.md}
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_split_vs_all import G, MAPS, WP, one  # noqa: E402

OUT = f'{WP}/results/analysis/split_ablation'
NS3 = (1000, 2000, 8000)
base = lambda s, n: f'src_split_n{n}' if s == 0 else f'seed_split{s}_n{n}'  # noqa: E731
CFG = []   # (組, 名稱, N, 種子, config)
for n in (1000, 2000, 4000, 8000):
    for s in (0, 1, 2):
        CFG.append(('base', 'base', n, s, base(s, n)))
for n in NS3:
    for s in (0, 1, 2):
        for b in ('0.25', '0.5'):
            CFG.append(('beta', f'β={b}', n, s, f'spb{b}_s{s}_n{n}'))
        for k in ('Direct', 'Cut', 'Rest'):
            CFG.append(('source', f'拿掉 {k}', n, s, f'spx{k}_s{s}_n{n}'))
        CFG.append(('yaw', '隨機航向', n, s, f'spyaw_s{s}_n{n}'))
for d in ('0.8', '0.7', '0.5', '0.4'):
    for n in (1000, 2000, 4000, 8000):
        CFG.append(('delta', f'δ{d}', n, 0, f'spd{d}_n{n}'))
for n in (500, 1000, 2000):
    CFG.append(('se2', 'SE(2)', n, 0, f'spse2_n{n}'))
for n in (2000, 4000, 8000):   # 12-02 補: 時間下界啟發函數 3 個種子 (同一個庫和基準成對)
    for s in (0, 1, 2):
        CFG.append(('h0', 'h0', n, s, f'spc_h0_n{n}' if s == 0 and n != 4000 else f'spc_h0_s{s}_n{n}'))
for c in ('bins', 'topk', 'sdf', 'hybrid', 'h0', 'pen', 'k1'):
    for n in (2000, 8000):
        CFG.append(('comp', c, n, 0, f'spc_{c}_n{n}'))


def ratio(A, B, c):
    """同圖成對: (平均比, 中位數比, p, n). A, B 以 map 為索引."""
    j = pd.concat([A[c].rename('a'), B[c].rename('b')], axis=1).dropna()
    p = wilcoxon(j.a, j.b).pvalue if len(j) and (j.a != j.b).any() else 1.0
    return j.a.mean() / j.b.mean(), (j.a / j.b).median(), p, len(j)


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = [c for c in CFG if os.path.exists(f'{G}/{c[4]}_ddp.csv')]
    print('缺:', [c[4] for c in CFG if c not in cfg])
    with Pool(4) as p:
        D = pd.DataFrame(p.map(one, [(f'{g}|{v}', f, n, s, m) for g, v, n, s, f in cfg for m in MAPS], chunksize=30))
    D[['grp', 'var']] = D.lib.str.split('|', expand=True)
    D.to_csv(f'{OUT}/runs.csv', index=False)
    sel = lambda g, v, n, s: D[(D.grp == g) & (D['var'] == v) & (D.N == n) & (D.seed == s)].set_index('map')  # noqa: E731
    feas = lambda d: d[d.feasible == 1]  # noqa: E731
    sol = lambda d: d[d.solved == 1]  # noqa: E731
    out = []

    def absrow(g, v, n, seeds):
        d = pd.concat([sel(g, v, n, s) for s in seeds]); f, so = feas(d), sol(d)
        q = lambda c, k=len(seeds): f'{f[c].median():.3g}'  # noqa: E731
        return {'粗略解': f'{int(d.solved.sum())}/{len(d)}', 'DDP 可行': f'{len(f)}/{len(d)} ({len(f) / len(d):.1%})',
                '搜尋 ms 中位': f'{so.t_ms.median():.3g}', 'p90': f'{so.t_ms.quantile(.9):.3g}', '候選/展開': f'{so.cand.median():.3g}', '展開': f'{so.expands.median():.0f}',
                '時長中位': q('cost'), '時長平均': f'{f.cost.mean():.3f}', '線jerk': q('jerk_lin'), '角jerk': q('jerk_ang'), '無因次線jerk': q('dimless'),
                '曲率': q('curv'), '倒車m平均': f'{f.reverse_m.mean():.3f}', '有倒車': f'{(f.reverse_m > 0.05).mean():.0%}',
                '粗略時長': f'{so.c_T.median():.3g}', '粗略線jerk': f'{so.c_jl.median():.3g}', '粗略角jerk': f'{so.c_ja.median():.3g}', '粗略有倒車': f'{so.c_rev.mean():.0%}',
                '粗略基元數': f'{so.c_prims.median():.0f}', '下限': f'{f.floor.mean():.1%}', 'DDP s': f'{f.ddp_s.median():.3g}'}

    def rng(pairs, c, use):
        r = [ratio(use(a), use(b), c) for a, b in pairs]
        return r

    def fmt9(rs):
        m = [x[0] for x in rs]; md = [x[1] for x in rs]
        flag = '▲' if min(m) > 1 else ('▼' if max(m) < 1 else '≈')
        return f'{flag} {np.mean(m):.3f} [{min(m):.3f}, {max(m):.3f}]; 中位數比 {min(md):.3g}~{max(md):.3g}'

    # 絕對值
    for g in ('base', 'beta', 'source', 'yaw', 'delta', 'se2', 'comp', 'h0'):
        rows = []
        for v in dict.fromkeys(c[1] for c in cfg if c[0] == g):
            for n in sorted({c[2] for c in cfg if c[0] == g and c[1] == v}):
                ss = [c[3] for c in cfg if c[0] == g and c[1] == v and c[2] == n]
                rows.append({'版本': v, 'N': n, '種子': len(ss), **absrow(g, v, n, ss)})
        out += [f'\n### 絕對值: {g}\n', pd.DataFrame(rows).to_markdown(index=False)]

    # 庫的消融 (9 組合), 含基準種子互比
    M = [('cost', feas), ('t_ms', sol), ('expands', sol), ('cand', sol), ('jerk_lin', feas), ('jerk_ang', feas), ('dimless', feas),
         ('c_T', sol), ('c_jl', sol), ('c_ja', sol)]
    rows = []
    for n in NS3:
        B = {s: sel('base', 'base', n, s) for s in (0, 1, 2)}
        items = [('種子雜訊 (基準互比)', [(B[i], B[j]) for i in B for j in B if i != j])]
        for g, v in (('beta', 'β=0.25'), ('beta', 'β=0.5'), ('source', '拿掉 Direct'), ('source', '拿掉 Cut'), ('source', '拿掉 Rest'), ('yaw', '隨機航向')):
            items.append((v, [(sel(g, v, n, i), B[j]) for i in (0, 1, 2) for j in B]))
        for v, ps in items:
            r = {'N': n, '版本': v}
            for c, use in M:
                r[c] = fmt9(rng(ps, c, use))
            # 每個種子分開 (版本種子 i ÷ 基準種子 i)
            if len(ps) == 9:
                r['cost 同種子'] = ' / '.join('{0:.3f} (p {2:.1g})'.format(*ratio(feas(ps[i * 4][0]), feas(ps[i * 4][1]), 'cost')) for i in range(3))
            rows.append(r)
    out += ['\n### 庫的消融 ÷ split 基準 (9 種種子組合, 同圖成對平均比: 平均 [範圍]; ▲ 全部 > 1, ▼ 全部 < 1, ≈ 跨過 1)\n', pd.DataFrame(rows).to_markdown(index=False)]

    # δ / SE(2) ÷ δ0.6 基準 3 個種子
    rows = []
    for g in ('delta', 'se2'):
        for v in dict.fromkeys(c[1] for c in cfg if c[0] == g):
            for n in sorted({c[2] for c in cfg if c[0] == g and c[1] == v}):
                A, r = sel(g, v, n, 0), {'版本': v, 'N': n}
                bs = [s for s in (0, 1, 2) if len(sel('base', 'base', n, s))]
                for c, use in M[:4] + [('jerk_lin', feas), ('dimless', feas), ('c_ja', sol)]:
                    if not bs:
                        continue
                    r[c] = ' / '.join('{0:.3f}(p{2:.0g})'.format(*ratio(use(A), use(sel('base', 'base', n, s)), c)) for s in bs)
                if bs:
                    b = sel('base', 'base', n, 0); x, y = int(((A.feasible == 1) & (b.feasible == 0)).sum()), int(((A.feasible == 0) & (b.feasible == 1)).sum())
                    r['可行 只有它/只有基準s0'] = f'{x}/{y} p{binomtest(min(x, y), x + y).pvalue if x + y else 1:.2g}'
                # 對 N8000 基準
                for nb in (1000, 8000):
                    r[f'cost ÷ 基準N{nb} (3種子)'] = ' / '.join('{0:.3f}'.format(*ratio(feas(A), feas(sel('base', 'base', nb, s)), 'cost')) for s in (0, 1, 2))
                rows.append(r)
    out += ['\n### δ、SE(2) ÷ split 基準 δ0.6 同 N (基準種子 0 / 1 / 2)\n', pd.DataFrame(rows).to_markdown(index=False)]

    # 元件
    rows = []
    for v in dict.fromkeys(c[1] for c in cfg if c[0] == 'comp'):
        for n in (2000, 8000):
            A, b, r = sel('comp', v, n, 0), sel('base', 'base', n, 0), {'元件': v, 'N': n}
            for c, use in M + [('curv', feas), ('reverse_m', feas)]:
                x = ratio(use(A), use(b), c); r[c] = f'{x[0]:.3f} (中位 {x[1]:.3f}, p {x[2]:.2g})'
            x, y = int(((A.feasible == 1) & (b.feasible == 0)).sum()), int(((A.feasible == 0) & (b.feasible == 1)).sum())
            r['可行 只有它/只有基準'] = f'{x}/{y} p{binomtest(min(x, y), x + y).pvalue if x + y else 1:.2g}'
            r['逾時/失敗'] = int((A.solved == 0).sum())
            rows.append(r)
    out += ['\n### 搜尋元件 ÷ split 基準 (同一個庫, 種子 0)\n', pd.DataFrame(rows).to_markdown(index=False)]
    # h0 3 個種子: 同一個庫 (同種子) 成對 + 合併 Wilcoxon
    rows = []
    for n in (2000, 4000, 8000):
        r, aa, bb = {'N': n}, [], []
        for s in (0, 1, 2):
            A, b = sel('h0', 'h0', n, s), sel('base', 'base', n, s)
            if A.empty or b.empty:
                continue
            x = ratio(feas(A), feas(b), 'cost'); r[f'時長 s{s}'] = f'{x[0]:.3f} (中位 {x[1]:.3f}, p {x[2]:.2g})'
            y = ratio(sol(A), sol(b), 't_ms'); r[f'搜尋時間 s{s}'] = f'{y[0]:.2f} (中位 {y[1]:.2f})'
            j = pd.concat([feas(A).cost.rename('a'), feas(b).cost.rename('b')], axis=1).dropna(); aa += list(j.a); bb += list(j.b)
            r[f'好/差 s{s}'] = f'{(j.a < j.b - 1e-9).sum()}/{(j.a > j.b + 1e-9).sum()}'
            u, v = int(((A.feasible == 1) & (b.feasible == 0)).sum()), int(((A.feasible == 0) & (b.feasible == 1)).sum())
            r[f'可行 只有h0/只有基準 s{s}'] = f'{u}/{v}'
        if aa:
            r['合併時長比'] = f'{np.mean(aa) / np.mean(bb):.3f} (p {wilcoxon(aa, bb).pvalue:.2g}, n {len(aa)})'
        rows.append(r)
    out += ['\n### 時間下界啟發函數 (h0) ÷ roadmap 啟發函數, 每個種子用同一個庫\n', pd.DataFrame(rows).to_markdown(index=False)]
    # N 之間 (3 種子, 9 種組合)
    rows = []
    for a, b in ((2000, 1000), (4000, 2000), (8000, 4000), (8000, 2000)):
        r = {'比較': f'N{a} ÷ N{b}'}
        ps = [(sel('base', 'base', a, i), sel('base', 'base', b, j)) for i in (0, 1, 2) for j in (0, 1, 2)]
        ps = [(x, y) for x, y in ps if len(x) and len(y)]
        for c, use in M[:4] + [('dimless', feas)]:
            r[c] = fmt9(rng(ps, c, use))
        rows.append(r)
    out += ['\n### 基準不同 N 之間 (3 個種子, 9 種組合)\n', pd.DataFrame(rows).to_markdown(index=False)]
    open(f'{OUT}/tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
