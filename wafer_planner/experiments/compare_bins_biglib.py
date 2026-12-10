#!/usr/bin/env python3
"""
大庫 + 分桶 (gpu_dbastar_bench.py 的 bs_<庫>_<桶>): 分桶能不能讓大庫用得起?
每組分桶設定和三種不分桶的設定成對比 (兩邊都 DDP 可行的圖, DDP cost 平均的比值, Wilcoxon):
  (1) 同一個大庫不分桶: 分桶掉多少品質、快多少
  (2) 同模式、搜尋時間最接近的小庫不分桶: 一樣快時誰好 (關鍵)
  (3) 平移 δ0.6 N8000 不分桶 (目前建議)
時間都用全 GPU 版 (<設定>_dev.csv 或 bs_*); SE(2) δ0.4 全部沒有重量, 用舊版時間並標註.
圖: x = 搜尋時間中位數 (對數), y = 共同可行圖的 DDP cost 平均; 線 = 不分桶的 N 系列, 點 = 分桶.
輸出: results/analysis/gpu_dbastar/bins/biglib.md、biglib.png
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/gpu_dbastar/bins'
REF = 'dl_t0.6_n8000'
# 不分桶的系列: (名稱, [設定...])
FAMILIES = [('平移 δ0.6', ['dl_t0.6_n1000', 'dl_t0.6_n2000', 'dl_t0.6_n4000', 'dl_t0.6_n8000', 'dl_t0.6_n16000',
                            'dl_t0.6_n32000']),
            ('SE(2) δ0.6', ['dl_s0.6_n500', 'dl_s0.6_n1000', 'dl_s0.6_n2000', 'dl_s0.6_nmax']),
            ('SE(2) δ0.5', ['dl_s0.5_n500', 'dl_s0.5_n1000', 'dl_s0.5_n2000', 'dl_s0.5_n4000', 'dl_s0.5_nmax']),
            ('SE(2) δ0.4', ['dl_s0.4_n1000', 'dl_s0.4_n2000', 'dl_s0.4_n4000', 'dl_s0.4_nmax'])]
BINS = [('bs_s05max_bin08x16', 'dl_s0.5_nmax'), ('bs_s05max_bin15', 'dl_s0.5_nmax'),
        ('bs_s04max_bin08x16', 'dl_s0.4_nmax'), ('bs_s04max_bin15', 'dl_s0.4_nmax'),
        ('bs_t06n32000_bin08x16', 'dl_t0.6_n32000'), ('bs_t06n32000_bin15', 'dl_t0.6_n32000')]
NAME = {'bs_s05max_bin08x16': 'SE(2) δ0.5 全部 4244 + 桶 0.8×1.6', 'bs_s05max_bin15': 'SE(2) δ0.5 全部 4244 + 桶 1.5×1.5',
        'bs_s04max_bin08x16': 'SE(2) δ0.4 全部 6611 + 桶 0.8×1.6', 'bs_s04max_bin15': 'SE(2) δ0.4 全部 6611 + 桶 1.5×1.5',
        'bs_t06n32000_bin08x16': '平移 δ0.6 N32000 + 桶 0.8×1.6', 'bs_t06n32000_bin15': '平移 δ0.6 N32000 + 桶 1.5×1.5'}
INK, MUTED, GRID, BG = '#1f1f1e', '#6b6a63', '#e4e3df', '#fcfcfb'
COLOR = {'平移 δ0.6': '#eb6834', 'SE(2) δ0.6': '#86b6ef', 'SE(2) δ0.5': '#3987e5', 'SE(2) δ0.4': '#0d366b'}


def search(c):
    """全 GPU 版的搜尋結果 (bs_* 本身就是新版; dl_* 用 _dev, 沒有就用舊版)."""
    for f, new in [(f'{B}/{c}_dev.csv', True), (f'{B}/{c}.csv', False)]:
        if os.path.exists(f):
            return pd.read_csv(f).set_index('map'), new
    raise FileNotFoundError(c)


def ddp(c):
    return pd.read_csv(f'{B}/{c}_ddp.csv').set_index('map')


def label(c):
    if c in NAME:
        return NAME[c]
    m, d, n = c.split('_')[1][0], c.split('_')[1][1:], c.split('_')[2][1:]
    return f'{"平移" if m == "t" else "SE(2)"} δ{d} {"全部" if n == "max" else "N" + n}'


def pair(a, b):
    x, y = ddp(a), ddp(b)
    f = (x.ddp_feasible == 1) & (y.ddp_feasible == 1)
    r = x.ddp_cost[f].mean() / y.ddp_cost[f].mean()
    p = wilcoxon(x.ddp_cost[f], y.ddp_cost[f]).pvalue if (x.ddp_cost[f] != y.ddp_cost[f]).any() else 1.0
    return r, p, int(f.sum())


def fmt(r, p):
    star = '**' if p < 0.05 else ''
    return f'{star}{r:.3f}{star}（p {p:.2g}）'


def main():
    os.makedirs(OUT, exist_ok=True)
    T, NEWV = {}, {}
    for _, cs in FAMILIES:
        for c in cs:
            s, new = search(c)
            T[c], NEWV[c] = s.time_search_ms[s.solved == 1].median(), new
    for c, _ in BINS:
        s = pd.read_csv(f'{B}/{c}.csv').set_index('map')
        T[c], NEWV[c] = s.time_search_ms[s.solved == 1].median(), True

    rows = []
    for c, full in BINS:
        s = pd.read_csv(f'{B}/{c}.csv').set_index('map')
        d = ddp(c)
        fam = [cs for _, cs in FAMILIES if full in cs][0]
        near = min([x for x in fam if x != full], key=lambda x: abs(T[x] - T[c]) / T[c])
        r1, p1, _ = pair(c, full)
        r2, p2, n2 = pair(c, near)
        r3, p3, _ = pair(c, REF)
        rows.append({'分桶設定': NAME[c], '解出': f'{int((s.solved == 1).sum())}/{len(s)}',
                     '超時': int((s.status == 'MAX_TIME').sum()), '每次展開的候選': (s.candidates / s.expands)[s.solved == 1].median(),
                     '搜尋 ms': T[c], 'DDP 可行': f'{int((d.ddp_feasible == 1).sum())}/{len(d)}',
                     f'(1) ÷ 同庫不分桶': f'{fmt(r1, p1)}；時間 {T[c] / T[full]:.2f} 倍' + ('' if NEWV[full] else '（不分桶用舊版時間）'),
                     '(2) ÷ 一樣快的小庫': f'{label(near)}（{T[near]:.0f} ms）：{fmt(r2, p2)}',
                     '(3) ÷ 平移 δ0.6 N8000': fmt(r3, p3)})
    tab = pd.DataFrame(rows)
    nob = pd.DataFrame([{'設定': label(c), '搜尋 ms': T[c], '時間版本': '全 GPU' if NEWV[c] else '舊版',
                         'DDP cost 比 ÷ 平移 δ0.6 N8000': fmt(*pair(c, REF)[:2]) if c != REF else '基準'}
                        for _, cs in FAMILIES for c in cs])
    txt = ('### 大庫 + 分桶（粗體 = p < 0.05；比值 < 1 = 分桶設定比較好）\n\n' + tab.to_markdown(index=False, floatfmt='.3g') +
           '\n\n### 不分桶的對照組\n\n' + nob.to_markdown(index=False, floatfmt='.3g') + '\n')
    open(f'{OUT}/biglib.md', 'w').write(txt)
    print(txt)

    # 圖: 共同可行圖上的 DDP cost 平均
    allc = [c for _, cs in FAMILIES for c in cs] + [c for c, _ in BINS]
    feas = pd.DataFrame({c: ddp(c).ddp_feasible == 1 for c in allc})
    dropped = []
    while feas.all(axis=1).sum() < 200:
        w = feas.sum().idxmin()
        dropped.append(w)
        feas = feas.drop(columns=w)
    common = feas.index[feas.all(axis=1)]
    y = {c: ddp(c).ddp_cost.reindex(common).mean() for c in allc if c not in dropped}
    plt.rcParams['font.family'] = 'Noto Sans CJK JP'
    fig, ax = plt.subplots(figsize=(9, 5.6), facecolor=BG)
    ax.set_facecolor(BG)
    for name, cs in FAMILIES:
        cs = [c for c in cs if c in y]
        ax.plot([T[c] for c in cs], [y[c] for c in cs], color=COLOR[name], lw=2, marker='o', ms=6, mec=BG, mew=1.2,
                label=f'{name}（不分桶，N 由小到大）')
        for c in cs:
            ax.annotate(label(c).split(' ')[-1], (T[c], y[c]), xytext=(4, 4), textcoords='offset points', fontsize=7,
                        color=MUTED)
    for c, full in BINS:
        if c not in y:
            continue
        name = [n for n, cs in FAMILIES if full in cs][0]
        mk = 's' if 'bin08x16' in c else 'D'
        ax.plot(T[c], y[c], marker=mk, ms=8, color=COLOR[name], mec=INK, mew=1.0, ls='none')
        ax.annotate('桶 ' + ('0.8×1.6' if 'bin08x16' in c else '1.5×1.5'), (T[c], y[c]), xytext=(5, -10),
                    textcoords='offset points', fontsize=7.5, color=INK)
    ax.plot([], [], 's', color=MUTED, mec=INK, label='大庫 + 桶 0.8×1.6')
    ax.plot([], [], 'D', color=MUTED, mec=INK, label='大庫 + 桶 1.5×1.5')
    ax.set_xscale('log')
    ax.set_xlabel('搜尋時間中位數（ms，對數；全 GPU 版，SE(2) δ0.4 全部是舊版時間）', color=INK)
    ax.set_ylabel(f'DDP cost 平均（s，{len(common)} 張全部可行的圖）', color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
    note = f'（拿掉可行圖太少的：{"、".join(label(c) for c in dropped)}）' if dropped else ''
    ax.set_title(f'大庫 + 分桶 vs 不分桶的小庫：越左下越好{note}', color=INK, fontsize=11, loc='left')
    fig.tight_layout()
    fig.savefig(f'{OUT}/biglib.png', dpi=150)
    print(f'{OUT}/biglib.png 共同圖 {len(common)}，拿掉 {dropped}')


if __name__ == '__main__':
    main()
