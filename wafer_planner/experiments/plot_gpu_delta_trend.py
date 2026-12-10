#!/usr/bin/env python3
"""
δ 消融的趨勢圖 (讀 compare_gpu_delta.py 輸出的 per_map.csv).
左右兩張: 平移庫 | SE(2) 庫. x = GPU 搜尋時間中位數 (ms, 對數), y = DDP cost 平均 (s), 只算每組設定都 DDP 可行的圖
(同一組圖才能比). 顏色 = δ (由淺到深 = 0.8 → 0.4), 點旁數字 = N ('全部' = 去重後挑得到的全部).
搜尋時間是舊版 (--loop host) 量的, 只看相對.
輸出: results/analysis/gpu_dbastar/delta/trend.png
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

OUT = f'{_WS}/wafer_planner/results/analysis/gpu_dbastar/delta'
COLOR = {0.8: '#86b6ef', 0.7: '#5598e7', 0.6: '#eb6834', 0.5: '#1c5cab', 0.4: '#0d366b'}   # δ0.6 (建議值) 用橘色突顯
INK, MUTED, GRID, BG = '#1f1f1e', '#6b6a63', '#e4e3df', '#fcfcfb'
MIN_COMMON = 200   # 共同可行圖太少時, 拿掉可行數最少的設定


def label(n, full):
    return f'全部 {n}' if full else (f'{n // 1000}k' if n >= 1000 else f'{n}')


def main():
    plt.rcParams['font.family'] = 'Noto Sans CJK JP'
    d = pd.read_csv(f'{OUT}/per_map.csv')
    feas = d.pivot(index='map', columns='config', values='ddp_feasible').eq(1)
    dropped = []
    while feas.all(axis=1).sum() < MIN_COMMON:
        worst = feas.sum().idxmin()
        dropped.append(worst)
        feas = feas.drop(columns=worst)
    common = feas.index[feas.all(axis=1)]
    d = d[~d.config.isin(dropped)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), facecolor=BG, sharey=True)
    for ax, (mode, name) in zip(axes, [('t', '平移庫'), ('s', 'SE(2) 庫')]):
        ax.set_facecolor(BG)
        for dl, c in COLOR.items():
            g = d[(d['mode'] == mode) & (d.delta == dl)]
            pts = []
            for (n, full), h in g.groupby(['N', 'N_all']):
                h = h.set_index('map')
                pts.append((n, full, h.time_search_ms[h.solved == 1].median(), h.ddp_cost.reindex(common).mean()))
            if not pts:
                continue
            pts.sort()
            ns, fulls, x, y = zip(*pts)
            ax.plot(x, y, color=c, lw=2, marker='o', ms=7, mec=BG, mew=1.5, label=f'δ {dl}')
            for n, full, xi, yi in pts:
                ax.annotate(label(n, full), (xi, yi), xytext=(5, 5), textcoords='offset points', fontsize=7.5, color=MUTED)
        ax.set_xscale('log')
        ax.set_title(name, color=INK, fontsize=12, loc='left')
        ax.set_xlabel('GPU 搜尋時間中位數（ms，對數；舊版 host 迴圈量的）', color=INK)
        ax.grid(True, which='major', color=GRID, lw=0.8)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        for s in ['left', 'bottom']:
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc='upper right')
    axes[0].set_ylabel(f'DDP cost 平均（s，{len(common)} 張全部可行的圖）', color=INK)
    note = f'（拿掉可行圖太少的：{"、".join(dropped)}）' if dropped else ''
    fig.suptitle(f'δ、N、平移 / SE(2) 的趨勢：越左下越好，點旁 = N{note}', color=INK, fontsize=12, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(f'{OUT}/trend.png', dpi=150)
    print(f'{OUT}/trend.png, 共同圖 {len(common)} 張, 拿掉 {dropped}')


if __name__ == '__main__':
    main()
