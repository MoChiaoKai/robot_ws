#!/usr/bin/env python3
"""
平行方式消融 (gpu_dbastar_bench.py 的 em_<設定>_<方式>) 的整理.
  warp    每條候選一個 warp, lane = 時間步 (現行)
  g16/g8  每條候選 16 / 8 個 lane, 一個 warp 放 2 / 4 條 (基元多半比 32 步短)
  thread  每條候選一個 thread, 一個 warp 同時檢查 32 條 (「每桶 32、一個 lane 一條基元」)
先確認各寫法的搜尋結果逐圖相同 (狀態、展開數、cost、檢查條數), 再比碰撞檢查 kernel 時間 (逐圖對 warp 的比值中位數, Wilcoxon).
每輪候選 = 每輪開的檢查數 (checked / rounds) 的中位數; GTX 1060 同時放 640 個 warp, thread 方式要約 2 萬條才填得滿.
輸出: results/analysis/gpu_dbastar/evalmap.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/gpu_dbastar/evalmap.md'
MODES = ['warp', 'g16', 'g8', 'thread']
SETS = [('k32', '平移 δ0.8 N1000（現在的預設）', ''),
        ('h0', '同上但 h = 時間下界（不查 roadmap）', ''),
        ('bins', '平移 + 分桶', ''),
        ('doc', 'doc_hybrid：SE(2) + 分桶 + 截斷 + SDF', ''),
        ('t06n8000', '平移 δ0.6 N8000', ''),
        ('t06n32000', '平移 δ0.6 N32000', ''),
        ('t06nmax', '平移 δ0.6 全部', ''),
        ('s06max', 'SE(2) δ0.6 全部（2836）', ''),
        ('s04max', 'SE(2) δ0.4 全部（6611）', ''),
        ('k32', '工廠地圖 7 張（平移 δ0.8 N1000）', '_fab')]
SAME = ['status', 'expands', 'cost', 'cost_search', 'checked', 'collision_free']


def same_as(w, t):
    return [c for c in SAME if not ((w[c] == t[c]).all() if w[c].dtype == object else np.allclose(w[c], t[c], rtol=1e-6))]


def main():
    lines = ['# 平行方式消融：每條候選一個 warp / 16 個 lane / 8 個 lane / 一個 thread', '',
             '比值 = 碰撞檢查 kernel 時間 ÷ warp 方式（逐圖中位數，< 1 代表比 warp 快）。', '',
             '| 設定 | 地圖 | 結果相同 | 每輪候選 | warp kernel | g16 | g8 | thread | 搜尋時間（warp） |',
             '|---|---|---|---|---|---|---|---|---|']
    for name, desc, tag in SETS:
        R = {}
        for m in MODES:
            try:
                R[m] = pd.read_csv(f'{B}/em_{name}_{m}{tag}.csv').set_index('map')
            except FileNotFoundError:
                pass
        if 'warp' not in R or len(R) < 2 or 'status' not in R['warp']:
            continue
        w = R['warp']
        idx = w.index
        for m in R:
            idx = idx.intersection(R[m].index)
        w = w.loc[idx]
        bad = {m: same_as(w, R[m].loc[idx]) for m in R if m != 'warp'}
        cells = []
        for m in MODES[1:]:
            if m not in R:
                cells.append('—')
                continue
            t = R[m].loc[idx]
            r = (t.t_eval_kernel_ms / w.t_eval_kernel_ms).median()
            p = wilcoxon(t.t_eval_kernel_ms, w.t_eval_kernel_ms).pvalue if len(idx) > 5 else float('nan')
            cells.append(f'{"**" if r < 1 else ""}{r:.2f}×{"**" if r < 1 else ""}（p = {p:.1g}）')
        per_round = (w.checked / w.rounds).median()
        lines.append(f'| {desc} | {len(idx)} | {"✅" if not any(bad.values()) else "❌"} | {per_round:.0f} | '
                     f'{w.t_eval_kernel_ms.median():.2f} ms | {" | ".join(cells)} | {w.time_search_ms.median():.1f} ms |')
        for m, cols in bad.items():
            if cols:
                lines.append(f'|  ↳ {m} 不同的欄位：{", ".join(cols)} | | | | | | | | |')
    open(OUT, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
