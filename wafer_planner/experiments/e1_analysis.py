#!/usr/bin/env python3
"""
E1 消融: 硬體 x batch (12-08). 主設定 = LD-90 TIP 庫 s0 (N4000) + GPU db-A* 主設定 (tipld90s_fb_s0: δ0.6、時間下界 h、
分桶 1.5、截斷 64/16、有退路的截斷), BARN 260 張, 每組 1 次, 依序跑 (同一時間只有一組).
硬體: GPU = GTX 1060 (--backend gpu, 全 GPU 迴圈); CPU = i7-8700 (6 核 12 緒), 同一演算法的 CPU 版 (cpu_planner.cpp, -O3),
      OpenMP 1 / 6 / 12 執行緒. batch: 1 (= 原本的 A*) / 32 (主設定).
指標: 解出率; 和同 batch 的 GPU 逐張比 (解出、搜尋代價、展開數是否完全相同); 搜尋時間 (中位數、p90、
      逐張比值的幾何平均與中位數, Wilcoxon); 每輪時間 (= 搜尋時間 / 輪數); batch 1 vs 32 的搜尋代價.
用法: python3 e1_analysis.py  -> results/analysis/e1/README.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_primitive_libs import fmt_p  # noqa: E402

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/e1'
HW = [('gpu', 'GPU (GTX 1060)'), ('cpu1', 'CPU 1 緒'), ('cpu6', 'CPU 6 緒'), ('cpu12', 'CPU 12 緒')]


def load(hw, b):
    f = f'{B}/e1_{hw}_b{b}.csv'
    if hw == 'gpu':   # 12-09 GPU 最新版 (_fd: 粗篩 + radix 截斷 + 近鄰雜湊格, 複雜度同 CPU 版); 沒有才用舊的
        for t in ('_fd2', '_fd', '_og'):
            if os.path.exists(f'{B}/e1_gpu_b{b}{t}.csv'):
                f = f'{B}/e1_gpu_b{b}{t}.csv'
                break
    return pd.read_csv(f) if os.path.exists(f) else None


def geo(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else np.nan


def workload_section():
    """12-08/09 補充: 每輪工作量變大時 CPU / GPU 時間比怎麼變 (batch 32, 其餘同主設定, 都依序單獨跑)."""
    sets = [('主設定（兩邊都有粗篩）', 'e1_{h}_b32', {'gpu': 'e1_gpu_b32_fd2'}),
            ('兩邊都不粗篩（`--obs_grid 0`）', 'e1_{h}_b32_noog', {'gpu': 'e1_gpu_b32_fd2_noog'}),
            ('拿掉截斷（top-K 與退路）', 'e1k_noK_{h}', {'gpu': 'e1k_noK_gpu_fd2'}),
            ('N 5974（同挑選，池用完）', 'e1n_all_n5974_{h}', {'gpu': 'e1n_all_n5974_gpu_fd2'}),
            ('N 4000（不去重 r0）', 'e1n_r0_n4000_{h}', {'gpu': 'e1n_r0_n4000_gpu_fd2'}),
            ('N 8000（r0）', 'e1n_r0_n8000_{h}', {'gpu': 'e1n_r0_n8000_gpu_fd2'}),
            ('N 16000（r0）', 'e1n_r0_n16000_{h}', {'gpu': 'e1n_r0_n16000_gpu_fd2'})]
    rows = []
    for lab, pat, ov in sets:
        D = {h: pd.read_csv(f"{B}/{ov.get(h, pat.format(h=h))}.csv") for h in ('gpu', 'cpu1', 'cpu6', 'cpu12')}
        g = D['gpu']
        row = {'設定': lab, '每輪檢查碰撞 (條)': (g.checked / g.rounds).median(), '搜尋代價 平均': g.cost_search.mean(),
               'GPU (ms)': g.time_search_ms.median()}
        same = True
        for h, hl in (('cpu1', 'CPU 1 緒'), ('cpu6', 'CPU 6 緒'), ('cpu12', 'CPU 12 緒')):
            m = D[h].merge(g, on='map', suffixes=('', '_g'))
            same &= bool(((m.solved == m.solved_g) & np.isclose(m.cost_search, m.cost_search_g, atol=1e-4)
                          & (m.expands == m.expands_g)).all())
            row[f'{hl} / GPU'] = geo(m.time_search_ms / m.time_search_ms_g)
        for k, kl in (('t_filter_ms', '篩候選'), ('t_eval_ms', '碰撞'), ('t_dedup_ms', '去重')):
            row[f'{kl} GPU / CPU12 (ms)'] = f"{g[k].median():.2f} / {D['cpu12'][k].median():.2f}"
        row['結果全同'] = 'O' if same else 'X'
        rows.append(row)
    W = pd.DataFrame(rows)
    return ['## 補充：每輪工作量對 CPU / GPU 時間比的影響（batch 32，> 1 = GPU 快）', '',
            '每組只改一個因素，其餘同主設定；r0 = 同一個 TIP 挑選但不做全庫去重（才能挑到 8000 以上）。時間比是逐張比值的幾何平均，各階段是中位數。', '',
            W.to_markdown(index=False, floatfmt='.3g'), '']


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, same_rows = [], []
    D = {(hw, b): load(hw, b) for hw, _ in HW for b in (1, 32)}
    for b in (1, 32):
        ref = D[('gpu', b)]
        for hw, lab in HW:
            d = D[(hw, b)]
            if d is None:
                continue
            t = d.time_search_ms
            row = {'batch': b, '硬體': lab, '解出': f'{int(d.solved.sum())}/{len(d)}',
                   '搜尋時間 中位數 (ms)': t.median(), 'p90 (ms)': t.quantile(0.9),
                   '輪數 中位數': d.rounds.median(), '每輪 (ms) 中位數': (t / d.rounds.clip(lower=1)).median()}
            if ref is not None and hw != 'gpu':
                m = d.merge(ref, on='map', suffixes=('', '_g'))
                same = ((m.solved == m.solved_g) & (np.isclose(m.cost_search, m.cost_search_g, atol=1e-4))
                        & (m.expands == m.expands_g)).sum()
                same_rows.append({'batch': b, '硬體': lab, '和 GPU 結果完全相同': f'{int(same)}/{len(m)}'})
                r = m.time_search_ms / m.time_search_ms_g
                row['時間 / GPU (幾何平均)'] = geo(r)
                row['時間 / GPU (逐張中位數)'] = r.median()
                row['p (vs GPU)'] = fmt_p(wilcoxon(m.time_search_ms, m.time_search_ms_g).pvalue)
            rows.append(row)
    T = pd.DataFrame(rows)
    S = pd.DataFrame(same_rows)

    # batch 1 vs 32 (同硬體): 速度與搜尋代價 (結果和硬體無關, 用 GPU 的)
    bb = []
    for hw, lab in HW:
        d1, d32 = D[(hw, 1)], D[(hw, 32)]
        if d1 is None or d32 is None:
            continue
        m = d1.merge(d32, on='map', suffixes=('_1', '_32'))
        r = m.time_search_ms_32 / m.time_search_ms_1
        bb.append({'硬體': lab, 'batch 32 / batch 1 時間 (幾何平均)': geo(r), '逐張中位數': r.median(),
                   'p': fmt_p(wilcoxon(m.time_search_ms_32, m.time_search_ms_1).pvalue),
                   '展開數 中位數 b1 → b32': f'{m.expands_1.median():.0f} → {m.expands_32.median():.0f}'})
    BB = pd.DataFrame(bb)
    q = ''
    if D[('gpu', 1)] is not None and D[('gpu', 32)] is not None:
        m = D[('gpu', 1)].merge(D[('gpu', 32)], on='map', suffixes=('_1', '_32'))
        m = m[(m.solved_1 == 1) & (m.solved_32 == 1)]
        r = m.cost_search_32 / m.cost_search_1
        q = (f'搜尋代價 (粗略解的 g) batch 32 / batch 1: 幾何平均 {geo(r):.3f}, 逐張中位數 {r.median():.3f}, '
             f'p = {fmt_p(wilcoxon(m.cost_search_32, m.cost_search_1).pvalue)} (兩邊都解出 {len(m)} 張)')

    qt = []
    g = D[('gpu', 32)]
    for hw, lab in HW[1:]:
        d = D[(hw, 32)]
        if g is None or d is None:
            continue
        m = d.merge(g, on='map', suffixes=('', '_g'))
        r = m.time_search_ms / m.time_search_ms_g
        q4 = pd.qcut(m.time_search_ms_g.rank(method='first'), 4, labels=['Q1 (最易)', 'Q2', 'Q3', 'Q4 (最難)'])
        qt.append({'硬體': lab, **{k: geo(r[q4 == k]) for k in q4.cat.categories}})
    QT = pd.DataFrame(qt)
    md = ['# E1 硬體 × batch（BARN 260 張，LD-90 主設定）', '',
          '設定：LD-90 TIP 庫 s0（N4000）、δ0.6、時間下界 h、分桶 1.5、碰撞前截斷 64/16、有退路的截斷（= `tipld90s_fb_s0`），只換硬體與 batch。',
          'GPU = GTX 1060，整個搜尋在 GPU 上（`--loop device`）；CPU = i7-8700（6 核 12 緒），同一演算法的 CPU 版（`cpu_planner.cpp`，-O3 -march=native，OpenMP）。',
          '搜尋時間只算搜尋（不含載入基元庫、距離場、上傳）。每組 1 次，依序跑。',
          'GPU 版的三個步驟改成和 CPU 版同樣的演算法複雜度（結果逐張不變）：方塊碰撞先用 0.25 m 均勻格粗篩（`--obs_grid`，12-08）、截斷用 radix select 找第 K 名（`--topk_select`，12-09，舊版兩兩比較 O(n²)）、同一輪新節點的近鄰用雜湊格（`--conf_hash`，12-09，舊版兩兩比較 O(E²)）。GPU 結果檔 `*_fd.csv`；舊版在 `e1_gpu_b*.csv`（都沒有）與 `*_og.csv`（只有粗篩）。', '',
          '## 結果和硬體無關（和同 batch 的 GPU 逐張比：解出、搜尋代價、展開數）', '', S.to_markdown(index=False), '',
          '## 搜尋時間', '', T.to_markdown(index=False, floatfmt='.3g'), '',
          '## batch 32：依難度（GPU 搜尋時間四分位）的 CPU / GPU 時間比（幾何平均，< 1 = CPU 快）', '',
          QT.to_markdown(index=False, floatfmt='.2f'), '',
          '## batch 32 vs batch 1（同硬體）', '', BB.to_markdown(index=False, floatfmt='.3g'), '', q, '']
    md += workload_section()
    open(f'{OUT}/README.md', 'w').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
