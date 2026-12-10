#!/usr/bin/env python3
"""
GPU db-A* 和 CPU 版 (dynoplan main_dbastar) 在 barn_test 260 張圖上的成對比較.
CPU 基準: results/benchmarks/drop_sources 的 distmatch_quota_b0, N = 1000 (平移模式、roadmap 啟發函數、FCL 車體方塊、
          weight_jerk 0.05、120 s), 之後接 dynoplan DDP (tsearch_max_rate 2.0).
GPU:      results/benchmarks/gpu_dbastar/<設定>.csv (gpu_dbastar_bench.py) 與 <設定>_ddp.csv (gpu_dbastar_ddp.py).
指標: 粗略解是否找到 (McNemar)、搜尋時間 (GPU 只算搜尋, 不含載入 / SDF / CUDA 初始化; CPU 的 time_search 也只算搜尋)、
      粗略解時長 (cost)、展開數、⑥ 精確連續碰撞檢查是否通過 (只有 GPU 版有)、DDP 可行與 DDP 後時長.
成對比值 = 每張圖 GPU / CPU 的中位數; p = Wilcoxon (兩邊都有值的圖).
用法: python3 compare_gpu_dbastar.py --configs cpu_k1 cpu_k32 doc doc_hybrid doc_k1
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_primitive_libs import fmt_p  # noqa: E402

WP = f'{_WS}/wafer_planner'
CPU = f'{WP}/results/benchmarks/drop_sources'
GPU = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/gpu_dbastar'


def cpu_rows():
    d = pd.read_csv(f'{CPU}/results.csv')
    d = d[(d.type == 'distmatch_quota_b0') & (d.N == 1000)].copy()
    rows = []
    for _, r in d.iterrows():
        m = r['map']
        f = f'{CPU}/dbastar/{m}/distmatch_quota_b0_1000_r0_result.yaml'
        res = yaml.load(open(f), Loader=yaml.CSafeLoader) if os.path.exists(f) else {}
        dd = res.get('data') or {}
        rows.append(dict(map=m, solved=int(r.solved_raw), time_search_ms=res.get('time_search', np.nan),
                         cost=res.get('cost', np.nan) if r.solved_raw else np.nan,
                         expands=float(dd.get('expands', np.nan)), checked=float(dd.get('num_col_motions', np.nan)),
                         ddp_feasible=int(r.feasible), ddp_cost=r.cost_first if r.feasible else np.nan))
    return pd.DataFrame(rows).set_index('map')


def gpu_rows(cfg):
    d = pd.read_csv(f'{GPU}/{cfg}.csv').set_index('map')
    d['cost'] = d.cost.where(d.solved == 1)
    if os.path.exists(f'{GPU}/{cfg}_ddp.csv'):
        dd = pd.read_csv(f'{GPU}/{cfg}_ddp.csv').set_index('map')
        d['ddp_feasible'] = dd.ddp_feasible
        d['ddp_cost'] = dd.ddp_cost.where(dd.ddp_feasible == 1)
    return d


def paired(g, c, col):
    j = pd.concat([g[col].rename('g'), c[col].rename('c')], axis=1).dropna()
    if len(j) < 5:
        return '—'
    j = j[(j.g > 0) & (j.c > 0)]
    r = (j.g / j.c).median()
    try:
        p = wilcoxon(j.g, j.c).pvalue if (j.g != j.c).any() else 1.0
    except ValueError:
        p = 1.0
    return f'{r:.3g} ({fmt_p(p)}, n={len(j)})'


def mcnemar(a, b):
    a, b = a.fillna(0).astype(int), b.fillna(0).astype(int)
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return f'{only_a} / {only_b} ({fmt_p(p)})'


FAB_CPU = f'{WP}/results/analysis/fab_skeleton/dbastar_raw'
ABL_NAME = dict(abl_se2='+ SE(2)', abl_bins='+ 分桶', abl_topk='+ 碰撞前截斷', abl_sdf='+ SDF 碰撞 (兩個圓)',
                abl_hybrid='+ hybrid 碰撞', abl_pen='+ 品質懲罰', abl_h0='+ h = 時間下界',
                doc_hybrid='全部 (doc_hybrid)', doc='全部 (doc)', doc_hybrid_nobins='全部但不分桶 (doc_hybrid_nobins)')


def ablation(configs, base='cpu_k32'):
    """元件消融: 每組和 cpu_k32 (現行 CPU 設定, 每輪 32 個) 逐圖比較."""
    if not os.path.exists(f'{GPU}/{base}.csv'):
        return []
    b = gpu_rows(base)
    lines = ['', f'元件消融 (和 {base} 逐圖比較, 比值 = 該組 / {base} 的中位數):', '',
             '| 加入的元件 | 粗略解 | 搜尋時間 | 粗略解時長 | 展開數 | DDP 可行 (只有該組 / 只有基準) | DDP 後時長 |',
             '|' + '---|' * 7]
    lines.append(f'| 基準 {base} | {int(b.solved.sum())}/{len(b)} | {b.time_search_ms.median():.1f} ms | '
                 f'{b.cost.median():.2f} s | {b.expands.median():.0f} | {int(b.ddp_feasible.sum())} | '
                 f'{b.ddp_cost.median():.2f} s |')
    for cfg in configs:
        if not os.path.exists(f'{GPU}/{cfg}.csv'):
            continue
        g = gpu_rows(cfg).reindex(b.index)
        has_ddp = 'ddp_feasible' in g
        lines.append(f'| {ABL_NAME.get(cfg, cfg)} | {int(g.solved.sum())}/{len(g)} | {paired(g, b, "time_search_ms")} | '
                     f'{paired(g, b, "cost")} | {paired(g, b, "expands")} | '
                     f'{mcnemar(g.ddp_feasible, b.ddp_feasible) if has_ddp else "—"} | '
                     f'{paired(g, b, "ddp_cost") if has_ddp else "—"} |')
    return lines


def fab(configs):
    """工廠地圖 7 條任務: CPU 版是 fab_skeleton 實驗的 db-A* (同庫, roadmap 8000 點自己建, 單核, 上限 300 s)."""
    maps = open(f'{WP}/data/envs/fab/maps.txt').read().split()
    lines = ['', '工廠地圖 (7 條任務): 搜尋時間 ms / 粗略解時長 s / 展開數', '',
             '| 任務 | CPU | ' + ' | '.join(f'GPU {c}' for c in configs) + ' |', '|' + '---|' * (2 + len(configs))]
    tabs = {c: pd.read_csv(f'{GPU}/{c}_fab.csv').set_index('map') for c in configs if os.path.exists(f'{GPU}/{c}_fab.csv')}
    for m in maps:
        f = f'{FAB_CPU}/{m}_q1000_result.yaml'
        r = yaml.load(open(f), Loader=yaml.CSafeLoader) if os.path.exists(f) else {}
        cpu = (f"{r['time_search']:.0f} / {r['cost']:.1f} / {int(float(r['data']['expands']))}"
               if r.get('solved') else '未解出')
        cells = []
        for c in configs:
            g = tabs.get(c)
            if g is None or m not in g.index or g.loc[m, 'solved'] != 1:
                cells.append('未解出')
            else:
                cells.append(f"{g.loc[m, 'time_search_ms']:.1f} / {g.loc[m, 'cost']:.1f} / {int(g.loc[m, 'expands'])}")
        lines.append(f'| {m[5:]} | {cpu} | ' + ' | '.join(cells) + ' |')
    for c, g in tabs.items():
        if os.path.exists(f'{GPU}/{c}_fab_ddp.csv'):
            dd = pd.read_csv(f'{GPU}/{c}_fab_ddp.csv')
            lines.append(f'- {c}: dynoplan DDP 可行 {int(dd.ddp_feasible.sum())}/{len(dd)}, '
                         f'時長 {", ".join(f"{v:.1f}" for v in dd.ddp_cost.dropna())}')
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', default=['cpu_k1', 'cpu_k32', 'doc', 'doc_hybrid', 'doc_k1'])
    ap.add_argument('--fab_configs', nargs='+', default=['cpu_k1', 'cpu_k32', 'doc', 'doc_hybrid'])
    ap.add_argument('--ablation', nargs='+', default=['abl_se2', 'abl_bins', 'abl_topk', 'abl_sdf', 'abl_hybrid',
                                                      'abl_pen', 'abl_h0', 'doc_hybrid', 'doc_hybrid_nobins', 'doc'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    c = cpu_rows()
    lines = []
    head = '| 設定 | 粗略解 | 搜尋時間 ms (中位數) | 粗略解時長 s | 展開數 | ⑥ 粗略解通過 | DDP 可行 | DDP 後時長 s |'
    lines += [head, '|' + '---|' * 8]
    lines.append(f'| CPU (dynoplan) | {c.solved.sum()}/{len(c)} | {c.time_search_ms.median():.0f} | '
                 f'{c.cost.median():.2f} | {c.expands.median():.0f} | — | {c.ddp_feasible.sum()} | {c.ddp_cost.median():.2f} |')
    rows = {}
    for cfg in args.configs:
        if not os.path.exists(f'{GPU}/{cfg}.csv'):
            continue
        g = gpu_rows(cfg).reindex(c.index)
        rows[cfg] = g
        ddp_f = f'{int(g.ddp_feasible.sum())}' if 'ddp_feasible' in g else '—'
        ddp_c = f'{g.ddp_cost.median():.2f}' if 'ddp_cost' in g else '—'
        lines.append(f'| GPU {cfg} | {int(g.solved.sum())}/{len(g)} | {g.time_search_ms.median():.1f} | '
                     f'{g.cost.median():.2f} | {g.expands.median():.0f} | {int(g.coarse_verified.sum())} | {ddp_f} | {ddp_c} |')
    lines += ['', '成對比較 (GPU / CPU, 每張圖比值的中位數):', '',
              '| 設定 | 粗略解 只有 GPU / 只有 CPU | 搜尋時間 | 粗略解時長 | 展開數 | DDP 可行 只有 GPU / 只有 CPU | DDP 後時長 |',
              '|' + '---|' * 7]
    for cfg, g in rows.items():
        ddp_m = mcnemar(g.ddp_feasible, c.ddp_feasible) if 'ddp_feasible' in g else '—'
        ddp_c = paired(g, c, 'ddp_cost') if 'ddp_cost' in g else '—'
        lines.append(f'| {cfg} | {mcnemar(g.solved, c.solved)} | {paired(g, c, "time_search_ms")} | '
                     f'{paired(g, c, "cost")} | {paired(g, c, "expands")} | {ddp_m} | {ddp_c} |')
    lines += ['', 'GPU 時間拆解 (中位數, ms):', '',
              '| 設定 | 搜尋 | 取出 (排序) | 篩候選 | 檢查 | 去重 | 輪數 | SDF 建立 | 上傳 (含 CUDA 初始化) | ⑥ 驗證 |',
              '|' + '---|' * 11]
    for cfg, g in rows.items():
        lines.append(f'| {cfg} | {g.time_search_ms.median():.1f} | {g.t_select_ms.median():.1f} | '
                     f'{g.t_filter_ms.median():.1f} | {g.t_eval_ms.median():.1f} | {g.t_dedup_ms.median():.1f} | '
                     f'{g.rounds.median():.0f} | {g.time_sdf_ms.median():.1f} | {g.time_upload_ms.median():.0f} | '
                     f'{g.time_verify_ms.median():.1f} |')
    lines += ['', '搜尋時間分布 (ms): 10% / 50% / 90% / 最大', '']
    lines.append(f'- CPU: ' + ' / '.join(f'{c.time_search_ms.quantile(q):.0f}' for q in (.1, .5, .9, 1)))
    for cfg, g in rows.items():
        lines.append(f'- {cfg}: ' + ' / '.join(f'{g.time_search_ms.quantile(q):.1f}' for q in (.1, .5, .9, 1)))
    lines += ablation(args.ablation)
    lines += fab(args.fab_configs)
    text = '\n'.join(lines)
    print(text)
    open(f'{OUT}/summary.md', 'w').write(text + '\n')


if __name__ == '__main__':
    main()
