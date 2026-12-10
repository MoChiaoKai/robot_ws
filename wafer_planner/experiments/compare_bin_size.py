#!/usr/bin/env python3
"""
桶的大小 (gpu_dbastar_bench.py 的 bs_*): 平移 δ0.6 N8000 加 (v, ω) 分桶, 和不分桶比. 都是全 GPU 版 (--loop device).
  不分桶的時間用 dl_t0.6_n8000_dev (同一個新版主程式), 品質用 dl_t0.6_n8000_ddp (粗略軌跡和 _dev 完全相同).
  接點半徑 αδ = 0.3, 換成 v、ω 各是 1.5; bin15nb1 = 1.5 x 1.5 + 周圍 3x3 格, 候選集合和不分桶相同 (順序依桶排).
比值 = 逐圖成對 (都解出 / 都 DDP 可行) 的中位數, p = Wilcoxon.
輸出: results/analysis/gpu_dbastar/bins/README.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os

import pandas as pd
from scipy.stats import wilcoxon

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/gpu_dbastar/bins'
CFGS = [('dl_t0.6_n8000', '不分桶', '_dev'), ('bs_bin04x08', '0.4 × 0.8，只看同一桶（原本的桶）', ''),
        ('bs_bin08x16', '0.8 × 1.6，只看同一桶', ''), ('bs_bin15', '1.5 × 1.5（= 接點半徑），只看同一桶', ''),
        ('bs_bin15nb1', '1.5 × 1.5 + 周圍 3×3 桶（不漏）', '')]
SAME = ['status', 'cost', 'expands', 'nodes', 'candidates', 'checked', 'collision_free']


def traj_body(f):
    return [l for l in open(f) if not l.startswith('time_stamp:')] if os.path.exists(f) else None


def main():
    os.makedirs(OUT, exist_ok=True)
    base = pd.read_csv(f'{B}/dl_t0.6_n8000_dev.csv').set_index('map')
    based = pd.read_csv(f'{B}/dl_t0.6_n8000_ddp.csv').set_index('map')
    rows = []
    for c, name, tag in CFGS:
        s = pd.read_csv(f'{B}/{c}{tag}.csv').set_index('map')
        d = pd.read_csv(f'{B}/{c}_ddp.csv').set_index('map')
        ok = s.solved == 1
        both = ok & (base.solved == 1)
        f = d.ddp_feasible == 1
        fb = f & (based.ddp_feasible == 1)
        r = {'分桶': name, '粗略解': f'{int(ok.sum())}/{len(s)}', '每次展開的候選': (s.candidates / s.expands)[ok].median(),
             '展開數': s.expands[ok].median(), '搜尋 ms': s.time_search_ms[ok].median(),
             '篩候選 ms': s.t_filter_ms[ok].median(), '粗略解時長 s': s.cost[ok].median(),
             'DDP 可行': f'{int(f.sum())}/{len(d)}', 'DDP cost': d.ddp_cost[f].median()}
        if c != 'dl_t0.6_n8000':
            r['搜尋時間比'] = (s.time_search_ms / base.time_search_ms)[both].median()
            r['DDP cost 比'] = (d.ddp_cost / based.ddp_cost)[fb].mean()
            r['p'] = wilcoxon(d.ddp_cost[fb], based.ddp_cost[fb]).pvalue
            same = (s.loc[both[both].index, SAME] == base.loc[both[both].index, SAME]).all(axis=1)
            r['和不分桶結果完全相同'] = f'{int(same.sum())}/{int(both.sum())}'
        rows.append(r)
    T = pd.DataFrame(rows)
    txt = T.to_markdown(index=False, floatfmt='.3g')
    open(f'{OUT}/table.md', 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
