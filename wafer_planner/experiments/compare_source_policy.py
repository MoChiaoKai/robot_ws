#!/usr/bin/env python3
"""
基元池的來源怎麼選: decision maker (依訓練解決定) vs 舊版固定比例 (40% seg / 15% static / 45% syn).
三個池都是 16000 組起終點對 → 優化 → split → 碰撞過濾, 再做成同樣的平移 δ0.6 β=0 quota 庫 (同 dl_t0.6):
  rnd   原本固定比例 (chunks_distmatch, 10-20)        搜尋設定 dl_t0.6_n<N>
  rnd2  固定比例, 同一組起終點對重新生成 (chunks_dm_src_full, 11-06; 看生成本身的雜訊)   src_rnd2_n<N>
  dec   decision maker v1: 依新不新 (chunks_dmdec)    src_dec_n<N>
  qual  decision maker v2: 依訓練解那一段的品質 (chunks_dmqual)   src_qual_n<N>
比較: 池的組成 + BARN 260 張的 GPU db-A* (解出、搜尋時間) + DDP (兩邊都可行的圖上 DDP cost 平均的比值, Wilcoxon).
輸出: results/analysis/source_policy/compare.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks/gpu_dbastar'
PRIMS = f'{WP}/data/primitives'
OUT = f'{WP}/results/analysis/source_policy'
NS = [1000, 2000, 4000, 8000]
POOLS = {'rnd': 'chunks_distmatch', 'rnd2': 'chunks_dm_src_full', 'dec': 'chunks_dmdec', 'qual': 'chunks_dmqual'}
NAME = {'rnd': '固定比例（原本）', 'rnd2': '固定比例（重新生成）', 'dec': '依新不新（v1）', 'qual': '依品質（v2）'}


def cfg(src, n):
    return f'dl_t0.6_n{n}' if src == 'rnd' else f'src_{src}_n{n}'


def search(c):
    f = f'{B}/{c}_dev.csv' if os.path.exists(f'{B}/{c}_dev.csv') else f'{B}/{c}.csv'
    return pd.read_csv(f).set_index('map')


def ddp(c):
    return pd.read_csv(f'{B}/{c}_ddp.csv').set_index('map')


def pair(a, b):
    x, y = ddp(a), ddp(b)
    f = (x.ddp_feasible == 1) & (y.ddp_feasible == 1)
    r = x.ddp_cost[f].mean() / y.ddp_cost[f].mean()
    p = wilcoxon(x.ddp_cost[f], y.ddp_cost[f]).pvalue if (x.ddp_cost[f] != y.ddp_cost[f]).any() else 1.0
    better, worse = int((x.ddp_cost[f] < y.ddp_cost[f] - 1e-9).sum()), int((x.ddp_cost[f] > y.ddp_cost[f] + 1e-9).sum())
    star = '**' if p < 0.05 else ''
    return f'{star}{r:.3f}{star}（p {p:.2g}，{better} 好 / {worse} 差）'


def pool_rows():
    rows = []
    for s, d in POOLS.items():
        row = {'池': NAME[s]}
        kp = f'{PRIMS}/{d}/pairs/kinds.npy'
        if os.path.exists(kp):
            k = np.load(kp)
        else:                                                   # 舊的池: 固定比例, 由 pairs.log 讀
            txt = open(f'{PRIMS}/{d}/pairs.log').read()
            cnt = eval(txt.split('kinds:')[1].split('\n')[0])
            k = np.concatenate([[x] * n for x, n in cnt.items()])
        row['起終點對 seg / syn / static'] = ' / '.join(f'{(k == x).mean():.0%}' for x in ('seg', 'syn', 'static'))
        kf = f'{PRIMS}/{d}/canon_free.yaml.kinds.npy'
        n_pool = sum(1 for line in open(f'{PRIMS}/{d}/canon_free.yaml') if 'states' in line)
        row['池（優化 + 切段 + 過濾後）'] = n_pool
        kk = np.load(kf, allow_pickle=True) if os.path.exists(kf) else None
        row['池 seg / syn / static'] = ' / '.join(f'{(kk == x).mean():.0%}' for x in ('seg', 'syn', 'static')) \
            if kk is not None else '—'
        lib = {'rnd': 'distmatch_quota_d0.6_b0', 'rnd2': 'dmrnd2_quota_d0.6_b0', 'dec': 'dmdec_quota_d0.6_b0',
               'qual': 'dmqual_quota_d0.6_b0'}[s]
        js = pd.read_json(f'{PRIMS}/{lib}/{lib}.json', typ='series')
        row['δ0.6 庫挑得到的上限'] = int(js['n_picked'])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for n in NS:
        for s in POOLS:
            c = cfg(s, n)
            x, d = search(c), ddp(c)
            rows.append({'N': n, '池': NAME[s], '解出': f'{int((x.solved == 1).sum())}/{len(x)}',
                         '搜尋 ms（中位數）': x.time_search_ms[x.solved == 1].median(),
                         '每次展開的候選': (x.candidates / x.expands)[x.solved == 1].median(),
                         'DDP 可行': f'{int((d.ddp_feasible == 1).sum())}/{len(d)}',
                         'DDP cost ÷ 原本': '基準' if s == 'rnd' else pair(c, cfg('rnd', n)),
                         'DDP cost ÷ 重新生成': pair(c, cfg('rnd2', n)) if s in ('dec', 'qual') else ''})
    tab = pd.DataFrame(rows)
    txt = ('### 基元池\n\n' + pool_rows().to_markdown(index=False) +
           '\n\n### BARN 260 張：GPU db-A\\* + DDP（粗體 = p < 0.05；比值 < 1 = 比較好）\n\n' +
           tab.to_markdown(index=False, floatfmt='.3g') + '\n')
    open(f'{OUT}/compare.md', 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
