#!/usr/bin/env python3
"""
起終點對的來源規則: split (11-26) vs quality (v2, 11-10) vs 原本固定比例 (rnd).
  split   每一對都是訓練解上真實的狀態 -> 狀態; 兩端速度反號的錨點在換檔點切開 (chunks_dmsplit)
  qual    依錨點那一段的品質: 靜止 -> static, 換檔 / jerk 超限 -> syn (合成終點), 其餘 -> seg (chunks_dmqual)
  rnd     固定比例擲骰子 (chunks_distmatch)
三個池都做成同樣的平移 δ0.6 β=0 quota 庫, 每個池 3 個 quota 亂數種子 (0/1/2), N = 1000 / 2000 / 8000.
目的不是要 split 比較好, 而是確認「有原則的規則」不比較差.
比較 (BARN 260 張, GPU db-A* + dynoplan DDP):
  解出 / DDP 可行、搜尋時間、DDP cost (= 軌跡時間) 兩兩配對的比值 (3 個種子的 地圖 x 種子 配對合併, Wilcoxon),
  DDP 輸出的 path length、mean curvature (Σ|Δθ| / L)、jerk RMS (線性、角各自)、倒車距離、換檔次數.
輸出: results/analysis/source_policy/split.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks/gpu_dbastar'
PRIMS = f'{WP}/data/primitives'
OUT = f'{WP}/results/analysis/source_policy'
DT = 0.1
NS = [1000, 2000, 8000]
SEEDS = [0, 1, 2]
SRCS = ['rnd', 'qual', 'split']
NAME = {'rnd': '固定比例（原本）', 'qual': '依品質（v2）', 'split': '真實轉移 + 換檔點切開（split）'}
POOL = {'rnd': 'chunks_distmatch', 'qual': 'chunks_dmqual', 'split': 'chunks_dmsplit'}


def cfg(src, n, s):
    if s == 0:
        return f'dl_t0.6_n{n}' if src == 'rnd' else f'src_{src}_n{n}'
    return f'seed_{src}{s}_n{n}'


def traj_quality(path):
    """DDP 輸出軌跡的品質 (缺檔回傳 None)."""
    if not os.path.exists(path):
        return None
    d = yaml.load(open(path), Loader=yaml.CSafeLoader)
    if not d.get('feasible') or not d.get('result'):
        return None
    S = np.array(d['result'][0]['states'], dtype=float)          # YAML 1.1 把 4e-05 (沒有小數點) 讀成字串
    A = np.array(d['result'][0]['actions'], dtype=float)
    step = np.hypot(*np.diff(S[:, :2], axis=0).T)
    L = step.sum()
    dth = np.abs((np.diff(S[:, 2]) + np.pi) % (2 * np.pi) - np.pi)
    J = np.diff(A, axis=0) / DT
    v = S[:, 3]
    mv = v[np.abs(v) > 0.05]
    return dict(length=L, curv=dth.sum() / max(L, 1e-9), jerk_lin=np.sqrt((J[:, 0] ** 2).mean()),
                jerk_ang=np.sqrt((J[:, 1] ** 2).mean()), reverse_m=step[v[:-1] < -0.05].sum(),
                gears=int((np.diff(np.sign(mv)) != 0).sum()))


def load(c):
    x = pd.read_csv(f'{B}/{c}.csv').set_index('map')
    d = pd.read_csv(f'{B}/{c}_ddp.csv').set_index('map')
    q = {m: traj_quality(f'{B}/{c}/{m}_opt.yaml') for m in d.index}
    q = pd.DataFrame({m: r for m, r in q.items() if r is not None}).T
    return x, d, q


def paired(A, B_, col='ddp_cost'):
    """A / B 在兩邊都 DDP 可行的 (地圖, 種子) 上的平均比值 + Wilcoxon."""
    a, b = [], []
    for (xa, da, _), (xb, db, _) in zip(A, B_):
        f = (da.ddp_feasible == 1) & (db.ddp_feasible == 1)
        a.append(da[col][f]); b.append(db[col][f])
    a, b = pd.concat(a), pd.concat(b)
    p = wilcoxon(a, b).pvalue if (a != b).any() else 1.0
    star = '**' if p < 0.05 else ''
    return f'{star}{a.mean() / b.mean():.3f}{star}（p {p:.2g}，n {len(a)}）'


def pool_row(src):
    k = np.load(f'{PRIMS}/{POOL[src]}/pairs/kinds.npy') if os.path.exists(f'{PRIMS}/{POOL[src]}/pairs/kinds.npy') else None
    P = yaml.load(open(f'{PRIMS}/{POOL[src]}/canon_free.yaml'), Loader=yaml.CSafeLoader)
    gear = 0
    for p in P:
        v = np.array(p['states'])[:, 3]
        mv = v[np.abs(v) > 0.05]
        gear += bool((np.diff(np.sign(mv)) != 0).any())
    row = {'池': NAME[src], '基元數（過濾後）': len(P), '中途換檔的基元': f'{gear / len(P):.1%}'}
    if k is not None:
        row['起終點對 seg / split / syn / static'] = ' / '.join(f'{(k == x).mean():.0%}' for x in ('seg', 'split', 'syn', 'static'))
    else:
        row['起終點對 seg / split / syn / static'] = '40% / 0% / 45% / 15%（固定比例）'
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for n in NS:
        R = {s: [load(cfg(s, n, sd)) for sd in SEEDS] for s in SRCS}
        for s in SRCS:
            X = pd.concat([x for x, _, _ in R[s]]); D = pd.concat([d for _, d, _ in R[s]])
            Q = pd.concat([q for _, _, q in R[s]])
            rows.append({'N': n, '來源規則': NAME[s],
                         '解出（3 種子）': f'{int((X.solved == 1).sum())}/{len(X)}',
                         'DDP 可行': f'{int((D.ddp_feasible == 1).sum())}/{len(D)}',
                         '搜尋 ms（中位數）': X.time_search_ms[X.solved == 1].median(),
                         'DDP cost ÷ qual': '基準' if s == 'qual' else paired(R[s], R['qual']),
                         'DDP cost ÷ rnd': '基準' if s == 'rnd' else paired(R[s], R['rnd']),
                         'length m': Q.length.mean(), 'curvature rad/m': Q.curv.mean(),
                         'jerk RMS 線性': Q.jerk_lin.mean(), 'jerk RMS 角': Q.jerk_ang.mean(),
                         '倒車 m': Q.reverse_m.mean(), '換檔次數': Q.gears.mean()})
    tab = pd.DataFrame(rows)
    # 每個種子分開看 split ÷ qual (看種子雜訊)
    per = []
    for n in NS:
        for sd in SEEDS:
            a, b = load(cfg('split', n, sd)), load(cfg('qual', n, sd))
            per.append({'N': n, '種子': sd, 'split ÷ qual': paired([a], [b])})
    txt = ('### 基元池\n\n' + pd.DataFrame([pool_row(s) for s in SRCS]).to_markdown(index=False) +
           '\n\n### BARN 260 張 x 3 個 quota 種子：GPU db-A\\* + DDP（粗體 = p < 0.05；比值 < 1 = 比較好；'
           '品質指標是 DDP 可行的軌跡平均）\n\n' + tab.to_markdown(index=False, floatfmt='.3g') +
           '\n\n### split ÷ qual，每個種子分開\n\n' + pd.DataFrame(per).to_markdown(index=False) + '\n')
    open(f'{OUT}/split.md', 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
