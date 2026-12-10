#!/usr/bin/env python3
"""
db-A* 一次展開能長出幾個「不同的」新節點 (distmatch 搜得慢的第二個原因: 候選彼此重複).
對解出的 db-A* 粗略解上的節點 (隨機 200 個), 取起點能接上的基元 (α·δ = 0.4, 同 primitive_match_density.py),
把它們平移到節點位置, 終點彼此加權距離 (1.0|Δxy| + 0.5|Δθ| + 0.2|Δv| + 0.2|Δω|) <= (1-α)δ = 0.4 的只算一個
(db-A* 的去重半徑, 這裡只看兄弟之間, 還沒算與樹中既有節點重複的部分).
輸出 results/analysis/primitive_libs/sibling_distinct.csv
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import sys
sys.path.insert(0, f'{_WS}/wafer_planner/analysis')
import numpy as np, pandas as pd
from primitive_stats import load_lib
from primitive_match_density import node_states, LIBS
W = np.array([1.0, 0.5, 0.2, 0.2])          # jackal distance_weights: |Δxy|, |Δθ|, |Δv|, |Δω|
def d_end(A, B):
    dxy = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
    dth = np.abs(np.arctan2(np.sin(A[:, None, 2] - B[None, :, 2]), np.cos(A[:, None, 2] - B[None, :, 2])))
    return W[0] * dxy + W[1] * dth + W[2] * np.abs(A[:, None, 3] - B[None, :, 3]) + W[3] * np.abs(A[:, None, 4] - B[None, :, 4])
rng = np.random.default_rng(0)
Q = node_states(); Q = Q[rng.choice(len(Q), 200, replace=False)]
rows = []
for k in LIBS:
    prims = load_lib(k)
    S0 = np.array([p['states'][0] for p in prims]); SE = np.array([p['states'][-1] for p in prims])
    for N in (1000, 3000, 10000):
        s0, se = S0[:N], SE[:N]
        n_match, n_distinct = [], []
        for q in Q:
            dth = np.abs(np.arctan2(np.sin(s0[:, 2] - q[2]), np.cos(s0[:, 2] - q[2])))
            m = 0.5 * dth + 0.2 * np.abs(s0[:, 3] - q[3]) + 0.2 * np.abs(s0[:, 4] - q[4]) <= 0.4
            E = se[m].copy(); E[:, :2] += q[:2] - s0[m, :2]          # 平移到節點位置 (平移不變)
            n_match.append(len(E))
            # 貪婪去重: 終點彼此距離 <= (1-α)δ = 0.4 的只算一個
            keep = []
            if len(E):
                D = d_end(E, E)
                alive = np.ones(len(E), bool)
                for i in range(len(E)):
                    if alive[i]:
                        keep.append(i); alive &= D[i] > 0.4
            n_distinct.append(len(keep))
        rows.append(dict(lib=k, N=N, match=np.mean(n_match), distinct=np.mean(n_distinct)))
        print(rows[-1], flush=True)
d = pd.DataFrame(rows); d['distinct_frac'] = d.distinct / d.match
d.to_csv(f'{_WS}/wafer_planner/results/analysis/primitive_libs/sibling_distinct.csv', index=False)
for c in ('match', 'distinct', 'distinct_frac'):
    print(c); print(d.pivot_table(index='lib', columns='N', values=c).reindex(LIBS).round(2).to_string())
