#!/usr/bin/env python3
"""
為什麼 distmatch 在 db-A* 搜得比較慢: 每個節點能接上的基元數 (= 每次展開的候選數).

db-A* 展開一個節點時, 用 nigh 找起點與節點距離 <= α·δ 的基元 (Expander, 半徑 0.5 x 0.8 = 0.4).
平移不變 (rotation_invariance: false): 位置不算, 距離 = 0.5|Δθ| + 0.2|Δv| + 0.2|Δω| (jackal distance_weights).
這裡用所有解出的 db-A* 粗略解上的節點 (起點 + 每個基元接點處前一條基元積分到的終點, 四個庫的解混在一起)
當查詢點, 對每個庫的前 N 條基元數配對數; 再拆成「只看航向」與「只看 (v, ω)」, 看差異來自哪一項.
並與搜尋實測的候選數 (*_result.yaml 的 num_col_motions / expands) 對照.

用法: python3 primitive_match_density.py [--out <dir>]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import yaml

from primitive_stats import load_lib

BENCH = f'{_WS}/wafer_planner/results/benchmarks/libs'
LIBS = ['distmatch', 'long', 'short', 'mixed']
NS = (500, 1000, 3000, 10000)
DT, RADIUS = 0.1, 0.5 * 0.8           # α·δ
L = yaml.CSafeLoader


def node_states():
    """所有解出的 db-A* 粗略解上的節點狀態 (x, y, θ, v, ω)."""
    Q = []
    res = pd.read_csv(f'{BENCH}/results.csv')
    for _, r in res[(res.alg == 'dbastar') & (res.solved_raw == 1)].iterrows():
        t = yaml.load(open(f"{BENCH}/dbastar/{r['map']}/{r.type}_{r.N}_r0_traj.yaml"), Loader=L)
        S, A = np.array(t['states']), np.array(t['actions'])
        nxt = np.c_[S[:-1, 0] + DT * S[:-1, 3] * np.cos(S[:-1, 2]), S[:-1, 1] + DT * S[:-1, 3] * np.sin(S[:-1, 2]),
                    S[:-1, 2] + DT * S[:-1, 4], S[:-1, 3] + DT * A[:, 0], S[:-1, 4] + DT * A[:, 1]]
        G = S[1:] - nxt
        G[:, 2] = np.arctan2(np.sin(G[:, 2]), np.cos(G[:, 2]))
        Q += [S[:1], nxt[np.abs(G).max(1) > 1e-4]]
    return np.vstack(Q)


def observed():
    """搜尋實測: 每次展開的候選數 (解出的執行, 3 張圖的中位數)."""
    rows = []
    for f in glob.glob(f'{BENCH}/dbastar/*/*_r0_result.yaml'):
        r = yaml.load(open(f), Loader=L)
        m = re.search(r'/(\w+)_(\d+)_r0_result', f)
        d = r.get('data') or {}
        if r.get('solved') and float(d.get('expands', 0)) > 0:
            rows.append(dict(lib=m.group(1), N=int(m.group(2)),
                             cand=float(d['num_col_motions']) / float(d['expands'])))
    return pd.DataFrame(rows).groupby(['lib', 'N']).cand.median()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=f'{_WS}/wafer_planner/results/analysis/primitive_libs')
    args = ap.parse_args()
    Q = node_states()
    print(f'查詢節點 {len(Q)} 個, |v| 中位數 {np.median(abs(Q[:, 3])):.2f}, |ω| 中位數 {np.median(abs(Q[:, 4])):.2f}')
    obs = observed()
    rows = []
    for k in LIBS:
        P = np.array([p['states'][0] for p in load_lib(k)], float)
        print(f'{k:9s} 起點 |v| 中位數 {np.median(abs(P[:, 3])):.2f}, |ω| 中位數 {np.median(abs(P[:, 4])):.2f}, '
              f'倒車起點比例 {np.mean(P[:, 3] < 0):.2f}')
        for N in NS:
            p = P[:N]
            dth = np.abs(np.arctan2(np.sin(p[None, :, 2] - Q[:, None, 2]), np.cos(p[None, :, 2] - Q[:, None, 2])))
            a = 0.5 * dth
            b = 0.2 * np.abs(p[None, :, 3] - Q[:, None, 3]) + 0.2 * np.abs(p[None, :, 4] - Q[:, None, 4])
            rows.append(dict(lib=k, N=N, match=(a + b <= RADIUS).sum(1).mean(),
                             heading_only=(a <= RADIUS).sum(1).mean(), vw_only=(b <= RADIUS).sum(1).mean(),
                             observed=obs.get((k, N), np.nan)))
    d = pd.DataFrame(rows)
    d.to_csv(f'{args.out}/match_density.csv', index=False)
    for col, name in (('match', '每個節點能接上的基元數 (靜態配對)'), ('observed', '搜尋實測: 每次展開的候選數'),
                      ('heading_only', '只看航向 (假設 v, ω 剛好對上)'), ('vw_only', '只看 (v, ω) (假設航向剛好對上)')):
        print('\n' + name)
        print(d.pivot_table(index='lib', columns='N', values=col).reindex(LIBS).round(1).to_string())


if __name__ == '__main__':
    main()
