#!/usr/bin/env python3
"""
粗略軌跡的 gap (README 4.5): 基元接縫、起點、終點, 用 db-A* 的加權距離 1.0|Δxy| + 0.5|Δθ| + 0.2|Δv| + 0.2|Δω|.
接縫 = 動力學殘差 > 1e-4 的步 (同 analyze_primitive_libs.coarse_metrics). 路線: db-A* 與 iDb-A* 第一個解出的那一輪.
輸出 coarse_gaps.csv (每條軌跡, 含 gap 加總 sum_*) 與 coarse_junction_gaps.csv (每個接縫).
用法: python3 coarse_gaps.py
"""
import numpy as np
import pandas as pd

from analyze_primitive_libs import BENCH, ENVS, LIBS, OUT, load
from compare_ddp_mppi import collect

DT = 0.1


def wdist(a, b):
    dth = abs(np.arctan2(np.sin(a[2] - b[2]), np.cos(a[2] - b[2])))
    dp, dv, dw = np.linalg.norm(a[:2] - b[:2]), abs(a[3] - b[3]), abs(a[4] - b[4])
    return dp + 0.5 * dth + 0.2 * dv + 0.2 * dw, dp, dth, dv, dw


def main():
    rows, jrows = [], []
    for lib in LIBS:
        for env, src, N, cf, _ in collect(BENCH, ['barn0', 'barn4', 'barn5'], lib):
            if src == 'idb_best':
                continue
            t = load(cf)
            S, A = np.array(t['states'], float), np.array(t['actions'], float)
            e = load(f'{ENVS}/{env}.yaml')['robots'][0]
            nxt = np.c_[S[:-1, 0] + DT * S[:-1, 3] * np.cos(S[:-1, 2]), S[:-1, 1] + DT * S[:-1, 3] * np.sin(S[:-1, 2]),
                        S[:-1, 2] + DT * S[:-1, 4], S[:-1, 3] + DT * A[:, 0], S[:-1, 4] + DT * A[:, 1]]
            G = S[1:] - nxt
            G[:, 2] = np.arctan2(np.sin(G[:, 2]), np.cos(G[:, 2]))
            Gj = np.abs(G[np.abs(G).max(1) > 1e-4])
            wd = np.hypot(Gj[:, 0], Gj[:, 1]) + 0.5 * Gj[:, 2] + 0.2 * Gj[:, 3] + 0.2 * Gj[:, 4]
            for q, w in zip(Gj, wd):
                jrows.append(dict(lib=lib, src=src, map=env, N=N, dpos=np.hypot(q[0], q[1]), dth=q[2], dv=q[3], dw=q[4], wdist=w))
            s = wdist(S[0], np.array(e['start'], float))
            g = wdist(S[-1], np.array(e['goal'], float))
            rows.append(dict(lib=lib, src=src, map=env, N=N, n_junc=len(Gj), junc_w_max=wd.max() if len(wd) else 0.0,
                             dyn_max_jump=t.get('max_jump'), start_w=s[0], start_pos=s[1], start_th=s[2], start_v=s[3], start_om=s[4],
                             goal_w=g[0], goal_pos=g[1], goal_th=g[2], goal_v=g[3], goal_om=g[4]))
    J = pd.DataFrame(jrows)
    J.to_csv(f'{OUT}/coarse_junction_gaps.csv', index=False)
    # 每條軌跡的 gap 加總: 接縫 (加權與各分量), 以及加上起點、終點
    k = ['src', 'lib', 'map', 'N']
    sums = J.groupby(k)[['wdist', 'dpos', 'dth', 'dv', 'dw']].sum().add_prefix('sum_')
    R = pd.DataFrame(rows).set_index(k).join(sums).fillna(0.0).reset_index()
    R['sum_all'] = R.sum_wdist + R.start_w + R.goal_w
    R.to_csv(f'{OUT}/coarse_gaps.csv', index=False)
    J['pos_gap'] = J.dpos > 1e-3
    print('有位置 gap 的接縫比例 (合併節點造成):')
    print(J.pivot_table(index=['src', 'lib'], columns='N', values='pos_gap', aggfunc='mean').round(2).to_string())


if __name__ == '__main__':
    main()
