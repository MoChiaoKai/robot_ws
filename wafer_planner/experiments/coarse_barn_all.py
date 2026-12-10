#!/usr/bin/env python3
"""
全部 BARN 測試地圖 (results/benchmarks/barn_all) 的粗略軌跡 (db-A* 直接輸出, DDP 之前) 指標.
只算粗略解有解出的 (solved_raw = 1). 狀態 [x, y, yaw, v, w], 動作 [a, alpha], dt = 0.1 s.
  - 時長 / 長度 / 平均速度 / 彎曲度 (長度 / 起終點直線距離) / 用了幾條基元
  - 接點跳動: db-A* 允許基元接點在 δ 公差內不連續, 這裡量位置、航向、v、ω 的跳動 (最大值; 航向另給總和)
  - 換檔次數 (v 正負號改變, |v| > 0.05 才算), 倒車比例 (v < -0.05 的步數比例)
  - 打滑 max |v·ω| (上限 μg = 0.6 × 9.81)
  - jerk = 相鄰動作差 / dt (線 = a 的變化, 角 = alpha 的變化), RMS 與最大值; 基元內部 / 含接點分開算
  - 終點離目標的距離
成對檢定 (同地圖、同 N, 兩邊都有粗略解): 每組庫對同大小的 long 與對 β = 0, Wilcoxon.
用法: python3 coarse_barn_all.py [--jobs 10]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_primitive_libs import fmt_p, load  # noqa: E402
from compare_barn_all import LIBS, NAME  # noqa: E402

BENCH = f'{_WS}/wafer_planner/results/benchmarks/barn_all'
ENVS = f'{_WS}/wafer_planner/data/envs/barn_test'
OUT = f'{_WS}/wafer_planner/results/analysis/barn_all'
DT = 0.1
MU_G = 0.6 * 9.81
COLS = ['T', 'length', 'v_mean', 'tort', 'n_prims', 'gap_pos', 'gap_yaw_deg', 'gap_yaw_sum_deg', 'gap_v', 'gap_w',
        'gear', 'rev_frac', 'vw_max', 'jl_rms_in', 'ja_rms_in', 'jl_rms', 'ja_rms', 'jl_max', 'ja_max', 'end_goal']


def metrics(job):
    lib, m, n = job
    t = load(f'{BENCH}/dbastar/{m}/{lib}_{n}_r0_traj.yaml')
    S, A = np.asarray(t['states'], float), np.asarray(t['actions'], float)
    g = np.asarray(load(f'{ENVS}/{m}.yaml')['robots'][0]['goal'], float)
    # 與 dynobench 相同的離散模型; 同一條基元內殘差 ~1e-6, 接點才有跳動
    nxt = np.c_[S[:-1, 0] + DT * S[:-1, 3] * np.cos(S[:-1, 2]), S[:-1, 1] + DT * S[:-1, 3] * np.sin(S[:-1, 2]),
                S[:-1, 2] + DT * S[:-1, 4], S[:-1, 3] + DT * A[:, 0], S[:-1, 4] + DT * A[:, 1]]
    G = S[1:] - nxt
    G[:, 2] = np.arctan2(np.sin(G[:, 2]), np.cos(G[:, 2]))
    junc = np.abs(G).max(1) > 1e-4                      # 第 k 步結束時跨到下一條基元
    seg = np.linalg.norm(np.diff(S[:, :2], axis=0), axis=1)
    L, T = seg.sum(), (len(S) - 1) * DT
    v = S[:, 3]
    sg = np.sign(v[np.abs(v) > 0.05])
    J = np.diff(A, axis=0) / DT                         # 第 k 個 = 動作 k → k+1
    inside = ~junc[:-1]                                 # 動作 k 和 k+1 屬於同一條基元
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0  # noqa: E731
    yaw_gap = np.degrees(np.abs(G[:, 2]))
    return dict(lib=lib, map=m, N=n, T=round(T, 2), length=round(L, 3), v_mean=round(L / T, 3),
                tort=round(L / max(np.linalg.norm(S[-1, :2] - S[0, :2]), 1e-6), 3), n_prims=int(junc.sum()) + 1,
                gap_pos=float(np.hypot(G[:, 0], G[:, 1]).max()), gap_yaw_deg=float(yaw_gap.max()),
                gap_yaw_sum_deg=float(yaw_gap[junc].sum()), gap_v=float(np.abs(G[:, 3]).max()),
                gap_w=float(np.abs(G[:, 4]).max()), gear=int(np.sum(sg[1:] != sg[:-1])) if len(sg) > 1 else 0,
                rev_frac=float(np.mean(v < -0.05)), vw_max=float(np.abs(v * S[:, 4]).max()),
                jl_rms_in=rms(J[inside, 0]), ja_rms_in=rms(J[inside, 1]), jl_rms=rms(J[:, 0]), ja_rms=rms(J[:, 1]),
                jl_max=float(np.abs(J[:, 0]).max()) if len(J) else 0.0,
                ja_max=float(np.abs(J[:, 1]).max()) if len(J) else 0.0,
                end_goal=float(np.linalg.norm(S[-1, :2] - g[:2])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=10)
    args = ap.parse_args()
    pd.set_option('display.width', 220)
    res = pd.read_csv(f'{BENCH}/results.csv')
    res = res[(res.alg == 'dbastar') & (res.solved_raw == 1)]
    with Pool(args.jobs) as p:
        d = pd.DataFrame(p.map(metrics, list(zip(res.type, res['map'], res.N)), chunksize=20))
    d.to_csv(f'{OUT}/coarse.csv', index=False)
    print(f'粗略解 {len(d)} 條, 地圖 {d["map"].nunique()} 張, N = {sorted(d.N.unique())}')
    print(f'打滑超過 μg 的: {int((d.vw_max > MU_G + 1e-6).sum())} 條')
    for n in sorted(d.N.unique()):
        x = d[d.N == n]
        t = x.groupby('lib')[COLS].median().reindex(LIBS)
        t.insert(0, 'count', x.groupby('lib').size().reindex(LIBS))
        t.index = [NAME[i] for i in t.index]
        print(f'\n=== N = {n} (中位數, 只算有粗略解的)')
        print(t.T.round(3).to_string())
        for ref in ('long', 'distmatch_quota_b0'):
            a = x[x.lib == ref].set_index('map')
            print(f'\n  對 {NAME[ref]} 成對 (基準中位數 -> 另一組; 另一組較小的地圖比例; p):')
            for lib in LIBS:
                if lib == ref:
                    continue
                b = x[x.lib == lib].set_index('map')
                out = []
                for c in ('T', 'length', 'v_mean', 'tort', 'n_prims', 'gap_yaw_sum_deg', 'jl_rms', 'ja_rms', 'gear'):
                    j = pd.concat([a[c], b[c]], axis=1, keys=['a', 'b']).dropna()
                    p = wilcoxon(j.a, j.b).pvalue if len(j) and (j.a != j.b).any() else 1.0
                    out.append(f'{c} {j.a.median():.3g}->{j.b.median():.3g} ({(j.b < j.a).mean():.0%}, p={fmt_p(p)})')
                print(f'    {NAME[lib]} (n={len(j)}): ' + '; '.join(out))


if __name__ == '__main__':
    main()
