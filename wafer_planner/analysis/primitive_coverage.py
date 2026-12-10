#!/usr/bin/env python3
"""
不跑搜尋, 離線評估基元庫 (前 N 條) 在「訓練解狀態」上的表現 (只用訓練地圖, 測試地圖 barn0/4/5 不參與):
  cand      每個節點能接上的候選數: 起點與節點距離 0.5|Δθ| + 0.2|Δv| + 0.2|Δω| <= α·δ = 0.4 的基元數
            (= db-A* 每次展開要處理的候選數, 平移不變所以位置不算)
  distinct  候選裡終點彼此不同的個數: 以隨機順序逐條加入, 終點和先前留下的都 > (1-α)δ = 0.4 才算新的
            (= 只看兄弟之間, 最多能長出幾個新節點)
  eff       distinct / cand (越低 = 越多候選是白做的)
  reach     能不能跟上訓練解: 節點在訓練解第 t 步, 長度 L 的候選終點 (平移到節點位置) 與訓練解第 t+L 步的
            加權距離 (1.0|Δxy| + 0.5|Δθ| + 0.2|Δv| + 0.2|Δω|), 取所有候選中最小的; 報中位數
  follow    reach <= 0.4 的節點比例 (有候選落在訓練解下一段的合併半徑內; 短基元容易達成, 要和 adv 一起看)
  adv       終點在訓練解合併半徑內 (<= 0.4) 的候選中, 最長的步數 (沒有記 0), 取平均
            (= 一條基元最多能沿訓練解前進幾步; 越大, 走完同一段路需要的展開越少)
  zero      沒有任何候選的節點比例
節點: data/training/train_states.npz (24 條訓練解, 3250 個狀態) 隨機抽 --n_nodes 個.
--se2: 規劃器開 rotation_invariance 的情況: 起點只比 0.2|Δv| + 0.2|Δω|, 基元轉到節點的航向再接上.
用法: python3 primitive_coverage.py [--libs ...] [--counts ...] [--out <csv>]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import subprocess

import numpy as np
import pandas as pd
import yaml

WS = _WS
PRIMS = f'{WS}/wafer_planner/data/primitives'
CACHE = f'{WS}/wafer_planner/results/analysis/cache'
TRAIN = f'{WS}/wafer_planner/data/training/train_states.npz'
LD = f'{WS}/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:{WS}/third_party/crocoddyl_install/lib'
LIBS = ['distmatch', 'distmatch_uniq', 'long', 'distmatch_quota_b1', 'distmatch_quota_b0.5', 'distmatch_quota_b0']
COUNTS = [500, 1000, 2000, 3000, 4000]
W = np.array([1.0, 0.5, 0.2, 0.2])
R_MATCH, R_MERGE = 0.4, 0.4


def load_bin(lib, n):
    """前 n 條 (讀該庫 n 條的檔; bintoyaml 會寫在輸入檔旁邊 -> 用 cache/ 的 symlink)."""
    src = f'{PRIMS}/{lib}/jackal_primitives_{n}_{lib}.bin'
    b = f'{CACHE}/{lib}_{n}.bin'
    os.makedirs(CACHE, exist_ok=True)
    if not os.path.lexists(b):
        os.symlink(src, b)
    if not os.path.exists(b + '.p0.yaml') or os.path.getmtime(b + '.p0.yaml') < os.path.getmtime(src):
        subprocess.run([f'{WS}/third_party/dynoplan/build/main_primitives', '--mode_gen_id', '11', '--dynamics', 'jackal',
                        '--models_base_path', f'{WS}/wafer_planner/data/models/', '--in_file', b],
                       check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, LD_LIBRARY_PATH=LD))
    with open(b + '.p0.yaml') as f:
        P = yaml.load(f, Loader=yaml.CSafeLoader)
    assert len(P) == n, (lib, n, len(P))
    return P


def wang(a):
    return np.abs(np.arctan2(np.sin(a), np.cos(a)))


def wdist(A, B):
    """A, B: (..., 5) 廣播."""
    return (W[0] * np.hypot(A[..., 0] - B[..., 0], A[..., 1] - B[..., 1]) + W[1] * wang(A[..., 2] - B[..., 2])
            + W[2] * np.abs(A[..., 3] - B[..., 3]) + W[3] * np.abs(A[..., 4] - B[..., 4]))


def rot(E, th):
    """把相對終點 E (以起點為原點) 繞原點轉 th."""
    E = E.copy()
    c, s = np.cos(th), np.sin(th)
    E[..., 0], E[..., 1] = c * E[..., 0] - s * E[..., 1], s * E[..., 0] + c * E[..., 1]
    E[..., 2] = E[..., 2] + th
    return E


def evaluate(P, nodes, traj, tidx, rng, se2=False):
    S = np.array([p['states'][0] for p in P], float)
    E = np.array([p['states'][-1] for p in P], float)
    E[:, :2] -= S[:, :2]                                        # 相對位移 (平移不變)
    if se2:                                                     # 旋轉版: 轉成航向 0 的標準形式, 用的時候再轉到節點航向
        E = rot(E, -S[:, 2])
        S[:, 2] = 0
    L = np.array([len(p['states']) - 1 for p in P])
    rows = []
    for q, j, t in zip(nodes, traj, tidx):
        m = (W[1] * wang(S[:, 2] - (0 if se2 else q[2])) + W[2] * np.abs(S[:, 3] - q[3])
             + W[3] * np.abs(S[:, 4] - q[4])) <= R_MATCH
        c = np.flatnonzero(m)
        r = dict(cand=len(c), distinct=0, reach=np.nan, adv=0)
        if len(c):
            c = rng.permutation(c)
            D = wdist(E[c][:, None], E[c][None])
            alive = np.ones(len(c), bool)
            for i in range(len(c)):
                if alive[i]:
                    r['distinct'] += 1
                    alive &= D[i] > R_MERGE
            ok = t + L[c] < len(j)
            if ok.any():
                cc = c[ok]
                tgt = j[t + L[cc]]
                end = rot(E[cc], q[2]) if se2 else E[cc].copy()
                end[:, :2] += q[:2]
                err = wdist(end, tgt)
                r['reach'] = float(err.min())
                r['adv'] = int(L[cc][err <= R_MERGE].max()) if (err <= R_MERGE).any() else 0
        rows.append(r)
    d = pd.DataFrame(rows)
    return dict(cand=d.cand.mean(), distinct=d.distinct.mean(), eff=(d.distinct / d.cand.where(d.cand > 0)).mean(),
                reach=d.reach.median(), follow=(d.reach <= R_MERGE).mean(), adv=d.adv.mean(), zero=(d.cand == 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--libs', nargs='+', default=LIBS)
    ap.add_argument('--counts', nargs='+', type=int, default=COUNTS)
    ap.add_argument('--n_nodes', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--se2', action='store_true', help='規劃器開 rotation_invariance: 只比 (v, ω), 基元轉到節點航向')
    ap.add_argument('--out', default=f'{WS}/wafer_planner/results/analysis/primitive_quota/static_coverage.csv')
    args = ap.parse_args()
    d = np.load(TRAIN)
    X, tid = d['states'], d['traj_id']
    trajs = {k: X[tid == k] for k in np.unique(tid)}
    start = {k: np.flatnonzero(tid == k)[0] for k in trajs}
    rng = np.random.default_rng(args.seed)
    sel = np.sort(rng.choice(len(X), size=min(args.n_nodes, len(X)), replace=False))
    nodes, traj, tidx = X[sel], [trajs[tid[i]] for i in sel], [i - start[tid[i]] for i in sel]
    out = []
    for lib in args.libs:
        nmax = max(args.counts)
        P = load_bin(lib, nmax)
        for n in args.counts:
            r = evaluate(P[:n], nodes, traj, tidx, np.random.default_rng(args.seed), args.se2)
            out.append(dict(lib=lib, N=n, **r))
            print(lib, n, {k: round(v, 3) for k, v in r.items()}, flush=True)
    res = pd.DataFrame(out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    res.to_csv(args.out, index=False)
    pd.set_option('display.width', 200)
    for k in ('cand', 'distinct', 'eff', 'reach', 'follow', 'adv', 'zero'):
        print(f'\n{k}')
        print(res.pivot(index='lib', columns='N', values=k).reindex(args.libs).round(3).to_string())


if __name__ == '__main__':
    main()
