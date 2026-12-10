#!/usr/bin/env python3
"""
SDF 碰撞檢查的省查詢量與誤判率 (CPU 上評估 GPU 設計)。

車體: 0.508 x 0.43 m, 以兩個圓覆蓋 (圓心沿車身 ±0.127 m, 半徑 0.25 m)。
      圓不碰撞 <=> SDF(圓心) >= 0.25 (SDF = 到最近障礙物的歐氏距離)。

擺放 (節點, 基元) 組合
  - 節點: libs benchmark / binning benchmark 在 barn0/4/5 解軌跡經過的狀態 (solution),
          以及自由空間均勻抽樣、朝向隨機的位姿 (free_uniform)
  - 基元: binH 庫中隨機抽 (SE(2) 擺到節點位姿)

方法 (查詢數 = SDF 查詢次數, 每個圓算一次)
  truth   沿圓心路徑每 1 cm 檢查 -> 視為真實答案
  state   只在每個狀態點檢查 (dynoplan 現行做法), 點與點之間可能漏掉
  ball    R(p) <= SDF(節點) 時整條保證安全, 只需 1 次查詢; 否則退回 stride 方法
  stride-k+fine  同 stride-k, 但過不了餘量的段落改為逐點細查 (精確, 保證安全)
  stride-k   每 k 個狀態設一個檢查點 c_i, 要求 SDF(c_i) >= 0.25 + L_i,
             L_i = 圓心從 c_i 走到下一個檢查點的路徑長 (依 SDF 1-Lipschitz, 保證安全)
             L_i 每條基元預先算好; 查詢數固定 -> GPU 上無分支分歧
  lipschitz  沿路徑走, 在某點量到 d 後直接跳過 d - 0.25 的路徑長 (逐步自適應; 參考下限,
             GPU 上各線程步數不同會分歧)

指標
  lookups  平均每個 (節點, 基元) 的 SDF 查詢數
  FN       真的會撞卻判定安全的比例 (不安全!)
  FP       真的不會撞卻判定碰撞的比例 (損失可行基元)
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import glob
import json
import sys

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt, map_coordinates

WS = _WS
ENVS = f'{WS}/wafer_planner/data/envs/jackal'
LIB = f'{WS}/wafer_planner/data/primitives/binning/binH/jackal_primitives_4032_binH.yaml'
RESULTS = [f'{WS}/wafer_planner/results/benchmarks/libs', f'{WS}/wafer_planner/results/benchmarks/binning']
RES = 0.01
R_C = 0.25
OFF = (-0.127, 0.127)
STEP = 0.01
rng = np.random.default_rng(0)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def sdf_map(env):
    e = yaml.load(open(f'{ENVS}/{env}.yaml'), Loader=yaml.CSafeLoader)['environment']
    lo, hi = np.array(e['min']), np.array(e['max'])
    sh = np.ceil((hi - lo) / RES).astype(int)
    free = np.ones(sh, bool)
    for o in e['obstacles']:
        c, s = np.array(o['center']), np.array(o['size'])
        a = np.floor((c - s / 2 - lo) / RES).astype(int)
        b = np.ceil((c + s / 2 - lo) / RES).astype(int)
        free[max(a[0], 0):b[0], max(a[1], 0):b[1]] = False
    free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = False
    D = distance_transform_edt(free) * RES
    return D, lo, free


def sdf(Dm, P):
    D, lo, _ = Dm
    ij = (P - lo) / RES
    return map_coordinates(D, [ij[..., 0].ravel(), ij[..., 1].ravel()], order=1, mode='constant',
                           cval=0.0).reshape(P.shape[:-1])


def circles(X):
    """X (..., 3) x,y,yaw -> (..., 2 circles, 2)."""
    h = np.stack([np.cos(X[..., 2]), np.sin(X[..., 2])], -1)
    return np.stack([X[..., :2] + o * h for o in OFF], -2)


def place(Xc, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    Y = np.empty_like(Xc)
    Y[:, 0] = pose[0] + c * Xc[:, 0] - s * Xc[:, 1]
    Y[:, 1] = pose[1] + s * Xc[:, 0] + c * Xc[:, 1]
    Y[:, 2] = Xc[:, 2] + pose[2]
    return Y


def densify(X):
    """依圓心最大位移把狀態插值到 <= STEP 間距 (x, y, yaw 線性)."""
    C = circles(X)
    seg = np.max(np.linalg.norm(np.diff(C, axis=0), axis=-1), axis=1)
    out = [X[:1]]
    for k in range(len(X) - 1):
        n = max(1, int(np.ceil(seg[k] / STEP)))
        t = np.arange(1, n + 1)[:, None] / n
        out.append(X[k] + t * (X[k + 1] - X[k]))
    return np.vstack(out)


def precompute(Xc, ks):
    """每條基元: 圓心路徑累積長 + 每個 stride 的 (檢查點索引, L_i)."""
    Xd = densify(Xc)
    C = circles(Xd)                                   # (m, 2, 2)
    seg = np.linalg.norm(np.diff(C, axis=0), axis=-1)  # (m-1, 2)
    arc = np.vstack([np.zeros((1, 2)), np.cumsum(seg, 0)])
    # 原始狀態在 dense 序列中的索引
    Cs = circles(Xc)
    segs = np.max(np.linalg.norm(np.diff(Cs, axis=0), axis=-1), axis=1)
    idx = np.concatenate([[0], np.cumsum([max(1, int(np.ceil(s / STEP))) for s in segs])])
    strides = {}
    for k in ks:
        cp = list(range(0, len(Xc), k))
        if cp[-1] != len(Xc) - 1:
            cp.append(len(Xc) - 1)
        L = []
        for a, b in zip(cp[:-1], cp[1:]):
            L.append(np.max(arc[idx[b]] - arc[idx[a]]))  # 兩個圓取較長者
        L.append(0.0)
        strides[k] = (np.array(cp), np.array(L))
    R = np.max(np.linalg.norm(Xd[:, :2], axis=1)) + np.hypot(0.127, 0) + R_C  # 掃掠半徑 (以節點中心為圓心)
    return dict(Xd=Xd, arc=arc, idx=idx, strides=strides, R=R)


def evaluate(Dm, pose, pre, Xc, ks):
    r = {}
    Yd = place(pre['Xd'], pose)
    dd = sdf(Dm, circles(Yd))                          # (m, 2)
    truth = bool(np.all(dd >= R_C))
    r['truth'] = (len(dd) * 2, truth)
    st = dd[pre['idx']]
    r['state'] = (len(st) * 2, bool(np.all(st >= R_C)))
    for k in ks:
        cp, L = pre['strides'][k]
        ok = bool(np.all(st[cp] >= R_C + L[:, None]))
        r[f'stride{k}'] = (len(cp) * 2, ok)
    # stride-k + fallback: 檢查點過不了餘量的那一段才逐點 (dense) 細查 -> 精確且保證安全
    for k in (3, 4):
        cp, L = pre['strides'][k]
        n, ok = len(cp) * 2, True
        if np.any(st[cp] < R_C):
            ok = False
        else:
            for j in range(len(cp) - 1):
                if np.any(st[cp[j]] < R_C + L[j]):
                    a, b = pre['idx'][cp[j]], pre['idx'][cp[j + 1]]
                    seg = dd[a:b + 1]
                    n += seg.size
                    if np.any(seg < R_C):
                        ok = False
                        break
        r[f'stride{k}+fine'] = (n, ok)
    d0 = sdf(Dm, pose[None, :2])[0]
    if pre['R'] <= d0:
        r['ball+stride4'] = (1, True)
    else:
        n, ok = r['stride4']
        r['ball+stride4'] = (1 + n, ok)
    # lipschitz 自適應: 對每個圓沿 arc 走
    n_look, ok = 0, True
    for c in range(2):
        arc = pre['arc'][:, c]
        i = 0
        while True:
            n_look += 1
            d = dd[i, c]
            if d < R_C:
                ok = False
                break
            # 與量測點 (arc[i]) 的路徑距離 <= d - R_C 的取樣點都保證安全;
            # 下一個要查的是第一個超出這個範圍的取樣點
            limit = arc[i] + max(d - R_C, 0.0)
            j = int(np.searchsorted(arc, limit, side='right'))
            if j >= len(arc):
                break
            i = max(j, i + 1)
        if not ok:
            break
    r['lipschitz'] = (n_look, ok)
    return r


def node_poses(env, Dm, n):
    S = []
    for B in RESULTS:
        for f in glob.glob(f'{B}/*/{env}/*opt.yaml.trajopt.yaml') + glob.glob(f'{B}/idbastar/{env}/*trajopt-0.yaml'):
            d = yaml.load(open(f), Loader=yaml.CSafeLoader) or {}
            if d.get('states'):
                S.append(np.array(d['states'], float)[:, :3])
    S = np.concatenate(S)
    sol = S[rng.choice(len(S), n, replace=False)]
    D, lo, free = Dm
    # 自由空間均勻: 車體本身不碰撞的位姿
    U = []
    while len(U) < n:
        p = np.r_[lo + rng.random(2) * np.array(D.shape) * RES, rng.uniform(-np.pi, np.pi)]
        if np.all(sdf(Dm, circles(p[None])[0]) >= R_C):
            U.append(p)
    return dict(solution=sol, free_uniform=np.array(U))


def main(n_nodes=150, n_prims=150):
    ks = (2, 3, 4, 6)
    P = yaml.load(open(LIB), Loader=yaml.CSafeLoader)
    sel = rng.choice(len(P), n_prims, replace=False)
    Xs = [np.array(P[i]['states'], float)[:, :3] for i in sel]
    pres = [precompute(X, ks) for X in Xs]
    out = {}
    for env in ('barn0', 'barn4', 'barn5'):
        Dm = sdf_map(env)
        for kind, poses in node_poses(env, Dm, n_nodes).items():
            acc = {}
            warp_max = []
            for pose in poses:
                lip = []
                for X, pre in zip(Xs, pres):
                    r = evaluate(Dm, pose, pre, X, ks)
                    lip.append(r['lipschitz'][0])
                    t = r['truth'][1]
                    for m, (n, ok) in r.items():
                        a = acc.setdefault(m, dict(look=0, fn=0, fp=0, n=0, free=0, acc=0))
                        a['look'] += n
                        a['n'] += 1
                        a['free'] += t
                        a['acc'] += ok
                        a['fn'] += ok and not t
                        a['fp'] += (not ok) and t
                warp_max += [max(lip[j:j + 32]) for j in range(0, len(lip), 32)]
            out[f'{env}/{kind}'] = {m: dict(lookups=a['look'] / a['n'], FN=a['fn'] / a['n'],
                                            FP_of_free=a['fp'] / max(a['free'], 1),
                                            free_frac=a['free'] / a['n'])
                                    for m, a in acc.items()}
            out[f'{env}/{kind}']['lipschitz']['warp_max_lookups'] = float(np.mean(warp_max))
            print(f'\n== {env} / {kind}  (truly free: {acc["truth"]["free"] / acc["truth"]["n"]:.1%}, '
                  f'lipschitz warp-max lookups {np.mean(warp_max):.1f})')
            for m, v in out[f'{env}/{kind}'].items():
                print(f'  {m:13s} lookups {v["lookups"]:7.1f}   FN {v["FN"]:.4f}   FP(of free) {v["FP_of_free"]:.3f}')
    json.dump(out, open(f'{WS}/wafer_planner/results/analysis/binning/sdf_masking.json', 'w'), indent=1)


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:]))
