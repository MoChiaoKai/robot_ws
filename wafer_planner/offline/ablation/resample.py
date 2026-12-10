#!/usr/bin/env python3
"""
切段後依分佈重新抽樣：讓基元起點 (v, w) 的分佈回到 BARN 訓練解的分佈。

權重 = p_train(v0, w0) / p_pool(v0, w0)，兩者都用同一個 2D 直方圖估計
(v: [-2, 2]、w: [-4, 4]，加 Laplace 平滑)。依權重不放回抽出 K 條。
只用訓練地圖的狀態 (wafer_planner/data/training/train_states.npz)。

Usage: python3 resample.py IN.yaml OUT.yaml --k 12000 [--seed 0]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, f'{_WS}/wafer_planner/offline/distmatch')
from postprocess import load, save  # noqa: E402

TRAIN = f'{_WS}/wafer_planner/data/training/train_states.npz'
VB = np.linspace(-2, 2, 21)
WB = np.linspace(-4, 4, 21)


def hist(vw):
    H, _, _ = np.histogram2d(vw[:, 0], vw[:, 1], bins=[VB, WB])
    H = H + 0.5  # Laplace 平滑, 避免除以 0
    return H / H.sum()


def cell(vw):
    i = np.clip(np.searchsorted(VB, vw[:, 0], side='right') - 1, 0, len(VB) - 2)
    j = np.clip(np.searchsorted(WB, vw[:, 1], side='right') - 1, 0, len(WB) - 2)
    return i, j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--k', type=int, required=True)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    P = load(args.inp)
    S = np.array([p['states'][0][3:5] for p in P], float)
    T = np.load(TRAIN)['states'][:, 3:5]
    pt, ps = hist(T), hist(S)
    i, j = cell(S)
    w = pt[i, j] / ps[i, j]
    w = w / w.sum()
    k = min(args.k, int(np.sum(w > 0)))
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(P), size=k, replace=False, p=w)
    save([P[t] for t in idx], args.out)
    med = lambda X: [float(np.median(np.abs(X[:, 0]))), float(np.median(np.abs(X[:, 1])))]
    info = dict(n_in=len(P), n_out=k, train_med_vw=med(T), pool_med_vw=med(S), out_med_vw=med(S[idx]))
    json.dump(info, open(args.out + '.resample.json', 'w'), indent=1)
    print('resample:', json.dumps(info))


if __name__ == '__main__':
    main()
