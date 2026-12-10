#!/usr/bin/env python3
"""
分桶會不會「少了可能性」: 比較各庫在 (v, w) 空間的覆蓋。

查詢點
  grid   整個合法 (v, w) 範圍 (|v|<=2, |w|<=4, |v w|<=mu g) 的均勻格點 -> 含少見的高速區
  barn   libs benchmark 在 barn0/4/5 解軌跡上的 (v, w) -> 規劃實際需要的區域

對每個查詢點, 計算 (DB-A* 套用條件: 0.2|dv| + 0.2|dw| <= delta*alpha = 0.4; SE(2) 下 yaw 不影響)
  nn        最近基元起點的距離 (不分桶 = CPU 原版的行為)
  nn_bin    只看同一桶的基元時的最近距離 (= GPU 分桶後的行為)
  n_app     可套用的基元數 (不分桶)
  n_app_bin 可套用且同桶的基元數
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import glob
import json
import sys

import numpy as np
import yaml

sys.path.insert(0, f'{_WS}/wafer_planner/offline/binning')
from build_binned_libs import bin_ids, NV, NW  # noqa: E402

WS = _WS
LIB = f'{WS}/wafer_planner/data/primitives/binning'
B5 = f'{WS}/wafer_planner/results/benchmarks/libs'
MU_G = 0.6 * 9.81
R_APP = 0.4


def read_bins(path):
    with open(path) as f:
        nv, nw = map(int, f.readline().split())
        v = np.array(f.readline().split(), float)
        w = np.array([f.readline().split() for _ in range(nv)], float)
    return v, w


def lib_starts(name, N):
    P = yaml.load(open(f'{LIB}/{name}/jackal_primitives_{N}_{name}.yaml'), Loader=yaml.CSafeLoader)
    return np.array([p['states'][0][3:5] for p in P], float)


def queries():
    vv, ww = np.meshgrid(np.arange(-2, 2.001, 0.05), np.arange(-4, 4.001, 0.1))
    G = np.c_[vv.ravel(), ww.ravel()]
    G = G[np.abs(G[:, 0] * G[:, 1]) <= MU_G]
    S = []
    for f in glob.glob(f'{B5}/*/barn*/*opt.yaml.trajopt.yaml') + glob.glob(f'{B5}/idbastar/barn*/*trajopt-0.yaml'):
        d = yaml.load(open(f), Loader=yaml.CSafeLoader) or {}
        if d.get('states'):
            S.append(np.array(d['states'], float)[:, 3:5])
    return dict(grid=G, barn=np.concatenate(S))


def measure(Q, L, v, w):
    bq, bl = bin_ids(Q, v, w), bin_ids(L, v, w)
    out = dict(nn=[], nn_bin=[], n_app=[], n_app_bin=[])
    for k in range(0, len(Q), 2000):
        q, b = Q[k:k + 2000], bq[k:k + 2000]
        D = 0.2 * (np.abs(q[:, None, 0] - L[None, :, 0]) + np.abs(q[:, None, 1] - L[None, :, 1]))
        same = b[:, None] == bl[None, :]
        Db = np.where(same, D, np.inf)
        out['nn'] += list(D.min(1))
        out['nn_bin'] += list(Db.min(1))
        out['n_app'] += list((D <= R_APP).sum(1))
        out['n_app_bin'] += list((Db <= R_APP).sum(1))
    return {k: np.array(x) for k, x in out.items()}


def summ(m):
    f = lambda a: float(np.median(a))
    nb = np.where(np.isinf(m['nn_bin']), 9.9, m['nn_bin'])
    return dict(nn_med=f(m['nn']), nn_p90=float(np.percentile(m['nn'], 90)),
                nn_bin_med=f(nb), nn_bin_p90=float(np.percentile(nb, 90)),
                frac_no_app=float(np.mean(m['n_app'] == 0)),
                frac_no_app_bin=float(np.mean(m['n_app_bin'] == 0)),
                n_app_med=f(m['n_app']), n_app_bin_med=f(m['n_app_bin']))


def main(N=4032):
    Qs = queries()
    res = {}
    for name in ('binU', 'binQ', 'binH'):
        L = lib_starts(name, N)
        # binU 以均勻 7x9 桶模擬 GPU 分桶
        v, w = read_bins(f'{LIB}/binUr.bins' if name == 'binU' else f'{LIB}/{name}.bins')
        res[name] = {q: summ(measure(Qs[q], L, v, w)) for q in Qs}
        # 高速區 (|v|>1.2 或 |w|>2.5) 單獨看
        G = Qs['grid']
        hi = (np.abs(G[:, 0]) > 1.2) | (np.abs(G[:, 1]) > 2.5)
        res[name]['grid_highspeed'] = summ(measure(G[hi], L, v, w))
    json.dump(res, open(f'{LIB}/coverage.json', 'w'), indent=1)
    rows = ['nn_med', 'nn_p90', 'nn_bin_med', 'nn_bin_p90', 'frac_no_app', 'frac_no_app_bin', 'n_app_med', 'n_app_bin_med']
    for q in ('grid', 'grid_highspeed', 'barn'):
        print(f'\n[{q}]  ' + '  '.join(f'{r:>15s}' for r in rows))
        for name in res:
            print(f'{name:6s}' + '  '.join(f'{res[name][q][r]:15.3f}' for r in rows))


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:]))
