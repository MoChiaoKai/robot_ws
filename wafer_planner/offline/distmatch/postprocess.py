#!/usr/bin/env python3
"""
步驟 3：基元庫的 Python 端後處理 (輸入 / 輸出都是 bintoyaml / yamltobin 的 yaml 格式)

  canon    把每條基元轉到起點座標系 (x=y=yaw=0)，讓 mode 3 sort 依 SE(2) 不變的
           距離 (起點 v,w + 相對終點) 排序，而不是被隨機起始 yaw 主導
  filter   局部佔據網格碰撞過濾：把基元放在「訓練地圖解軌跡」的位姿上 (SE(2) 擺放)，
           統計不碰撞的比例，比例低於 --min_free 的基元丟掉。只用訓練地圖。
  rerotate 每條基元繞起點旋轉一個隨機 yaw (給只有平移不變的規劃器用)

Usage:
    python3 postprocess.py canon    IN.yaml OUT.yaml
    python3 postprocess.py filter   IN.yaml OUT.yaml --min_free 0.05
    python3 postprocess.py rerotate IN.yaml OUT.yaml --seed 0
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt

WS = _WS
OUT = f'{WS}/wafer_planner/data/training'
TEST_WORLDS = {0, 4, 5}
RES = 0.02
# 0.508 x 0.43 車體以兩個圓 (±0.127 m, r=0.25) 覆蓋; 12-06 起從 robot_cfg 讀 (DM_MODELS 換車型)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot_cfg import BODY_C, R_BODY  # noqa: E402
BODY_OFF = (-BODY_C, BODY_C)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.CSafeLoader)


def num(v):
    # 一定帶小數點: PyYAML 會把 "1e-05" 讀成字串
    return f'{float(v):.10f}'


def save(prims, path):
    with open(path, 'w') as f:
        for p in prims:
            f.write('-\n  states:\n')
            for x in p['states']:
                f.write('    - [' + ','.join(num(v) for v in x) + ']\n')
            f.write('  actions:\n')
            for u in p['actions']:
                f.write('    - [' + ','.join(num(v) for v in u) + ']\n')


def se2(X, p):
    """把以原點 / yaw 0 為起點的狀態 X 放到位姿 p=(x,y,yaw)."""
    c, s = np.cos(p[2]), np.sin(p[2])
    Y = X.copy()
    Y[..., 0] = p[0] + c * X[..., 0] - s * X[..., 1]
    Y[..., 1] = p[1] + s * X[..., 0] + c * X[..., 1]
    Y[..., 2] = wrap(X[..., 2] + p[2])
    return Y


def canon_states(X):
    x0 = X[0]
    c, s = np.cos(x0[2]), np.sin(x0[2])
    d = X[:, :2] - x0[:2]
    Y = X.copy()
    Y[:, 0] = c * d[:, 0] + s * d[:, 1]
    Y[:, 1] = -s * d[:, 0] + c * d[:, 1]
    Y[:, 2] = wrap(X[:, 2] - x0[2])
    return Y


def cmd_canon(args):
    P = load(args.inp)
    for p in P:
        p['states'] = canon_states(np.array(p['states'], float)).tolist()
    save(P, args.out)
    print(f'canon: {len(P)} primitives -> {args.out}')


def cmd_rerotate(args):
    rng = np.random.default_rng(args.seed)
    P = load(args.inp)
    for p in P:
        X = canon_states(np.array(p['states'], float))
        p['states'] = se2(X, (0.0, 0.0, rng.uniform(-np.pi, np.pi))).tolist()
    save(P, args.out)
    print(f'rerotate: {len(P)} primitives -> {args.out}')


# ------------------------------------------------------------------ filter
def edt_map(env_file):
    e = load(env_file)['environment']
    lo, hi = np.array(e['min']), np.array(e['max'])
    shape = np.ceil((hi - lo) / RES).astype(int)
    free = np.ones(shape, bool)
    for o in e['obstacles']:
        c, s = np.array(o['center']), np.array(o['size'])
        a = np.floor((c - s / 2 - lo) / RES).astype(int)
        b = np.ceil((c + s / 2 - lo) / RES).astype(int)
        free[max(a[0], 0):b[0], max(a[1], 0):b[1]] = False
    free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = False
    return distance_transform_edt(free) * RES, lo, shape


def collides(D, lo, shape, X):
    """X: (k, n, 5) -> (k,) bool."""
    h = np.stack([np.cos(X[..., 2]), np.sin(X[..., 2])], -1)
    P = np.stack([X[..., :2] + off * h for off in BODY_OFF], -2)
    ij = np.floor((P - lo) / RES).astype(int)
    out = (ij[..., 0] < 0) | (ij[..., 1] < 0) | (ij[..., 0] >= shape[0]) | (ij[..., 1] >= shape[1])
    ij[..., 0] = np.clip(ij[..., 0], 0, shape[0] - 1)
    ij[..., 1] = np.clip(ij[..., 1], 0, shape[1] - 1)
    bad = out | (D[ij[..., 0], ij[..., 1]] < R_BODY)
    return bad.reshape(bad.shape[0], -1).any(1)


def training_placements(n_per_map, rng, train_dir=OUT):
    """(map, pose) 擺放點：訓練地圖上「可行解軌跡」經過的位姿.
    train_dir 不是預設 (BARN) 時, 讀 <train_dir>/runs/<任務>_opt.yaml 與 <train_dir>/envs/<任務>.yaml (例如 data/training_fab)."""
    places = []
    barn = train_dir == OUT
    for fn in sorted(glob.glob(f'{train_dir}/runs/barn*_opt.yaml' if barn else f'{train_dir}/runs/*_opt.yaml')):
        name = os.path.basename(fn)[:-len('_opt.yaml')]
        idx = int(re.search(r'barn(\d+)_opt', fn).group(1)) if barn else name
        assert not barn or idx not in TEST_WORLDS
        o = load(fn)
        if not o.get('feasible'):
            continue
        S = np.array(o.get('states') or o['result'][0]['states'], float)
        D, lo, shape = edt_map(f'{train_dir}/envs/barn{idx}.yaml' if barn else f'{train_dir}/envs/{name}.yaml')
        sel = rng.choice(len(S), size=min(n_per_map, len(S)), replace=False)
        places.append((idx, (D, lo, shape), S[sel, :3]))
    return places


def cmd_filter(args):
    rng = np.random.default_rng(args.seed)
    P = load(args.inp)
    places = training_placements(args.n_per_map, rng, args.train_dir)
    n_place = sum(len(p[2]) for p in places)
    maxlen = max(len(p['states']) for p in P)
    free = np.zeros(len(P))
    B = 256
    for a in range(0, len(P), B):
        chunk = P[a:a + B]
        C = [canon_states(np.array(p['states'], float)) for p in chunk]
        X = np.stack([np.vstack([c, np.repeat(c[-1:], maxlen - len(c), 0)]) for c in C])
        cnt = np.zeros(len(chunk))
        for _, (D, lo, shape), poses in places:
            for q in poses:
                cnt += ~collides(D, lo, shape, se2(X, q))
        free[a:a + len(chunk)] = cnt / n_place
    keep = free >= args.min_free
    save([p for p, k in zip(P, keep) if k], args.out)
    np.save(args.out + '.free_frac.npy', free)
    info = dict(n_in=len(P), n_kept=int(keep.sum()), min_free=args.min_free,
                placements=n_place, maps=[p[0] for p in places],
                free_frac_quantiles={q: float(np.quantile(free, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)})
    json.dump(info, open(args.out + '.filter.json', 'w'), indent=1)
    print('filter:', json.dumps(info))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['canon', 'filter', 'rerotate'])
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--min_free', type=float, default=0.05)
    ap.add_argument('--n_per_map', type=int, default=25)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train_dir', default=OUT, help='訓練解資料夾 (filter 用; 預設 BARN 的 data/training)')
    args = ap.parse_args()
    dict(canon=cmd_canon, filter=cmd_filter, rerotate=cmd_rerotate)[args.cmd](args)


if __name__ == '__main__':
    main()
