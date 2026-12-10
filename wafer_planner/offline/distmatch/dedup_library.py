#!/usr/bin/env python3
"""
基元庫去重: 起點與終點都在 r 以內 (jackal 加權距離 1.0|Δxy| + 0.5|Δθ| + 0.2|Δv| + 0.2|Δω|) 的兩條基元只留排序較前的那條.
db-A* 展開時, 從同一個節點出發、終點距離 <= (1-α)δ = 0.4 的兩條基元只會長出一個節點, 另一條是白做 (README 4.3 原因 B);
r = 0.4 就是去掉這些.
依原本的順序貪婪去重 (前面的基元只會刪掉後面的), 所以「前 N 條去重」= 「全部去重後, 原本編號 < N 的那些」, 各 N 仍是巢狀.
所有基元起點都在原點 (平移不變的標準形式), 所以直接比起點與終點狀態.

輸出 (預設) data/primitives/<lib>_dedup/jackal_primitives_<N>_<lib>_dedup.bin, N = 原本前綴的大小 (檔內條數較少)
     (--exact)  data/primitives/<lib>_uniq/jackal_primitives_<N>_<lib>_uniq.bin, 檔內剛好 N 條 = 去重後的前 N 條
                (與其他庫用相同條數比較; N 不能超過去重後的總數)
用法: python3 dedup_library.py [--lib distmatch] [--r 0.4] [--exact --counts 500 1000 2000 3000 4000]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import subprocess
import sys

import numpy as np

WS = _WS
sys.path.insert(0, f'{WS}/wafer_planner/analysis')
from primitive_stats import load_lib  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot_cfg import BUILD, MODELS  # noqa: E402  (12-06: DM_BUILD / DM_MODELS 可換)
PRIMS = f'{WS}/wafer_planner/data/primitives'
LD = f'{WS}/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:{WS}/third_party/crocoddyl_install/lib'
NS = (500, 1000, 3000, 5000, 8000, 10000)
W = np.array([1.0, 0.5, 0.2, 0.2])


def jdist(A, B):
    dxy = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
    dth = np.abs(np.arctan2(np.sin(A[:, None, 2] - B[None, :, 2]), np.cos(A[:, None, 2] - B[None, :, 2])))
    return W[0] * dxy + W[1] * dth + W[2] * np.abs(A[:, None, 3] - B[None, :, 3]) + W[3] * np.abs(A[:, None, 4] - B[None, :, 4])


def dedup(P, r):
    S = np.array([p['states'][0] for p in P], float)
    G = np.array([p['states'][-1] for p in P], float)
    keep = np.ones(len(P), bool)
    for a in range(0, len(P), 500):
        D = np.maximum(jdist(S[a:a + 500], S), jdist(G[a:a + 500], G))
        for ii in range(D.shape[0]):
            i = a + ii
            if keep[i]:
                nb = np.where(D[ii] <= r)[0]
                keep[nb[nb > i]] = False
    return keep


def num(v):
    return repr(float(v))


def save_yaml(prims, path):
    with open(path, 'w') as f:
        for p in prims:
            f.write('-\n  states:\n')
            for x in p['states']:
                f.write('    - [' + ','.join(num(v) for v in x) + ']\n')
            f.write('  actions:\n')
            for u in p['actions']:
                f.write('    - [' + ','.join(num(v) for v in u) + ']\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default='distmatch')
    ap.add_argument('--r', type=float, default=0.4)
    ap.add_argument('--exact', action='store_true', help='每個檔剛好 N 條 (去重後的前 N 條)')
    ap.add_argument('--counts', nargs='+', type=int, default=list(NS))
    args = ap.parse_args()
    name = f'{args.lib}_uniq' if args.exact else f'{args.lib}_dedup'
    out = f'{PRIMS}/{name}'
    os.makedirs(out, exist_ok=True)
    P = load_lib(args.lib)
    keep = dedup(P, args.r)
    uniq = [p for p, k in zip(P, keep) if k]
    for N in args.counts:
        if args.exact:
            assert N <= len(uniq), f'去重後只有 {len(uniq)} 條, 不夠 N = {N}'
            sel = uniq[:N]
        else:
            sel = [p for p, k in zip(P[:N], keep[:N]) if k]
        y = f'{out}/jackal_primitives_{N}_{name}.yaml'
        b = f'{out}/jackal_primitives_{N}_{name}.bin'
        save_yaml(sel, y)
        subprocess.run([f'{BUILD}/main_primitives', '--dynamics', 'jackal', '--models_base_path', MODELS,
                        '--mode_gen_id', '12', '--in_file', y, '--out_file', b], check=True,
                       stdout=subprocess.DEVNULL, env=dict(os.environ, LD_LIBRARY_PATH=LD))
        os.remove(y)
        print(f'N={N}: {len(sel)} 條 -> {b}', flush=True)


if __name__ == '__main__':
    main()
