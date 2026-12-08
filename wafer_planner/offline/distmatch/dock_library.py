"""12-08 出入站基元: 在既有庫裡保證有「靜止起步 -> 靜止」的原地轉向與直線倒退.

原因: SMAT 停靠起點 (車頭朝機台, 前方 0.2 m, v=0) 只能原地轉或倒退離開.
選庫 (quota, min_prog) 幾乎不選這種近乎不位移的基元, 某些種子在某個朝向一條可用的都沒有 -> EMPTY_QUEUE.

做法: 固定一組出入站基元 (16 個朝向 x {原地轉 ±π/4, ±π/2, 直線倒退 0.4 m} = 80 條) 放在庫最前面,
      其餘取原庫前 N-80 條 (quota 挑選順序巢狀, 等同 N-80 的 quota 庫), 總數 N 不變.
      動作是加速度, 狀態用和 dynoplan 相同的 Euler 積分 (位置/角度用更新前的速度).
用法: python3 dock_library.py --src tip_ld90s_s1 --models data/models_ld90s [--N 4000]
輸出 data/primitives/<src>_dock/jackal_primitives_<N>_<src>_dock.bin
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dedup_library import BUILD, LD, PRIMS, save_yaml  # noqa: E402

DT = 0.1
WP = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def rollout(yaw0, U):
    x = np.array([0.0, 0.0, yaw0, 0.0, 0.0])
    X = [x.copy()]
    for a, al in U:
        x = x + DT * np.array([x[3] * np.cos(x[2]), x[3] * np.sin(x[2]), x[4], a, al])
        x[2] = np.angle(np.exp(1j * x[2]))
        X.append(x.copy())
    return dict(states=np.array(X).tolist(), actions=[list(u) for u in U])


def turn(yaw0, dth, n):
    # bang-bang: dth = al * DT^2 * n^2, 靜止到靜止
    al = dth / (DT * DT * n * n)
    return rollout(yaw0, [(0.0, al)] * n + [(0.0, -al)] * n)


def reverse(yaw0, a=1.0, ramp=2, cruise=18):
    # v: 0 -> -a*DT*ramp -> 0, 距離 = DT*(0.1+0.2*cruise+0.3) (a=1, ramp=2) = 0.4 m
    return rollout(yaw0, [(-a, 0.0)] * ramp + [(0.0, 0.0)] * cruise + [(a, 0.0)] * ramp)


def dock_set(n_yaw=16):
    P = []
    for k in range(n_yaw):
        y = np.angle(np.exp(1j * (2 * np.pi * k / n_yaw)))
        for d, n in ((np.pi / 4, 4), (np.pi / 2, 6)):
            P += [turn(y, d, n), turn(y, -d, n)]
        P.append(reverse(y))
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--N', type=int, default=4000)
    args = ap.parse_args()
    models = os.path.join(WP, args.models) + '/'
    src = f'{PRIMS}/{args.src}/jackal_primitives_{args.N}_{args.src}.bin'
    name = args.src + '_dock'
    out = f'{PRIMS}/{name}'
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, LD_LIBRARY_PATH=LD)
    tmp = f'{out}/src.bin'
    subprocess.run(['cp', src, tmp], check=True)
    subprocess.run([f'{BUILD}/main_primitives', '--dynamics', 'jackal', '--models_base_path', models,
                    '--mode_gen_id', '11', '--in_file', tmp], check=True, stdout=subprocess.DEVNULL, env=env)
    base = yaml.load(open(tmp + '.p0.yaml'), Loader=yaml.CSafeLoader)
    dock = dock_set()
    lib = dock + [dict(states=p['states'], actions=p['actions']) for p in base[:args.N - len(dock)]]
    assert len(lib) == args.N
    y = f'{out}/jackal_primitives_{args.N}_{name}.yaml'
    b = f'{out}/jackal_primitives_{args.N}_{name}.bin'
    save_yaml(lib, y)
    subprocess.run([f'{BUILD}/main_primitives', '--dynamics', 'jackal', '--models_base_path', models,
                    '--mode_gen_id', '12', '--in_file', y, '--out_file', b], check=True,
                   stdout=subprocess.DEVNULL, env=env)
    for f in (y, tmp, tmp + '.p0.yaml'):
        os.remove(f)
    print(f'{name}: {len(dock)} dock + {args.N - len(dock)} from {args.src} -> {b}')


if __name__ == '__main__':
    main()
