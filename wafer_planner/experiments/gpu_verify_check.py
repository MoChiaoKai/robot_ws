#!/usr/bin/env python3
"""
⑥ 輸出前驗證: GPU 版 (gpu_verify) 和 Python 版 (online/mppi_refine.py 的 verify_collision) 是否給出相同判斷.
軌跡: results/benchmarks/drop_sources 的 distmatch_quota_b0 (N=1000) 在 260 張 barn_test 上的
      粗略解 (*_traj.yaml, 接點有跳躍, 常常不過) 與 DDP 輸出 (*_opt.yaml.trajopt.yaml).
輸出: results/analysis/gpu_dbastar/verify_check.csv (每條: Python / GPU 的通過與第一個出問題的區段, GPU 時間)
用法: python3 gpu_verify_check.py
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

WP = f'{_WS}/wafer_planner'
sys.path.insert(0, f'{WP}/online')
from mppi_refine import verify_collision  # noqa: E402

BENCH = f'{WP}/results/benchmarks/drop_sources/dbastar'
ENVS = f'{WP}/data/envs/barn_test'
BIN = f'{WP}/gpu_planner/cpp_planner/build/gpu_verify'
OUT = f'{WP}/results/analysis/gpu_dbastar'
FILES = dict(coarse='distmatch_quota_b0_1000_r0_traj.yaml', ddp='distmatch_quota_b0_1000_r0_opt.yaml.trajopt.yaml')


def py_check(job):
    m, kind, f = job
    d = yaml.load(open(f), Loader=yaml.CSafeLoader) or {}
    if not d.get('states'):
        return None
    X = np.array(d['states'], float)
    X[:, 2] = np.unwrap(X[:, 2])   # 和 GPU 版相同: 航向先展開 (DDP 輸出本來就連續, 不受影響)
    ok, k = verify_collision(X, m)
    return dict(map=m, kind=kind, file=f, n_states=len(X), py_ok=int(ok), py_bad=int(k))


def main():
    os.makedirs(OUT, exist_ok=True)
    maps = open(f'{ENVS}/maps.txt').read().split()
    jobs = [(m, kind, f'{BENCH}/{m}/{fn}') for m in maps for kind, fn in FILES.items()
            if os.path.exists(f'{BENCH}/{m}/{fn}')]
    with Pool(10) as pool:
        rows = pool.map(py_check, jobs)
    df = pd.DataFrame([r for r in rows if r is not None])
    gpu = {}
    for m, g in df.groupby('map'):
        p = subprocess.run([BIN, '--env_file', f'{ENVS}/{m}.yaml', '--models_base_path', f'{WP}/data/models']
                           + list(g.file), capture_output=True, text=True)
        for line in p.stdout.split('\n'):
            parts = line.split()
            if len(parts) == 4 and parts[0].endswith('.yaml'):
                gpu[parts[0]] = (int(parts[1]), int(parts[2]), float(parts[3]))
    df['gpu_ok'] = [gpu[f][0] for f in df.file]
    df['gpu_bad'] = [gpu[f][1] for f in df.file]
    df['gpu_ms'] = [gpu[f][2] for f in df.file]
    df.to_csv(f'{OUT}/verify_check.csv', index=False)
    for kind, g in df.groupby('kind'):
        same = (g.py_ok == g.gpu_ok).mean()
        same_k = (g.py_bad == g.gpu_bad).mean()
        print(f'{kind}: {len(g)} 條, Python 通過 {g.py_ok.sum()}, GPU 通過 {g.gpu_ok.sum()}, '
              f'判斷相同 {same:.1%}, 第一個出問題的區段相同 {same_k:.1%}, GPU 中位數 {g.gpu_ms.median():.2f} ms')
    diff = df[df.py_ok != df.gpu_ok]
    if len(diff):
        print('判斷不同:')
        print(diff[['map', 'kind', 'py_ok', 'py_bad', 'gpu_ok', 'gpu_bad']].to_string(index=False))


if __name__ == '__main__':
    main()
