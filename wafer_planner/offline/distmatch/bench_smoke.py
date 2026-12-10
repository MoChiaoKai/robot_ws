#!/usr/bin/env python3
"""
小型 DB-A* (+ Crocoddyl 後優化) 比較：distmatch vs 現有庫，平移不變 / SE(2) 不變兩種模式。
測試地圖 barn0/4/5 只用於「評估」。重用 run_benchmark_fair.run_dbastar (相同搜尋/優化設定)。

Usage:
    python3 bench_smoke.py --types long mixed distmatch --counts 500 1000 --timelimit 60
輸出: wafer_planner/data/training/bench_smoke/{trans,se2}/... 與 results.csv
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import csv
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'experiments'))
import run_benchmark as rb  # noqa: E402

WS = _WS
OUT = f'{WS}/wafer_planner/data/training/bench_smoke'
MODELS_ROT = f'{WS}/wafer_planner/data/models_se2/'


def make_models_rot():
    os.makedirs(MODELS_ROT, exist_ok=True)
    src = f'{WS}/wafer_planner/data/models/'
    for f in os.listdir(src):
        if f.endswith('.yaml'):
            shutil.copy(src + f, MODELS_ROT + f)
    p = MODELS_ROT + 'jackal.yaml'
    s = open(p).read()
    assert 'rotation_invariance: false' in s
    open(p, 'w').write(s.replace('rotation_invariance: false', 'rotation_invariance: true'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', nargs='+', default=['barn0', 'barn4', 'barn5'])
    ap.add_argument('--types', nargs='+', default=['long', 'mixed', 'distmatch'])
    ap.add_argument('--counts', nargs='+', type=int, default=[500, 1000])
    ap.add_argument('--modes', nargs='+', default=['trans', 'se2'])
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--timelimit', type=int, default=60)
    ap.add_argument('--cores', type=int, default=10)
    args = ap.parse_args()
    make_models_rot()

    rows = []
    for mode in args.modes:
        rb.MODELS = MODELS_ROT if mode == 'se2' else f'{WS}/wafer_planner/data/models/'
        rb.OUT = f'{OUT}/{mode}'
        for m in args.maps:
            os.makedirs(f'{rb.OUT}/dbastar/{m}', exist_ok=True)
        jobs = [dict(map=m, type=t, N=n, rep=r) for m in args.maps for t in args.types
                for n in args.counts for r in range(args.reps)]
        free, lock = list(range(args.cores)), threading.Lock()

        def run(job):
            with lock:
                core = free.pop()
            try:
                row = rb.run_dbastar(job, core, args.timelimit)
            finally:
                with lock:
                    free.append(core)
            row.update(job, mode=mode)
            print(mode, job, row.get('status'), row.get('t_feas_first_s'), flush=True)
            return row

        with ThreadPoolExecutor(args.cores) as ex:
            rows += list(ex.map(run, jobs))

    keys = ['mode', 'map', 'type', 'N', 'rep', 'solved_raw', 'feasible', 't_raw_first_s',
            't_feas_first_s', 'cost_first', 'length_m', 'max_vw', 'slip_ok', 'status']
    with open(f'{OUT}/results.csv', 'w') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'-> {OUT}/results.csv')


if __name__ == '__main__':
    main()
