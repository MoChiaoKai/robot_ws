#!/usr/bin/env python3
"""
把 GPU db-A* 的粗略解交給和 CPU 基準相同的 dynoplan DDP (main_optimization, 設定同 drop_sources:
run_benchmark.py 的 TRAJOPT_COMMON, tsearch_max_rate 2.0), 看最後的軌跡品質是否和 CPU 版一樣.
DDP 本身不在 GPU 版的範圍內, 這裡只是用來評估粗略解.
輸入: results/benchmarks/gpu_dbastar/<設定>/<地圖>_traj.yaml (gpu_dbastar_bench.py 的輸出)
輸出: 同資料夾的 <地圖>_opt.yaml 與 results/benchmarks/gpu_dbastar/<設定>_ddp.csv
用法: python3 gpu_dbastar_ddp.py --configs cpu_k1 doc_hybrid
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark as RB  # noqa: E402

WP = f'{_WS}/wafer_planner'
OUT = f'{WP}/results/benchmarks/gpu_dbastar'
ENVS = f'{WP}/data/envs/barn_test'
TRAJOPT = [a if a != '1.0' else '2.0' for a in RB.TRAJOPT_COMMON]   # tsearch_max_rate 2.0, 同 drop_sources


def one(job):
    cfg, m, core, envs, models = job
    base = f'{OUT}/{cfg}/{m}'
    row = dict(map=m, config=cfg, ddp_feasible=0)
    if not os.path.exists(base + '_traj.yaml'):
        return row
    cmd = [f'{RB.BUILD}/main_optimization', '--env_file', f'{envs}/{m}.yaml', '--init_file', base + '_traj.yaml',
           '--models_base_path', models, '--results_file', base + '_opt.yaml'] + TRAJOPT
    wall, status = RB.run_cmd(cmd, base + '_opt.log', core, 300)
    if status != 'ok' or not os.path.exists(base + '_opt.yaml'):
        row['ddp_status'] = status
        return row
    opt = yaml.load(open(base + '_opt.yaml'), Loader=yaml.CSafeLoader)
    row.update(ddp_feasible=int(bool(opt.get('feasible'))), ddp_cost=opt.get('cost'),
               ddp_time_s=float((opt.get('info') or {}).get('time_ddp_total', wall * 1000)) / 1000, ddp_wall_s=wall)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', required=True)
    ap.add_argument('--envs', default=ENVS)
    ap.add_argument('--tag', default='')
    ap.add_argument('--cores', type=int, default=10)
    ap.add_argument('--models', default=RB.MODELS, help='車型資料夾 (預設 data/models)')
    args = ap.parse_args()
    maps = open(f'{args.envs}/maps.txt').read().split()
    for cfg in args.configs:
        name = cfg + args.tag
        jobs = [(name, m, i % args.cores, args.envs, args.models.rstrip('/') + '/') for i, m in enumerate(maps)]
        with ThreadPoolExecutor(args.cores) as ex:
            rows = list(ex.map(one, jobs))
        df = pd.DataFrame(rows)
        df.to_csv(f'{OUT}/{name}_ddp.csv', index=False)
        print(f'{name}: DDP 可行 {df.ddp_feasible.sum()}/{len(df)}, cost 中位數 {df.ddp_cost.median():.2f}', flush=True)


if __name__ == '__main__':
    main()
