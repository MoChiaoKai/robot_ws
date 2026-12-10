#!/usr/bin/env python3
"""
Batch benchmark: DB-A* (+ Crocoddyl post-optimization) vs iDb-A*
on the unified BARN envs, for every primitive type / library size,
with repeated runs (random planner seeds).

Every run gets the same wall-clock budget (TIMELIMIT_S) and the same
env file, so results are directly comparable. Results are appended to
a CSV (one row per run); finished runs are skipped on restart.

Usage:
    python3 run_benchmark.py                 # full grid
    python3 run_benchmark.py --reps 1 --maps barn5 --types long --counts 500
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import argparse
import csv
import math
import os
import queue
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

WS = _WS
BUILD = f'{WS}/dynoplan/build'
MODELS = f'{WS}/dynoplan/dynobench/models/'
ENVS = f'{WS}/dynoplan/dynobench/envs/jackal'
PRIMS = f'{WS}/dynoplan/dynobench/primitives'
OUT = f'{WS}/dynoplan/dynobench/result/bench_v2'
LD = f'/opt/openrobots/lib:{WS}/crocoddyl_install/lib'

MU_G = 0.6 * 9.81

FIELDS = ['alg', 'map', 'type', 'N', 'rep', 'solved', 'feasible',
          't_first_s', 't_total_s', 'cost', 'length_m', 'straight_m',
          'tortuosity', 'max_vw', 'slip_ok', 'prims_used', 'status']


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.CSafeLoader)


def traj_metrics(states, start, goal):
    length = sum(math.dist(states[i][:2], states[i + 1][:2])
                 for i in range(len(states) - 1))
    straight = math.dist(start[:2], goal[:2])
    max_vw = max(abs(s[3] * s[4]) for s in states)
    return {
        'length_m': round(length, 3),
        'straight_m': round(straight, 3),
        'tortuosity': round(length / straight, 3) if straight > 1e-6 else '',
        'max_vw': round(max_vw, 3),
        'slip_ok': int(max_vw <= MU_G + 1e-6),
    }


def run_cmd(cmd, log, core, timeout):
    full = ['taskset', '-c', str(core), 'env', f'LD_LIBRARY_PATH={LD}'] + cmd
    t0 = time.time()
    with open(log, 'w') as f:
        try:
            subprocess.run(full, stdout=f, stderr=subprocess.STDOUT,
                           cwd=BUILD, timeout=timeout)
            status = 'ok'
        except subprocess.TimeoutExpired:
            status = 'killed'
    return time.time() - t0, status


def run_dbastar(job, core, timelimit):
    m, t, n, rep = job['map'], job['type'], job['N'], job['rep']
    base = f'{OUT}/dbastar/{m}/{t}_{n}_r{rep}'
    env_file = f'{ENVS}/{m}.yaml'
    traj_file, res_file, opt_file = base + '_traj.yaml', base + '_result.yaml', base + '_opt.yaml'

    cmd = [f'{BUILD}/main_dbastar',
           '--env_file', env_file,
           '--motionsFile', f'{PRIMS}/{t}/jackal_primitives_{n}_{t}.bin',
           '--models_base_path', MODELS,
           '--heuristic', '1',
           '--search_timelimit', str(timelimit * 1000),
           '--delta', '0.8',
           '--weight_jerk', '0.05',
           '--limit_branching_factor', '1000000',
           '--anytime_search', '0',
           '--outFile', traj_file,
           '--results_file', res_file]
    wall, status = run_cmd(cmd, base + '.log', core, timelimit + 120)

    row = {'solved': 0, 'feasible': 0, 'status': status, 'prims_used': n}
    env = load_yaml(env_file)['robots'][0]
    if not os.path.exists(res_file):
        row['status'] = 'crash' if status == 'ok' else status
        return row
    res = load_yaml(res_file)
    if not res.get('solved'):
        row['status'] = 'unsolved'
        return row

    t_search = res['time_search'] / 1000.0
    row.update({'solved': 1, 't_first_s': round(t_search, 3)})

    # Crocoddyl post-optimization of the raw DB-A* trajectory
    remaining = max(timelimit - t_search, 10)
    cmd = [f'{BUILD}/main_optimization',
           '--env_file', env_file,
           '--init_file', traj_file,
           '--models_base_path', MODELS,
           '--results_file', opt_file,
           '--max_iter', '30',
           '--smooth_traj', '1',
           '--solver_id', '9',
           '--tsearch_min_rate', '0.4',
           '--tsearch_max_rate', '1.0',
           '--tsearch_num_check', '10']
    t_opt, status = run_cmd(cmd, base + '_opt.log', core, remaining + 60)
    row['t_total_s'] = round(t_search + t_opt, 3)
    if status != 'ok' or not os.path.exists(opt_file):
        row['status'] = 'opt_' + status
        return row
    opt = load_yaml(opt_file)
    row['feasible'] = int(bool(opt.get('feasible')))
    row['status'] = 'ok' if row['feasible'] else 'opt_infeasible'
    if row['feasible']:
        row['cost'] = opt.get('cost')
        states = opt.get('states') or opt['result'][0]['states']
        row.update(traj_metrics(states, env['start'], env['goal']))
    return row


def run_idbastar(job, core, timelimit):
    m, t, n, rep = job['map'], job['type'], job['N'], job['rep']
    base = f'{OUT}/idbastar/{m}/{t}_{n}_r{rep}'
    env_file = f'{ENVS}/{m}.yaml'
    res_file = base + '_result.yaml'

    cmd = [f'{BUILD}/main_idbastar',
           '--env_file', env_file,
           '--motionsFile', f'{PRIMS}/{t}/jackal_primitives_{n}_{t}.bin',
           '--models_base_path', MODELS,
           '--heuristic', '1',
           '--delta_0', '0.8',
           '--num_primitives_0', str(min(500, n)),
           '--delta_rate', '0.9',
           '--num_primitives_rate', '1.5',
           '--max_motions_primitives', str(n),
           '--timelimit', str(timelimit),
           '--max_it', '10',
           '--max_num_sol', '3',
           '--add_primitives_opt', '1',
           '--results_file', res_file]
    wall, status = run_cmd(cmd, base + '.log', core, timelimit + 120)

    row = {'solved': 0, 'feasible': 0, 'status': status, 't_total_s': round(wall, 3)}
    if not os.path.exists(res_file):
        row['status'] = 'crash' if status == 'ok' else status
        return row
    res = load_yaml(res_file)
    used = [i.get('num_primitives', 0) for i in (res.get('infos_raw') or [])]
    row['prims_used'] = max(used) if used else ''
    feas = [tr for tr in (res.get('trajs_opt') or []) if tr.get('feasible')]
    if not res.get('solved') or not feas:
        row['status'] = 'unsolved'
        return row

    env = load_yaml(env_file)['robots'][0]
    best = min(feas, key=lambda tr: tr['cost'])
    row.update({
        'solved': 1, 'feasible': 1,
        't_first_s': round(min(tr['time_stamp'] for tr in feas) / 1000.0, 3),
        'cost': best['cost'],
    })
    row.update(traj_metrics(best['states'], env['start'], env['goal']))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', nargs='+', default=['barn0', 'barn4', 'barn5'])
    ap.add_argument('--types', nargs='+', default=['long', 'short', 'mixed'])
    ap.add_argument('--counts', nargs='+', type=int,
                    default=[500, 1000, 3000, 5000, 8000, 10000])
    ap.add_argument('--algs', nargs='+', default=['dbastar', 'idbastar'])
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--timelimit', type=int, default=300, help='seconds per run')
    ap.add_argument('--cores', type=int, default=10)
    ap.add_argument('--csv', default=f'{OUT}/results.csv')
    args = ap.parse_args()

    for alg in args.algs:
        for m in args.maps:
            os.makedirs(f'{OUT}/{alg}/{m}', exist_ok=True)

    done = set()
    if os.path.exists(args.csv):
        with open(args.csv) as f:
            for r in csv.DictReader(f):
                done.add((r['alg'], r['map'], r['type'], int(r['N']), int(r['rep'])))
    else:
        with open(args.csv, 'w', newline='') as f:
            csv.DictWriter(f, FIELDS).writeheader()

    # largest libraries first so the long jobs do not end up last
    jobs = [{'alg': a, 'map': m, 'type': t, 'N': n, 'rep': r}
            for r in range(args.reps)
            for n in sorted(args.counts, reverse=True)
            for t in args.types for m in args.maps for a in args.algs
            if (a, m, t, n, r) not in done]
    print(f'{len(jobs)} runs to do ({len(done)} already done), '
          f'{args.cores} cores, {args.timelimit}s limit', flush=True)

    cores = queue.Queue()
    for c in range(args.cores):
        cores.put(c)
    runners = {'dbastar': run_dbastar, 'idbastar': run_idbastar}
    counter = {'n': 0}

    def work(job):
        core = cores.get()
        try:
            row = runners[job['alg']](job, core, args.timelimit)
        except Exception as e:  # keep the batch going, record the failure
            row = {'solved': 0, 'feasible': 0, 'status': f'error: {e}'[:80]}
        finally:
            cores.put(core)
        row.update(job)
        with open(args.csv, 'a', newline='') as f:
            csv.DictWriter(f, FIELDS, extrasaction='ignore').writerow(row)
        counter['n'] += 1
        print(f'[{time.strftime("%H:%M:%S")}] {counter["n"]}/{len(jobs)} '
              f'{job["alg"]} {job["map"]} {job["type"]} N={job["N"]} r{job["rep"]}: '
              f'{row["status"]} t_first={row.get("t_first_s", "-")} cost={row.get("cost", "-")}',
              flush=True)

    with ThreadPoolExecutor(max_workers=args.cores) as ex:
        list(ex.map(work, jobs))


if __name__ == '__main__':
    main()
