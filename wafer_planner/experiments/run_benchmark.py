#!/usr/bin/env python3
"""
Fair benchmark: DB-A* (+ Crocoddyl post-optimization) vs iDb-A*
on the unified BARN envs, for every primitive type / library size,
with repeated runs (random planner seeds).  Output -> original_libs benchmark.

What is held EQUAL between the two algorithms (舊版 benchmark differed on all of these):
  * primitives          : same slip-constrained library  dynobench/primitives/{type}
  * total time budget   : TIMELIMIT_S for both (iDb-A* previously stopped at ~100 s
                          because max_it=10 x 10 s inner search limit)
  * trajectory optimizer: same Crocoddyl settings for both
                          (solver_id 9, max_iter 30, tsearch 0.4-1.0, smooth_traj 1)
                          -- iDb-A* previously used solver_id 0, max_iter 50, tsearch 0.3-2.0
  * graph-search options: weight_jerk 0.05, limit_branching_factor 1e6, heuristic 1,
                          (initial) delta 0.8 -- iDb-A* previously used weight_jerk 0, branching 20
  * time accounting     : both use  search time + DDP time  (planner-internal clocks,
                          loading / heuristic-map building excluded for both)
  * budget cut-off      : a solution only counts if found within TIMELIMIT_S

Recorded per run:
  t_raw_first_s   time of first raw (discontinuous) graph-search solution
  t_feas_first_s  time of first dynamically FEASIBLE (optimized) trajectory  <- main speed metric
  cost_first      cost (trajectory duration, s) of that first feasible trajectory
  cost_best       best feasible cost within the budget (== cost_first for DB-A*)
  n_sol           number of feasible solutions within budget

Usage:
    python3 run_benchmark.py                      # full grid (3 maps x 3 types x 6 N x 2 algs x 5 reps)
    python3 run_benchmark.py --reps 1 --maps barn5 --types long --counts 500   # smoke test
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import argparse
import csv
import math
import os
import queue
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

WS = _WS
BUILD = f'{WS}/third_party/dynoplan/build'
MODELS = f'{WS}/wafer_planner/data/models/'
ENVS = f'{WS}/wafer_planner/data/envs/jackal'
PRIMS = f'{WS}/wafer_planner/data/primitives'          # slip-constrained libraries
OUT = f'{WS}/wafer_planner/results/benchmarks/new_run'   # 預設輸出, 請用 --out 指定
# crocoddyl_install was built against pinocchio 3.9.0; the system was upgraded to 4.1
LD = (f'{WS}/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:'
      f'{WS}/third_party/crocoddyl_install/lib')

MU_G = 0.6 * 9.81

# ---- shared settings (identical for both algorithms) -----------------------
DELTA = 0.8
SEARCH_COMMON = ['--heuristic', '1',
                 '--weight_jerk', '0.05',
                 '--limit_branching_factor', '1000000']
TRAJOPT_COMMON = ['--max_iter', '30',
                  '--smooth_traj', '1',
                  '--solver_id', '9',
                  '--tsearch_min_rate', '0.4',
                  '--tsearch_max_rate', '1.0',
                  '--tsearch_num_check', '10']

# ---- iDb-A* specific schedule ----------------------------------------------
IDB_ITER_SEARCH_S = 30      # per-iteration graph-search limit (was 10 s default)
IDB_MAX_IT = 1000           # effectively unlimited: the time budget decides
IDB_MAX_NUM_SOL = 3
IDB_DELTA_RATE = 0.9
IDB_NPRIM_RATE = 1.5
IDB_ADD_PRIMS = 1          # --idb_add_prims 0: ablation, do not add optimized trajs back

FIELDS = ['alg', 'map', 'type', 'N', 'rep', 'solved_raw', 'feasible',
          't_raw_first_s', 't_feas_first_s', 'cost_first', 'cost_best', 'n_sol',
          'length_m', 'straight_m', 'tortuosity', 'max_vw', 'slip_ok',
          'prims_used', 'wall_s', 'status']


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


def prim_file(t, n):
    return f'{PRIMS}/{t}/jackal_primitives_{n}_{t}.bin'


BIN_DIR = None      # --bin_dir: <bin_dir>/<type>.bins restricts expansion to (v,w) bins
BIN_NEIGHBORS = 0


def bin_args(t, m=None):
    out = []
    if BIN_DIR and os.path.exists(f'{BIN_DIR}/{t}.bins'):
        out += ['--bin_file', f'{BIN_DIR}/{t}.bins', '--bin_neighbors', str(BIN_NEIGHBORS)]
    # <bin_dir>/<type>.search: extra search options for this type (whitespace separated);
    # {map} is replaced by the map name (e.g. a per-map --heu_map_file)
    if BIN_DIR and os.path.exists(f'{BIN_DIR}/{t}.search'):
        out += open(f'{BIN_DIR}/{t}.search').read().replace('{map}', m or '{map}').split()
    return out


def search_common(t):
    # options in a type's .search file override the same option in SEARCH_COMMON
    extra = set(a for a in bin_args(t) if a.startswith('--'))
    out, i = [], 0
    while i < len(SEARCH_COMMON):
        if SEARCH_COMMON[i] in extra:
            i += 2
            continue
        out.append(SEARCH_COMMON[i])
        i += 1
    return out


def run_dbastar(job, core, budget):
    m, t, n, rep = job['map'], job['type'], job['N'], job['rep']
    base = f'{OUT}/dbastar/{m}/{t}_{n}_r{rep}'
    env_file = f'{ENVS}/{m}.yaml'
    traj_file, res_file, opt_file = base + '_traj.yaml', base + '_result.yaml', base + '_opt.yaml'

    cmd = [f'{BUILD}/main_dbastar',
           '--env_file', env_file,
           '--motionsFile', prim_file(t, n),
           '--models_base_path', MODELS,
           '--delta', str(DELTA),
           '--search_timelimit', str(budget * 1000),
           '--anytime_search', '0',
           '--outFile', traj_file,
           '--results_file', res_file] + search_common(t) + bin_args(t, m)
    wall, status = run_cmd(cmd, base + '.log', core, budget + 180)

    row = {'solved_raw': 0, 'feasible': 0, 'n_sol': 0, 'status': status,
           'prims_used': n, 'wall_s': round(wall, 3)}
    env = load_yaml(env_file)['robots'][0]
    if not os.path.exists(res_file):
        row['status'] = 'crash' if status == 'ok' else status
        return row
    res = load_yaml(res_file)
    if not res.get('solved'):
        row['status'] = 'unsolved'
        return row

    t_search = res['time_search'] / 1000.0
    row.update({'solved_raw': 1, 't_raw_first_s': round(t_search, 3)})

    # Crocoddyl post-optimization (same settings iDb-A* uses internally)
    remaining = max(budget - t_search, 1)
    cmd = [f'{BUILD}/main_optimization',
           '--env_file', env_file,
           '--init_file', traj_file,
           '--models_base_path', MODELS,
           '--results_file', opt_file] + TRAJOPT_COMMON
    t_opt_wall, status = run_cmd(cmd, base + '_opt.log', core, remaining + 120)
    row['wall_s'] = round(wall + t_opt_wall, 3)
    if status != 'ok' or not os.path.exists(opt_file):
        row['status'] = 'opt_' + status
        return row
    opt = load_yaml(opt_file)
    t_ddp = float((opt.get('info') or {}).get('time_ddp_total', t_opt_wall * 1000)) / 1000.0
    t_feas = t_search + t_ddp
    if not opt.get('feasible'):
        row['status'] = 'opt_infeasible'
        return row
    if t_feas > budget:
        row['status'] = 'over_budget'
        return row
    states = opt.get('states') or opt['result'][0]['states']
    row.update({'feasible': 1, 'n_sol': 1, 'status': 'ok',
                't_feas_first_s': round(t_feas, 3),
                'cost_first': opt.get('cost'), 'cost_best': opt.get('cost')})
    row.update(traj_metrics(states, env['start'], env['goal']))
    return row


def run_idbastar(job, core, budget):
    m, t, n, rep = job['map'], job['type'], job['N'], job['rep']
    base = f'{OUT}/idbastar/{m}/{t}_{n}_r{rep}'
    env_file = f'{ENVS}/{m}.yaml'
    res_file = base + '_result.yaml'

    cmd = [f'{BUILD}/main_idbastar',
           '--env_file', env_file,
           '--motionsFile', prim_file(t, n),
           '--models_base_path', MODELS,
           '--delta_0', str(DELTA),
           '--num_primitives_0', str(min(500, n)),
           '--delta_rate', str(IDB_DELTA_RATE),
           '--num_primitives_rate', str(IDB_NPRIM_RATE),
           '--max_motions_primitives', str(n),
           '--timelimit', str(budget),
           '--max_it', str(IDB_MAX_IT),
           '--max_num_sol', str(IDB_MAX_NUM_SOL),
           '--add_primitives_opt', str(IDB_ADD_PRIMS),
           '--search_timelimit', str(IDB_ITER_SEARCH_S * 1000),
           '--results_file', res_file] + search_common(t) + TRAJOPT_COMMON + bin_args(t, m)
    # the outer loop only checks the budget between iterations -> allow overshoot,
    # solutions found after the budget are discarded below
    wall, status = run_cmd(cmd, base + '.log', core, budget + IDB_ITER_SEARCH_S + 240)

    row = {'solved_raw': 0, 'feasible': 0, 'n_sol': 0, 'status': status,
           'wall_s': round(wall, 3)}
    if not os.path.exists(res_file):
        row['status'] = 'crash' if status == 'ok' else status
        return row
    res = load_yaml(res_file)
    infos_raw = res.get('infos_raw') or []
    trajs_raw = res.get('trajs_raw') or []
    used = [i.get('num_primitives', 0) for i in infos_raw]
    row['prims_used'] = max(used) if used else ''

    budget_ms = budget * 1000.0
    raw_ts = [tr['time_stamp'] for tr, inf in zip(trajs_raw, infos_raw)
              if inf.get('solved') and tr['time_stamp'] <= budget_ms]
    if raw_ts:
        row.update({'solved_raw': 1, 't_raw_first_s': round(min(raw_ts) / 1000.0, 3)})

    feas = [tr for tr in (res.get('trajs_opt') or [])
            if tr.get('feasible') and tr['time_stamp'] <= budget_ms]
    if not feas:
        row['status'] = 'unsolved'
        return row

    env = load_yaml(env_file)['robots'][0]
    first = min(feas, key=lambda tr: tr['time_stamp'])
    best = min(feas, key=lambda tr: tr['cost'])
    row.update({
        'feasible': 1, 'status': 'ok', 'n_sol': len(feas),
        't_feas_first_s': round(first['time_stamp'] / 1000.0, 3),
        'cost_first': first['cost'], 'cost_best': best['cost'],
    })
    row.update(traj_metrics(best['states'], env['start'], env['goal']))
    return row


def main():
    global OUT, MODELS, PRIMS, BIN_DIR, BIN_NEIGHBORS, IDB_ADD_PRIMS, ENVS
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', nargs='+', default=['barn0', 'barn4', 'barn5'])
    ap.add_argument('--types', nargs='+', default=['long', 'short', 'mixed'])
    ap.add_argument('--counts', nargs='+', type=int,
                    default=[500, 1000, 3000, 5000, 8000, 10000])
    ap.add_argument('--algs', nargs='+', default=['dbastar', 'idbastar'])
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--timelimit', type=int, default=300, help='seconds per run (both algs)')
    ap.add_argument('--cores', type=int, default=10)
    ap.add_argument('--out', default=OUT, help='output dir (default original_libs benchmark)')
    ap.add_argument('--models', default=MODELS, help='models dir (e.g. one with rotation_invariance: true)')
    ap.add_argument('--prims_root', default=PRIMS)
    ap.add_argument('--bin_dir', default=None)
    ap.add_argument('--bin_neighbors', type=int, default=0)
    ap.add_argument('--tsearch_max_rate', type=float, default=1.0,
                    help='trajopt time-scaling upper bound (1.0 = may only shrink time)')
    ap.add_argument('--idb_add_prims', type=int, default=1,
                    help='iDb-A*: add optimized solution back as primitives (0 = ablation)')
    ap.add_argument('--csv', default=None, help='default <out>/results.csv')
    ap.add_argument('--envs', default=ENVS, help='env 檔資料夾 (<envs>/<map>.yaml)')
    args = ap.parse_args()
    ENVS = os.path.abspath(args.envs)
    OUT = os.path.abspath(args.out)   # the planners run with cwd=BUILD
    MODELS = args.models if args.models.endswith('/') else args.models + '/'
    PRIMS, BIN_DIR, BIN_NEIGHBORS = args.prims_root, args.bin_dir, args.bin_neighbors
    IDB_ADD_PRIMS = args.idb_add_prims
    i = TRAJOPT_COMMON.index('--tsearch_max_rate')
    TRAJOPT_COMMON[i + 1] = str(args.tsearch_max_rate)
    if args.csv is None:
        args.csv = f'{OUT}/results.csv'

    # sanity checks before burning hours of CPU
    for t in args.types:
        for n in args.counts:
            assert os.path.exists(prim_file(t, n)), f'missing primitives: {prim_file(t, n)}'
    for m in args.maps:
        assert os.path.exists(f'{ENVS}/{m}.yaml'), f'missing env: {m}'
    for a in args.algs:
        for m in args.maps:
            os.makedirs(f'{OUT}/{a}/{m}', exist_ok=True)

    with open(f'{OUT}/config.yaml', 'w') as f:
        yaml.safe_dump({'timelimit_s': args.timelimit, 'primitives': PRIMS, 'envs': ENVS, 'delta': DELTA,
                        'models': MODELS, 'bin_dir': BIN_DIR, 'bin_neighbors': BIN_NEIGHBORS,
                        'search_common': SEARCH_COMMON, 'trajopt_common': TRAJOPT_COMMON,
                        'idb_iter_search_s': IDB_ITER_SEARCH_S, 'idb_max_it': IDB_MAX_IT,
                        'idb_max_num_sol': IDB_MAX_NUM_SOL, 'idb_delta_rate': IDB_DELTA_RATE,
                        'idb_num_primitives_rate': IDB_NPRIM_RATE,
                        'idb_add_prims': IDB_ADD_PRIMS,
                        'started': time.strftime('%Y-%m-%d %H:%M:%S')}, f)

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
          f'{args.cores} cores, {args.timelimit}s budget', flush=True)

    cores = queue.Queue()
    for c in range(args.cores):
        cores.put(c)
    runners = {'dbastar': run_dbastar, 'idbastar': run_idbastar}
    counter = {'n': 0}
    csv_lock = threading.Lock()

    def work(job):
        core = cores.get()
        try:
            row = runners[job['alg']](job, core, args.timelimit)
        except Exception as e:  # keep the batch going, record the failure
            row = {'solved_raw': 0, 'feasible': 0, 'status': f'error: {e}'[:80]}
        finally:
            cores.put(core)
        row.update(job)
        with csv_lock:
            with open(args.csv, 'a', newline='') as f:
                csv.DictWriter(f, FIELDS, extrasaction='ignore').writerow(row)
            counter['n'] += 1
        print(f'[{time.strftime("%H:%M:%S")}] {counter["n"]}/{len(jobs)} '
              f'{job["alg"]} {job["map"]} {job["type"]} N={job["N"]} r{job["rep"]}: '
              f'{row["status"]} t_feas={row.get("t_feas_first_s", "-")} '
              f'cost={row.get("cost_first", "-")}/{row.get("cost_best", "-")}',
              flush=True)

    with ThreadPoolExecutor(max_workers=args.cores) as ex:
        list(ex.map(work, jobs))
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
