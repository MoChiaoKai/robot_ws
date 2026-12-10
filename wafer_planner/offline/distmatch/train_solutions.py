#!/usr/bin/env python3
"""
步驟 1：在 BARN「訓練」地圖上取得解軌跡，作為分佈匹配基元的經驗分佈來源。

  * 測試地圖 barn0 / barn4 / barn5 (TEST_WORLDS) 一律排除，避免資訊洩漏。
  * 以 make_barn_env.py 的 30x30 grid frame 建出環境檔 (只寫到 OUT/envs/，
    不碰共用的 envs/jackal)。
  * 每張地圖跑 DB-A* (現有 mixed 庫, 只有平移不變) + Crocoddyl 後優化，
    收集「優化後可行」的軌跡狀態 (x, y, yaw, v, w)。

輸出: OUT/train_states.npz  (states: (N,5) 全部狀態; traj_id: (N,) 軌跡編號;
                              worlds: 使用的 world index)
      OUT/train_solutions.json (每張地圖的結果摘要)

Usage:
    python3 train_solutions.py --num_worlds 40 --cores 10 --timelimit 60
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
from make_barn_env import build_env, write_env  # noqa: E402

WS = _WS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot_cfg import BUILD, MODELS  # noqa: E402  (12-06: DM_BUILD / DM_MODELS 可換)
PRIMS = f'{WS}/wafer_planner/data/primitives'
OUT = os.environ.get('DM_TRAIN_OUT', f'{WS}/wafer_planner/data/training')   # 12-06: 換車型時另存
LD = f'{WS}/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:{WS}/third_party/crocoddyl_install/lib'

TEST_WORLDS = {0, 4, 5}  # barn0 / barn4 / barn5: never used for generation
NUM_BARN = 300

SEARCH = ['--delta', '0.8', '--heuristic', '1', '--weight_jerk', '0.05',
          '--limit_branching_factor', '1000000', '--anytime_search', '0']
TRAJOPT = ['--max_iter', '30', '--smooth_traj', '1', '--solver_id', '9',
           '--tsearch_min_rate', '0.4', '--tsearch_max_rate', '1.0',
           '--tsearch_num_check', '10']


def train_worlds(num, seed):
    pool = [i for i in range(NUM_BARN) if i not in TEST_WORLDS]
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(pool, size=num, replace=False))


def run(cmd, log, core, timeout):
    full = ['taskset', '-c', str(core), 'env', f'LD_LIBRARY_PATH={LD}'] + cmd
    with open(log, 'w') as f:
        try:
            subprocess.run(full, stdout=f, stderr=subprocess.STDOUT, cwd=BUILD,
                           timeout=timeout)
            return 'ok'
        except subprocess.TimeoutExpired:
            return 'killed'


def load(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.CSafeLoader)


def solve_world(idx, core, args):
    assert idx not in TEST_WORLDS
    env_file = f'{OUT}/envs/barn{idx}.yaml'
    write_env(build_env(idx), idx, env_file)
    base = f'{OUT}/runs/barn{idx}'
    traj, res, opt = base + '_traj.yaml', base + '_result.yaml', base + '_opt.yaml'
    row = {'world': idx, 'solved_raw': 0, 'feasible': 0}

    if not os.path.exists(opt):
        run([f'{BUILD}/main_dbastar', '--env_file', env_file,
             '--motionsFile', args.library, '--models_base_path', MODELS,
             '--search_timelimit', str(args.timelimit * 1000),
             '--outFile', traj, '--results_file', res] + SEARCH,
            base + '.log', core, args.timelimit + 120)
        if not (os.path.exists(res) and load(res).get('solved')):
            return row
        run([f'{BUILD}/main_optimization', '--env_file', env_file,
             '--init_file', traj, '--models_base_path', MODELS,
             '--results_file', opt] + TRAJOPT, base + '_opt.log', core, 600)
    row['solved_raw'] = 1
    if not os.path.exists(opt):
        return row
    o = load(opt)
    if not o.get('feasible'):
        return row
    states = o.get('states') or o['result'][0]['states']
    row.update(feasible=1, cost=o.get('cost'), states=states)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num_worlds', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cores', type=int, default=10)
    ap.add_argument('--timelimit', type=int, default=60, help='DB-A* search seconds')
    ap.add_argument('--library', default=f'{PRIMS}/mixed/jackal_primitives_3000_mixed.bin')
    args = ap.parse_args()

    os.makedirs(f'{OUT}/envs', exist_ok=True)
    os.makedirs(f'{OUT}/runs', exist_ok=True)
    worlds = train_worlds(args.num_worlds, args.seed)
    assert not TEST_WORLDS & set(worlds)
    print('training worlds:', worlds, flush=True)

    free = list(range(args.cores))
    import threading
    lock = threading.Lock()

    def job(idx):
        with lock:
            core = free.pop()
        try:
            r = solve_world(idx, core, args)
        finally:
            with lock:
                free.append(core)
        print(f"world {idx}: raw={r['solved_raw']} feasible={r['feasible']}", flush=True)
        return r

    with ThreadPoolExecutor(args.cores) as ex:
        rows = list(ex.map(job, worlds))

    S, tid, summary = [], [], []
    for k, r in enumerate(rows):
        if r.get('states'):
            X = np.asarray(r['states'], float)
            S.append(X)
            tid.append(np.full(len(X), k))
        summary.append({kk: v for kk, v in r.items() if kk != 'states'})
    np.savez(f'{OUT}/train_states.npz', states=np.concatenate(S),
             traj_id=np.concatenate(tid), worlds=np.array(worlds))
    with open(f'{OUT}/train_solutions.json', 'w') as f:
        json.dump({'test_worlds_excluded': sorted(TEST_WORLDS), 'library': args.library,
                   'runs': summary}, f, indent=1)
    n_ok = sum(r['feasible'] for r in rows)
    X = np.concatenate(S)
    print(f'{n_ok}/{len(rows)} feasible, {len(X)} states; '
          f'median |v|={np.median(abs(X[:, 3])):.3f} |w|={np.median(abs(X[:, 4])):.3f}')


if __name__ == '__main__':
    main()
