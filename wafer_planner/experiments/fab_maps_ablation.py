#!/usr/bin/env python3
"""公開工廠類地圖 (MovingAI warehouse / room、ROS depot / warehouse / AWS, tools/gridmap_to_env.py) + fab1 上的實驗 (2026-11-08).

1. 骨架消融: db-A* (GPU, distmatch_quota_b0 N=1000) vs grid A* (幾何 + 曲率速度曲線), 同樣的後端 (公平 DDP / MBD trk_s5).
2. 基元庫: 在訓練圖上產生的工廠庫 vs BARN 庫 (distmatch_quota_b0) vs 同大小 long, 前端 GPU db-A* + dynoplan DDP.

任務: data/envs/fabmaps/{train,test}/maps.txt; 測試另加 data/envs/fab 的 fab1 7 條.
roadmap 啟發函數檔: 每條任務一份 (dynoplan 的 roadmap 把起點和終點都放進去), results/benchmarks/fabmaps/heu_maps/.
  main_dbastar 會把 roadmap 寫到固定路徑 /tmp/dynoplan/tmp_heu_map.yaml, 所以每個行程用 `unshare -rm` 掛一份私有的 tmpfs 才能平行.
前端輸出: results/benchmarks/fabmaps/<庫>_n<N>/<任務>_{traj,result}.yaml 與 <庫>_n<N>.csv
grid 骨架與後端結果: results/analysis/fab_maps/

用法:
  python3 fab_maps_ablation.py roadmaps --split test train --jobs 8
  python3 fab_maps_ablation.py dbastar --split test [--lib distmatch_quota_b0 --n 1000]     # 骨架消融的 db-A* (BARN 庫)
  python3 fab_maps_ablation.py dbastar --split train && python3 fab_maps_ablation.py opt --split train --cores 4
  python3 fab_maps_ablation.py trainset                     # -> data/training_fab (工廠庫的訓練解)
  python3 fab_maps_ablation.py libs --root <資料夾> --libs fabmatch_quota_b1_n1000 distmatch_quota_b0_n1000 ...
  python3 fab_maps_ablation.py libs_opt --root <資料夾> --libs ... --cores 6                # dynoplan DDP 收尾
  python3 fab_maps_ablation.py grid --split test
  python3 fab_maps_ablation.py link                         # 粗略路線 -> coarse/ (dbastar, dbastar_fab)
  .venv_croc/bin/python fab_maps_ablation.py ddp --cores 7
  MBD_GPU_FRAC=0.9 .venv_gpu/bin/python fab_maps_ablation.py mbd     # GPU 只夠一個行程
  python3 fab_maps_ablation.py analyze --root <資料夾> --libs ...
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

WP = f'{_WS}/wafer_planner'
WS = _WS
sys.path.insert(0, f'{WP}/online')
sys.path.insert(0, f'{WP}/experiments')
import numpy as np
import pandas as pd
import yaml

ENVS = f'{WP}/data/envs/fabmaps'
ENVS_FAB = f'{WP}/data/envs/fab'
BENCH = f'{WP}/results/benchmarks/fabmaps'
HEU = f'{BENCH}/heu_maps'
LIBCMP = f'{BENCH}/libcmp'                  # 基元庫比較 (各庫交錯跑)
OUT = f'{WP}/results/analysis/fab_maps'
BUILD = f'{WS}/third_party/dynoplan/build'
LD = f'{WS}/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:{WS}/third_party/crocoddyl_install/lib'
GPU_BIN = f'{WP}/gpu_planner/cpp_planner/build/gpu_dbastar'
PRIMS = f'{WP}/data/primitives'
ROADMAP = ['--max_size_heu_map', '10000', '--num_sample_trials', '40000']
ROADMAP_BIG = ['--max_size_heu_map', '25000', '--num_sample_trials', '100000']   # 10000 點連不通的任務
SRCS = ('dbastar', 'grid', 'dbastar_fab')   # dbastar = BARN 庫 distmatch_quota_b0; dbastar_fab = 工廠庫 fabmatch_quota_b1 (libcmp2)
PAIRS = [('dbastar', 'grid'), ('dbastar_fab', 'grid'), ('dbastar_fab', 'dbastar')]
J_MAX = (5.0, 10.0)


def load(f):
    with open(f) as fh:
        return yaml.load(fh, Loader=yaml.CSafeLoader)


def tasks(split):
    t = open(f'{ENVS}/{split}/maps.txt').read().split()
    if split == 'test':
        t += sorted(os.path.basename(f)[:-5] for f in glob.glob(f'{ENVS_FAB}/fab1_*.yaml'))
    return t


def env_path(task):
    for d in (f'{ENVS}/test', f'{ENVS}/train', ENVS_FAB):
        if os.path.exists(f'{d}/{task}.yaml'):
            return f'{d}/{task}.yaml'
    raise FileNotFoundError(task)


def map_of(task):
    return 'fab1' if task.startswith('fab1_') else task.split('_')[1]


# ---------------------------------------------------------------- roadmap
def build_roadmap(task):
    dst = f'{HEU}/{task}.yaml'
    if os.path.exists(dst):
        return task, 'exists', 0.0
    big = os.path.exists(f'{HEU}/{task}.disconnected.yaml')
    os.makedirs(f'{HEU}/_build', exist_ok=True)
    tmp = tempfile.mkdtemp(dir=f'{HEU}/_build')
    cmd = (f'mount -t tmpfs tmpfs /tmp/dynoplan && cd {BUILD} && LD_LIBRARY_PATH={LD} ./main_dbastar '
           f'--env_file {env_path(task)} --motionsFile {PRIMS}/long/jackal_primitives_500_long.bin '
           f'--models_base_path {WP}/data/models/ --delta 0.8 --heuristic 1 --search_timelimit 1 '
           f'--outFile {tmp}/traj.yaml --results_file {tmp}/res.yaml {" ".join(ROADMAP_BIG if big else ROADMAP)} > {tmp}/log 2>&1; '
           f'cp /tmp/dynoplan/tmp_heu_map.yaml {tmp}/heu.yaml')
    t0 = time.time()
    subprocess.run(['unshare', '-rm', 'sh', '-c', cmd])
    wall = time.time() - t0
    if not os.path.exists(f'{tmp}/heu.yaml'):
        return task, 'FAILED (no roadmap)', wall
    H = load(f'{tmp}/heu.yaml')['heu_map']
    d0 = H[0]['d']                          # 第一個取樣 = 起點, 最後一個 = 終點 (d = 0)
    shutil.move(f'{tmp}/heu.yaml', dst)
    shutil.rmtree(tmp)
    return task, f'{len(H)} 點, 起點 d = {d0:.2f}' + ('  <- 起點和終點不連通!' if d0 > 1e300 else ''), wall


def run_roadmaps(splits, jobs):
    from concurrent.futures import ThreadPoolExecutor
    todo = [t for s in splits for t in tasks(s)]
    with ThreadPoolExecutor(jobs) as ex:
        for k, (t, msg, wall) in enumerate(ex.map(build_roadmap, todo)):
            if '不連通' in msg:                      # 窄門 / 窄走道裡節點太少: 改用 25000 點重建 (只有部分訓練任務需要)
                os.rename(f'{HEU}/{t}.yaml', f'{HEU}/{t}.disconnected.yaml')
            print(f'{k + 1}/{len(todo)} {t}: {msg} ({wall:.0f} s)', flush=True)


# ---------------------------------------------------------------- GPU db-A*
def lib_file(lib, n):
    return f'{PRIMS}/{lib}/jackal_primitives_{n}_{lib}.bin'


def parse_tag(tag):
    lib, n = tag.rsplit('_n', 1)
    return lib, int(n)


def run_dbastar(splits, tags, root=BENCH, timelimit=60.0):
    """tags = ['<庫>_n<N>', ...]; 每條任務依序跑完所有庫再換下一條, 讓各庫的搜尋時間在同樣的 GPU 負載下量."""
    rows = {tag: [] for tag in tags}
    for split in splits:
        for t in tasks(split):
            for tag in tags:
                lib, n = parse_tag(tag)
                out = f'{root}/{tag}'
                os.makedirs(out, exist_ok=True)
                res, traj = f'{out}/{t}_result.yaml', f'{out}/{t}_traj.yaml'
                if not os.path.exists(res):
                    cmd = [GPU_BIN, '--env_file', env_path(t), '--motionsFile', lib_file(lib, n),
                           '--models_base_path', f'{WP}/data/models', '--outFile', traj, '--results_file', res,
                           '--search_timelimit', str(int(timelimit * 1000)), '--preset', 'cpu', '--batch', '32',
                           '--heu_map_file', f'{HEU}/{t}.yaml']
                    subprocess.run(cmd, capture_output=True, text=True)
                if not os.path.exists(res):
                    rows[tag].append(dict(task=t, split=split, map=map_of(t), error='no result'))
                    continue
                d = load(res)
                r = dict(task=t, split=split, map=map_of(t), lib=lib, n=n, status=d['status'], solved=d['solved'],
                         cost=d['cost'], time_search_ms=d['time_search'], coarse_verified=d.get('coarse_verified'))
                r.update(d.get('data', {}))
                rows[tag].append(r)
                print(tag, t, r['status'], r['cost'], f"{r['time_search_ms']:.0f} ms", flush=True)
    for tag, R in rows.items():
        df = pd.DataFrame(R)
        df.to_csv(f'{root}/{tag}' + ('' if splits == ['test'] else '_' + '_'.join(splits)) + '.csv', index=False)
        print(tag, f'解出 {int(df.solved.sum())}/{len(df)}')


# ---------------------------------------------------------------- 骨架消融 (同 fab_skeleton_ablation)
def coarse_file(src, task):
    return f'{OUT}/coarse/{src}_{task}_traj.yaml'


def run_grid(splits):
    from fab_skeleton_ablation import build_grid
    os.makedirs(f'{OUT}/coarse', exist_ok=True)
    for split in splits:
        for t in tasks(split):
            if os.path.exists(coarse_file('grid', t)):
                continue
            c = build_grid(t)
            if c is None:
                print(t, 'grid A* 無解', flush=True)
                continue
            with open(coarse_file('grid', t), 'w') as f:
                yaml.safe_dump(c, f, default_flow_style=None)
            print(t, f"r={c['radius']} σ={c['sigma']} L={c['length_m']} m T={(len(c['states']) - 1) * 0.1:.1f} s "
                  f"A* {c['t_astar_s']} s", flush=True)


def link_dbastar():
    """把 GPU db-A* 解出的粗略路線複製到 coarse/ (沒解出的不放, 該任務 db-A* 骨架算失敗).
    dbastar: BARN 庫 (骨架消融原本的設定); dbastar_fab: 工廠庫 fabmatch_quota_b1 (基元庫比較裡最好的)."""
    os.makedirs(f'{OUT}/coarse', exist_ok=True)
    for src, d in (('dbastar', f'{BENCH}/distmatch_quota_b0_n1000'),
                   ('dbastar_fab', f'{BENCH}/libcmp2/fabmatch_quota_b1_n1000')):
        for t in tasks('test'):
            res = f'{d}/{t}_result.yaml'
            if os.path.exists(res) and load(res)['solved'] and not os.path.exists(coarse_file(src, t)):
                shutil.copy(f'{d}/{t}_traj.yaml', coarse_file(src, t))


def jobs():
    return [(src, t) for t in tasks('test') for src in SRCS if os.path.exists(coarse_file(src, t))]


def ddp_job(a):
    from fab_skeleton_ablation import row_of
    src, t = a
    import torch
    torch.set_num_threads(1)
    from ddp_refine import refine_ddp
    c = load(coarse_file(src, t))
    X, U, info, sdf = refine_ddp(t, c, j_max=J_MAX)
    np.save(f'{OUT}/traj/ddp_{src}_{t}.npy', X)
    return row_of('ddp', src, t, c, X, U, info, sdf)


def run_backend(method, cores=7):
    from fab_skeleton_ablation import row_of
    os.makedirs(f'{OUT}/traj', exist_ok=True)
    csv = f'{OUT}/{method}.csv'
    rows = pd.read_csv(csv).to_dict('records') if os.path.exists(csv) else []
    done = {(r['src'], r['map']) for r in rows}
    todo = [j for j in jobs() if j not in done]
    if method == 'ddp':
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(cores) as ex:
            for f in as_completed([ex.submit(ddp_job, j) for j in todo]):
                r = f.result()
                rows.append(r)
                pd.DataFrame(rows).to_csv(csv, index=False)
                print(method, r['src'], r['map'], r['verified'], r['rate'], r['duration_s'], r['jerk_lin_rms'],
                      r['jerk_ang_rms'], r['wall_s'], flush=True)
        return
    # MBD 可以開好幾個行程同時跑 (GPU 使用率只有約 40%): MBD_WORKER=k 的結果寫到 mbd.csv (k = 0) 或 mbd_w<k>.csv,
    # 每條工作開始前先建認領檔 claims/<src>_<任務>, 已經有人認領或任何一個 CSV 已經有結果的就跳過.
    import torch
    if torch.cuda.is_available():     # GTX 1060 只有 6 GB: torch 的快取會吃滿, gpu_dbastar 就配不到記憶體; 每個行程限制用量
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MBD_GPU_FRAC', '0.4')))
    import mbd_refine as M
    # 長任務 (room16、navwh) 的 B × n × 外框點 張量太大會 OOM: 把 clearance 沿樣本維度分批算, 結果逐元素相同
    _clr = M.clearance

    def clearance_chunked(sdf, x, y, th, max_elems=2_000_000):
        n = -(-x.numel() // max_elems)
        if x.dim() < 2 or n <= 1:
            return _clr(sdf, x, y, th)
        return torch.cat([_clr(sdf, a, b, c) for a, b, c in zip(x.chunk(n), y.chunk(n), th.chunk(n))])
    M.clearance = clearance_chunked
    k = int(os.environ.get('MBD_WORKER', '0'))
    csv = f'{OUT}/mbd.csv' if k == 0 else f'{OUT}/mbd_w{k}.csv'
    rows = pd.read_csv(csv).to_dict('records') if os.path.exists(csv) else []
    os.makedirs(f'{OUT}/claims', exist_ok=True)
    for src, t in todo:
        if (src, t) in mbd_done():
            continue
        try:
            os.close(os.open(f'{OUT}/claims/mbd_{src}_{t}', os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        c = load(coarse_file(src, t))
        X, U, info, sdf = M.refine_mbd(t, c, j_max=J_MAX, seed=0)
        np.save(f'{OUT}/traj/mbd_{src}_{t}.npy', X)
        r = row_of('mbd', src, t, c, X, U, info, sdf)
        rows.append(r)
        pd.DataFrame(rows).to_csv(csv, index=False)
        print(method, f'w{k}', src, t, r['verified'], r['rate'], r['duration_s'], r['jerk_lin_rms'], r['jerk_ang_rms'],
              r['min_clearance_m'], r['wall_s'], flush=True)


def mbd_done():
    return {(r.src, r.map) for f in glob.glob(f'{OUT}/mbd*.csv') for r in pd.read_csv(f).itertuples()}


def read_backend(method):
    """ddp.csv, 或 mbd.csv + mbd_w*.csv (多個行程) 合併."""
    fs = sorted(glob.glob(f'{OUT}/{method}.csv') + glob.glob(f'{OUT}/{method}_w*.csv'))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


# ---------------------------------------------------------------- dynoplan DDP 收尾 (基元庫比較、訓練解)
# 設定同 gpu_dbastar_ddp.py / drop_sources: run_benchmark.TRAJOPT_COMMON, tsearch_max_rate 2.0
TRAJOPT = ['--max_iter', '30', '--smooth_traj', '1', '--solver_id', '9', '--tsearch_min_rate', '0.4',
           '--tsearch_max_rate', '2.0', '--tsearch_num_check', '10']


def opt_one(job):
    tag, t, core, root = job
    import torch
    torch.set_num_threads(1)
    from mppi_refine import Sdf, metrics
    base = f'{root}/{tag}/{t}'
    row = dict(task=t, map=map_of(t), lib_tag=tag, ddp_feasible=0)
    res = base + '_result.yaml'
    if not (os.path.exists(res) and load(res)['solved']):
        return row
    if not os.path.exists(base + '_opt.yaml'):
        cmd = ['taskset', '-c', str(core), 'env', f'LD_LIBRARY_PATH={LD}', f'{BUILD}/main_optimization',
               '--env_file', env_path(t), '--init_file', base + '_traj.yaml', '--models_base_path', f'{WP}/data/models/',
               '--results_file', base + '_opt.yaml'] + TRAJOPT
        with open(base + '_opt.log', 'w') as f:
            try:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=BUILD, timeout=600)
            except subprocess.TimeoutExpired:
                row['ddp_status'] = 'killed'
    if not os.path.exists(base + '_opt.yaml'):
        return row
    o = load(base + '_opt.yaml')
    row.update(ddp_feasible=int(bool(o.get('feasible'))), ddp_cost=o.get('cost'))
    if o.get('feasible'):
        X = np.array(o.get('states') or o['result'][0]['states'], float)
        U = np.array(o.get('actions') or o['result'][0]['actions'], float)
        sdf = Sdf(t)
        row.update(metrics(X, U, sdf, sdf.goal))
    c = load(base + '_traj.yaml')
    row['coarse_s'] = round((len(c['states']) - 1) * 0.1, 2)
    return row


def run_opt(splits, tags, cores, root=BENCH):
    from concurrent.futures import ThreadPoolExecutor
    suffix = '' if splits == ['test'] else '_' + '_'.join(splits)
    for tag in tags:
        todo = [(tag, t, 4 + k % cores, root) for k, t in enumerate(t for s in splits for t in tasks(s))]   # 核 4.. (0-3 留給別人)
        with ThreadPoolExecutor(cores) as ex:
            rows = list(ex.map(opt_one, todo))
        df = pd.DataFrame(rows)
        fe = pd.read_csv(f'{root}/{tag}{suffix}.csv')[['task', 'solved', 'time_search_ms', 'cost']].rename(columns={'cost': 'coarse_cost'})
        df = fe.merge(df, on='task', how='left')
        df.to_csv(f'{root}/{tag}_ddp{suffix}.csv', index=False)
        print(tag, f'DDP 可行 {int(df.ddp_feasible.sum())}/{len(df)}, 時長中位數 {df.duration_s.median():.2f} s', flush=True)


def build_trainset(lib='distmatch_quota_b0', n=1000):
    """訓練圖的 db-A* + DDP 可行解 -> data/training_fab/ (格式同 data/training: envs/、runs/<任務>_opt.yaml、train_states.npz)."""
    td = f'{WP}/data/training_fab'
    os.makedirs(f'{td}/envs', exist_ok=True)
    os.makedirs(f'{td}/runs', exist_ok=True)
    S, tid, names, summary = [], [], [], []
    for t in tasks('train'):
        base = f'{BENCH}/{lib}_n{n}/{t}'
        r = dict(task=t, feasible=0)
        if os.path.exists(base + '_opt.yaml'):
            o = load(base + '_opt.yaml')
            if o.get('feasible'):
                shutil.copy(env_path(t), f'{td}/envs/{t}.yaml')
                shutil.copy(base + '_opt.yaml', f'{td}/runs/{t}_opt.yaml')
                X = np.array(o.get('states') or o['result'][0]['states'], float)
                S.append(X)
                tid.append(np.full(len(X), len(names)))
                names.append(t)
                r.update(feasible=1, cost=o.get('cost'))
        summary.append(r)
    X = np.concatenate(S)
    np.savez(f'{td}/train_states.npz', states=X, traj_id=np.concatenate(tid), worlds=np.array(names))
    with open(f'{td}/train_solutions.json', 'w') as f:
        json.dump({'source': f'fab_maps_ablation.py: GPU db-A* {lib} N={n} + dynoplan DDP on data/envs/fabmaps/train',
                   'runs': summary}, f, indent=1)
    print(f'{len(names)}/{len(summary)} 可行, {len(X)} 個狀態; |v| 中位數 {np.median(abs(X[:, 3])):.3f}, '
          f'|ω| 中位數 {np.median(abs(X[:, 4])):.3f}')


# ---------------------------------------------------------------- 彙整
COLS = ['duration_s', 'length_m', 'jerk_lin_rms', 'jerk_ang_rms', 'log_dj_lin', 'log_dj_ang', 'jerk_lin_max',
        'jerk_ang_max', 'reverse_dist_m', 'min_clearance_m', 'coarse_s', 'wall_s']


def add_dimless(d):
    """無因次 jerk (Hogan & Sternad 2009): ∫j² dt · T⁵ / L² = rms² · T⁶ / L², 取 log10 (越小越平順).
    和時長、尺度無關, 用來排除「開得慢 -> jerk 低」. 線: L = 路線長度; 角: L = 總轉角 abs_turn_rad."""
    T = d.duration_s.astype(float)
    d['log_dj_lin'] = np.log10(d.jerk_lin_rms.astype(float) ** 2 * T ** 6 / d.length_m.astype(float).clip(lower=1e-6) ** 2)
    d['log_dj_ang'] = np.log10(d.jerk_ang_rms.astype(float) ** 2 * T ** 6 / d.abs_turn_rad.astype(float).clip(lower=1e-6) ** 2)
    return d


def mcnemar(a, b):
    """成對通過與否 (bool 陣列) -> (只有 a 過, 只有 b 過, 精確雙尾 p)."""
    from scipy.stats import binomtest
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p


def wilcoxon_p(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    return wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else float('nan')


def analyze_skeleton(lines):
    T = tasks('test')
    for method in ('ddp', 'mbd'):
        d = read_backend(method)
        if d is None:
            continue
        d['ok'] = d.verified.astype(str) == 'True'
        d = add_dimless(d)
        # 還沒跑完 (例如 MBD 中途暫停) 時只比三種骨架都跑完的任務; 沒有粗略路線的骨架算跑完 (= 失敗)
        ran = set(zip(d['src'], d['map']))
        T = [t for t in tasks('test') if all((s, t) in ran or not os.path.exists(coarse_file(s, t)) for s in SRCS)]
        P = {s: d[d.src == s].set_index('map').reindex(T) for s in SRCS}     # 沒有粗略路線的任務 = 失敗
        OK = {s: P[s].ok.fillna(False).astype(bool).values for s in SRCS}
        part = '' if len(T) == len(tasks('test')) else f'，未完成：只算三種骨架都跑完的 {len(T)}/{len(tasks("test"))} 條'
        lines.append(f'\n### {method.upper()}（{len(T)} 條測試任務{part}）\n')
        lines.append('- 已跑：' + '、'.join(f'{s} {int(P[s].verified.notna().sum())}' for s in SRCS) + '（沒跑或沒有粗略路線算失敗）。')
        lines.append('- 通過：' + '、'.join(f'{s} **{OK[s].sum()}/{len(T)}**' for s in SRCS) + '。')
        G = pd.DataFrame(dict(map=[map_of(t) for t in T], **{s: OK[s] for s in SRCS}))
        g = G.groupby('map', sort=False).sum(numeric_only=True)
        n = G.groupby('map', sort=False).size()
        lines.append('- 各圖通過數（' + ' / '.join(SRCS) + '）：' +
                     '、'.join(f'{m} ' + '/'.join(str(int(r[s])) for s in SRCS) + f'（{n[m]}）' for m, r in g.iterrows()) + '。')
        for A, B in PAIRS:
            a, b = OK[A], OK[B]
            n10, n01, p = mcnemar(a, b)
            both = a & b
            lines.append(f'\n**{A} vs {B}**：只有 {A} 過 {n10}、只有 {B} 過 {n01}（McNemar 精確 p = {p:.3g}）；'
                         f'兩者都通過 {both.sum()} 條（中位數，Wilcoxon 成對）：\n')
            lines.append(f'| 指標 | {A} | {B} | {A} 較低 | p |\n|---|---|---|---|---|')
            for c in COLS:
                if c not in P[A]:
                    continue
                x, y = P[A][c].values[both].astype(float), P[B][c].values[both].astype(float)
                if len(x):
                    lines.append(f'| {c} | {np.median(x):.3f} | {np.median(y):.3f} | {int((x < y).sum())}/{len(x)} | '
                                 f'{wilcoxon_p(x, y):.3g} |')
        for s in SRCS:
            r = P[s]
            if 'tried' in r and r.tried.notna().any():
                ntry = r.tried.dropna().map(lambda z: len(json.loads(z)))
                lines.append(f'- {s} 嘗試次數（rate 數）：中位數 {ntry.median():.0f}，平均 {ntry.mean():.1f}；'
                             f'通過的選到 rate 中位數 {r.rate[r.ok == True].median():.2f}')   # noqa: E712


def analyze_libs(tags, lines, ref=None, root=LIBCMP):
    """基元庫比較: 每個庫 <root>/<tag>_ddp.csv (測試任務), 成對比較."""
    D = {}
    for t in tags:
        f = f'{root}/{t}_ddp.csv'
        if os.path.exists(f):
            D[t] = add_dimless(pd.read_csv(f)).set_index('task').reindex(tasks('test'))
    if not D:
        return
    lines.append('\n| 庫 | 粗略解出 | 搜尋時間中位數 (ms) | DDP 可行 | 時長中位數 (s) | 線 jerk RMS | 角 jerk RMS | '
                 'log 無因次 jerk 線 / 角 | 倒車距離中位數 (m) | 倒車 > 0.5 m |\n|---|---|---|---|---|---|---|---|---|---|')
    for t, d in D.items():
        ok = d.ddp_feasible.fillna(0).astype(bool)
        lines.append(f'| {t} | {int(d.solved.fillna(0).sum())}/{len(d)} | {d.time_search_ms.median():.0f} | '
                     f'{ok.sum()}/{len(d)} | {d.duration_s[ok].median():.2f} | {d.jerk_lin_rms[ok].median():.2f} | '
                     f'{d.jerk_ang_rms[ok].median():.2f} | {d.log_dj_lin[ok].median():.2f} / {d.log_dj_ang[ok].median():.2f} | '
                     f'{d.reverse_dist_m[ok].median():.2f} | {int((d.reverse_dist_m[ok] > 0.5).sum())}/{ok.sum()} |')
    ref = ref or tags[0]
    for t in D:
        if t == ref:
            continue
        a, b = D[ref].ddp_feasible.fillna(0).astype(bool).values, D[t].ddp_feasible.fillna(0).astype(bool).values
        n10, n01, p = mcnemar(a, b)
        both = a & b
        s = f'- {ref} vs {t}：DDP 可行只有前者 {n10}、只有後者 {n01}（p = {p:.3g}）；兩者都可行 {both.sum()} 條'
        for c in ('time_search_ms', 'duration_s', 'jerk_lin_rms', 'jerk_ang_rms', 'log_dj_lin', 'log_dj_ang', 'reverse_dist_m'):
            x, y = D[ref][c].values[both].astype(float), D[t][c].values[both].astype(float)
            s += f'；{c} {np.median(x):.2f} vs {np.median(y):.2f}（前者較低 {int((x < y).sum())}/{len(x)}，p = {wilcoxon_p(x, y):.3g}）'
        lines.append(s + '。')


def analyze(libs, root=LIBCMP):
    lines = ['## 骨架消融']
    analyze_skeleton(lines)
    lines.append(f'\n## 基元庫比較 ({os.path.basename(root)})')
    analyze_libs(libs, lines, root=root)
    txt = '\n'.join(lines)
    print(txt)
    with open(f'{OUT}/analysis.md', 'w') as f:
        f.write(txt + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--split', nargs='+', default=['test'])
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--cores', type=int, default=7)
    ap.add_argument('--lib', default='distmatch_quota_b0')
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--timelimit', type=float, default=60.0)
    ap.add_argument('--libs', nargs='+', default=['fabmatch_quota_b0_n1000', 'distmatch_quota_b0_n1000', 'long_n1000'])
    ap.add_argument('--root', default=LIBCMP, help='基元庫比較的輸出資料夾')
    a = ap.parse_args()
    a.root = os.path.abspath(a.root)            # main_optimization 在 BUILD 執行, 相對路徑會錯
    if a.cmd == 'roadmaps':
        run_roadmaps(a.split, a.jobs)
    elif a.cmd == 'dbastar':
        run_dbastar(a.split, [f'{a.lib}_n{a.n}'], BENCH, a.timelimit)
    elif a.cmd == 'libs':
        run_dbastar(a.split, a.libs, a.root, a.timelimit)
    elif a.cmd == 'libs_opt':
        run_opt(a.split, a.libs, a.cores, a.root)
    elif a.cmd == 'grid':
        run_grid(a.split)
    elif a.cmd == 'link':
        link_dbastar()
    elif a.cmd in ('ddp', 'mbd'):
        run_backend(a.cmd, a.cores)
    elif a.cmd == 'opt':
        run_opt(a.split, [f'{a.lib}_n{a.n}'], a.cores, BENCH)
    elif a.cmd == 'trainset':
        build_trainset(a.lib, a.n)
    elif a.cmd == 'analyze':
        analyze(a.libs, a.root)
    print('done')
