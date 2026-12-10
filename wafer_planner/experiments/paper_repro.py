#!/usr/bin/env python3
"""
重現原論文 (Ortiz-Haro et al., iDb-A*, T-RO; Hönig et al., db-A*, IROS 2022) 的 benchmark, 並和 grid A* 比 (12-04).
第一步 (本檔 robot=uni2): 原論文車型 unicycle2_v0 驗證流程, 數字要對得上論文 Table I; 之後才換 Jackal (robot=jackal).
  車型    uni2: data/models_uni2/jackal.yaml = dynobench models/unicycle2_v0.yaml 的參數 (v, ω ±0.5, 加速度 0.25, 車 0.5x0.25,
          distance_weights [1, .5, .25, .25]), 用 jackal 動力學表示 (方程式相同), 側滑關掉
  地圖    data/envs/paper_maps/{bugtrap_0,kink_0,parallelpark_0} (dynobench envs/unicycle2_v0, robot type 改 jackal)
  基元    作者發布的 unicycle2 基元 data/primitives/paper_uni2/u2_full.msgpack (21567 條, 預設載入前 10000)
  協定    每張圖 10 次, 單核, 總時間 120 s (論文: 120 s 預算, 單核); 指標 p, t^st (首解時間中位數), J^st, J^f (中位數)
  iDb-A*  benchmark/config/algs/idbastar_v0.yaml 的 unicycle2_v0 段 (delta_0 .5, num_primitives_0 200, solver_id 1,
          search_timelimit 15 s) + C++ 預設 (δ×0.9, 條數×1.5, max_it 10, max_num_sol 5, heuristic 0, branching 20)
  db-A*   paper_baselines_barn.py 的 DB (δ0.4, 500 條, heuristic 0, branching 1000, 30 s) + free-time DDP
  grid A* fab_skeleton_ablation.build_grid, 改成本車型的半徑/速度/加速度, + 頭尾原地旋轉 (paper_maps_compare.add_turns),
          + 同一個 free-time DDP (main_optimization --solver_id 1)
  執行檔  third_party/dynoplan/build_release (-O3 -DNDEBUG; 原本的 build 是 -O0, 時間不能和論文比)
用法: python3 paper_repro.py run [--robot uni2|jackal] [--trials 10] | analyze | tune --trials 3 (Jackal 重調 δ, N)
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import queue
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'online'))
import run_benchmark as RB  # noqa: E402
import paper_baselines_barn as PB  # noqa: E402

WP = f'{_WS}/wafer_planner'
BUILD = f'{_WS}/third_party/dynoplan/build_release'
ENVS = f'{WP}/data/envs/paper_maps'
MAPS = ['bugtrap_0', 'kink_0', 'parallelpark_0']
ROBOTS = {
    'uni2': dict(models=f'{WP}/data/models_uni2/', lib=f'{WP}/data/primitives/paper_uni2/u2_full.msgpack',
                 r_in=0.125, r_c=0.105, v=0.5, w=0.5, a=0.25, aw=0.25),
    # Jackal 原車型 (data/models) + DDP 的 v, ω 上下限懲罰 bound_weight 200 (同 upstream unicycle2; 原本 jackal 沒有);
    # 基元 = 原論文流程 (隨機起終點 + 最佳化 -> split -> sort) 的 Jackal 版 paper_split (12-03);
    # grid 用 fab_skeleton_ablation / mppi_refine 的 Jackal 預設值 (半徑 0.215/0.18, v 2, ω 4, 側滑 μg), 原地旋轉 ω 1.5, 角加速度 2
    'jackal': dict(models=f'{WP}/data/models_jackal_bw/',
                   lib=f'{WP}/data/primitives/paper_split/jackal_primitives_10000_paper_split.bin'),
    # 12-04 降低加速度實驗: Jackal 加速度、角加速度降為 1/acc (速度上限不變), 各自用論文流程生成的基元庫;
    # acc1 = Jackal 原值 (結果和 jackal 相同的 iDb/db, 只有 grid 改成 90% 規則), 三個等級的 grid 做法一致
    'acc1': dict(models=f'{WP}/data/models_jackal_bw/', acc=1,
                 lib=f'{WP}/data/primitives/paper_split/jackal_primitives_10000_paper_split.bin'),
    'acc5': dict(models=f'{WP}/data/models_acc5/', acc=5, lib=f'{WP}/data/primitives/paper_acc5/jackal_primitives_10000_paper.bin'),
    'acc10': dict(models=f'{WP}/data/models_acc10/', acc=10, lib=f'{WP}/data/primitives/paper_acc10/jackal_primitives_10000_paper.bin'),
    # 12-05 iDb-A* 優勢小的因素實驗 (BARN 260, 只看 iDb-A*):
    #   jackal_d05: Jackal 原車型 + 原庫, iDb δ0 0.5 (原論文 unicycle2 值, 調參選的是 1.0)
    #   rev05: 倒車上限 -0.5 (其餘同 Jackal), 原論文流程重新生成的庫, 參數沿用 Jackal 調參結果
    'jackal_d05': dict(models=f'{WP}/data/models_jackal_bw/', acc=1,
                       lib=f'{WP}/data/primitives/paper_split/jackal_primitives_10000_paper_split.bin'),
    'rev05': dict(models=f'{WP}/data/models_rev05bw/', acc=1,
                  lib=f'{WP}/data/primitives/paper_rev05bw/jackal_primitives_10000_paper.bin'),
    # 12-05 ld90: Jackal 尺寸 + Omron LD-90 官方運動限制 (手冊 I611 §4-20: v 1.35, 倒車 -0.21, ω 3.14, a 1.0, α 6.28),
    #   原論文流程重新生成的庫, 參數沿用 Jackal 調參結果; lim = grid 速度曲線用的上限 (排到 90%)
    'ld90': dict(models=f'{WP}/data/models_ld90/', acc=1, lim=dict(v=1.35, w=3.1416, a=1.0, aw=6.2832),
                 lib=f'{WP}/data/primitives/paper_ld90/jackal_primitives_10000_paper.bin'),
    # ld90s: ld90 + LD-90 外形 0.698 x 0.50 m (碰撞用方形); 基元在空地生成, 和尺寸無關 -> 沿用 paper_ld90 庫;
    #   r_grid = grid A* 的內切半徑 / 找不到時的中心半徑 (Jackal 0.215 / 0.18 依寬度等比例放大)
    'ld90s': dict(models=f'{WP}/data/models_ld90s/', acc=1, lim=dict(v=1.35, w=3.1416, a=1.0, aw=6.2832), r_grid=(0.25, 0.21),
                  lib=f'{WP}/data/primitives/paper_ld90/jackal_primitives_10000_paper.bin'),
    # ld90v09: ld90s 但速度上限 0.9 m/s (Fabmatics HERO FAB 300 型錄值) 的敏感度測試, 速度上限變了 -> 重新生成庫
    'ld90v09': dict(models=f'{WP}/data/models_ld90v09/', acc=1, lim=dict(v=0.9, w=3.1416, a=1.0, aw=6.2832), r_grid=(0.25, 0.21),
                    lib=f'{WP}/data/primitives/paper_ld90v09/jackal_primitives_10000_paper.bin'),
}
# 依論文方法對 Jackal 重調的 (δ0, N0) / (δ, N), 由 tune 決定後填入; None = 用論文 unicycle2 的值
TUNED = {'jackal': dict(idbastar=(1.0, 200), dbastar=(0.4, 2000)), 'acc1': dict(idbastar=(1.0, 200), dbastar=(0.4, 2000)),
         'jackal_d05': dict(idbastar=(0.5, 200), dbastar=(0.4, 2000)), 'rev05': dict(idbastar=(1.0, 200), dbastar=(0.4, 2000)),
         'ld90': dict(idbastar=(1.0, 200), dbastar=(0.4, 2000)),
         'ld90s': dict(idbastar=(1.0, 200), dbastar=(0.4, 2000)),
         'ld90v09': dict(idbastar=(1.0, 200), dbastar=(0.4, 2000))}   # 12-04 tune 結果 (results/analysis/paper_repro/jackal_tune.md)
IDB_GRID = [(d, n) for d in (0.3, 0.5, 0.7, 1.0) for n in (200, 500, 1000)]
DB_GRID = [(d, n) for d in (0.4, 0.6, 0.8, 1.0) for n in (500, 2000, 5000)]


def set_arg(args, k, v):
    a = list(args)
    a[a.index(k) + 1] = str(v)
    return a


def tuned(robot, alg):
    """TUNED 有填就用; 否則讀 tune 的結果 (成功率最高, 再比首解時間中位數); 都沒有 -> None (論文 unicycle2 值)"""
    if TUNED.get(robot, {}).get(alg):
        return TUNED[robot][alg]
    f = f'{WP}/results/analysis/paper_repro/{robot}_tune_runs.csv'
    if not os.path.exists(f):
        return None
    D = pd.read_csv(f)
    T = D[D.alg == alg].groupby(['delta', 'N']).agg(p=('solved', 'mean'), t=('t_first', 'median')).reset_index()
    b = T.sort_values(['p', 't'], ascending=[False, True]).iloc[0]
    return (float(b.delta), int(b.N))


def idb_args(robot, dn=None):
    dn = dn or tuned(robot, 'idbastar')
    a = PB.IDB
    return set_arg(set_arg(a, '--delta_0', dn[0]), '--num_primitives_0', dn[1]) if dn else a


def db_args(robot, dn=None):
    dn = dn or tuned(robot, 'dbastar')
    a = PB.DB
    return set_arg(set_arg(a, '--delta', dn[0]), '--max_motions', dn[1]) if dn else a
# 論文 Table I (iDb-A* T-RO, unicycle 2): p, t^st [s], J^st, J^f; kink 不在 unicycle2 列
PAPER = {('iDb-A*', 'bugtrap_0'): (1.0, 1.2, 25.2, 25.0), ('iDb-A*', 'parallelpark_0'): (1.0, 0.1, 5.8, 5.8)}
TL = 120


def out_dir(robot):
    return f'{WP}/results/benchmarks/paper_repro/{robot}'


def ddp(env, init, base, R, core):
    cmd = [f'{BUILD}/main_optimization', '--env_file', env, '--init_file', init, '--models_base_path', R['models'],
           '--results_file', base + '_opt.yaml', '--solver_id', '1']
    return RB.run_cmd(cmd, base + '_opt.log', core, 600)


def grid(robot):
    """grid A* 粗略路線 (只做一次, 決定性) -> <out>/grid/<map>_traj.yaml"""
    import fab_skeleton_ablation as FS
    import mppi_refine
    import paper_maps_compare as PM
    R = ROBOTS[robot]
    if 'r_in' in R:
        FS.R_INSCRIBED, FS.R_CENTER, FS.A_LIM = R['r_in'], R['r_c'], R['a']
        mppi_refine.V_MAX, mppi_refine.W_MAX, mppi_refine.MU_G = R['v'], R['w'], 1e6
        PM.turn.__defaults__ = (R['w'], R['aw'], 0.1)      # 原地旋轉的 ω 上限 / 角加速度
    elif 'acc' in R:   # Jackal 系列: 速度、角速度、加速度都排到上限的 90%, 原地旋轉 ω ≤ min(1.5, 0.9 ω_max)
        a, aw = 0.9 * 4.905 / R['acc'], 0.9 * 8.0 / R['acc']
        FS.A_LIM = a
        mppi_refine.V_MAX, mppi_refine.W_MAX = 0.9 * 2.0, 0.9 * 4.0
        PM.turn.__defaults__ = (1.5, aw, 0.1)
    # 12-09 修正: ld90 系列 (有 lim) 原本也走上面的 'acc' 分支, 用了 Jackal 的半徑和速度; 改成該車自己的半徑與 90% 上限
    #   (同 paper_repro_barn.g90_one / smat_compare.setup). Jackal 系列 (沒有 lim) 不受影響.
    if 'r_grid' in R:
        FS.R_INSCRIBED, FS.R_CENTER = R['r_grid']
    if 'lim' in R:
        m_ = R['lim']
        mppi_refine.V_MAX, mppi_refine.W_MAX, FS.A_LIM = 0.9 * m_['v'], 0.9 * m_['w'], 0.9 * m_['a']
        PM.turn.__defaults__ = (min(1.5, 0.9 * m_['w']), 0.9 * m_['aw'], 0.1)
    mppi_refine.env_file = lambda e: f'{ENVS}/{e}.yaml'
    d = f'{out_dir(robot)}/grid'
    os.makedirs(d, exist_ok=True)
    for m in MAPS:
        e = yaml.safe_load(open(f'{ENVS}/{m}.yaml'))['robots'][0]
        t0 = time.time()
        c = FS.build_grid(m)
        res = dict(solved=c is not None)
        if c:
            S = PM.add_turns(np.asarray(c['states'], float), e['start'][2], e['goal'][2])
            A = np.diff(S[:, 3:5], axis=0) / 0.1
            yaml.safe_dump(dict(states=S.round(6).tolist(), actions=A.round(6).tolist()), open(f'{d}/{m}_traj.yaml', 'w'),
                           default_flow_style=None)
            res.update(time_search=(time.time() - t0) * 1000, coarse_s=round((len(S) - 1) * 0.1, 2))
        yaml.safe_dump(res, open(f'{d}/{m}_result.yaml', 'w'))
        print(m, 'grid', res, flush=True)


def job(robot, alg, m, rep, core, dn=None):
    R = ROBOTS[robot]
    d = f'{out_dir(robot)}/' + (f'tune/{alg}_d{dn[0]}_n{dn[1]}' if dn else alg) + f'/r{rep}'
    os.makedirs(d, exist_ok=True)
    base, env = f'{d}/{m}', f'{ENVS}/{m}.yaml'
    if alg == 'idbastar':
        if not os.path.exists(base + '_result.yaml'):
            cmd = [f'{BUILD}/main_idbastar', '--env_file', env, '--motionsFile', R['lib'], '--models_base_path', R['models'],
                   '--results_file', base + '_result.yaml'] + idb_args(robot, dn)
            RB.run_cmd(cmd, base + '.log', core, TL + 300)
    elif alg == 'dbastar':
        if not os.path.exists(base + '_result.yaml'):
            cmd = [f'{BUILD}/main_dbastar', '--env_file', env, '--motionsFile', R['lib'], '--models_base_path', R['models'],
                   '--outFile', base + '_traj.yaml', '--results_file', base + '_result.yaml'] + db_args(robot, dn)
            RB.run_cmd(cmd, base + '.log', core, 120)
        r = RB.load_yaml(base + '_result.yaml') if os.path.exists(base + '_result.yaml') else {}
        if r.get('solved') and not os.path.exists(base + '_opt.yaml'):
            ddp(env, base + '_traj.yaml', base, R, core)
    else:   # grid: 粗略路線固定, 只有 DDP 的初始雜訊會變
        init = f'{out_dir(robot)}/grid/{m}_traj.yaml'
        if os.path.exists(init) and not os.path.exists(base + '_opt.yaml'):
            ddp(env, init, base, R, core)


def run(robot, trials, algs, cores):
    if 'grid' in algs and not os.path.exists(f'{out_dir(robot)}/grid/{MAPS[-1]}_result.yaml'):
        grid(robot)
    q = queue.Queue()
    for a in algs:                                          # 最久的先排
        for r in range(trials):
            for m in MAPS:
                q.put((a, m, r))

    def worker(core):
        while True:
            try:
                a, m, r = q.get_nowait()
            except queue.Empty:
                return
            job(robot, a, m, r, core)
            print(f'[core {core}] {a} {m} r{r} ({q.qsize()} left)', flush=True)

    with ThreadPoolExecutor(cores) as ex:
        list(ex.map(worker, range(cores)))


def tune(robot, trials, cores):
    """在 3 張論文地圖上掃 (δ0, N0) / (δ, N), 每組 trials 次; 選法: 成功率最高, 再比首解時間中位數."""
    q = queue.Queue()
    for r in range(trials):
        for alg, G in (('idbastar', IDB_GRID), ('dbastar', DB_GRID)):
            for dn in G:
                for m in MAPS:
                    q.put((alg, m, r, dn))

    def worker(core):
        while True:
            try:
                a, m, r, dn = q.get_nowait()
            except queue.Empty:
                return
            job(robot, a, m, r, core, dn)
            print(f'[core {core}] tune {a} {dn} {m} r{r} ({q.qsize()} left)', flush=True)

    with ThreadPoolExecutor(cores) as ex:
        list(ex.map(worker, range(cores)))


def tune_table(robot, trials):
    O = out_dir(robot)
    rows = []
    for alg, G in (('idbastar', IDB_GRID), ('dbastar', DB_GRID)):
        for dn in G:
            for m in MAPS:
                for r in range(trials):
                    base = f'{O}/tune/{alg}_d{dn[0]}_n{dn[1]}/r{r}/{m}'
                    row = dict(alg=alg, delta=dn[0], N=dn[1], map=m, rep=r, solved=0)
                    d = RB.load_yaml(base + '_result.yaml') if os.path.exists(base + '_result.yaml') else {}
                    if alg == 'idbastar':
                        feas = [t for t in (d.get('trajs_opt') or []) if t.get('feasible') and t['time_stamp'] <= TL * 1000]
                        if feas:
                            t1 = min(feas, key=lambda x: x['time_stamp'])
                            row.update(solved=1, t_first=t1['time_stamp'] / 1000, J_final=min(t['cost'] for t in feas))
                    else:
                        X, tddp = opt_cost(base + '_opt.yaml')
                        if X is not None:
                            row.update(solved=1, t_first=d.get('time_search', np.nan) / 1000 + tddp, J_final=(len(X['states']) - 1) * 0.1)
                    rows.append(row)
    D = pd.DataFrame(rows)
    T = D.groupby(['alg', 'delta', 'N']).agg(p=('solved', 'mean'), t_first=('t_first', 'median'), J_final=('J_final', 'median'),
                                             maps_solved=('map', lambda x: x[D.loc[x.index, 'solved'] == 1].nunique())).reset_index()
    os.makedirs(f'{WP}/results/analysis/paper_repro', exist_ok=True)
    D.to_csv(f'{WP}/results/analysis/paper_repro/{robot}_tune_runs.csv', index=False)
    out = [f'## Tuning {robot} on the 3 paper maps, {trials} trials each (pick: highest p, then lowest median t^st)\n',
           T.round(3).to_markdown(index=False), '']
    for alg in ('idbastar', 'dbastar'):
        b = T[T.alg == alg].sort_values(['p', 't_first'], ascending=[False, True]).iloc[0]
        out.append(f'best {alg}: delta {b.delta}, N {int(b.N)} (p {b.p:.2f}, t^st {b.t_first:.2f} s)')
    open(f'{WP}/results/analysis/paper_repro/{robot}_tune.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


def opt_cost(f):
    if not os.path.exists(f):
        return None, None
    o = RB.load_yaml(f)
    if not o.get('feasible'):
        return None, None
    X = o['result'][0] if o.get('result') else o
    t = float((o.get('info') or {}).get('time_ddp_total', np.nan)) / 1000 if isinstance(o.get('info'), dict) else np.nan
    return X, t


def analyze(robot, trials):
    from grid_vs_dbastar_barn import quality
    O = out_dir(robot)
    rows = []
    for m in MAPS:
        g = RB.load_yaml(f'{O}/grid/{m}_result.yaml') if os.path.exists(f'{O}/grid/{m}_result.yaml') else {}
        for r in range(trials):
            # iDb-A*: 首解 = 最早的可行最佳化軌跡, 最終 = 120 s 內成本最低
            f = f'{O}/idbastar/r{r}/{m}_result.yaml'
            d = RB.load_yaml(f) if os.path.exists(f) else {}
            feas = [t for t in (d.get('trajs_opt') or []) if t.get('feasible') and t['time_stamp'] <= TL * 1000]
            row = dict(alg='iDb-A*', map=m, rep=r, solved=int(bool(feas)))
            if feas:
                t1, tb = min(feas, key=lambda x: x['time_stamp']), min(feas, key=lambda x: x['cost'])
                row.update(t_first=t1['time_stamp'] / 1000, J_first=t1['cost'], J_final=tb['cost'], n_sol=len(feas),
                           **{f'{k}_final': v for k, v in quality(tb['states'], tb['actions']).items()})
            rows.append(row)
            # db-A*: 一次搜尋 + 一次 DDP
            f = f'{O}/dbastar/r{r}/{m}_result.yaml'
            d = RB.load_yaml(f) if os.path.exists(f) else {}
            X, tddp = opt_cost(f'{O}/dbastar/r{r}/{m}_opt.yaml')
            row = dict(alg='db-A*', map=m, rep=r, coarse=int(bool(d.get('solved'))), solved=int(X is not None))
            if X is not None:
                q = quality(X['states'], X['actions'])
                row.update(t_first=d.get('time_search', np.nan) / 1000 + tddp, J_first=q['cost'], J_final=q['cost'],
                           **{f'{k}_final': v for k, v in q.items()})
            rows.append(row)
            # grid A* + DDP
            X, tddp = opt_cost(f'{O}/grid/r{r}/{m}_opt.yaml')
            row = dict(alg='grid A* + DDP', map=m, rep=r, coarse=int(bool(g.get('solved'))), solved=int(X is not None))
            if X is not None:
                q = quality(X['states'], X['actions'])
                row.update(t_first=g.get('time_search', np.nan) / 1000 + tddp, J_first=q['cost'], J_final=q['cost'],
                           **{f'{k}_final': v for k, v in q.items()})
            rows.append(row)
    D = pd.DataFrame(rows)
    os.makedirs(f'{WP}/results/analysis/paper_repro', exist_ok=True)
    D.to_csv(f'{WP}/results/analysis/paper_repro/{robot}_runs.csv', index=False)
    T = []
    for (a, m), d in D.groupby(['alg', 'map'], sort=False):
        s = d[d.solved == 1]
        p = PAPER.get((a, m))
        T.append({'algorithm': a, 'map': m, 'p': d.solved.mean(), 't^st median (s)': s.t_first.median(),
                  'J^st median (s)': s.J_first.median(), 'J^f median (s)': s.J_final.median(),
                  'dimless jerk (final)': s.dimless_final.median() if 'dimless_final' in s else np.nan,
                  'reversing m (final)': s.reverse_m_final.median() if 'reverse_m_final' in s else np.nan,
                  'paper p / t^st / J^st / J^f': ' / '.join(map(str, p)) if p else ''})
    out = [f'## Paper benchmark reproduction, robot = {robot}, {trials} trials, {TL} s, single core, dynoplan -O3\n',
           pd.DataFrame(T).round(3).to_markdown(index=False), '']
    open(f'{WP}/results/analysis/paper_repro/{robot}_tables.md', 'w').write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--robot', default='uni2')
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--algs', nargs='+', default=['idbastar', 'dbastar', 'grid'])
    ap.add_argument('--cores', type=int, default=10)
    a = ap.parse_args()
    if a.cmd == 'run':
        run(a.robot, a.trials, a.algs, a.cores)
    elif a.cmd == 'grid':
        grid(a.robot)
    elif a.cmd == 'tune':
        tune(a.robot, a.trials, a.cores)
        tune_table(a.robot, a.trials)
    elif a.cmd == 'tune_table':
        tune_table(a.robot, a.trials)
    else:
        analyze(a.robot, a.trials)
