#!/usr/bin/env python3
"""
δ 消融 (gpu_dbastar_bench.py 的 dl_<t|s><δ>_n<N> + gpu_dbastar_ddp.py) 的整理.
每個 δ 用自己的 quota β=0 庫 (去重半徑 = 最短進展 = δ/2, 格內上限 = δ), GPU 搜尋 --delta δ (batch 32, 其餘同 cpu_k32),
粗略解再交給 dynoplan DDP.
  粗略解: 解出數、搜尋時間、展開數、節點數、每次展開的候選、粗略時長
  接點跳動: 粗略軌跡裡基元內部符合動力學 (誤差 0), 只有接點會跳; 每條路徑的接點數、朝向跳動 (總和 / 最大, 度)、
           速度跳動 |Δv| + |Δω| 總和、位置跳動總和, 以及起點、終點的距離
  DDP: 可行數、cost (= 軌跡時長) 中位數; 和同模式 δ = 0.8、N = 1000 成對比較 (兩邊都可行的圖, Wilcoxon);
       離已知最佳 = cost / 每張圖目前所有實驗裡最低的 DDP cost - 1 (中位數), 差1%內 = 在已知最佳 1% 以內的圖的比例
       (已知最佳是幾十組設定取最小值, 會偏樂觀)
輸出: results/analysis/gpu_dbastar/delta/table.md、per_map.csv
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/gpu_dbastar/delta'
PRIMS = f'{WP}/data/primitives'
DT = 0.1
DELTAS = [0.8, 0.7, 0.6, 0.5, 0.4]
MODES = {'t': ('平移', [1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000, 'max'],
               {d: 'distmatch_quota_b0' if d == 0.8 else f'distmatch_quota_d{d}_b0' for d in DELTAS}),
         's': ('SE(2)', [500, 1000, 2000, 4000, 'max'],
               {d: 'distmatch_quota_se2_b0' if d == 0.8 else f'distmatch_quota_se2_d{d}_b0' for d in DELTAS})}


def junctions(path):
    d = yaml.load(open(path), Loader=yaml.CSafeLoader)
    X, U = np.array(d['states'], float), np.array(d['actions'], float)
    if len(U) == 0:
        return {}
    dth = np.arctan2(np.sin(X[1:, 2] - X[:-1, 2] - X[:-1, 4] * DT), np.cos(X[1:, 2] - X[:-1, 2] - X[:-1, 4] * DT))
    dv = X[1:, 3] - X[:-1, 3] - U[:, 0] * DT
    dw = X[1:, 4] - X[:-1, 4] - U[:, 1] * DT
    dx = X[1:, 0] - X[:-1, 0] - X[:-1, 3] * np.cos(X[:-1, 2]) * DT
    dy = X[1:, 1] - X[:-1, 1] - X[:-1, 3] * np.sin(X[:-1, 2]) * DT
    pos = np.hypot(dx, dy)
    j = (np.abs(dth) + np.abs(dv) + np.abs(dw) + pos) > 1e-4
    th = np.degrees(np.abs(dth[j]))
    return dict(n_junc=int(j.sum()), junc_th_sum=th.sum(), junc_th_max=th.max() if j.any() else 0.0,
                junc_vw_sum=(np.abs(dv[j]) + np.abs(dw[j])).sum(), junc_pos_sum=pos[j].sum(),
                start_dist=d.get('start_distance'), goal_dist=d.get('goal_distance'))


def best_known():
    """每張圖目前已知最低的 DDP cost: barn_all、drop_sources 與 gpu_dbastar 所有設定 (含這次的 δ) 裡可行解的最小值."""
    import glob
    c = []
    for src in ['barn_all', 'drop_sources']:
        d = pd.read_csv(f'{WP}/results/benchmarks/{src}/results.csv')
        d = d[d.feasible == 1]
        c.append(d[['map', 'cost_best']].rename(columns={'cost_best': 'cost'}))
    for f in glob.glob(f'{B}/*_ddp.csv'):
        if 'fab' not in f:
            d = pd.read_csv(f)
            c.append(d[d.ddp_feasible == 1][['map', 'ddp_cost']].rename(columns={'ddp_cost': 'cost'}))
    return pd.concat(c).groupby('map').cost.min()


def lib_size(name):
    try:
        import json
        return json.load(open(f'{PRIMS}/{name}/{name}.json'))['n_picked']
    except (FileNotFoundError, KeyError):
        return np.nan


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, per_map = [], []
    best = best_known()
    for mode, (mname, Ns, libs) in MODES.items():
        base = None
        for dl in DELTAS:
            for n in Ns:
                cfg = f'dl_{mode}{dl}_n{n}'
                if not os.path.exists(f'{B}/{cfg}.csv'):
                    continue
                s = pd.read_csv(f'{B}/{cfg}.csv')
                if 'status' not in s:
                    continue
                s = s.set_index('map')
                d = pd.read_csv(f'{B}/{cfg}_ddp.csv').set_index('map') if os.path.exists(f'{B}/{cfg}_ddp.csv') else None
                J = pd.DataFrame({m: junctions(f'{B}/{cfg}/{m}_traj.yaml') for m in s.index[s.solved == 1]}).T
                df = s.join(J)
                if d is not None:
                    df = df.join(d[['ddp_feasible', 'ddp_cost', 'ddp_time_s']])
                nn = lib_size(libs[dl]) if n == 'max' else n           # 'max' = 去重後挑得到的全部
                df['config'], df['mode'], df['delta'], df['N'], df['N_all'] = cfg, mode, dl, nn, n == 'max'
                per_map.append(df.reset_index())
                ok = df.solved == 1
                r = dict(模式=mname, δ=dl, N=f'{nn}（全部）' if n == 'max' else n, 庫內不重複=lib_size(libs[dl]), 粗略解=f'{int(ok.sum())}/{len(df)}',
                         搜尋ms=df.time_search_ms[ok].median(), 展開=df.expands[ok].median(),
                         節點=df.nodes[ok].median(), 候選每展開=(df.checked / df.expands)[ok].median(),
                         粗略時長=df.cost[ok].median(), 接點數=df.n_junc.median(), 朝向跳總和=df.junc_th_sum.median(),
                         朝向跳最大=df.junc_th_max.median(), 速度跳總和=df.junc_vw_sum.median(),
                         位置跳總和=df.junc_pos_sum.median(), 終點距離=df.goal_dist.median())
                if d is not None:
                    f = df.ddp_feasible == 1
                    gap = df.ddp_cost[f] / best.reindex(df.index[f]) - 1
                    r.update(DDP可行=f'{int(f.sum())}/{len(df)}', DDP_cost=df.ddp_cost[f].median(),
                             DDP秒=df.ddp_time_s[f].median(), 離已知最佳=gap.median(), **{'差1%內': (gap <= 0.01).mean()})
                    if dl == 0.8 and n == (1000 if mode == 't' else 1000):
                        base = df
                    if base is not None and base is not df:
                        both = (base.ddp_feasible == 1) & f.reindex(base.index, fill_value=False)
                        idx = both[both].index
                        ratio = df.ddp_cost[idx] / base.ddp_cost[idx]
                        r['DDP_cost比'] = ratio.median()
                        r['p'] = wilcoxon(df.ddp_cost[idx], base.ddp_cost[idx]).pvalue if len(idx) > 5 else np.nan
                        bt = (base.solved == 1) & ok.reindex(base.index, fill_value=False)
                        r['搜尋時間比'] = (df.time_search_ms / base.time_search_ms)[bt[bt].index].median()
                rows.append(r)
    T = pd.DataFrame(rows)
    pd.concat(per_map).to_csv(f'{OUT}/per_map.csv', index=False)
    md = T.to_markdown(index=False, floatfmt='.3g')
    open(f'{OUT}/table.md', 'w').write(md + '\n')
    print(md)


if __name__ == '__main__':
    main()
