#!/usr/bin/env python3
"""
distmatch 三種來源 (seg 真實片段 / syn 合成 / static 靜止) 的消融 (results/benchmarks/dm_sources, run_all.sh).
每個版本拿掉一種來源、其餘照原比例補滿 16000 對重新生成; 每個池建 N = 1000 的原本 distmatch 排序庫 (dm_src_<v>)
與 β = 0 限額庫 (dm_src_<v>_q0). 5 張 barn_test 地圖 x 1 次, db-A* + dynoplan DDP, 120 s.
輸出:
  1. 各版本的基元池大小與庫的組成 (起點靜止 / 起點倒車 / 終點靜止 / 基元內換檔的比例, 時長與位移中位數)
  2. 各庫在 5 張圖的結果 (成功數 + 中位數): 時間拆解 (粗略搜尋 / DDP 第一次成功 / DDP 完成) 與 cost, 粗略軌跡指標
  3. 每張圖的「開始到 DDP 完成的時間 / 最後 cost」
只有 5 張圖, 不做檢定 (Wilcoxon 最小 p = 0.0625), 只看各圖是否一致.
用法: python3 compare_dm_sources.py
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis'))
import analyze_primitive_libs as A  # noqa: E402
import coarse_barn_all as C  # noqa: E402
import ddp_timing_barn_all as T  # noqa: E402
import summarize_primitive_libs as S  # noqa: E402
from primitive_coverage import load_bin  # noqa: E402

WP = f'{_WS}/wafer_planner'
BENCH = f'{WP}/results/benchmarks/dm_sources'
OUT = f'{WP}/results/analysis/dm_sources'
ENVS = f'{WP}/data/envs/barn_test'
PRIMS = f'{WP}/data/primitives'
N = 1000
MAPS = ['barn162', 'barn137', 'barn36', 'barn100', 'barn5']   # 難度第 10/30/50/70/90 百分位 (barn_all 結果)
VARS = ['full', 'noseg', 'nosyn', 'nostatic']
VNAME = {'full': '完整', 'noseg': '無真實片段', 'nosyn': '無合成', 'nostatic': '無靜止'}
LIBS = ([f'dm_src_{v}_q0' for v in VARS] + [f'dm_src_{v}' for v in VARS] + ['distmatch_quota_b0', 'distmatch', 'long'])
NAME = dict({f'dm_src_{v}_q0': f'{VNAME[v]}·限額' for v in VARS}, **{f'dm_src_{v}': f'{VNAME[v]}·原排序' for v in VARS},
            distmatch_quota_b0='現有 β=0', distmatch='現有 distmatch', long='long')


def pool_info(v):
    d = f'{PRIMS}/chunks_dm_src_{v}'
    kinds = re.search(r"kinds: (\{.*\})", open(f'{d}/pairs.log').read())[1]
    merged = re.search(r'merge: (\d+)', open(f'{BENCH}/gen_{v}.log').read())
    filt = json.load(open(f'{d}/canon_free.yaml.filter.json'))
    q = json.load(open(f'{PRIMS}/dm_src_{v}_q0/dm_src_{v}_q0.json'))
    return {'來源 (seg/syn/static)': '/'.join(str(eval(kinds).get(k, 0)) for k in ('seg', 'syn', 'static')),
            '優化成功': int(merged[1]) if merged else np.nan, '切段後': filt['n_in'], '過濾後 (池)': filt['n_kept'],
            '限額: 有基元的 (v,ω) 格': q.get('n_cells', np.nan)}


def composition(lib):
    out = {}
    P = load_bin(lib, N)
    S0 = np.array([p['states'][0] for p in P], float)
    out['起點靜止'] = np.mean((np.abs(S0[:, 3]) < 0.05) & (np.abs(S0[:, 4]) < 0.05))
    out['起點倒車'] = np.mean(S0[:, 3] < -0.05)
    G0 = np.array([p['states'][-1] for p in P], float)
    out['終點靜止'] = np.mean((np.abs(G0[:, 3]) < 0.05) & (np.abs(G0[:, 4]) < 0.05))
    gear, T_, disp = [], [], []
    for p in P:
        X = np.asarray(p['states'], float)
        sg = np.sign(X[np.abs(X[:, 3]) > 0.05, 3])
        gear.append(bool(len(sg) > 1 and np.any(sg[1:] != sg[:-1])))
        T_.append((len(X) - 1) * 0.1)
        disp.append(np.hypot(*(X[-1, :2] - X[0, :2])))
    out['基元內換檔'] = np.mean(gear)
    out['時長中位數 (s)'] = np.median(T_)
    out['位移中位數 (m)'] = np.median(disp)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    S.BUDGET = 120
    A.ENVS = ENVS
    C.BENCH = T.BENCH = BENCH
    C.ENVS = ENVS

    print('=== 1. 基元池與 N = 1000 庫的組成')
    info = pd.DataFrame({VNAME[v]: pool_info(v) for v in VARS})
    print(info.to_string())
    comp = pd.DataFrame({NAME[lib]: composition(lib) for lib in LIBS}).T
    print()
    print(comp.round(3).to_string())

    d = S.rows(BENCH)
    d = d[d.alg == 'dbastar']
    res = pd.read_csv(f'{BENCH}/results.csv')
    res = res[(res.alg == 'dbastar') & (res.solved_raw == 1)]
    jobs = list(zip(res.type, res['map'], res.N))
    with Pool(10) as p:
        co = pd.DataFrame(p.map(C.metrics, jobs))
        tm = pd.DataFrame(p.map(T.parse, [j + (t,) for j, t in zip(jobs, res.t_raw_first_s)]))
    d = (d.merge(co[['lib', 'map', 'N', 'rev_frac', 'gear', 'tort', 'n_prims', 'jl_rms', 'ja_rms']], on=['lib', 'map', 'N'], how='left')
          .merge(tm[['lib', 'map', 'N', 't_search', 't_ddp_first', 't_ddp_total', 'cost_ddp_first']], on=['lib', 'map', 'N'], how='left'))
    d.to_csv(f'{OUT}/summary.csv', index=False)

    g = d.groupby('lib')
    ok = d[d.feasible == 1].groupby('lib')
    f2 = lambda a, b: a.map('{:.2f}'.format) + ' / ' + b.map('{:.1f}'.format)  # noqa: E731
    t = pd.DataFrame({'粗略解': g.solved_raw.sum().astype(str) + '/' + g.size().astype(str),
                      'DDP 可行': g.feasible.sum().astype(str) + '/' + g.size().astype(str),
                      '① 粗略搜尋 / 粗略 cost': f2(ok.t_search.median(), ok.coarse_cost.median()),
                      '② DDP 第一次成功 / cost': f2(ok.t_ddp_first.median(), ok.cost_ddp_first.median()),
                      '③ DDP 完成 / cost': f2(ok.t_ddp_total.median(), ok.ddp_cost.median()),
                      '開始到完成 / cost': f2(ok.t_feas_first.median(), ok.ddp_cost.median()),
                      '每節點候選': g.cand_per_exp.median().round(1), '展開數': g.expands.median().round(0),
                      '粗略倒車比例': g.rev_frac.mean().round(3), '粗略換檔': g.gear.median(),
                      '粗略彎曲度': g.tort.median().round(2), '粗略線 jerk': g.jl_rms.median().round(2),
                      '粗略角 jerk': g.ja_rms.median().round(2)}).reindex(LIBS)
    t.index = [NAME[i] for i in t.index]
    print('\n=== 2. 5 張圖的結果 (時間 / cost 為 DDP 可行者的中位數, s; 倒車比例為平均, 其餘中位數)')
    print(t.to_string())

    x = d.set_index(['lib', 'map'])
    cell = lambda r: f"{r.t_feas_first:.2f} / {r.ddp_cost:.1f}" if r.feasible else ('DDP 失敗' if r.solved_raw else '未解')  # noqa: E731
    pm = pd.DataFrame({m: {NAME[lib]: cell(x.loc[(lib, m)]) for lib in LIBS} for m in MAPS})
    print('\n=== 3. 每張圖: 開始到 DDP 完成的時間 / 最後 cost (s)')
    print(pm.to_string())


if __name__ == '__main__':
    main()
