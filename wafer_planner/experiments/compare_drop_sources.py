#!/usr/bin/env python3
"""
distmatch 三種來源 (seg 真實片段 / syn 合成 / static 靜止) 的消融, 無重新生成雜訊版 (results/benchmarks/drop_sources, run_all.sh).
distmatch_quota_no<來源>_b0 = 現有 distmatch_quota_b0 的同一個基元池 (chunks_distmatch/canon_free.yaml) 拿掉該來源的基元
(trace_pool_sources.py 追來源; quota_library.py --beta 0 --drop <來源>), 其餘設定和亂數都相同.
260 張 barn_test 地圖 x N = 1000; distmatch_quota_b0 同批重跑當對照; long 用 barn_all 的結果 (設定相同).
輸出:
  1. 各庫結果: DDP 可行數, 時間拆解 (粗略搜尋 / DDP 第一次成功 / DDP 完成 / 開始到完成) 與 cost, 搜尋與粗略軌跡指標,
     DDP 輸出軌跡 (最後選中的那條, *_opt.yaml.trajopt.yaml) 的指標, 定義同 online/mppi_refine.py 與 analyze_primitive_libs.py:
       jerk = 相鄰動作差 / dt (線 = a, 角 = alpha) 的 RMS 與最大值; ∫jerk² dt = RMS² x T;
       無因次 jerk (Hogan & Sternad 2009) = ∫jerk² dt x T⁵ / L² (角向 L 用總轉角, 下限 0.1 rad): 時間縮放不變, 不受時長不同影響
  2. 成對比較 (同地圖): 各消融版對現有 β = 0 與對 long; 可行性 McNemar; 兩邊都可行的地圖上, 時間與 cost 的 Wilcoxon
  3. 對照檢查: 同批重跑的 β = 0 和 barn_all 的 β = 0 (同一個庫) 差多少 = 測試本身 (計時) 的雜訊
用法: python3 compare_drop_sources.py
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_primitive_libs as A  # noqa: E402
import coarse_barn_all as C  # noqa: E402
import ddp_timing_barn_all as T  # noqa: E402
import summarize_primitive_libs as S  # noqa: E402
from analyze_primitive_libs import fmt_p  # noqa: E402

WP = f'{_WS}/wafer_planner'
BENCH = f'{WP}/results/benchmarks/drop_sources'
OLD = f'{WP}/results/analysis/barn_all'
OUT = f'{WP}/results/analysis/drop_sources'
ENVS = f'{WP}/data/envs/barn_test'
N = 1000
DROPS = ['noseg', 'nosyn', 'nostatic']
LIBS = DROPS + ['b0', 'b0_old', 'long']
NAME = dict(noseg='無真實片段', nosyn='無合成', nostatic='無靜止',
            b0='現有 β=0 (同批重跑)', b0_old='現有 β=0 (barn_all)', long='long (barn_all)')
CO = ['rev_frac', 'gear', 'tort', 'jl_rms', 'ja_rms']
TM = ['t_search', 't_ddp_first', 't_ddp_total', 'cost_ddp_first']
DM = ['ddp_len', 'ddp_turn', 'ddp_gear', 'ddp_rev_m', 'ddp_vw_max', 'djl_rms', 'dja_rms', 'djl_max', 'dja_max',
      'dijl', 'dija', 'ddj_lin', 'ddj_ang']
DT = 0.1


def ddp_metrics(job):
    bench, lib, m = job
    y = A.load(f'{bench}/dbastar/{m}/{lib}_{N}_r0_opt.yaml.trajopt.yaml')
    X, U = np.asarray(y['states'], float), np.asarray(y['actions'], float)
    T_ = (len(X) - 1) * DT
    seg = np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1)
    turn = float(np.abs(np.diff(np.unwrap(X[:, 2]))).sum())
    v = X[:, 3]
    sg = np.sign(v[np.abs(v) > 0.05])
    J = np.abs(np.diff(U, axis=0)) / DT
    jl, ja = np.sqrt(np.mean(J[:, 0] ** 2)), np.sqrt(np.mean(J[:, 1] ** 2))
    return dict(lib=lib, map=m, N=N, ddp_len=seg.sum(), ddp_turn=turn,
                ddp_gear=int(np.sum(sg[1:] != sg[:-1])) if len(sg) > 1 else 0,
                ddp_rev_m=float(seg[v[:-1] < -0.05].sum()), ddp_vw_max=float(np.abs(v * X[:, 4]).max()),
                djl_rms=jl, dja_rms=ja, djl_max=J[:, 0].max(), dja_max=J[:, 1].max(), dijl=jl ** 2 * T_, dija=ja ** 2 * T_,
                ddj_lin=jl ** 2 * T_ ** 6 / max(seg.sum(), 1e-6) ** 2, ddj_ang=ja ** 2 * T_ ** 6 / max(turn, 0.1) ** 2)


def add_ddp(d, bench):
    x = d[d.feasible == 1]
    with Pool(10) as p:
        dm = pd.DataFrame(p.map(ddp_metrics, list(zip([bench] * len(x), x.lib, x['map']))))
    return d.merge(dm, on=['lib', 'map', 'N'], how='left')


def new_batch():
    S.BUDGET = 120
    A.ENVS = C.ENVS = ENVS
    C.BENCH = T.BENCH = BENCH
    d = S.rows(BENCH)
    d = d[d.alg == 'dbastar']
    res = pd.read_csv(f'{BENCH}/results.csv')
    res = res[(res.alg == 'dbastar') & (res.solved_raw == 1)]
    jobs = list(zip(res.type, res['map'], res.N))
    with Pool(10) as p:
        co = pd.DataFrame(p.map(C.metrics, jobs))
        tm = pd.DataFrame(p.map(T.parse, [j + (t,) for j, t in zip(jobs, res.t_raw_first_s)]))
    d = (d.merge(co[['lib', 'map', 'N'] + CO], on=['lib', 'map', 'N'], how='left')
          .merge(tm[['lib', 'map', 'N'] + TM], on=['lib', 'map', 'N'], how='left'))
    d = add_ddp(d, BENCH)
    d['lib'] = d.lib.map(dict({f'distmatch_quota_{v}_b0': v for v in DROPS}, distmatch_quota_b0='b0'))
    return d


def old_batch():
    """barn_all 已經算好的 summary / coarse / ddp_timing (N = 1000 的 β = 0 與 long)."""
    key = ['lib', 'map', 'N']
    d = pd.read_csv(f'{OLD}/summary.csv')
    d = (d.merge(pd.read_csv(f'{OLD}/coarse.csv')[key + CO], on=key, how='left')
          .merge(pd.read_csv(f'{OLD}/ddp_timing.csv')[key + TM], on=key, how='left'))
    d = d[(d.N == N) & d.lib.isin(['distmatch_quota_b0', 'long'])].copy()
    d = add_ddp(d, f'{WP}/results/benchmarks/barn_all')
    d['lib'] = d.lib.map({'distmatch_quota_b0': 'b0_old', 'long': 'long'})
    return d


def compare(x, ref, lib):
    a, b = x[x.lib == ref].set_index('map'), x[x.lib == lib].set_index('map')
    n10, n01 = int(((a.feasible == 1) & (b.feasible == 0)).sum()), int(((a.feasible == 0) & (b.feasible == 1)).sum())
    p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
    print(f'\n  {NAME[ref]} -> {NAME[lib]}: DDP 可行 只有前者 {n10} / 只有後者 {n01} (p={fmt_p(p)})')
    both = a.index[(a.feasible == 1) & (b.feasible.reindex(a.index) == 1)]
    rows = {}
    for c, lab in (('t_search', '① 粗略搜尋'), ('t_ddp_total', '③ DDP 完成 (只算 DDP)'), ('t_feas_first', '開始到完成'),
                   ('coarse_cost', '粗略 cost'), ('ddp_cost', '最後 cost'), ('expands', '展開數'), ('rev_frac', '粗略倒車比例'),
                   ('jl_rms', '粗略線 jerk'), ('ja_rms', '粗略角 jerk'),
                   ('djl_rms', '最後線 jerk RMS'), ('dja_rms', '最後角 jerk RMS'), ('djl_max', '最後線 jerk 最大'),
                   ('dja_max', '最後角 jerk 最大'), ('dijl', '最後線 ∫jerk²'), ('dija', '最後角 ∫jerk²'),
                   ('ddj_lin', '最後無因次線 jerk'), ('ddj_ang', '最後無因次角 jerk'), ('ddp_len', '最後長度'),
                   ('ddp_rev_m', '最後倒車距離')):
        j = pd.concat([a.loc[both, c], b.loc[both, c]], axis=1, keys=['a', 'b']).dropna()
        # DDP 輸出檔只印 6 位有效數字, 同一個庫重跑會在最後一位不同 (相對差 ~1e-7); 這種差異當成一樣
        j['b'] = j.b.where(~np.isclose(j.a, j.b, rtol=1e-4, atol=1e-9), j.a)
        p = wilcoxon(j.a, j.b).pvalue if (j.a != j.b).any() else 1.0
        r = (j.b / j.a).replace([np.inf, -np.inf], np.nan).dropna()
        rows[lab] = {'前者中位數': j.a.median(), '後者中位數': j.b.median(), '每圖比值中位數 (後/前)': r.median(),
                     '後者較小': (j.b < j.a).mean(), '一樣': (j.b == j.a).mean(), 'p': fmt_p(p)}
    t = pd.DataFrame(rows).T
    print(f'  兩邊都可行的 {len(both)} 張圖:')
    print(t.to_string(float_format=lambda v: f'{v:.3g}'))


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    d = pd.concat([new_batch(), old_batch()], ignore_index=True)
    num = d.select_dtypes('number').columns
    d[num] = d[num].round(9)            # barn_all 的值是從 csv 讀回來的, 最後幾位和直接算的不同; 不 round 會被當成有差
    d.to_csv(f'{OUT}/summary.csv', index=False)
    print(f'地圖 {d["map"].nunique()} 張; 各庫筆數', d.groupby('lib').size().to_dict())

    g = d.groupby('lib')
    ok = d[d.feasible == 1].groupby('lib')
    f2 = lambda a, b: a.map('{:.2f}'.format) + ' / ' + b.map('{:.1f}'.format)  # noqa: E731
    t = pd.DataFrame({'DDP 可行': g.feasible.sum().astype(str) + '/' + g.size().astype(str),
                      '① 粗略搜尋 / 粗略 cost': f2(ok.t_search.median(), ok.coarse_cost.median()),
                      '② DDP 第一次成功 / cost': f2(ok.t_ddp_first.median(), ok.cost_ddp_first.median()),
                      '③ DDP 完成 / cost': f2(ok.t_ddp_total.median(), ok.ddp_cost.median()),
                      '開始到完成 / cost': f2(ok.t_feas_first.median(), ok.ddp_cost.median()),
                      '開始到完成平均 (失敗記 120 s)': g.t_feas_first.mean().round(2),
                      '展開數': g.expands.median().round(0), '每節點候選': g.cand_per_exp.median().round(1),
                      '粗略倒車比例': g.rev_frac.mean().round(3), '粗略線 jerk': g.jl_rms.median().round(2),
                      '粗略角 jerk': g.ja_rms.median().round(2)}).reindex(LIBS)
    t.index = [NAME[i] for i in t.index]
    print('\n=== 1. 結果 (時間 / cost 為 DDP 可行者的中位數, s; 倒車比例為平均, 其餘中位數)')
    print(t.T.to_string())

    t = pd.DataFrame({'最後 cost (時長)': ok.ddp_cost.median(), '長度 (m)': ok.ddp_len.median(),
                      '線 jerk RMS': ok.djl_rms.median(), '角 jerk RMS': ok.dja_rms.median(),
                      '線 jerk 最大': ok.djl_max.median(), '角 jerk 最大': ok.dja_max.median(),
                      '線 ∫jerk²': ok.dijl.median(), '角 ∫jerk²': ok.dija.median(),
                      '無因次線 jerk': ok.ddj_lin.median(), '無因次角 jerk': ok.ddj_ang.median(),
                      '換檔次數 (平均)': ok.ddp_gear.mean(), '倒車距離 m (平均)': ok.ddp_rev_m.mean(),
                      '有倒車的比例': ok.ddp_rev_m.apply(lambda r: (r > 0).mean()),
                      'max |vω| (上限 5.89)': ok.ddp_vw_max.max()}).reindex(LIBS)
    t.index = [NAME[i] for i in t.index]
    print('\n=== 1b. DDP 輸出軌跡 (DDP 可行者; 中位數, 標明平均的除外)')
    print(t.T.to_string(float_format=lambda v: f'{v:.3g}'))

    print('\n=== 2. 成對比較 (同地圖)')
    for v in DROPS:
        compare(d, 'b0', v)
    for v in DROPS:
        compare(d, 'long', v)
    print('\n=== 3. 對照檢查: 同一個庫兩次測試 (只差計時與機器負載)')
    compare(d, 'b0_old', 'b0')


if __name__ == '__main__':
    main()
