#!/usr/bin/env python3
"""MBD 完整驗證 (2026-11-07): BARN 260 張測試地圖扣掉調參用的 barn0/4/5 (257 張), 粗略路線 = db-A* 預設庫
(distmatch_quota_b0, N=1000, results/benchmarks/barn_all) 的解. 比較:
  ddp      公平 DDP (ddp_refine.refine_ddp, 同一個 7 維 jerk 模型與檢查; CPU 平行)
  mbd      MBD 設定 (各自 rate 搜尋; GPU, 依序跑, 計算時間才可比)
  matched  MBD 時域 = 公平 DDP 的時長 (只在 DDP 通過的路線; 偏向 DDP: 時長是 DDP 自己選的)
  analyze  彙整 (成對 Wilcoxon, 通過率用 McNemar 精確檢定)
結果在 results/analysis/mppi/mbd_barn_all/ (<名稱>.csv, matched_<名稱>.csv, traj/). 中斷後重跑會跳過已完成的地圖.

用法:
  .venv_croc/bin/python mbd_barn_all.py ddp --cores 11
  .venv_gpu/bin/python mbd_barn_all.py mbd trk_s5 '{}' j16m10d4 '{"init_track": false, ...}'
  .venv_gpu/bin/python mbd_barn_all.py matched trk_s5 '{}'
  python3 mbd_barn_all.py analyze trk_s5 j16m10d4
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import json
import os
import sys

WP = f'{_WS}/wafer_planner'
sys.path.insert(0, f'{WP}/online')
import numpy as np
import pandas as pd
import yaml

OUT = f'{WP}/results/analysis/mppi/mbd_barn_all'
BENCH = f'{WP}/results/benchmarks/barn_all/dbastar'
LIB, NPRIM = 'distmatch_quota_b0', 1000
TUNED = {'barn0', 'barn4', 'barn5'}          # MBD 調參用過的地圖, 排除
J_MAX = (5.0, 10.0)


def load(f):
    with open(f) as fh:
        return yaml.load(fh, Loader=yaml.CSafeLoader)


def paths():
    """[(env, 粗略路線檔)]: db-A* 有解的測試地圖 (逾時的部分路線不算)."""
    out = []
    for env in open(f'{WP}/data/envs/barn_test/maps.txt').read().split():
        tf = f'{BENCH}/{env}/{LIB}_{NPRIM}_r0_traj.yaml'
        if env not in TUNED and (load(tf.replace('_traj.yaml', '_result.yaml')) or {}).get('solved'):
            out.append((env, tf))
    return out


def done(csv):
    return set(pd.read_csv(csv)['map']) if os.path.exists(csv) else set()


def row_of(name, env, coarse, X, U, info, sdf, **extra):
    from mppi_refine import DT, metrics
    r = dict(cfg=name, map=env, N=NPRIM, coarse_s=round((len(coarse['states']) - 1) * DT, 2), **extra,
             **metrics(X[:, :5], U, sdf, sdf.goal))
    r.update({k: v for k, v in info.items() if k != 'tried'})
    r['bad'] = json.dumps([k for k, v in info.items() if isinstance(v, (bool, np.bool_)) and not v and k != 'verified'])
    r['tried'] = json.dumps([{k: v for k, v in t.items() if k != 'log'} for t in info['tried']], default=float)
    return r


def ddp_job(a):
    env, tf = a
    import torch
    torch.set_num_threads(1)
    from ddp_refine import refine_ddp
    c = load(tf)
    X, U, info, sdf = refine_ddp(env, c, j_max=J_MAX)
    np.save(f'{OUT}/traj/ddp_fair_{env}.npy', X)
    return row_of('ddp_fair', env, c, X, U, info, sdf)


def run_ddp(cores):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    csv = f'{OUT}/ddp_fair.csv'
    skip = done(csv)
    rows = pd.read_csv(csv).to_dict('records') if skip else []
    todo = [p for p in paths() if p[0] not in skip]
    with ProcessPoolExecutor(cores) as ex:
        for f in as_completed([ex.submit(ddp_job, p) for p in todo]):
            r = f.result()
            rows.append(r)
            pd.DataFrame(rows).to_csv(csv, index=False)
            print('ddp', len(rows), r['map'], r['verified'], r['rate'], r['duration_s'], r['jerk_lin_rms'],
                  r['jerk_ang_rms'], r['wall_s'], flush=True)


def run_mbd(name, w, matched=False):
    import mbd_refine as M
    from mppi_refine import DT
    w = dict(w)
    seed = w.pop('seed', 0)
    tag = f'matched_{name}' if matched else name
    csv = f'{OUT}/{tag}.csv'
    skip = done(csv)
    rows = pd.read_csv(csv).to_dict('records') if skip else []
    todo = paths()
    if matched:
        d = pd.read_csv(f'{OUT}/ddp_fair.csv')
        dur = dict(zip(d[d.verified == True]['map'], d[d.verified == True].duration_s))
        todo = [p for p in todo if p[0] in dur]
    for env, tf in todo:
        if env in skip:
            continue
        c = load(tf)
        extra = dict(w=json.dumps(w), seed=seed)
        h = None
        if matched:                        # 時域 = DDP 步數 - 1 (settle 通常多 1 步)
            h = int(round(dur[env] / DT)) - 1
            extra.update(horizon=h, ddp_duration=dur[env])
        X, U, info, sdf = M.refine_mbd(env, c, j_max=J_MAX, w=w, seed=seed, horizon=h)
        np.save(f'{OUT}/traj/{tag}_{env}.npy', X)
        r = row_of(name, env, c, X, U, info, sdf, **extra)
        rows.append(r)
        pd.DataFrame(rows).to_csv(csv, index=False)
        print(tag, len(rows), env, r['verified'], r['rate'], r['duration_s'], r['jerk_lin_rms'], r['jerk_ang_rms'],
              r['min_clearance_m'], r['wall_s'], flush=True)


# ---------------------------------------------------------------- 彙整
COLS = ['duration_s', 'jerk_lin_rms', 'jerk_ang_rms', 'dimless_lin', 'jerk_lin_max', 'jerk_ang_max', 'min_clearance_m',
        'reverse_dist_m', 'wall_s']


def add(d):
    d = d.copy()
    # 無因次線 jerk = ∫j² dt · T⁵ / L² (時長不同也能比; RMS 會被長時間稀釋)
    d['dimless_lin'] = d.jerk_lin_rms ** 2 * d.duration_s ** 6 / d.length_m ** 2
    return d


def pw(a, b):
    from scipy.stats import wilcoxon
    try:
        return wilcoxon(a, b).pvalue
    except ValueError:
        return np.nan


def mcnemar(a, b):
    from scipy.stats import binomtest
    x, y = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return x, y, (binomtest(x, x + y).pvalue if x + y else 1.0)


def paired(A, B, na, nb, cols=COLS):
    m = A.merge(B, on='map', suffixes=('', '_b'))
    va, vb = m.verified.astype(bool).values, m.verified_b.astype(bool).values
    x, y, p = mcnemar(va, vb)
    print(f'\n{na} vs {nb}: 配對 {len(m)} 條; 通過 {va.sum()} vs {vb.sum()} (只有 {na} 過 {x}, 只有 {nb} 過 {y}, McNemar p={p:.3g})')
    m = m[va & vb]
    print(f'  兩者都通過 n={len(m)}:  中位數 {na} / {nb}   成對中位比   {na} 較低的比例   Wilcoxon p')
    for c in cols:
        a, b = m[c].values, m[c + '_b'].values
        ok = b > 0
        ratio = np.median(a[ok] / b[ok]) if ok.any() else np.nan
        print(f'  {c:16s} {np.median(a):8.3f} / {np.median(b):8.3f}   {ratio:6.3f}   {np.mean(a < b):5.1%}   {pw(a, b):.2g}')
    return m


def analyze(names):
    d = add(pd.read_csv(f'{OUT}/ddp_fair.csv'))
    S = {n: add(pd.read_csv(f'{OUT}/{n}.csv')) for n in names if os.path.exists(f'{OUT}/{n}.csv')}
    Mt = {n: add(pd.read_csv(f'{OUT}/matched_{n}.csv')) for n in names if os.path.exists(f'{OUT}/matched_{n}.csv')}
    print(f'路線: {LIB} N={NPRIM}, db-A* 有解 {len(paths())} 條 (排除 {sorted(TUNED)})')
    print('\n%-18s %9s ' % ('方法', '通過') + ' '.join('%10s' % c[:10] for c in COLS))
    for n, g in [('ddp_fair', d), *S.items(), *[('matched_' + k, v) for k, v in Mt.items()]]:
        v = g[g.verified == True]
        print('%-18s %4d/%4d ' % (n, len(v), len(g)) + ' '.join('%10.3f' % v[c].median() for c in COLS))
    print('\n未通過的檢查項目 (次數):')
    for n, g in [('ddp_fair', d), *S.items(), *[('matched_' + k, v) for k, v in Mt.items()]]:
        bad = pd.Series([b for s in g[g.verified != True].bad for b in json.loads(s)]).value_counts()
        print('  %-18s %s' % (n, dict(bad)))
    ks = list(S)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            paired(S[a], S[b], a, b)
    for n, g in S.items():
        paired(g, d, n, 'ddp_fair')
    for n, g in Mt.items():
        paired(g, d, 'matched_' + n, 'ddp_fair')


if __name__ == '__main__':
    a = sys.argv[1:]
    os.makedirs(f'{OUT}/traj', exist_ok=True)
    if a[0] == 'ddp':
        run_ddp(int(a[2]) if len(a) > 2 and a[1] == '--cores' else 10)
    elif a[0] in ('mbd', 'matched'):
        for name, w in zip(a[1::2], a[2::2]):
            run_mbd(name, json.loads(w), matched=a[0] == 'matched')
    elif a[0] == 'analyze':
        analyze(a[1:])
    print('done')
