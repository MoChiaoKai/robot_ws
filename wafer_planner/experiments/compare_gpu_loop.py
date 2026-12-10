#!/usr/bin/env python3
"""
全 GPU 版 (--loop device) 的一致性與速度 (gpu_dbastar_bench.py 的 <設定>_dev / _devser / _host, 同一個新版主程式):
  _host    --loop host: CPU 控制迴圈 (舊版), 決定插入 = 單一 thread 逐條
  _devser  --loop device --resolve serial: 整個搜尋在 GPU 常駐 kernel 裡, 決定插入仍是單一 thread
  _dev     --loop device --resolve parallel (預設): 再加上平行決定插入
一致性: 和 <設定>.csv (舊主程式的結果) 逐張比搜尋統計與粗略軌跡 (軌跡檔去掉沒初始化的 time_stamp).
速度: BARN 260 張 (都解出的圖) 的中位數, 比值 = 逐圖比值的中位數.
平行方式: em_<k32|t06n8000|s06max>_<warp|g16|g8|thread>_dev (新版上量), 和 warp 逐圖比, Wilcoxon.
輸出: results/analysis/gpu_dbastar/allgpu/README.md 的表 (tables.md)
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os

import pandas as pd
from scipy.stats import wilcoxon

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/gpu_dbastar/allgpu'
CFGS = [('cpu_k32', '平移 δ0.8 N1000'), ('doc_hybrid', '文件設定 SE(2) N1000'), ('dl_t0.8_n1000', '平移 δ0.8 N1000 (δ 消融)'),
        ('dl_t0.6_n8000', '平移 δ0.6 N8000'), ('dl_s0.6_n500', 'SE(2) δ0.6 N500'), ('dl_s0.6_nmax', 'SE(2) δ0.6 全部 2836')]
SAME = ['status', 'cost', 'cost_search', 'expands', 'rounds', 'nodes', 'candidates', 'checked', 'collision_free',
        'inserted']   # updated: 平行決定插入時定義不同; coarse_verified: 舊結果在驗證修正之前


def traj_body(f):
    return [l for l in open(f) if not l.startswith('time_stamp:')] if os.path.exists(f) else None


def md(df):
    return df.to_markdown(index=False, floatfmt='.3g')


def main():
    os.makedirs(OUT, exist_ok=True)
    cons, speed, phase = [], [], []
    for c, name in CFGS:
        ref = pd.read_csv(f'{B}/{c}.csv').set_index('map')
        D = {t: pd.read_csv(f'{B}/{c}{t}.csv').set_index('map') for t in ['_host', '_devser', '_dev']}
        r = {'設定': name}
        for t, d in D.items():
            diff = (d[SAME] != ref.loc[d.index, SAME]).any(axis=1).sum()
            tr = sum(traj_body(f'{B}/{c}/{m}_traj.yaml') != traj_body(f'{B}/{c}{t}/{m}_traj.yaml') for m in d.index)
            r[t.strip('_')] = f'{len(d) - diff}/{len(d)} 相同, 軌跡不同 {tr}'
        cons.append(r)
        ok = D['_dev'].solved == 1
        h, s, d = D['_host'][ok], D['_devser'][ok], D['_dev'][ok]
        speed.append({'設定': name, '每輪候選': (d.checked / d.rounds).median(), '輪數': d.rounds.median(),
                      '舊版 host': h.time_search_ms.median(), 'device + 逐條': s.time_search_ms.median(),
                      'device + 平行（預設）': d.time_search_ms.median(),
                      '比值 device+逐條 / host': (s.time_search_ms / h.time_search_ms).median(),
                      '比值 預設 / host': (d.time_search_ms / h.time_search_ms).median(),
                      'p（預設 vs host）': wilcoxon(d.time_search_ms, h.time_search_ms).pvalue})
        rest = h.time_search_ms - h.t_select_ms - h.t_filter_ms - h.t_eval_ms - h.t_dedup_ms
        phase.append({'設定': name,
                      '選節點 host → 預設': f'{h.t_select_ms.median():.2f} → {d.t_select_ms.median():.2f}',
                      '篩候選': f'{h.t_filter_ms.median():.2f} → {d.t_filter_ms.median():.2f}',
                      '檢查候選': f'{h.t_eval_kernel_ms.median():.2f} → {d.t_eval_ms.median():.2f}',
                      '去重（不含決定插入）': f'{(h.t_dedup_ms - h.t_resolve_ms).median():.2f} → '
                                          f'{(d.t_dedup_ms - d.t_resolve_ms).median():.2f}',
                      '決定插入': f'{h.t_resolve_ms.median():.2f} → {d.t_resolve_ms.median():.2f}',
                      'host 回 CPU 等待': f'{rest.median():.2f}（{(rest / h.time_search_ms).median() * 100:.0f}%）',
                      '平行決定回合 / 輪': (d.resolve_passes / d.rounds).median()})
    em = []
    for b, name in [('k32', '平移 δ0.8 N1000'), ('t06n8000', '平移 δ0.6 N8000'), ('s06max', 'SE(2) δ0.6 全部 2836')]:
        D = {m: pd.read_csv(f'{B}/em_{b}_{m}_dev.csv').set_index('map') for m in ['warp', 'g16', 'g8', 'thread']}
        w = D['warp']
        ok = w.solved == 1
        same = all((D[m][SAME] == w[SAME]).all(axis=1).all() for m in D)
        r = {'設定': name, '每輪候選': (w.checked / w.rounds)[ok].median(), '結果相同': same,
             'warp 檢查 kernel': f'{w.t_eval_kernel_ms[ok].median():.2f} ms（佔 {(w.t_eval_kernel_ms / w.time_search_ms)[ok].median() * 100:.0f}%）'}
        for m in ['g16', 'g8', 'thread']:
            k = (D[m].t_eval_kernel_ms / w.t_eval_kernel_ms)[ok].median()
            p = wilcoxon(D[m].t_eval_kernel_ms[ok], w.t_eval_kernel_ms[ok]).pvalue
            s = (D[m].time_search_ms / w.time_search_ms)[ok].median()
            r[m] = f'{"**" if k < 1 and p < 0.01 else ""}{k:.2f}{"**" if k < 1 and p < 0.01 else ""}（p {p:.0e}）；搜尋 {s:.2f}'
        em.append(r)
    txt = ('### 一致性（和舊主程式逐張比，BARN 260 張）\n\n' + md(pd.DataFrame(cons)) +
           '\n\n### 搜尋時間（ms，中位數）\n\n' + md(pd.DataFrame(speed)) +
           '\n\n### 各段時間（ms，中位數；舊版 host → 預設）\n\n' + md(pd.DataFrame(phase)) +
           '\n\n### 平行方式（新版上量；檢查 kernel 時間比值 = 該方式 / warp，逐圖中位數；粗體 = 顯著較快）\n\n' +
           md(pd.DataFrame(em)) + '\n')
    open(f'{OUT}/tables.md', 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
