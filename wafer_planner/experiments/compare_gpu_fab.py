#!/usr/bin/env python3
"""
δ / N 的幾組設定在工廠地圖 (data/envs/fab, 7 張) 上: GPU 搜尋 (舊版主程式 --loop host) + DDP.
每張圖列出來 (只有 7 張, 不做檢定), 另外給「兩邊都 DDP 可行的圖」對平移 δ0.8 N1000 的 cost 比 (平均).
輸出: results/analysis/gpu_dbastar/delta/fab.md
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os

import pandas as pd

WP = f'{_WS}/wafer_planner'
B = f'{WP}/results/benchmarks/gpu_dbastar'
OUT = f'{WP}/results/analysis/gpu_dbastar/delta'
CFGS = [('dl_t0.8_n1000', '平移 δ0.8 N1000'), ('dl_t0.7_n8000', '平移 δ0.7 N8000'), ('dl_t0.6_n8000', '平移 δ0.6 N8000'),
        ('dl_t0.5_n8000', '平移 δ0.5 N8000'), ('dl_t0.6_n32000', '平移 δ0.6 N32000'),
        ('dl_t0.6_nmax', '平移 δ0.6 全部 39479'), ('dl_s0.6_n500', 'SE(2) δ0.6 N500'), ('dl_s0.6_nmax', 'SE(2) δ0.6 全部 2836')]


def main():
    base = pd.read_csv(f'{B}/dl_t0.8_n1000_fab_ddp.csv').set_index('map')
    rows, per = [], {}
    for c, name in CFGS:
        if not os.path.exists(f'{B}/{c}_fab.csv'):
            continue
        s = pd.read_csv(f'{B}/{c}_fab.csv').set_index('map')
        d = pd.read_csv(f'{B}/{c}_fab_ddp.csv').set_index('map') if os.path.exists(f'{B}/{c}_fab_ddp.csv') else None
        ok = s.solved == 1
        r = {'設定': name, '粗略解': f'{int(ok.sum())}/{len(s)}', '搜尋 s（解出的中位數）': s.time_search_ms[ok].median() / 1000,
             '超時': int((s.status == 'MAX_TIME').sum()), '展開': s.expands[ok].median(), '粗略解時長 s': s.cost[ok].median()}
        if d is not None and 'ddp_cost' in d:
            f = d.ddp_feasible == 1
            fb = f & (base.ddp_feasible == 1)
            r.update({'DDP 可行': f'{int(f.sum())}/{len(d)}', 'DDP cost 中位數': d.ddp_cost[f].median(),
                      '對 δ0.8 N1000（兩邊可行，平均）': (d.ddp_cost / base.ddp_cost)[fb].mean() if fb.any() else float('nan'),
                      '兩邊可行': int(fb.sum())})
            per[name] = d.ddp_cost.where(f)
        rows.append(r)
    T = pd.DataFrame(rows)
    P = pd.DataFrame(per)
    txt = ('### 工廠地圖（7 張）\n\n' + T.to_markdown(index=False, floatfmt='.3g') +
           '\n\n逐圖 DDP cost（s；空白 = 搜尋沒解出或 DDP 不可行）\n\n' + P.to_markdown(floatfmt='.1f') + '\n')
    open(f'{OUT}/fab.md', 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
