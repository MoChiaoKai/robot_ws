"""測試地圖上走廊曲線 (MBD 初始解) 在各 rate 是否無解; 假設: 起點航向與 db-A* 第一點不同 (平移模式接點跳動) 導致方塊無法滿足."""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import sys; sys.path.insert(0, f'{_WS}/wafer_planner/online'); sys.path.insert(0, f'{_WS}/wafer_planner/experiments')
import numpy as np, torch, pandas as pd
torch.set_num_threads(1)
import corridor_minjerk as C, mbd_refine as M
from mppi_refine import Sdf
import mbd_barn_all as B
P = B.paths()[::8]
RATES = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
rows = []
for env, tf in P:
    c = B.load(tf); S = np.asarray(c['states'], float); sdf = Sdf(env)
    x0 = np.r_[sdf.start[:5], 0, 0]
    cor = C.Corridor(sdf, C.CW['r_infl'], C.CW['box_max']); Bx = [cor.box(s[:2]) for s in S]
    cw = dict(C.CW, sqp=False, rot_tol=np.inf, tmin_margin=1.3)
    lo = dict(cw, v_frac=50., a_frac=50., j_frac=50., scp_iters=0)
    def first(x0_, w_):
        for r in RATES:
            if C.build(x0_, S, sdf.goal, Bx, [], r, w_) is not None: return r
        return None
    xa = x0.copy(); xa[2] = S[0, 2]                    # 起點航向改成 db-A* 第一點的
    r = dict(env=env, dth=round(float(np.angle(np.exp(1j * (S[0, 2] - x0[2])))), 3),
             strict=first(x0, cw), loose=first(x0, lo), loose_dbth=first(xa, lo))
    rows.append(r); print(r, flush=True); pd.DataFrame(rows).to_csv("spline_diag.csv", index=False)
import pandas as pd
d = pd.DataFrame(rows); d.to_csv('spline_diag.csv', index=False)
for k in ['strict', 'loose', 'loose_dbth']:
    print(k, 'first feasible rate:', d[k].value_counts(dropna=False).sort_index().to_dict())
