#!/usr/bin/env python3
"""
SMAT2022 (dataset 1, HVLM) -> dynobench 環境檔: load port 到 load port 的停靠任務 (12-07).
  資料    data/maps_raw/smat2022/SMAT_2022_Model_Data_-_HVLM.xlsx (單位 mm)
          Equipment: 機台中心 + 寬高 (1091 台, 2.1-2.5 x 2.1-7.3 m); Port (EQPPort): 軌道線段 + 沿線距離.
          量測: bay 走道 7.56 m, 機台背後維修通道 2.56 m, 同排機台間缺口 0-4 m; port 在機台 x 面外 0.39-0.40 m.
  照原資料, 不加牆 (使用者 12-07 選定): 障礙物 = 機台方塊; 走道、維修通道、缺口都可以走.
  停靠點  每台機台取中間那個 EQPPort (最靠機台中心 y). 車子中心在 port 的 y, 距機台面 STANDOFF, 車頭朝向機台 (航向 0 或 ±π).
          LD-90 半長 0.349 -> 車頭離機台面 0.20 m; Jackal 半長 0.254 -> 0.30 m.
  任務    起點、終點都是停靠點 (速度 0), 直線距離 >= 8 m, |Δy| <= 25 m. 三類:
            aisle     同一條 bay 走道 (|Δx| < 7 m, 同一半廠)
            adjacent  相鄰走道 (8 < |Δx| < 22 m, 同一半廠): 要穿機台缺口 + 維修通道, 或繞 bay 端
            corridor  跨主走廊 (北半廠 <-> 南半廠, |Δx| < 7 m)
  裁切    起終點外框 + MARGIN (x 10 m, y 6 m, 每邊; x 方向含走道對面那排機台), 夾在廠區內; 和裁切框相交的機台都放進去 (裁切後的部分). 地圖邊界 = 牆.
          注意: 裁切會拿掉遠處的繞路 (例如繞 bay 的另一端).
  每類依固定種子打亂後依序寫 POOL 個候選; 實驗 (experiments/smat_compare.py envs) 再挑兩台車都有 grid 路徑的前幾個.
用法: python3 smat_to_env.py
輸出: data/envs/smat/pool/smat_<類>_<k>.yaml, pool/index.csv
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os

import numpy as np
import pandas as pd
import yaml

WP = f'{_WS}/wafer_planner'
XLSX = f'{WP}/data/maps_raw/smat2022/SMAT_2022_Model_Data_-_HVLM.xlsx'
OUT = f'{WP}/data/envs/smat/pool'
STANDOFF = 0.55
MARGIN = (10.0, 6.0)        # x: 走道 7.56 + 機台 2.5, 讓對面那排機台也在圖裡; y: 6
POOL = 30
LD90 = (0.698, 0.50)        # 停靠點碰撞檢查用最大的車 (長, 寬) + 0.05 m
SEED = 0


def load():
    x = pd.ExcelFile(XLSX)
    A = x.parse('Address').set_index('NAME')
    R = x.parse('Rail').set_index('NAME')
    E = x.parse('Equipment').set_index('NAME')
    P = x.parse('Port')
    P = P[P.PORT_TYPE == 'EQPPort'].copy()
    r = R.loc[P.RAILLINE_NAME]
    a = A.loc[r.FROM_NODE][['POSITION_X', 'POSITION_Y']].values
    b = A.loc[r.TO_NODE][['POSITION_X', 'POSITION_Y']].values
    u = (b - a) / np.linalg.norm(b - a, axis=1)[:, None]
    p = (a + u * P.DISTANCE.values[:, None]) / 1000
    P['px'], P['py'] = p[:, 0], p[:, 1]
    for c in ('WIDTH', 'HEIGHT', 'POSITION_X', 'POSITION_Y'):
        E[c] = E[c] / 1000
    return E, P


def docks(E, P):
    """每台機台一個停靠點: (機台, x, y, 航向)."""
    out = []
    for name, d in P.groupby('EQP_NAME'):
        e = E.loc[name]
        p = d.iloc[np.argmin(np.abs(d.py.values - e.POSITION_Y))]
        side = np.sign(p.px - e.POSITION_X)                    # port 在機台的 +x 或 -x 面外
        face = e.POSITION_X + side * e.WIDTH / 2
        x = face + side * STANDOFF
        yaw = 0.0 if side < 0 else np.pi - 1e-5                # 車頭朝向機台
        out.append(dict(tool=name, bay=e.BAY, x=round(float(x), 4), y=round(float(p.py), 4), yaw=yaw))
    return pd.DataFrame(out)


def boxes(E):
    return np.c_[E.POSITION_X - E.WIDTH / 2, E.POSITION_Y - E.HEIGHT / 2, E.POSITION_X + E.WIDTH / 2, E.POSITION_Y + E.HEIGHT / 2]


def dock_free(B, x, y):
    hx, hy = LD90[0] / 2 + 0.05, LD90[1] / 2 + 0.05          # 航向沿 x
    return not ((B[:, 0] < x + hx) & (B[:, 2] > x - hx) & (B[:, 1] < y + hy) & (B[:, 3] > y - hy)).any()


def write(name, cat, s, g, B, lo_fab, hi_fab):
    lo = np.maximum(np.minimum([s.x, s.y], [g.x, g.y]) - np.array(MARGIN), lo_fab)
    hi = np.minimum(np.maximum([s.x, s.y], [g.x, g.y]) + np.array(MARGIN), hi_fab)
    obs = []
    for b in B:
        c0, c1 = np.maximum(b[:2], lo), np.minimum(b[2:], hi)
        if (c1 - c0 > 1e-3).all():
            obs.append(dict(type='box', center=((c0 + c1) / 2 - lo).round(4).tolist(), size=(c1 - c0).round(4).tolist()))
    env = dict(name=name,
               environment=dict(min=[0.0, 0.0], max=(hi - lo).round(4).tolist(), obstacles=obs),
               robots=[dict(type='jackal', start=[round(float(s.x - lo[0]), 4), round(float(s.y - lo[1]), 4), float(s.yaw), 0.0, 0.0],
                            goal=[round(float(g.x - lo[0]), 4), round(float(g.y - lo[1]), 4), float(g.yaw), 0.0, 0.0])])
    with open(f'{OUT}/{name}.yaml', 'w') as f:
        f.write(f'# SMAT2022 HVLM, {cat}: {s.tool} ({s.bay}) -> {g.tool} ({g.bay}); 裁切原點 (廠區座標, m) {lo.round(3).tolist()}\n')
        yaml.safe_dump(env, f, default_flow_style=None, sort_keys=False)
    return dict(map=name, cat=cat, start_tool=s.tool, goal_tool=g.tool, start_bay=s.bay, goal_bay=g.bay,
                dist=round(float(np.hypot(g.x - s.x, g.y - s.y)), 2), w=round(float(hi[0] - lo[0]), 2), h=round(float(hi[1] - lo[1]), 2),
                n_obs=len(obs), origin_x=round(float(lo[0]), 3), origin_y=round(float(lo[1]), 3))


def main():
    os.makedirs(OUT, exist_ok=True)
    E, P = load()
    B = boxes(E)
    lo_fab, hi_fab = B[:, :2].min(0) - 2.0, B[:, 2:].max(0) + 2.0
    D = docks(E, P)
    D = D[[dock_free(B, r.x, r.y) for r in D.itertuples()]].reset_index(drop=True)
    ymid = 71.0                                                 # 主走廊 (北半廠機台 y > 74, 南半廠 < 68)
    D['north'] = D.y > ymid
    X, Y, N = D.x.values, D.y.values, D.north.values
    dx, dy = np.abs(X[:, None] - X[None]), np.abs(Y[:, None] - Y[None])
    ok = (np.hypot(dx, dy) >= 8) & (dy <= 25) & ~np.eye(len(D), dtype=bool)
    same = N[:, None] == N[None]
    cats = {'aisle': ok & same & (dx < 7), 'adjacent': ok & same & (dx > 8) & (dx < 22), 'corridor': ok & ~same & (dx < 7)}
    rng = np.random.default_rng(SEED)
    rows = []
    for cat, M in cats.items():
        I, J = np.nonzero(M)
        k = rng.permutation(len(I))[:POOL]
        print(cat, len(I), 'pairs ->', len(k))
        for n, t in enumerate(k):
            rows.append(write(f'smat_{cat}_{n:02d}', cat, D.iloc[I[t]], D.iloc[J[t]], B, lo_fab, hi_fab))
    pd.DataFrame(rows).to_csv(f'{OUT}/index.csv', index=False)
    print(len(rows), 'candidates ->', OUT)


if __name__ == '__main__':
    main()
