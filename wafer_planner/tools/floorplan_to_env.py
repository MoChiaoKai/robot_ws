#!/usr/bin/env python3
"""
把工廠平面圖 (彩色圖片) 轉成 dynobench 環境 yaml (障礙物 = 合併後的方塊), 每條任務一個檔.

像素分類:
  - 地板是米色、路線是彩色 (飽和度高) -> 可通行
  - 灰 / 黑 / 白 (飽和度 < SAT) -> 障礙物 (機台、牆、桌子、建築外、廁所白地板)
  - 細線 (門的弧線、文字的陰影、白色路線) 用 opening 去掉
  - 從 seed 點連通不到的地方一律算障礙物 (窗戶、建築外)
  - 手動補上的牆 (EXTRA_WALLS, 像素座標): 停靠站後面的細欄杆, 太細會被 opening 去掉
  - 手動清掉的區域 (CLEAR): 停靠站的白色方框 (地上標記)
之後縮成 CELL 公尺的格子 (覆蓋 ≥ 一半才算障礙物), 每列找連續段再往下合併成方塊.
座標: 圖片左下角 = 世界原點 (y 軸翻轉), 單位公尺.

比例尺 0.03 m/px 是從門寬估的 (單門弧半徑約 31 px ≈ 0.9 m, 雙開門約 55 px ≈ 1.8 m), 不是量測值.

用法:
    python3 floorplan_to_env.py --img <圖> --out data/envs/fab --name fab1 [--scale 0.03] [--png 預覽.png]
"""
import argparse
import math
import os

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

SAT = 30                  # 飽和度 (max - min) 低於這個 = 灰 / 黑 / 白
OPEN_PX = 5               # opening 核大小 (px), 去掉 ≤ 4 px 的細線
SEED = (450, 600)         # 一定是地板的點 (組裝區), 像素 (x, y)
EXTRA_WALLS = [(671, 462, 675, 660)]   # 停靠站後面的欄杆 (x0, y0, x1, y1) 像素
CLEAR = [(676, 515, 702, 662)]         # 停靠站的白色小方框是地上的標記, 不是障礙物

# 任務: 各區的起點 (圓點) -> 停靠站, 像素座標與航向 (世界座標, rad). 停靠方向朝西 (π), 車頭朝欄杆.
# 停靠點 x 取 686: 欄杆在 673, 車長 0.508 m (半長 8.5 px), 再留約 0.13 m.
DOCK_X = 686
TASKS = {
    'finishing':    ((262, 406), 0.0,          (DOCK_X, 530)),
    'electronics':  ((374, 437), 0.0,          (DOCK_X, 551)),
    'metalworking': ((322, 289), 0.0,          (DOCK_X, 572)),
    'cnc':          ((287, 133), 0.0,          (DOCK_X, 592)),
    'wood':         ((513, 193), math.pi,      (DOCK_X, 612)),
    'clean':        ((690, 120), -math.pi / 2, (DOCK_X, 631)),
    'design':       ((825, 238), math.pi,      (DOCK_X, 648)),
}
GOAL_YAW = math.pi


def yaw4(a):
    """四捨五入到 4 位; dynobench 要求 |yaw| <= π (round(π, 4) = 3.1416 會超過)."""
    return max(-3.1415, min(3.1415, round(a, 4)))


def occupancy(img):
    a = np.asarray(Image.open(img).convert('RGB')).astype(int)
    obs = (a.max(2) - a.min(2)) < SAT
    obs = ndimage.binary_opening(obs, structure=np.ones((OPEN_PX, OPEN_PX)))
    for x0, y0, x1, y1 in CLEAR:
        obs[y0:y1 + 1, x0:x1 + 1] = False
    for x0, y0, x1, y1 in EXTRA_WALLS:
        obs[y0:y1 + 1, x0:x1 + 1] = True
    lab, _ = ndimage.label(~obs)
    inside = lab == lab[SEED[1], SEED[0]]
    return ~inside, a


def boxes(occ):
    """格子佔據圖 (列 = y 由上往下) -> [(r0, c0, r1, c1)] 不重疊的長方形 (含端點)."""
    occ = occ.copy()
    out = []
    H, W = occ.shape
    for r in range(H):
        c = 0
        while c < W:
            if not occ[r, c]:
                c += 1
                continue
            c1 = c
            while c1 + 1 < W and occ[r, c1 + 1]:
                c1 += 1
            r1 = r
            while r1 + 1 < H and occ[r1 + 1, c:c1 + 1].all():
                r1 += 1
            occ[r:r1 + 1, c:c1 + 1] = False
            out.append((r, c, r1, c1))
            c = c1 + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='fab1')
    ap.add_argument('--scale', type=float, default=0.03, help='公尺 / 像素')
    ap.add_argument('--cell', type=int, default=3, help='格子邊長 (像素)')
    ap.add_argument('--png', help='輸出預覽圖')
    args = ap.parse_args()

    obs, rgb = occupancy(args.img)
    ys, xs = np.nonzero(~obs)
    k = args.cell
    x0, y0 = (xs.min() // k - 1) * k, (ys.min() // k - 1) * k          # 裁到可通行範圍 + 一格
    x1, y1 = (xs.max() // k + 2) * k, (ys.max() // k + 2) * k
    sub = obs[y0:y1, x0:x1]
    occ = sub.reshape(sub.shape[0] // k, k, sub.shape[1] // k, k).mean((1, 3)) >= 0.5
    res = k * args.scale
    Hc = occ.shape[0]

    x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))

    def world(px, py):                       # 像素 -> 世界 (左下角為原點)
        return (px - x0) * args.scale, (y1 - py) * args.scale

    obstacles = []
    for r, c, r1, c1 in boxes(occ):
        r, c, r1, c1 = map(int, (r, c, r1, c1))
        cx, cy = (c + c1 + 1) / 2 * res, (Hc - (r + r1 + 1) / 2) * res
        obstacles.append({'type': 'box', 'center': [round(cx, 4), round(cy, 4)],
                          'size': [round((c1 - c + 1) * res, 4), round((r1 - r + 1) * res, 4)]})
    W, H = occ.shape[1] * res, Hc * res

    os.makedirs(args.out, exist_ok=True)
    for t, (s, syaw, g) in TASKS.items():
        sx, sy = world(*s)
        gx, gy = world(*g)
        env = {'name': f'jackal-{args.name}_{t}',
               'environment': {'min': [0.0, 0.0], 'max': [round(W, 4), round(H, 4)], 'obstacles': obstacles},
               'robots': [{'type': 'jackal', 'start': [round(sx, 4), round(sy, 4), yaw4(syaw), 0.0, 0.0],
                           'goal': [round(gx, 4), round(gy, 4), yaw4(GOAL_YAW), 0.0, 0.0]}]}
        with open(f'{args.out}/{args.name}_{t}.yaml', 'w') as f:
            f.write(f'# {os.path.basename(args.img)}: {args.scale} m/px (由門寬估計), 格子 {res:.2f} m, '
                    f'{len(obstacles)} 個方塊; 任務 {t} -> 停靠站\n')
            yaml.safe_dump(env, f, default_flow_style=None, sort_keys=False)
    print(f'{W:.2f} x {H:.2f} m, 格子 {res:.2f} m ({occ.shape[1]} x {Hc}), 障礙格 {occ.mean():.1%}, '
          f'{len(obstacles)} 個方塊, {len(TASKS)} 條任務 -> {args.out}')

    if args.png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        fig, ax = plt.subplots(figsize=(W / 2.2, H / 2.2))
        ax.imshow(rgb[y0:y1, x0:x1], extent=(0, W, 0, H), alpha=0.45)
        for o in obstacles:
            (cx, cy), (sx, sy) = o['center'], o['size']
            ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fc='k', alpha=0.55, lw=0))
        for t, (s, syaw, g) in TASKS.items():
            sx, sy = world(*s)
            gx, gy = world(*g)
            ax.arrow(sx, sy, 0.6 * math.cos(syaw), 0.6 * math.sin(syaw), width=0.08, color='tab:green')
            ax.arrow(gx, gy, 0.4 * math.cos(GOAL_YAW), 0.4 * math.sin(GOAL_YAW), width=0.06, color='tab:red')
            ax.text(sx, sy + 0.3, t, fontsize=8, color='tab:green')
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.set_aspect('equal')
        fig.savefig(args.png, dpi=110, bbox_inches='tight')


if __name__ == '__main__':
    main()
