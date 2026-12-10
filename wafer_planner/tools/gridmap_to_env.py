#!/usr/bin/env python3
"""
把公開格點地圖 (MovingAI .map、ROS 佔據地圖) 轉成 dynobench 環境 yaml, 並產生「停靠點到停靠點」的任務.
原始地圖在 data/maps_raw/ (來源與授權見那裡的 README).

每張輸出地圖 (MAPS) 由一個原始地圖 + 比例尺 + 裁窗決定, 並指定是訓練圖還是測試圖 (以原始地圖切開, 測試圖不產生基元):
  MovingAI: '.' 可通行, 其他字元 (@ T O W S) 都算障礙物; 一格 SCALE 公尺 (格子本身沒有尺寸, 這是我們選的).
  ROS:      trinary: 佔據機率 p = (255 - 像素) / 255 (negate = 0) > occupied_thresh 才是障礙物, < free_thresh 才是可通行,
            中間 (未知) 也當障礙物. 先 closing 補牆上掃描的小缺口.
處理: 原始格子 -> 細格 CELL (0.1 m, MovingAI 放大、ROS 用 max-pool 縮小, 只要有一點障礙就算) -> 只留和種子點相連
     (最大) 的自由空間 -> 四周加一圈 0.2 m 的牆 (dynoplan 的地圖邊界只限制車體中心) -> 合併成方塊 (沿用 floorplan_to_env.boxes).

任務 (每張圖 N_GOALS 個終點 × N_STARTS 個起點):
  起點和終點都是「停靠姿態」: 車頭朝向最近的障礙物平面 (機台 / 貨架 / 牆), 車體中心離它 DOCK_D 公尺
  (車頭離它約 0.25-0.4 m), 兩側 ±0.25 m 也要是同一個平面 (不是轉角). 晶圓廠就是 load port 到 load port.
  起終點直線距離 >= MIN_DIST, 而且在「到障礙物 >= 0.3 m」的同一個連通區域 (車子過得去).
  航向在軸向 10° 內就對齊軸向; 寫檔前夾到 |yaw| <= 3.1415 (dynobench 的距離檢查要求 |yaw| <= π).

輸出: data/envs/fabmaps/<split>/fm_<圖>_g<i>s<j>.yaml, 同資料夾 tasks.csv / maps.txt, 預覽圖 previews/<圖>.png.
用法: python3 gridmap_to_env.py [--only wh1a depot] [--png]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import csv
import math
import os
import sys

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floorplan_to_env import boxes, yaw4  # noqa: E402

WP = f'{_WS}/wafer_planner'
RAW = f'{WP}/data/maps_raw'
OUT = f'{WP}/data/envs/fabmaps'
CELL = 0.1                       # 障礙物細格 (m)
BORDER = 2                       # 四周加的牆 (細格數)
DOCK_D = (0.45, 0.65)            # 停靠時車體中心到最近障礙物的距離 (m); 車體外接圓半徑 0.333; 1 m 走道中心 = 0.5
REACH_R = 0.3                    # 連通性: 到障礙物 >= 0.3 m 的區域
MIN_DIST = 8.0
N_GOALS, N_STARTS = 2, 4

# 名稱: (原始檔, 比例尺 m/格 或 None (ROS 自帶), 裁窗 (x0, y0, w, h) 原始格子 / 像素, 左上角為原點, None = 整張; 分組)
# MovingAI warehouse: 貨架 10×2 格; -2-1 走道 1 格 (= 1 m), -2-2 走道 2 格 (= 2 m). room: 牆 1 格, 門 1 格.
# 切法: 訓練 = warehouse-10-20-10-2-1、warehouse-20-40-10-2-2、room-64-64-8、nav2 depot;
#       測試 = warehouse-10-20-10-2-2、warehouse-20-40-10-2-1、room-64-64-16、nav2 warehouse、AWS small warehouse (+ fab1)
MAPS = {
    'wh1a':   ('movingai/warehouse-10-20-10-2-1.map', 1.0, (10, 0, 32, 24), 'train'),
    'wh1b':   ('movingai/warehouse-10-20-10-2-1.map', 1.0, (60, 20, 32, 24), 'train'),
    'wh1c':   ('movingai/warehouse-10-20-10-2-1.map', 1.0, (120, 35, 36, 28), 'train'),
    'wh4a':   ('movingai/warehouse-20-40-10-2-2.map', 1.0, (35, 0, 32, 24), 'train'),
    'wh4b':   ('movingai/warehouse-20-40-10-2-2.map', 1.0, (150, 70, 32, 24), 'train'),
    'room8a': ('movingai/room-64-64-8.map', 1.0, (0, 0, 32, 32), 'train'),
    'room8b': ('movingai/room-64-64-8.map', 1.0, (32, 32, 32, 32), 'train'),
    'depot':  ('ros/depot.yaml', None, None, 'train'),
    'wh2a':   ('movingai/warehouse-10-20-10-2-2.map', 1.0, (10, 0, 32, 24), 'test'),
    'wh2b':   ('movingai/warehouse-10-20-10-2-2.map', 1.0, (80, 40, 32, 24), 'test'),
    'wh3a':   ('movingai/warehouse-20-40-10-2-1.map', 1.0, (35, 50, 32, 24), 'test'),
    'wh3b':   ('movingai/warehouse-20-40-10-2-1.map', 1.0, (150, 20, 32, 24), 'test'),
    'room16': ('movingai/room-64-64-16.map', 1.0, (8, 0, 40, 32), 'test'),
    'navwh':  ('ros/warehouse.yaml', None, (0, 674, 1006, 1000), 'test'),     # 下半部 30 × 30 m (三排長貨架)
    'aws':    ('ros/aws_small_warehouse.yaml', None, None, 'test'),
}
ROS_IMG = {'aws_small_warehouse.yaml': 'aws_small_warehouse.png'}   # yaml 裡寫的是原檔名
# AWS 的貨架在雷射地圖上只剩一段段的腳架 (中間有 0.5-1 m 的空隙, 車子其實過不去): 沿垂直方向 closing 1.5 m 連起來
CLOSE_V = {'aws': 15}


# ---------------------------------------------------------------- 讀地圖 -> 細格佔據 (列 = y 由上往下)
def load_movingai(path, scale, crop):
    L = open(path).read().split('\n')
    h, w = int(L[1].split()[1]), int(L[2].split()[1])
    g = np.array([[c != '.' for c in r[:w]] for r in L[4:4 + h]])
    if crop:
        x0, y0, cw, ch = crop
        g = g[y0:y0 + ch, x0:x0 + cw]
    k = int(round(scale / CELL))
    return np.kron(g, np.ones((k, k), bool))


def load_ros(path, crop):
    meta = yaml.safe_load(open(path))
    img = f'{os.path.dirname(path)}/{ROS_IMG.get(os.path.basename(path), meta["image"])}'
    a = np.asarray(Image.open(img).convert('L')).astype(float)
    p = a / 255.0 if meta.get('negate', 0) else (255.0 - a) / 255.0
    occ = ~(p < meta['free_thresh'])                      # 佔據 + 未知 都當障礙物
    res = float(meta['resolution'])
    if crop:
        x0, y0, cw, ch = crop
        occ = occ[y0:y0 + ch, x0:x0 + cw]
    occ = ndimage.binary_closing(occ, np.ones((3, 3), bool), border_value=0) | occ   # 補掃描牆的 1 px 缺口
    k = CELL / res                                        # 每個細格涵蓋幾個像素
    H, W = int(occ.shape[0] / k), int(occ.shape[1] / k)
    out = np.zeros((H, W), bool)
    for r in range(H):                                     # max-pool (細格內只要有障礙就算)
        r0, r1 = int(r * k), max(int((r + 1) * k), int(r * k) + 1)
        out[r] = np.add.reduceat(occ[r0:r1].any(0), np.minimum((np.arange(W) * k).astype(int), occ.shape[1] - 1))[:W] > 0
    return ndimage.binary_closing(out, np.ones((3, 3), bool), border_value=0) | out   # 再補 ≤ 0.2 m 的缺口


def clean(occ):
    """只留最大的自由連通區域, 其他 (封閉的小空間、牆外) 都當障礙物; 四周加牆."""
    lab, n = ndimage.label(~occ)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        occ = lab != (1 + int(np.argmax(sizes)))
    return np.pad(occ, BORDER, constant_values=True)


# ---------------------------------------------------------------- 停靠姿態
def box_dist(P, B):
    """點 P (n, 2) 到方塊 B (m, 4: cx cy hx hy) 的精確距離與最近點."""
    dx = np.abs(P[:, None, 0] - B[None, :, 0]) - B[None, :, 2]
    dy = np.abs(P[:, None, 1] - B[None, :, 1]) - B[None, :, 3]
    d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
    k = d.argmin(1)
    b = B[k]
    q = np.c_[np.clip(P[:, 0], b[:, 0] - b[:, 2], b[:, 0] + b[:, 2]), np.clip(P[:, 1], b[:, 1] - b[:, 3], b[:, 1] + b[:, 3])]
    return d.min(1), q


def dock_poses(occ, B, rng, n_try=6000):
    """回傳 (n, 3) 停靠姿態 (x, y, yaw) 與它們的連通區域編號."""
    Hc = occ.shape[0]
    d = ndimage.distance_transform_edt(~occ) * CELL - CELL / 2        # 細格中心到障礙格邊的近似距離
    lab, _ = ndimage.label(d >= REACH_R)
    rr, cc = np.nonzero((d >= DOCK_D[0] - 0.1) & (d <= DOCK_D[1] + 0.1))
    pick = rng.choice(len(rr), size=min(n_try, len(rr)), replace=False)
    rr, cc = rr[pick], cc[pick]
    P = np.c_[(cc + 0.5) * CELL, (Hc - rr - 0.5) * CELL] + rng.uniform(-CELL / 2, CELL / 2, (len(rr), 2))
    dist, q = box_dist(P, B)
    ok = (dist >= DOCK_D[0]) & (dist <= DOCK_D[1])
    yaw = np.arctan2(q[:, 1] - P[:, 1], q[:, 0] - P[:, 0])
    snap = np.round(yaw / (np.pi / 2)) * (np.pi / 2)
    yaw = np.where(np.abs(yaw - snap) < math.radians(10), snap, yaw)
    for s in (-0.25, 0.25):                                           # 兩側也要面對同一個平面
        Q = P + s * np.c_[-np.sin(yaw), np.cos(yaw)]
        dq, qq = box_dist(Q, B)
        along = np.einsum('ij,ij->i', qq - Q, np.c_[np.cos(yaw), np.sin(yaw)])     # 最近點在車頭方向
        ok &= (np.abs(dq - dist) < 0.08) & (along > 0.9 * dq)
    P, yaw = P[ok], yaw[ok]
    comp = lab[np.clip((Hc - P[:, 1] / CELL).astype(int), 0, Hc - 1), np.clip((P[:, 0] / CELL).astype(int), 0, occ.shape[1] - 1)]
    return np.c_[P, yaw], comp


def pick_tasks(D, comp, rng):
    """N_GOALS 個終點 (彼此相距 >= MIN_DIST) × N_STARTS 個起點 (離終點 >= MIN_DIST, 起點彼此 >= 2 m)."""
    main = np.bincount(comp[comp > 0]).argmax()
    idx = np.nonzero(comp == main)[0]
    rng.shuffle(idx)
    goals = []
    for i in idx:
        if all(np.hypot(*(D[i, :2] - D[g, :2])) >= MIN_DIST for g in goals):
            goals.append(i)
        if len(goals) == N_GOALS:
            break
    tasks = []
    for gi, g in enumerate(goals):
        starts = []
        for i in idx:
            if np.hypot(*(D[i, :2] - D[g, :2])) >= MIN_DIST and all(np.hypot(*(D[i, :2] - D[s, :2])) >= 2.0 for s in starts):
                starts.append(i)
            if len(starts) == N_STARTS:
                break
        tasks += [(gi, si, D[s], D[g]) for si, s in enumerate(starts)]
    return tasks


# ---------------------------------------------------------------- 主程式
def build(name, spec, png):
    src, scale, crop, split = spec
    path = f'{RAW}/{src}'
    occ = load_movingai(path, scale, crop) if src.endswith('.map') else load_ros(path, crop)
    if name in CLOSE_V:
        occ = ndimage.binary_closing(occ, np.ones((CLOSE_V[name], 1), bool), border_value=0) | occ
    occ = clean(occ)
    Hc, Wc = occ.shape
    obstacles, B = [], []
    for r, c, r1, c1 in boxes(occ):
        r, c, r1, c1 = map(int, (r, c, r1, c1))
        cx, cy = (c + c1 + 1) / 2 * CELL, (Hc - (r + r1 + 1) / 2) * CELL
        sx, sy = (c1 - c + 1) * CELL, (r1 - r + 1) * CELL
        obstacles.append({'type': 'box', 'center': [round(cx, 4), round(cy, 4)], 'size': [round(sx, 4), round(sy, 4)]})
        B.append((cx, cy, sx / 2, sy / 2))
    B = np.array(B)
    W, H = Wc * CELL, Hc * CELL
    rng = np.random.default_rng(sum(map(ord, name)))                  # 固定種子 (每張圖不同)
    D, comp = dock_poses(occ, B, rng)
    tasks = pick_tasks(D, comp, rng)
    od = f'{OUT}/{split}'
    os.makedirs(od, exist_ok=True)
    rows = []
    for gi, si, s, g in tasks:
        tn = f'fm_{name}_g{gi}s{si}'
        env = {'name': f'jackal-{tn}',
               'environment': {'min': [0.0, 0.0], 'max': [round(W, 4), round(H, 4)], 'obstacles': obstacles},
               'robots': [{'type': 'jackal', 'start': [round(float(s[0]), 4), round(float(s[1]), 4), yaw4(float(s[2])), 0.0, 0.0],
                           'goal': [round(float(g[0]), 4), round(float(g[1]), 4), yaw4(float(g[2])), 0.0, 0.0]}]}
        with open(f'{od}/{tn}.yaml', 'w') as f:
            f.write(f'# {src} 比例 {scale or "ROS"} 裁窗 {crop}; 細格 {CELL} m, {len(obstacles)} 個方塊; 停靠點 -> 停靠點\n')
            yaml.safe_dump(env, f, default_flow_style=None, sort_keys=False)
        rows.append(dict(task=tn, map=name, split=split, src=src, goal=gi, start=si,
                         dist_m=round(float(np.hypot(*(s[:2] - g[:2]))), 2), W=round(W, 2), H=round(H, 2),
                         n_boxes=len(obstacles)))
    print(f'{name:7s} {split:5s} {W:5.1f} x {H:5.1f} m  {len(obstacles):4d} 方塊  停靠候選 {len(D):4d}  任務 {len(rows)}', flush=True)
    if png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        os.makedirs(f'{OUT}/previews', exist_ok=True)
        fig, ax = plt.subplots(figsize=(max(4, W / 3), max(3, H / 3)))
        ax.imshow(~occ, cmap='gray', extent=(0, W, 0, H), vmin=0, vmax=1)
        ax.plot(D[:, 0], D[:, 1], '.', ms=1, color='tab:gray')
        for gi, si, s, g in tasks:
            ax.arrow(s[0], s[1], 0.5 * math.cos(s[2]), 0.5 * math.sin(s[2]), width=0.1, color='tab:green')
            ax.arrow(g[0], g[1], 0.5 * math.cos(g[2]), 0.5 * math.sin(g[2]), width=0.12, color='tab:red')
            ax.text(s[0], s[1] + 0.4, f'g{gi}s{si}', fontsize=6, color='tab:green')
            ax.text(g[0], g[1] - 0.8, f'g{gi}', fontsize=8, color='tab:red')
        ax.set_title(f'{name} ({split}) {src}', fontsize=8)
        fig.savefig(f'{OUT}/previews/{name}.png', dpi=80, bbox_inches='tight')
        plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='+')
    ap.add_argument('--png', action='store_true')
    args = ap.parse_args()
    rows = []
    for name, spec in MAPS.items():
        if args.only and name not in args.only:
            continue
        rows += build(name, spec, args.png)
    if args.only:
        return
    for split in ('train', 'test'):
        R = [r for r in rows if r['split'] == split]
        with open(f'{OUT}/{split}/tasks.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(R[0]))
            w.writeheader()
            w.writerows(R)
        with open(f'{OUT}/{split}/maps.txt', 'w') as f:
            f.write('\n'.join(r['task'] for r in R) + '\n')
        print(f'{split}: {len(R)} 條任務')


if __name__ == '__main__':
    main()
