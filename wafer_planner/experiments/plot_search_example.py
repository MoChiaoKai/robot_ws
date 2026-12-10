#!/usr/bin/env python3
"""
用一張圖講解 GPU db-A* (--loop device) 的整個搜尋: 跑一次 gpu_dbastar (環境變數 GDB_ROUNDS 記下每輪的計數、
取出的節點、第 0 輪每條候選的結果、所有節點), 畫兩張圖:
  左: 第 0 輪 (展開起點) — 接得上的候選基元: 撞到 / 沒撞但和別條太近 (去重) / 插入
  右: 整個搜尋 — 節點依「第幾輪新增」上色, 被展開的節點加框, 粗略解
並把每輪的計數寫成表.
預設設定 = 平移 δ0.6 N8000 (--preset cpu --batch 32 --delta 0.6, roadmap 啟發函數), 地圖 barn200.
輸出: results/analysis/gpu_dbastar/example/<地圖>.png、<地圖>_rounds.md (與跑出來的 json / 軌跡)
用法: python3 plot_search_example.py [--map barn200] [--bin <gpu_dbastar>]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import json
import os
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import yaml

WS = _WS
WP = f'{WS}/wafer_planner'
OUT = f'{WP}/results/analysis/gpu_dbastar/example'
LIB = 'distmatch_quota_d0.6_b0'
N = 8000
INK, MUTED, GRID, BG = '#1f1f1e', '#6b6a63', '#e4e3df', '#fcfcfb'
OBS = '#b9b8b1'
HIT, MERGED, KEPT, PATH = '#e34948', '#a3a29b', '#2a78d6', '#eb6834'
ROUND = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']   # 依輪次由淺到深


def run(bin_path, m):
    lib = f'{WP}/data/primitives/{LIB}/jackal_primitives_{N}_{LIB}.bin'
    env = dict(os.environ, GDB_ROUNDS=f'{OUT}/{m}_rounds.json')
    cmd = [bin_path, '--env_file', f'{WP}/data/envs/barn_test/{m}.yaml', '--motionsFile', lib,
           '--models_base_path', f'{WP}/data/models', '--preset', 'cpu', '--batch', '32', '--delta', '0.6',
           '--heu_map_file', f'{WP}/results/benchmarks/barn_all/heu_maps/{m}.yaml',
           '--outFile', f'{OUT}/{m}_traj.yaml', '--results_file', f'{OUT}/{m}_result.yaml']
    subprocess.run(cmd, env=env, check=True, capture_output=True)
    return lib


def prim_states(lib):
    """基元庫 .bin -> yaml (dynoplan main_primitives mode 11), 快取在輸出資料夾."""
    cache = f'{OUT}/lib_{N}.bin'
    if not os.path.exists(cache + '.p0.yaml'):
        shutil.copy(lib, cache)
        env = dict(os.environ, LD_LIBRARY_PATH=f'{WS}/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:'
                   f'{WS}/third_party/crocoddyl_install/lib:' + os.environ.get('LD_LIBRARY_PATH', ''))
        subprocess.run([f'{WS}/third_party/dynoplan/build/main_primitives', '--dynamics', 'jackal',
                        '--models_base_path', f'{WP}/data/models/', '--mode_gen_id', '11', '--in_file', cache],
                       env=env, check=True, capture_output=True)
    return [np.array(p['states'], float) for p in yaml.load(open(cache + '.p0.yaml'), Loader=yaml.CSafeLoader)]


def draw_map(ax, env):
    e = env['environment']
    for o in e['obstacles']:
        (cx, cy), (sx, sy) = o['center'], o['size']
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=OBS, lw=0))
    ax.set_xlim(e['min'][0], e['max'][0])
    ax.set_ylim(e['min'][1], e['max'][1])
    ax.set_aspect('equal')
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='barn200')
    ap.add_argument('--bin', default=f'{WP}/gpu_planner/cpp_planner/build/gpu_dbastar')
    args = ap.parse_args()
    m = args.map
    os.makedirs(OUT, exist_ok=True)
    lib = run(args.bin, m)
    P = prim_states(lib)
    d = json.load(open(f'{OUT}/{m}_rounds.json'))
    env = yaml.safe_load(open(f'{WP}/data/envs/barn_test/{m}.yaml'))
    traj = np.array(yaml.load(open(f'{OUT}/{m}_traj.yaml'), Loader=yaml.CSafeLoader)['states'], float)
    nodes = np.array(d['nodes'], float)
    R = d['rounds']
    start, goal = env['robots'][0]['start'], env['robots'][0]['goal']

    plt.rcParams['font.family'] = 'Noto Sans CJK JP'
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 6.6), facecolor=BG)

    # 左: 第 0 輪
    draw_map(a0, env)
    e0 = d['e0']
    sx, sy = nodes[0, 0], nodes[0, 1]
    groups = [('撞到 / 出界（整條畫出，撞到的位置沒記）', HIT, 0.35, [e for e in e0 if not e[1]]),
              ('沒撞，但和先插入的太近（去重）', MERGED, 0.9, [e for e in e0 if e[1] and not e[3]]),
              ('插入，成為新節點', KEPT, 0.9, [e for e in e0 if e[3]])]
    for name, c, al, es in groups:
        for i, e in enumerate(es):
            st = P[e[0]]
            a0.plot(sx + st[:, 0], sy + st[:, 1], color=c, lw=1.0, alpha=al, label=f'{name}（{len(es)} 條）' if i == 0 else None)
            if e[1]:   # 撞到的沒有算終點, 只畫整條基元
                a0.plot(e[4], e[5], 'o', color=c, ms=3, alpha=al)
    a0.plot(sx, sy, marker='^', color=INK, ms=10, ls='none', label='起點')
    a0.set_xlim(sx - 0.35, sx + 2.0)
    a0.set_ylim(sy - 1.2, sy + 1.2)
    a0.set_title(f'第 0 輪：展開起點\n{N} 條基元 → 速度、朝向接得上 {len(e0)} 條 → 沒撞 {R[0]["free"]} 條 → 插入 {R[0]["new"]} 個',
                 color=INK, fontsize=11, loc='left')
    a0.legend(frameon=False, fontsize=8.5, loc='lower right', labelcolor=INK)

    # 右: 整個搜尋
    draw_map(a1, env)
    bounds = [r['nodes'] for r in R] + [len(nodes)]
    for r in range(len(R)):
        lo, hi = (0, 1) if r == 0 else (bounds[r], bounds[r + 1])
        if r == 0:
            lo, hi = 1, bounds[1]   # 第 0 輪新增的 (節點 0 是起點)
        if hi <= lo:
            continue
        c = ROUND[min(r, len(ROUND) - 1)]
        a1.plot(nodes[lo:hi, 0], nodes[lo:hi, 1], 'o', color=c, ms=2.6, mec='none',
                label=f'第 {r} 輪新增（{hi - lo} 個）')
    popped = sorted({i for r in R for i in r['pop']})
    a1.plot(nodes[popped, 0], nodes[popped, 1], 'o', mfc='none', mec=INK, mew=0.7, ms=5,
            label=f'被展開過（{len(popped)} 個）')
    a1.plot(traj[:, 0], traj[:, 1], color=PATH, lw=2.6, label=f'粗略解（{len(traj) - 1} 步 = {(len(traj) - 1) * 0.1:.1f} s）')
    a1.plot(start[0], start[1], marker='^', color=INK, ms=11, ls='none')
    a1.plot(goal[0], goal[1], marker='*', color=INK, ms=15, ls='none')
    a1.set_title(f'整個搜尋：{len(R) - 1} 輪展開 + 第 {len(R) - 1} 輪取出時到終點\n共 {len(nodes)} 個節點，'
                 f'展開 {sum(r["popped"] for r in R)} 次', color=INK, fontsize=11, loc='left')
    a1.legend(frameon=False, fontsize=8, loc='upper left', labelcolor=INK, markerscale=1.6)
    fig.tight_layout()
    fig.savefig(f'{OUT}/{m}.png', dpi=150)

    # 每輪計數
    rows = ['| 輪 | 開始時節點數 | 取出 | 接得上的候選 | 沒撞 | 插入 | 更新新節點 | 更新舊節點（提案） | 決定插入回合 | 到終點 |',
            '|---|---|---|---|---|---|---|---|---|---|']
    for i, r in enumerate(R):
        rows.append(f'| {i} | {r["nodes"]} | {r["popped"]} | {r["cand_pre"]} | {r["free"]} | {r["new"]} | {r["upd_new"]} | '
                    f'{r["upd_old"]}（{r["props"]}） | {r["passes"]} | {"第 %d 個" % r["goal"] if r["goal"] >= 0 else ""} |')
    open(f'{OUT}/{m}_rounds.md', 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))
    print(f'{OUT}/{m}.png')


if __name__ == '__main__':
    main()
