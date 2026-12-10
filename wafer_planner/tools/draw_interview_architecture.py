#!/usr/bin/env python3
"""面試用架構圖（依原本投影片的版面，固定座標繪製）。
輸出 wafer_planner/docs/interview_architecture.png
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = f'{_WS}/wafer_planner/docs/interview_architecture.png'
BLUE, ORANGE, RED, GREEN, GRAY = '#3a6fb0', '#c75000', '#f06a6a', '#2e8b57', '#a9b8cc'
CONTRIB = '#c0392b'
plt.rcParams['font.family'] = 'DejaVu Sans'

fig, ax = plt.subplots(figsize=(20, 15.5))
ax.set_xlim(0, 20); ax.set_ylim(-0.6, 15.6); ax.axis('off')


def box(x, y, w, h, text, ec=GRAY, lw=1.6, fs=17):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc='white', ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, linespacing=1.5)
    return (x, y, w, h)


def frame(x, y, w, h, title, color, dashed=False, fs=19, bold=False, title_inside=True):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=2.2 if dashed else 1.6,
                           ls=(0, (6, 4)) if dashed else '-'))
    ty = y + h - 0.32 if title_inside else y + h + 0.05
    ax.text(x + w / 2, ty, title, ha='center', va='center', fontsize=fs, color=color,
            fontweight='bold' if bold else 'normal',
            bbox=dict(fc='white', ec='none', pad=1) if dashed else None)


def arrow(x1, y1, x2, y2, color=BLUE, lw=2.2, ls='-', text=None, tx=0, ty=0, fs=15):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls, mutation_scale=22,
                                shrinkA=0, shrinkB=0))
    if text:
        ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, fontsize=fs, color=color,
                ha='center', va='center', bbox=dict(fc='white', ec='none', pad=2))


def line(xs, ys, color=BLUE, lw=2.2, ls='-'):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle='round')


# ---------------- 離線建庫
frame(4.2, 13.25, 15.4, 2.1, 'Offline Library Construction (CPU)', '#888888', dashed=True, fs=18)
b_exp = box(4.6, 13.45, 4.4, 1.15, 'Planning Experience\n(training maps)')
b_gen = box(9.6, 13.45, 4.4, 1.15, 'Distribution-Matched\nPrimitive Generation', ec=CONTRIB, lw=2.6)
b_bin = box(14.6, 13.45, 4.6, 1.15, 'Warp-Aware\n(v, ω) Binning', ec=CONTRIB, lw=2.6)
arrow(9.0, 14.02, 9.6, 14.02); arrow(14.0, 14.02, 14.6, 14.02)

# ---------------- 第一列：任務與 GPU 記憶體
b_task = box(0.8, 10.95, 5.0, 1.25, 'Task (CPU)\nmap · start · goal')
frame(7.4, 10.6, 5.4, 2.1, 'CUDA Global Memory', ORANGE, dashed=True, bold=True, title_inside=False)
b_prim = box(7.6, 10.95, 5.0, 1.25, 'Binned\nMotion Primitives')
frame(14.2, 10.6, 5.4, 2.1, 'CUDA Texture Memory', ORANGE, dashed=True, bold=True, title_inside=False)
b_sdf = box(14.4, 10.95, 5.0, 1.25, 'Signed\nDistance Field')
line([16.9, 16.9, 7.0, 7.0], [13.45, 13.0, 13.0, 11.57], color=ORANGE)   # binning -> primitives (從左側進入)
arrow(7.0, 11.57, 7.6, 11.57, color=ORANGE)

# ---------------- VRAM 執行迴圈
frame(0.4, 2.55, 19.2, 7.55, 'Execution Loop in VRAM', RED, dashed=True, fs=21, bold=True)
arrow(3.3, 10.95, 3.3, 9.3)                                           # task -> search
line([10.1, 10.1], [10.95, 10.35], color=ORANGE)
line([16.9, 16.9], [10.95, 10.35], color=ORANGE)
line([10.1, 16.9], [10.35, 10.35], color=ORANGE)
arrow(13.5, 10.35, 13.5, 9.3, color=ORANGE)                           # memory -> search

# 搜尋
frame(0.7, 6.15, 18.6, 3.15, 'Global Kinodynamic Search', '#1f6fd1', fs=20)
xs = [1.0, 5.65, 10.3, 14.95]
names = ['Parallel Node\nExpansion', 'Pre-Collision\nTop-K Selection',
         'Lipschitz SDF\nCollision Check', 'Duplicate Pruning\natomicMin']
for x, n in zip(xs, names):
    box(x, 7.15, 4.05, 1.4, n)
for i in range(3):
    arrow(xs[i] + 4.05, 7.85, xs[i + 1], 7.85)
line([17.0, 17.0, 3.0], [7.15, 6.55, 6.55])
arrow(3.0, 6.55, 3.0, 7.15)
ax.text(10.0, 6.55, 'Iteration Loop', fontsize=17, ha='center', va='center',
        bbox=dict(fc='white', ec='none', pad=3))

arrow(10.0, 6.15, 10.0, 5.95)                                         # search -> MPPI

# MPPI
frame(0.7, 2.8, 18.6, 3.15, 'Jerk-Controlled MPPI', '#1f6fd1', fs=20)
names = ['Nominal Trajectory\nSeeding', 'Parallel Rollouts\n+ Safety Filter',
         'Optimal Control\nSynthesis', 'Terminal Controller\n(stop & align)']
for x, n in zip(xs, names):
    box(x, 3.8, 4.05, 1.4, n)
for i in range(3):
    arrow(xs[i] + 4.05, 4.5, xs[i + 1], 4.5)
line([12.3, 12.3, 7.7], [3.8, 3.2, 3.2])
arrow(7.7, 3.2, 7.7, 3.8)
ax.text(10.0, 3.2, 'Receding Horizon', fontsize=17, ha='center', va='center',
        bbox=dict(fc='white', ec='none', pad=3))

# ---------------- 輸出
arrow(10.0, 2.55, 10.0, 1.95)
box(7.5, 0.7, 5.0, 1.25, 'Continuous Collision\nVerification', ec=GREEN, lw=2)
box(14.4, 0.7, 5.0, 1.25, 'Control Output (CPU)', ec=GREEN, lw=2)
arrow(12.5, 1.32, 14.4, 1.32, text='pass', ty=0.35)
line([7.5, 2.6], [1.32, 1.32], color='#999999', ls='--')
arrow(2.6, 1.32, 2.6, 2.8, color='#999999', ls='--')
ax.text(5.05, 0.95, 'fail: enlarge margin & retry', fontsize=14, color='#777777', ha='center')

# 圖例
ax.add_patch(Rectangle((0.8, -0.35), 0.5, 0.3, fc='white', ec=CONTRIB, lw=2.6))
ax.text(1.45, -0.2, 'Contribution', fontsize=14, va='center')

plt.savefig(OUT, dpi=150, bbox_inches='tight', facecolor='white')
print('saved', OUT)
