#!/usr/bin/env python3
"""
Generate comprehensive high-resolution trajectory comparison plots for BARN0 and BARN4.
Comparing:
  - Long  (10,000)
  - Mixed (10,000)
  - Short (10,000)
Both GPU DB-A* and CPU DB-A*
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import os
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PatchCollection

ROBOT_L = 0.508
ROBOT_W = 0.430

def load_yaml(path):
    if not os.path.exists(path):
        print(f"Warning: {path} not found")
        return None
    with open(path) as f:
        return yaml.safe_load(f)

def get_robot_polygon(x, y, yaw):
    hl = ROBOT_L / 2.0
    hw = ROBOT_W / 2.0
    corners = np.array([
        [ hl,  hw],
        [-hl,  hw],
        [-hl, -hw],
        [ hl, -hw]
    ])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    rot = np.dot(corners, R.T)
    rot[:, 0] += x
    rot[:, 1] += y
    return rot

def draw_env(ax, env_data):
    env = env_data.get('environment', {})
    min_b = env.get('min', [-5, 0])
    max_b = env.get('max', [1, 11])
    ax.set_xlim(min_b[0] - 0.2, max_b[0] + 0.2)
    ax.set_ylim(min_b[1] - 0.2, max_b[1] + 0.2)
    ax.set_aspect('equal')
    ax.set_facecolor('#F8F9FA')

    obs_patches = []
    for obs in env.get('obstacles', []):
        if obs.get('type') == 'box':
            c = obs.get('center', [0, 0])
            s = obs.get('size', [0.15, 0.15])
            rect = patches.Rectangle(
                (c[0] - s[0] / 2.0, c[1] - s[1] / 2.0),
                s[0], s[1],
                edgecolor='#2B2D42', facecolor='#4A4E69', alpha=0.9
            )
            obs_patches.append(rect)
    if obs_patches:
        ax.add_collection(PatchCollection(obs_patches, match_original=True, zorder=2))

def draw_footprints(ax, states, num_fp=7, color='#1D3557', alpha=0.25):
    if len(states) == 0:
        return
    step = max(1, len(states) // num_fp)
    for idx in range(0, len(states), step):
        st = states[idx]
        poly = patches.Polygon(get_robot_polygon(st[0], st[1], st[2]),
                               closed=True, facecolor=color, edgecolor=color,
                               alpha=alpha, zorder=3)
        ax.add_patch(poly)

def plot_barn4_comparison(output_path):
    env_path = f'{_WS}/third_party/dynoplan/dynobench/envs/jackal/barn4.yaml'
    env_data = load_yaml(env_path)
    
    # Load GPU trajectories
    gpu_long  = load_yaml(f'{_WS}/visualizations/gpu_barn4_long_traj.yaml')
    gpu_mixed = load_yaml(f'{_WS}/visualizations/gpu_barn4_mixed_traj.yaml')
    gpu_short = load_yaml(f'{_WS}/visualizations/gpu_barn4_short_traj.yaml')

    # Load CPU trajectories
    cpu_long  = load_yaml(f'{_WS}/third_party/dynoplan/dynobench/result/Anytime_300_long/barn4/jackal_primitives_10000_long_barn4_trajectory.yaml')
    cpu_mixed = load_yaml(f'{_WS}/third_party/dynoplan/dynobench/result/Anytime_300_mixed/barn4/jackal_primitives_10000_mixed_barn4_trajectory.yaml')
    cpu_short = load_yaml(f'{_WS}/third_party/dynoplan/dynobench/result/Anytime_300_short/barn4/jackal_primitives_10000_short_barn4_trajectory.yaml')

    fig, axes = plt.subplots(1, 4, figsize=(22, 6.5), dpi=200)

    start_pt = [0.075, 1.275]
    goal_pt  = [4.425, 2.175]

    configs = [
        ("Long (10,000 Primitives)", gpu_long,
         "GPU: 3 steps (1.72s, cost 7.16)", '#E63946'),
        ("Mixed (10,000 Primitives)", gpu_mixed,
         "GPU: 4 steps (2.22s, cost 6.87)", '#2A9D8F'),
        ("Short (10,000 Primitives)", gpu_short,
         "GPU: 21 steps (11.21s, cost 9.81)", '#9B5DE5'),
    ]

    for ax_idx in range(3):
        ax = axes[ax_idx]
        title, gpu_t, subtitle, col_gpu = configs[ax_idx]
        draw_env(ax, env_data)

        # Plot GPU trajectory
        if gpu_t and 'states' in gpu_t:
            st = np.array(gpu_t['states'])
            ax.plot(st[:, 0], st[:, 1], color=col_gpu, linestyle='-', linewidth=2.8,
                    label=title.split()[0], zorder=5)
            draw_footprints(ax, st, num_fp=6, color=col_gpu, alpha=0.3)

        # Start / Goal
        ax.plot(start_pt[0], start_pt[1], 'o', color='#06D6A0', markersize=10, label='Start', zorder=6)
        ax.plot(goal_pt[0], goal_pt[1], '*', color='#FFD166', markersize=14, label='Goal', zorder=6)

        ax.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight='bold', pad=8)
        ax.set_xlabel('X [m]', fontsize=10)
        ax.set_ylabel('Y [m]', fontsize=10)
        ax.legend(loc='lower right', framealpha=0.9, fontsize=9)
        ax.grid(True, linestyle=':', alpha=0.5)

    # Panel 4: All 3 GPU Strategies Overlay
    ax = axes[3]
    draw_env(ax, env_data)
    if gpu_long and 'states' in gpu_long:
        st = np.array(gpu_long['states'])
        ax.plot(st[:, 0], st[:, 1], color='#E63946', linewidth=2.6, label='Long (3 steps)', zorder=5)
    if gpu_mixed and 'states' in gpu_mixed:
        st = np.array(gpu_mixed['states'])
        ax.plot(st[:, 0], st[:, 1], color='#2A9D8F', linewidth=2.6, label='Mixed (4 steps)', zorder=5)
    if gpu_short and 'states' in gpu_short:
        st = np.array(gpu_short['states'])
        ax.plot(st[:, 0], st[:, 1], color='#9B5DE5', linewidth=2.6, label='Short (21 steps)', zorder=5)

    ax.plot(start_pt[0], start_pt[1], 'o', color='#06D6A0', markersize=10, label='Start', zorder=6)
    ax.plot(goal_pt[0], goal_pt[1], '*', color='#FFD166', markersize=14, label='Goal', zorder=6)
    ax.set_title("GPU Strategies Overlay (BARN4)\nLong vs Mixed vs Short", fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel('X [m]', fontsize=10)
    ax.set_ylabel('Y [m]', fontsize=10)
    ax.legend(loc='lower right', framealpha=0.9, fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.5)

    plt.suptitle("BARN4 Benchmark (134 Obstacles, 4.5m x 4.5m) - 10,000 Motion Primitives Trajectory Comparison",
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=200)
    plt.close()
    print(f"Generated BARN4 plot: {output_path}")

def plot_barn0_comparison(output_path):
    env_path = f'{_WS}/third_party/dynoplan/dynobench/envs/jackal/barn0.yaml'
    env_data = load_yaml(env_path)

    gpu_long  = load_yaml(f'{_WS}/visualizations/gpu_barn0_long_traj.yaml')
    gpu_mixed = load_yaml(f'{_WS}/visualizations/gpu_barn0_mixed_traj.yaml')
    gpu_short = load_yaml(f'{_WS}/visualizations/gpu_barn0_short_traj.yaml')

    fig, axes = plt.subplots(1, 4, figsize=(22, 6.5), dpi=200)
    start_pt = [0.075, 0.525]
    goal_pt  = [4.425, 1.725]

    configs = [
        ("Long (10,000 Primitives)", gpu_long, "GPU: 3 steps (1.74s, cost 6.46)", '#E63946'),
        ("Mixed (10,000 Primitives)", gpu_mixed, "GPU: 3 steps (1.56s, cost 5.68)", '#2A9D8F'),
        ("Short (10,000 Primitives)", gpu_short, "GPU: 14 steps (7.42s, cost 8.06)", '#9B5DE5'),
    ]

    for ax_idx in range(3):
        ax = axes[ax_idx]
        title, gpu_t, subtitle, col_gpu = configs[ax_idx]
        draw_env(ax, env_data)

        if gpu_t and 'states' in gpu_t:
            st = np.array(gpu_t['states'])
            ax.plot(st[:, 0], st[:, 1], color=col_gpu, linestyle='-', linewidth=2.8,
                    label=title.split()[0], zorder=5)
            draw_footprints(ax, st, num_fp=6, color=col_gpu, alpha=0.3)

        ax.plot(start_pt[0], start_pt[1], 'o', color='#06D6A0', markersize=10, label='Start', zorder=6)
        ax.plot(goal_pt[0], goal_pt[1], '*', color='#FFD166', markersize=14, label='Goal', zorder=6)

        ax.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight='bold', pad=8)
        ax.set_xlabel('X [m]', fontsize=10)
        ax.set_ylabel('Y [m]', fontsize=10)
        ax.legend(loc='lower right', framealpha=0.9, fontsize=9)
        ax.grid(True, linestyle=':', alpha=0.5)

    # Panel 4: Overlay of all 3
    ax = axes[3]
    draw_env(ax, env_data)
    if gpu_long and 'states' in gpu_long:
        st = np.array(gpu_long['states'])
        ax.plot(st[:, 0], st[:, 1], color='#E63946', linewidth=2.6, label='Long (3 steps)', zorder=5)
    if gpu_mixed and 'states' in gpu_mixed:
        st = np.array(gpu_mixed['states'])
        ax.plot(st[:, 0], st[:, 1], color='#2A9D8F', linewidth=2.6, label='Mixed (3 steps)', zorder=5)
    if gpu_short and 'states' in gpu_short:
        st = np.array(gpu_short['states'])
        ax.plot(st[:, 0], st[:, 1], color='#9B5DE5', linewidth=2.6, label='Short (14 steps)', zorder=5)

    ax.plot(start_pt[0], start_pt[1], 'o', color='#06D6A0', markersize=10, label='Start', zorder=6)
    ax.plot(goal_pt[0], goal_pt[1], '*', color='#FFD166', markersize=14, label='Goal', zorder=6)
    ax.set_title("GPU Strategies Overlay (BARN0)\nLong vs Mixed vs Short", fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel('X [m]', fontsize=10)
    ax.set_ylabel('Y [m]', fontsize=10)
    ax.legend(loc='lower right', framealpha=0.9, fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.5)

    plt.suptitle("BARN0 Benchmark (113 Obstacles, 4.5m x 4.5m) - 10,000 Motion Primitives Trajectory Comparison",
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=200)
    plt.close()
    print(f"Generated BARN0 plot: {output_path}")

if __name__ == '__main__':
    os.makedirs(f'{_WS}/visualizations', exist_ok=True)
    plot_barn4_comparison(f'{_WS}/visualizations/barn4_trajectory_comparison.png')
    plot_barn0_comparison(f'{_WS}/visualizations/barn0_trajectory_comparison.png')
