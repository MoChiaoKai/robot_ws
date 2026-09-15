#!/usr/bin/env python3
"""
Trajectory Visualizer & Animator for Dynoplan / Dynobench
Supports:
  1. High-resolution comparison & trajectory plots (PNG)
  2. Dynamic robot movement animations (GIF / MP4) with obstacles and footprint
"""

import os
import sys
import argparse
import math
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.collections import PatchCollection

# Jackal dimensions (meters)
ROBOT_LENGTH = 0.508
ROBOT_WIDTH = 0.430

def load_yaml(filepath):
    if not os.path.exists(filepath):
        print(f"Error: file not found: {filepath}", file=sys.stderr)
        return None
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)

def get_robot_polygon(x, y, yaw, length=ROBOT_LENGTH, width=ROBOT_WIDTH):
    """Generate 4 corners of the robot rectangular footprint at (x, y, yaw)."""
    hl = length / 2.0
    hw = width / 2.0
    corners = np.array([
        [ hl,  hw],
        [-hl,  hw],
        [-hl, -hw],
        [ hl, -hw]
    ])
    cos_t = np.cos(yaw)
    sin_t = np.sin(yaw)
    R = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    rot_corners = np.dot(corners, R.T)
    rot_corners[:, 0] += x
    rot_corners[:, 1] += y
    return rot_corners

def draw_environment(ax, env_data):
    """Draw boundary and obstacles from env yaml."""
    env = env_data.get('environment', {})
    min_b = env.get('min', [-5, 0])
    max_b = env.get('max', [1, 11])
    
    # Boundary
    ax.set_xlim(min_b[0] - 0.2, max_b[0] + 0.2)
    ax.set_ylim(min_b[1] - 0.2, max_b[1] + 0.2)
    ax.set_aspect('equal')
    ax.set_facecolor('#F8F9FA')

    # Obstacles
    obs_patches = []
    for obs in env.get('obstacles', []):
        if obs.get('type') == 'box':
            c = obs.get('center', [0, 0])
            s = obs.get('size', [0.15, 0.15])
            rect = patches.Rectangle(
                (c[0] - s[0] / 2.0, c[1] - s[1] / 2.0),
                s[0], s[1],
                edgecolor='#333333', facecolor='#495057', alpha=0.9
            )
            obs_patches.append(rect)
    
    if obs_patches:
        p_coll = PatchCollection(obs_patches, match_original=True, zorder=2)
        ax.add_collection(p_coll)

def plot_static(env_data, traj_opt_data, traj_raw_data=None, output_png="trajectory.png", title="Trajectory"):
    fig, ax = plt.subplots(figsize=(8, 12), dpi=200)
    
    draw_environment(ax, env_data)
    
    opt_states = np.array(traj_opt_data.get('states', []))
    start_pt = traj_opt_data.get('start', opt_states[0] if len(opt_states) else [0, 0, 0])
    goal_pt = traj_opt_data.get('goal', opt_states[-1] if len(opt_states) else [0, 0, 0])

    # Draw Raw Trajectory if provided
    if traj_raw_data:
        raw_states = np.array(traj_raw_data.get('states', []))
        if len(raw_states) > 0:
            ax.plot(raw_states[:, 0], raw_states[:, 1], color='#E63946', linestyle='--', linewidth=1.8,
                    label=f"DB-A* Raw ({len(raw_states)*0.1:.1f}s)", zorder=3, alpha=0.85)

    # Draw Optimized Trajectory
    if len(opt_states) > 0:
        opt_cost = traj_opt_data.get('cost', len(opt_states) * 0.1)
        ax.plot(opt_states[:, 0], opt_states[:, 1], color='#1D3557', linestyle='-', linewidth=2.8,
                label=f"Optimized Smooth ({opt_cost:.1f}s)", zorder=4)
        
        # Draw sample footprints along trajectory
        num_footprints = 6
        step = max(1, len(opt_states) // num_footprints)
        for idx in range(0, len(opt_states), step):
            st = opt_states[idx]
            corners = get_robot_polygon(st[0], st[1], st[2])
            poly = patches.Polygon(corners, closed=True, facecolor='#457B9D', edgecolor='#1D3557', alpha=0.35, zorder=3)
            ax.add_patch(poly)
            # Heading arrow
            ax.arrow(st[0], st[1], 0.25*np.cos(st[2]), 0.25*np.sin(st[2]),
                     head_width=0.08, head_length=0.08, fc='#1D3557', ec='#1D3557', zorder=5)

    # Start and Goal markers
    ax.plot(start_pt[0], start_pt[1], marker='o', markersize=10, color='#2A9D8F', label='Start', zorder=6)
    ax.plot(goal_pt[0], goal_pt[1], marker='*', markersize=14, color='#E76F51', label='Goal', zorder=6)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('X [meters]', fontsize=11)
    ax.set_ylabel('Y [meters]', fontsize=11)
    ax.legend(loc='lower left', framealpha=0.95, fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_png, bbox_inches='tight', dpi=200)
    plt.close()
    print(f" Saved static image: {output_png}")

def animate_trajectory(env_data, traj_data, output_anim="animation.gif", fps=20, speedup=1.0, title="Robot Motion"):
    states = np.array(traj_data.get('states', []))
    if len(states) == 0:
        print("No states in trajectory for animation.")
        return

    dt = 0.1 / speedup
    total_time = len(states) * 0.1
    
    fig, ax = plt.subplots(figsize=(7, 11), dpi=150)
    draw_environment(ax, env_data)

    start_pt = traj_data.get('start', states[0])
    goal_pt = traj_data.get('goal', states[-1])
    ax.plot(start_pt[0], start_pt[1], marker='o', markersize=9, color='#2A9D8F', label='Start', zorder=5)
    ax.plot(goal_pt[0], goal_pt[1], marker='*', markersize=13, color='#E76F51', label='Goal', zorder=5)

    # Full trajectory path faint line
    ax.plot(states[:, 0], states[:, 1], color='#A8DADC', linestyle='-', linewidth=1.5, zorder=3)

    # Dynamic line (trail)
    trail_line, = ax.plot([], [], color='#1D3557', linewidth=2.5, zorder=4)

    # Robot footprint patch
    init_corners = get_robot_polygon(states[0, 0], states[0, 1], states[0, 2])
    robot_poly = patches.Polygon(init_corners, closed=True, facecolor='#E63946', edgecolor='#9B2226', alpha=0.85, zorder=6)
    ax.add_patch(robot_poly)

    # Arrow for heading
    arrow_line, = ax.plot([], [], color='#FFFFFF', linewidth=2.0, zorder=7)

    # Status info text
    time_text = ax.text(0.03, 0.96, '', transform=ax.transAxes, fontsize=11, fontweight='bold',
                        verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#CCCCCC'))

    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('X [m]', fontsize=10)
    ax.set_ylabel('Y [m]', fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.4)

    def init():
        trail_line.set_data([], [])
        arrow_line.set_data([], [])
        time_text.set_text('')
        return trail_line, robot_poly, arrow_line, time_text

    def update(frame):
        curr_state = states[frame]
        x, y, yaw = curr_state[0], curr_state[1], curr_state[2]
        vel = curr_state[3] if len(curr_state) > 3 else 0.0
        w = curr_state[4] if len(curr_state) > 4 else 0.0

        # Update trail
        trail_line.set_data(states[:frame+1, 0], states[:frame+1, 1])

        # Update robot box
        corners = get_robot_polygon(x, y, yaw)
        robot_poly.set_xy(corners)

        # Update heading line
        hx = [x, x + 0.3 * np.cos(yaw)]
        hy = [y, y + 0.3 * np.sin(yaw)]
        arrow_line.set_data(hx, hy)

        curr_t = frame * 0.1
        time_text.set_text(f"Time: {curr_t:.1f}s / {total_time:.1f}s\nSpeed v: {vel:.2f} m/s\nOmega w: {w:.2f} rad/s")
        return trail_line, robot_poly, arrow_line, time_text

    anim = animation.FuncAnimation(fig, update, init_func=init, frames=len(states), interval=1000.0/fps, blit=True)

    if output_anim.endswith('.mp4'):
        anim.save(output_anim, writer='ffmpeg', fps=fps, dpi=150)
        print(f" Saved video animation (MP4): {output_anim}")
    else:
        anim.save(output_anim, writer='pillow', fps=fps, dpi=150)
        print(f" Saved GIF animation: {output_anim}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Plot and animate robot trajectories.")
    parser.add_argument("--env", required=True, help="Path to environment YAML file")
    parser.add_argument("--traj", required=True, help="Path to main/optimized trajectory YAML file")
    parser.add_argument("--raw_traj", default=None, help="Path to raw DB-A* trajectory YAML file (optional comparison)")
    parser.add_argument("--save_png", default=None, help="Path to output static PNG image")
    parser.add_argument("--save_gif", default=None, help="Path to output GIF animation")
    parser.add_argument("--save_mp4", default=None, help="Path to output MP4 video")
    parser.add_argument("--title", default="Jackal AMR Trajectory", help="Plot title")
    parser.add_argument("--fps", type=int, default=15, help="Animation frames per second")
    parser.add_argument("--speedup", type=float, default=1.5, help="Animation playback speed multiplier")
    args = parser.parse_args()

    env_data = load_yaml(args.env)
    traj_data = load_yaml(args.traj)
    raw_traj_data = load_yaml(args.raw_traj) if args.raw_traj else None

    if not env_data or not traj_data:
        sys.exit(1)

    # Generate static plot
    if args.save_png:
        plot_static(env_data, traj_data, raw_traj_data, args.save_png, args.title)

    # Generate GIF
    if args.save_gif:
        animate_trajectory(env_data, traj_data, args.save_gif, fps=args.fps, speedup=args.speedup, title=args.title)

    # Generate MP4
    if args.save_mp4:
        animate_trajectory(env_data, traj_data, args.save_mp4, fps=args.fps, speedup=args.speedup, title=args.title)

if __name__ == '__main__':
    main()
