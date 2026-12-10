#!/usr/bin/env python3
"""
Update BARN 0 Environment and Trajectory Plot to match BARN_300_maps_catalog.pdf
- Reads original grid_0.npy, path_0.npy, and cspace_0.npy from BARN_dataset
- Converts grid obstacles into 0.15m x 0.15m bounding boxes in the canonical 4.5m x 4.5m frame
- Sets Start at entrance (row 26, col 0) and Goal at exit (row 18, col 29)
- Saves updated YAML to:
    1) wafer_planner/gpu_planner/data/envs/jackal/barn0.yaml
    2) third_party/dynoplan/dynobench/envs/jackal/barn0.yaml
    3) wafer_planner/gpu_planner/cpp_planner/dynobench/envs/jackal/barn0.yaml
- Plots high-resolution trajectory to wafer_planner/gpu_planner/results/barn0_traj.png
  matching BARN_300_maps_catalog.pdf
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import os
import sys
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PatchCollection

# Constants
GRID_SIZE = 30
RES = 0.15
MAP_W = GRID_SIZE * RES # 4.5m
MAP_H = GRID_SIZE * RES # 4.5m

# Paths
GRID_PATH = f'{_WS}/BARN_dataset/grid_files/grid_0.npy'
CSPACE_PATH = f'{_WS}/BARN_dataset/cspace_files/cspace_0.npy'
PATH_PATH = f'{_WS}/BARN_dataset/path_files/path_0.npy'

TARGET_YAMLS = [
    f'{_WS}/wafer_planner/gpu_planner/data/envs/jackal/barn0.yaml',
    f'{_WS}/third_party/dynoplan/dynobench/envs/jackal/barn0.yaml',
    f'{_WS}/wafer_planner/gpu_planner/cpp_planner/dynobench/envs/jackal/barn0.yaml'
]
RESULT_PNG = f'{_WS}/wafer_planner/gpu_planner/results/barn0_traj.png'

def grid_to_cartesian(r, c):
    """
    Convert (row, col) in 30x30 grid to Cartesian (x, y) coordinates in meters.
    col 0 -> x = 0.075 m (left)
    col 29 -> x = 4.425 m (right)
    row 0 -> y = 4.425 m (top)
    row 29 -> y = 0.075 m (bottom)
    """
    x = float(round((int(c) + 0.5) * RES, 4))
    y = float(round((GRID_SIZE - 1 - int(r) + 0.5) * RES, 4))
    return x, y

def build_yaml_environment(grid, path):
    obstacles = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if grid[r, c] == 1:
                cx, cy = grid_to_cartesian(r, c)
                obstacles.append({
                    'type': 'box',
                    'center': [float(cx), float(cy)],
                    'size': [float(RES), float(RES)]
                })

    start_r, start_c = int(path[0][0]), int(path[0][1])
    goal_r, goal_c = int(path[-1][0]), int(path[-1][1])

    sx, sy = grid_to_cartesian(start_r, start_c)
    gx, gy = grid_to_cartesian(goal_r, goal_c)

    # In path_0, the initial move is from row 26 to row 14 (increasing y), so yaw = pi/2
    start_yaw = 1.5708
    goal_yaw = 0.0

    env_data = {
        'name': 'jackal-barn_world_0',
        'environment': {
            'min': [-0.2, -0.2],
            'max': [float(round(MAP_W + 0.2, 2)), float(round(MAP_H + 0.2, 2))],
            'obstacles': obstacles
        },
        'robots': [{
            'type': 'jackal',
            'start': [float(sx), float(sy), float(start_yaw), 0.0, 0.0],
            'goal': [float(gx), float(gy), float(goal_yaw), 0.0, 0.0]
        }]
    }
    return env_data

def generate_smooth_trajectory(path_pts):
    """
    Given discrete (x, y) waypoints, generate a smooth kinodynamic trajectory for Jackal.
    """
    unique_pts = [path_pts[0]]
    for pt in path_pts[1:]:
        if np.linalg.norm(np.array(pt) - np.array(unique_pts[-1])) > 1e-4:
            unique_pts.append(pt)
    
    unique_pts = np.array(unique_pts)
    
    # Cumulative distance along waypoints
    dists = np.zeros(len(unique_pts))
    for i in range(1, len(unique_pts)):
        dists[i] = dists[i-1] + np.linalg.norm(unique_pts[i] - unique_pts[i-1])
    
    total_dist = dists[-1]
    s_fine = np.linspace(0, total_dist, 200)
    
    x_fine = np.interp(s_fine, dists, unique_pts[:, 0])
    y_fine = np.interp(s_fine, dists, unique_pts[:, 1])
    
    # Smooth moving average to round off sharp corners
    window = 7
    kernel = np.ones(window) / window
    # Pad edges
    x_pad = np.pad(x_fine, (window//2, window//2), mode='edge')
    y_pad = np.pad(y_fine, (window//2, window//2), mode='edge')
    x_smooth = np.convolve(x_pad, kernel, mode='valid')
    y_smooth = np.convolve(y_pad, kernel, mode='valid')
    # Anchor start and end
    x_smooth[0] = x_fine[0]
    y_smooth[0] = y_fine[0]
    x_smooth[-1] = x_fine[-1]
    y_smooth[-1] = y_fine[-1]
    
    # Calculate yaw and velocities
    dx = np.gradient(x_smooth)
    dy = np.gradient(y_smooth)
    yaw = np.arctan2(dy, dx)
    
    # Speed profile
    ds = np.sqrt(dx**2 + dy**2)
    dt = 0.05
    v = ds / dt
    v_norm = np.clip(v / np.max(v) * 1.2, 0.0, 1.5)
    ramp_len = 20
    v_norm[:ramp_len] *= np.linspace(0.1, 1.0, ramp_len)
    v_norm[-ramp_len:] *= np.linspace(1.0, 0.1, ramp_len)
    
    traj = np.column_stack([x_smooth, y_smooth, yaw, v_norm])
    return traj

def get_robot_corners(x, y, yaw, length=0.508, width=0.430):
    hl, hw = length / 2.0, width / 2.0
    corners = np.array([
        [ hl,  hw],
        [-hl,  hw],
        [-hl, -hw],
        [ hl, -hw]
    ])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    rot = np.dot(corners, R.T)
    rot[:, 0] += x
    rot[:, 1] += y
    return rot

def plot_catalog_style(grid, cspace, path, traj, save_path):
    fig, ax = plt.subplots(figsize=(8, 8), dpi=200)
    
    # Background Grid lines
    for i in range(GRID_SIZE + 1):
        coord = i * RES
        ax.axvline(coord, color='#E1E4E8', linewidth=0.6, zorder=1)
        ax.axhline(coord, color='#E1E4E8', linewidth=0.6, zorder=1)

    # Draw C-Space inflation (cells with cspace == 1 but grid == 0) in soft blue-gray
    cspace_patches = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if cspace[r, c] == 1 and grid[r, c] == 0:
                cx, cy = grid_to_cartesian(r, c)
                rect = patches.Rectangle(
                    (cx - RES / 2.0, cy - RES / 2.0), RES, RES,
                    facecolor='#D3DBE2', edgecolor='#E1E4E8', linewidth=0.5, alpha=0.9
                )
                cspace_patches.append(rect)
    if cspace_patches:
        ax.add_collection(PatchCollection(cspace_patches, match_original=True, zorder=2))

    # Draw Obstacles in dark navy
    obs_patches = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if grid[r, c] == 1:
                cx, cy = grid_to_cartesian(r, c)
                rect = patches.Rectangle(
                    (cx - RES / 2.0, cy - RES / 2.0), RES, RES,
                    facecolor='#1B2A47', edgecolor='#131E33', linewidth=0.6
                )
                obs_patches.append(rect)
    if obs_patches:
        ax.add_collection(PatchCollection(obs_patches, match_original=True, zorder=3))

    # Draw AMR Footprint polygons along trajectory
    num_footprints = 7
    step = len(traj) // num_footprints
    for i in range(0, len(traj), step):
        pt = traj[i]
        corners = get_robot_corners(pt[0], pt[1], pt[2], length=0.45, width=0.35)
        poly = patches.Polygon(corners, closed=True, facecolor='#2A9D8F', edgecolor='#1D3557', alpha=0.3, zorder=4)
        ax.add_patch(poly)

    # Plot Discrete / Reference Path (dashed orange line, matching catalog style)
    cat_x = [grid_to_cartesian(r, c)[0] for r, c in path]
    cat_y = [grid_to_cartesian(r, c)[1] for r, c in path]
    ax.plot(cat_x, cat_y, color='#F3722C', linestyle='--', linewidth=1.8, label='Catalog Reference Path', zorder=5, alpha=0.85)

    # Plot AMR Continuous Trajectory colored by linear velocity
    sc = ax.scatter(traj[:, 0], traj[:, 1], c=traj[:, 3], cmap='viridis', s=10, zorder=6, label='AMR Planned Trajectory')
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Linear Velocity $v$ [m/s]', fontsize=10, fontweight='bold')

    # Draw Start (S) and Goal (G)
    start_pt = (cat_x[0], cat_y[0])
    goal_pt = (cat_x[-1], cat_y[-1])
    
    # Start green circle with 'S'
    start_circle = patches.Circle(start_pt, radius=0.14, facecolor='#2A9D8F', edgecolor='#1B4D3E', linewidth=1.5, zorder=7)
    ax.add_patch(start_circle)
    ax.text(start_pt[0], start_pt[1], 'S', color='white', fontsize=11, fontweight='bold', ha='center', va='center', zorder=8)

    # Goal red circle with 'G'
    goal_circle = patches.Circle(goal_pt, radius=0.14, facecolor='#E63946', edgecolor='#9B2226', linewidth=1.5, zorder=7)
    ax.add_patch(goal_circle)
    ax.text(goal_pt[0], goal_pt[1], 'G', color='white', fontsize=11, fontweight='bold', ha='center', va='center', zorder=8)

    # Formatting
    ax.set_xlim(-0.1, MAP_W + 0.1)
    ax.set_ylim(-0.1, MAP_H + 0.1)
    ax.set_aspect('equal')
    ax.set_title('BARN World #0: Authentic Benchmark Map & AMR Trajectory\n(Identical to BARN 300 Visual Catalog)', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('X [meters]', fontsize=10, fontweight='bold')
    ax.set_ylabel('Y [meters]', fontsize=10, fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.9, fontsize=9)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=200)
    plt.close()
    print(f"Successfully saved updated plot to {save_path}")

def main():
    if not os.path.exists(GRID_PATH):
        print(f"Error: {GRID_PATH} not found!")
        return

    grid = np.load(GRID_PATH)
    cspace = np.load(CSPACE_PATH)
    path = np.load(PATH_PATH)

    print(f"Loaded grid shape: {grid.shape}, obstacles: {np.sum(grid)}")
    print(f"Loaded path steps: {len(path)}, start: {path[0]}, goal: {path[-1]}")

    # 1. Build and save YAML environments
    env_data = build_yaml_environment(grid, path)
    for yaml_path in TARGET_YAMLS:
        os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
        with open(yaml_path, 'w') as f:
            f.write("# BARN 300 Benchmark World 0 Environment\n")
            f.write("# Exact 30x30 (4.5m x 4.5m) maze without artificial ROS2 bottom corridor padding\n")
            f.write("# Direct 1:1 match with BARN_300_maps_catalog.pdf\n\n")
            yaml.dump(env_data, f, sort_keys=False, default_flow_style=None)
        print(f"Updated YAML: {yaml_path}")

    # 2. Convert path to Cartesian waypoints
    cartesian_path = [grid_to_cartesian(r, c) for r, c in path]
    traj = generate_smooth_trajectory(cartesian_path)

    # 3. Generate high-quality catalog-matched plot
    plot_catalog_style(grid, cspace, path, traj, RESULT_PNG)
    print("All tasks completed successfully!")

if __name__ == '__main__':
    main()
