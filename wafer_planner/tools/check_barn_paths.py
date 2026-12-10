#!/usr/bin/env python3
"""
Inspect BARN dataset path files and verify kinodynamics of primitives & trajectories.
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import os
import glob
import yaml
import numpy as np

def inspect_barn_paths():
    print("=== BARN Official Path Files Inspection ===")
    for world_idx in [0, 4, 5]:
        p_path = f"{_WS}/wafer_planner/data/BARN_dataset/path_files/path_{world_idx}.npy"
        g_path = f"{_WS}/wafer_planner/data/BARN_dataset/grid_files/grid_{world_idx}.npy"
        c_path = f"{_WS}/wafer_planner/data/BARN_dataset/cspace_files/cspace_{world_idx}.npy"
        m_path = f"{_WS}/wafer_planner/data/BARN_dataset/metrics_files/metrics_{world_idx}.npy"
        
        if not os.path.exists(p_path):
            print(f"World {world_idx} path file not found.")
            continue
            
        p = np.load(p_path)
        metrics = np.load(m_path) if os.path.exists(m_path) else None
        
        # In BARN: grid is 30x30, resolution is 0.15m per cell
        # row, col
        # Let's calculate Euclidean path length
        diffs = np.diff(p, axis=0)
        step_dists_grid = np.linalg.norm(diffs, axis=1)
        total_len_grid = np.sum(step_dists_grid)
        total_len_m = total_len_grid * 0.15
        
        # Start and Goal in grid:
        start_rc = p[0]
        goal_rc = p[-1]
        
        # Convert to metric coordinates as defined in update_barn0_and_plot.py:
        # col -> x, row -> y (y = (29 - r + 0.5) * 0.15)
        start_x = (start_rc[1] + 0.5) * 0.15
        start_y = (29 - start_rc[0] + 0.5) * 0.15
        goal_x = (goal_rc[1] + 0.5) * 0.15
        goal_y = (29 - goal_rc[0] + 0.5) * 0.15
        eucl_dist_m = np.linalg.norm([goal_x - start_x, goal_y - start_y])
        
        print(f"World #{world_idx}:")
        print(f"  Points: {len(p)} waypoints")
        print(f"  Grid Start (r,c): {start_rc} -> Metric (x,y): ({start_x:.3f}, {start_y:.3f})")
        print(f"  Grid Goal (r,c):  {goal_rc} -> Metric (x,y): ({goal_x:.3f}, {goal_y:.3f})")
        print(f"  Euclidean dist: {eucl_dist_m:.3f} m")
        print(f"  Path length:    {total_len_m:.3f} m ({total_len_grid:.2f} cells)")
        if metrics is not None:
            print(f"  Catalog Metrics: ObsDist={metrics[0]:.2f}m, Vis={metrics[1]:.2f}, Disp={metrics[2]:.2f}, CD={metrics[3]:.2f}m, Tort={metrics[4]:.2f}")
            print(f"  Calculated Tortuosity: {total_len_m / eucl_dist_m:.2f}")

if __name__ == '__main__':
    inspect_barn_paths()
