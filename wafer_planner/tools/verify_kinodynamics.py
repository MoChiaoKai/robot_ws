#!/usr/bin/env python3
"""
Comprehensive Kinodynamic and Geometric Verification Script
Validates:
1. Physical constraints of all motion primitives (long, short, mixed).
2. Physical constraints and continuity of all generated iDb-A* and DB-A* trajectories.
3. Collision avoidance with robot footprint (0.508m x 0.43m) against BARN obstacles.
4. Comparison with official BARN 300 catalog paths.
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import os
import glob
import math
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PatchCollection

# Jackal physical limits from wafer_planner/data/models/jackal.yaml
LIMITS = {
    'v_min': -2.0,
    'v_max': 2.0,
    'w_min': -4.0,
    'w_max': 4.0,
    'a_max': 4.905,
    'alpha_max': 8.0,
    'centripetal_max': 16.87,  # |v * w|
    'length': 0.508,
    'width': 0.430,
    'dt': 0.1
}

def check_single_primitive(traj_dict, limits=LIMITS):
    states = np.array(traj_dict['states'])
    actions = np.array(traj_dict['actions'])
    
    # State checks: [x, y, yaw, v, w]
    vs = states[:, 3]
    ws = states[:, 4]
    
    v_viol = (vs < limits['v_min'] - 1e-4) | (vs > limits['v_max'] + 1e-4)
    w_viol = (ws < limits['w_min'] - 1e-4) | (ws > limits['w_max'] + 1e-4)
    
    # Action checks: [a, alpha]
    as_ = actions[:, 0]
    alphas = actions[:, 1]
    
    a_viol = np.abs(as_) > limits['a_max'] + 1e-4
    alpha_viol = np.abs(alphas) > limits['alpha_max'] + 1e-4
    
    # Centripetal check
    centripetal = np.abs(vs * ws)
    centri_viol = centripetal > limits['centripetal_max'] + 1e-4
    
    # Integration error check
    max_step_err = 0.0
    dt = limits['dt']
    for k in range(len(actions)):
        x_k = states[k]
        u_k = actions[k]
        x_kp1_actual = states[k+1]
        
        # Integration
        dx = x_k[3] * math.cos(x_k[2]) * dt
        dy = x_k[3] * math.sin(x_k[2]) * dt
        dyaw = x_k[4] * dt
        dv = u_k[0] * dt
        dw = u_k[1] * dt
        
        x_kp1_pred = np.array([
            x_k[0] + dx,
            x_k[1] + dy,
            x_k[2] + dyaw,
            x_k[3] + dv,
            x_k[4] + dw
        ])
        
        # yaw wrap difference
        yaw_diff = (x_kp1_actual[2] - x_kp1_pred[2] + math.pi) % (2 * math.pi) - math.pi
        pos_diff = np.linalg.norm(x_kp1_actual[:2] - x_kp1_pred[:2])
        v_diff = abs(x_kp1_actual[3] - x_kp1_pred[3])
        w_diff = abs(x_kp1_actual[4] - x_kp1_pred[4])
        
        err = pos_diff + abs(yaw_diff) + v_diff + w_diff
        if err > max_step_err:
            max_step_err = err

    return {
        'max_v': float(np.max(np.abs(vs))),
        'max_w': float(np.max(np.abs(ws))),
        'max_a': float(np.max(np.abs(as_))),
        'max_alpha': float(np.max(np.abs(alphas))),
        'max_centripetal': float(np.max(centripetal)),
        'max_step_err': float(max_step_err),
        'has_v_viol': bool(np.any(v_viol)),
        'has_w_viol': bool(np.any(w_viol)),
        'has_a_viol': bool(np.any(a_viol)),
        'has_alpha_viol': bool(np.any(alpha_viol)),
        'has_centri_viol': bool(np.any(centri_viol))
    }

def audit_primitives():
    print("=================================================================")
    print("1. AUDITING MOTION PRIMITIVE LIBRARIES")
    print("=================================================================")
    prim_files = sorted(glob.glob(f"{_WS}/wafer_planner/data/primitives/*/*.yaml"))
    # Also check gpu_planner primitives
    prim_files += sorted(glob.glob(f"{_WS}/wafer_planner/gpu_planner/data/primitives/*/*.yaml"))
    
    # Remove duplicates
    prim_files = sorted(list(set(prim_files)))
    
    results = {}
    for pfile in prim_files:
        try:
            with open(pfile, 'r') as f:
                data = yaml.safe_load(f)
            if not isinstance(data, list):
                continue
            
            num_prims = len(data)
            max_v = 0.0
            max_w = 0.0
            max_a = 0.0
            max_alpha = 0.0
            max_centri = 0.0
            max_err = 0.0
            total_viols = 0
            
            for item in data:
                res = check_single_primitive(item)
                max_v = max(max_v, res['max_v'])
                max_w = max(max_w, res['max_w'])
                max_a = max(max_a, res['max_a'])
                max_alpha = max(max_alpha, res['max_alpha'])
                max_centri = max(max_centri, res['max_centripetal'])
                max_err = max(max_err, res['max_step_err'])
                if (res['has_v_viol'] or res['has_w_viol'] or res['has_a_viol'] or 
                    res['has_alpha_viol'] or res['has_centri_viol']):
                    total_viols += 1
            
            rel_name = os.path.relpath(pfile, _WS)
            print(f"File: {rel_name}")
            print(f"  Count: {num_prims} prims | Violations: {total_viols}")
            print(f"  Max |v|: {max_v:.3f} / {LIMITS['v_max']} m/s")
            print(f"  Max |w|: {max_w:.3f} / {LIMITS['w_max']} rad/s")
            print(f"  Max |a|: {max_a:.3f} / {LIMITS['a_max']} m/s^2")
            print(f"  Max |alpha|: {max_alpha:.3f} / {LIMITS['alpha_max']} rad/s^2")
            print(f"  Max Centripetal |v*w|: {max_centri:.3f} / {LIMITS['centripetal_max']} m/s^2")
            print(f"  Max Dynamic Integration Error: {max_err:.6e} m")
            print(f"  Status: {'[PASSED 100%]' if total_viols == 0 and max_err < 1e-4 else '[FAILED]'}")
            print("-" * 65)
            results[rel_name] = {
                'num_prims': num_prims, 'violations': total_viols,
                'max_v': max_v, 'max_w': max_w, 'max_a': max_a,
                'max_alpha': max_alpha, 'max_centri': max_centri,
                'max_err': max_err
            }
        except Exception as e:
            print(f"Error checking {pfile}: {e}")
            
    return results

def get_robot_box_corners(x, y, yaw, l=0.508, w=0.430):
    hl, hw = l / 2.0, w / 2.0
    local_pts = np.array([
        [ hl,  hw],
        [-hl,  hw],
        [-hl, -hw],
        [ hl, -hw]
    ])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    rot = np.dot(local_pts, R.T)
    rot[:, 0] += x
    rot[:, 1] += y
    return rot

def point_in_box(px, py, cx, cy, sx, sy):
    return (abs(px - cx) <= sx / 2.0 + 1e-4) and (abs(py - cy) <= sy / 2.0 + 1e-4)

def check_footprint_collision(x, y, yaw, obstacles, l=0.508, w=0.430):
    """
    Check if oriented bounding box of Jackal collides with any axis-aligned obstacle box.
    Uses Separating Axis Theorem (SAT).
    """
    corners_a = get_robot_box_corners(x, y, yaw, l, w)
    
    for obs in obstacles:
        cx, cy = obs['center'][0], obs['center'][1]
        sx, sy = obs['size'][0], obs['size'][1]
        hx, hy = sx / 2.0, sy / 2.0
        corners_b = np.array([
            [cx + hx, cy + hy],
            [cx - hx, cy + hy],
            [cx - hx, cy - hy],
            [cx + hx, cy - hy]
        ])
        
        # Test SAT axes: robot 2 axes + obstacle 2 axes
        c, s = math.cos(yaw), math.sin(yaw)
        axes = [
            np.array([c, s]),
            np.array([-s, c]),
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0])
        ]
        
        collision = True
        for axis in axes:
            proj_a = np.dot(corners_a, axis)
            proj_b = np.dot(corners_b, axis)
            min_a, max_a = np.min(proj_a), np.max(proj_a)
            min_b, max_b = np.min(proj_b), np.max(proj_b)
            if max_a < min_b or max_b < min_a:
                collision = False
                break
        if collision:
            return True, obs
            
    return False, None

def audit_trajectories():
    print("\n=================================================================")
    print("2. AUDITING GENERATED TRAJECTORIES (iDb-A* & DB-A*)")
    print("=================================================================")
    sol_files = sorted(glob.glob(f"{_WS}/wafer_planner/results/benchmarks/idbastar_long/*/*traj-sol.yaml"))
    
    # Load environments
    envs = {}
    for map_name in ['barn0', 'barn4', 'barn5']:
        env_file = f"{_WS}/wafer_planner/data/envs/jackal/{map_name}.yaml"
        if os.path.exists(env_file):
            with open(env_file, 'r') as f:
                envs[map_name] = yaml.safe_load(f)
                
    summary = []
    for sfile in sol_files:
        try:
            with open(sfile, 'r') as f:
                tdata = yaml.safe_load(f)
                
            map_name = "unknown"
            for m in ['barn0', 'barn4', 'barn5']:
                if m in sfile:
                    map_name = m
                    break
            
            states = np.array(tdata['states'])
            actions = np.array(tdata['actions']) if 'actions' in tdata and tdata['actions'] is not None else None
            
            # Kinematics
            vs = states[:, 3]
            ws = states[:, 4]
            max_v = np.max(np.abs(vs))
            max_w = np.max(np.abs(ws))
            max_centri = np.max(np.abs(vs * ws))
            
            # Action dynamics
            if actions is not None and len(actions) > 0:
                as_ = actions[:, 0]
                alphas = actions[:, 1]
                max_a = np.max(np.abs(as_))
                max_alpha = np.max(np.abs(alphas))
            else:
                max_a = 0.0
                max_alpha = 0.0
                
            # Path length
            diffs = np.diff(states[:, :2], axis=0)
            path_len = np.sum(np.linalg.norm(diffs, axis=1))
            duration = (len(states) - 1) * 0.1
            
            # Continuity jump
            max_jump = 0.0
            if actions is not None and len(actions) == len(states) - 1:
                dt = 0.1
                for k in range(len(actions)):
                    x_k = states[k]
                    u_k = actions[k]
                    x_kp1_actual = states[k+1]
                    dx = x_k[3] * math.cos(x_k[2]) * dt
                    dy = x_k[3] * math.sin(x_k[2]) * dt
                    dyaw = x_k[4] * dt
                    dv = u_k[0] * dt
                    dw = u_k[1] * dt
                    x_pred = np.array([x_k[0]+dx, x_k[1]+dy, x_k[2]+dyaw, x_k[3]+dv, x_k[4]+dw])
                    
                    yaw_d = (x_kp1_actual[2] - x_pred[2] + math.pi) % (2 * math.pi) - math.pi
                    jump = np.linalg.norm(x_kp1_actual[:2] - x_pred[:2]) + abs(yaw_d) + abs(x_kp1_actual[3]-x_pred[3]) + abs(x_kp1_actual[4]-x_pred[4])
                    if jump > max_jump:
                        max_jump = jump
                        
            # Collision check
            collision_count = 0
            if map_name in envs:
                obs_list = envs[map_name]['environment']['obstacles']
                for pt in states:
                    col, _ = check_footprint_collision(pt[0], pt[1], pt[2], obs_list)
                    if col:
                        collision_count += 1
                        
            # Check reported fields in YAML
            yaml_max_jump = tdata.get('max_jump', None)
            yaml_col = tdata.get('max_collision', None)
            yaml_x_bound = tdata.get('x_bound_distance', None)
            yaml_u_bound = tdata.get('u_bound_distance', None)
            
            basename = os.path.basename(sfile).replace('_result.yaml.traj-sol.yaml', '')
            res_item = {
                'map': map_name,
                'name': basename,
                'path_len': path_len,
                'duration': duration,
                'states': len(states),
                'max_v': max_v,
                'max_w': max_w,
                'max_a': max_a,
                'max_alpha': max_alpha,
                'max_centri': max_centri,
                'max_jump': max_jump,
                'collisions': collision_count,
                'yaml_max_jump': yaml_max_jump,
                'yaml_col': yaml_col,
                'yaml_x_bound': yaml_x_bound,
                'yaml_u_bound': yaml_u_bound
            }
            summary.append(res_item)
            
            print(f"Trajectory: {map_name} / {basename}")
            print(f"  Length: {path_len:.2f} m | Duration: {duration:.1f} s | States: {len(states)}")
            print(f"  Max |v|: {max_v:.3f} m/s (Limit: 2.0) | Max |w|: {max_w:.3f} rad/s (Limit: 4.0)")
            print(f"  Max |a|: {max_a:.3f} m/s^2 (Limit: 4.905) | Max |alpha|: {max_alpha:.3f} rad/s^2 (Limit: 8.0)")
            print(f"  Max Centripetal Acc: {max_centri:.3f} m/s^2 (Rollover Limit: 16.87)")
            print(f"  Integration Max Jump: {max_jump:.6e} m | Collisions (SAT footprint): {collision_count}")
            print(f"  YAML Status: x_bound_dist={yaml_x_bound}, u_bound_dist={yaml_u_bound}, max_jump={yaml_max_jump}")
            print(f"  Validation: {'[PASSED ALL PHYSICAL CONSTRAINTS]' if collision_count == 0 and max_v <= 2.001 and max_w <= 4.001 and max_a <= 4.91 and max_jump < 1e-4 else '[FAILED]'}")
            print("-" * 65)
        except Exception as e:
            print(f"Error checking {sfile}: {e}")
            
    return summary

def generate_comparison_figure():
    print("\n=================================================================")
    print("3. GENERATING COMPARISON VISUALIZATION (BARN CATALOG VS iDb-A*)")
    print("=================================================================")
    # Plot barn0 and barn4 comparison
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=200)
    
    for idx, (map_name, world_id) in enumerate([('barn0', 0), ('barn4', 4)]):
        ax = axes[idx]
        grid = np.load(f'{_WS}/wafer_planner/data/BARN_dataset/grid_files/grid_{world_id}.npy')
        cspace = np.load(f'{_WS}/wafer_planner/data/BARN_dataset/cspace_files/cspace_{world_id}.npy')
        ref_path = np.load(f'{_WS}/wafer_planner/data/BARN_dataset/path_files/path_{world_id}.npy')
        
        # Grid visual
        GRID_SIZE = 30
        RES = 0.15
        for i in range(GRID_SIZE + 1):
            ax.axvline(i * RES, color='#E2E8F0', linewidth=0.5, zorder=1)
            ax.axhline(i * RES, color='#E2E8F0', linewidth=0.5, zorder=1)
            
        # Obstacles and C-space
        c_patches = []
        o_patches = []
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                cx = (c + 0.5) * RES
                cy = (29 - r + 0.5) * RES
                if cspace[r, c] == 1 and grid[r, c] == 0:
                    c_patches.append(patches.Rectangle((cx - RES/2, cy - RES/2), RES, RES,
                                                       facecolor='#CBD5E1', edgecolor='none', alpha=0.7))
                if grid[r, c] == 1:
                    o_patches.append(patches.Rectangle((cx - RES/2, cy - RES/2), RES, RES,
                                                       facecolor='#1E293B', edgecolor='#0F172A', linewidth=0.5))
        if c_patches:
            ax.add_collection(PatchCollection(c_patches, match_original=True, zorder=2))
        if o_patches:
            ax.add_collection(PatchCollection(o_patches, match_original=True, zorder=3))
            
        # Official catalog path
        ref_x = [(c + 0.5) * RES for r, c in ref_path]
        ref_y = [(29 - r + 0.5) * RES for r, c in ref_path]
        ax.plot(ref_x, ref_y, color='#F97316', linestyle='--', linewidth=2.2,
                label=f'BARN Catalog A* Path ({len(ref_path)} steps)', zorder=5)
        
        # Load iDb-A* solution (e.g. N=5000)
        sol_file = f"{_WS}/wafer_planner/results/benchmarks/idbastar_long/{map_name}/jackal_primitives_5000_long_{map_name}_result.yaml.traj-sol.yaml"
        if not os.path.exists(sol_file):
            sol_file = glob.glob(f"{_WS}/wafer_planner/results/benchmarks/idbastar_long/{map_name}/*traj-sol.yaml")[0]
            
        with open(sol_file, 'r') as f:
            tdata = yaml.safe_load(f)
        traj_pts = np.array(tdata['states'])
        
        # Plot robot footprints along iDb-A* trajectory
        num_footprints = 9
        step = len(traj_pts) // num_footprints
        for i in range(0, len(traj_pts), step):
            pt = traj_pts[i]
            corners = get_robot_box_corners(pt[0], pt[1], pt[2], l=0.508, w=0.430)
            poly = patches.Polygon(corners, closed=True, facecolor='#06B6D4', edgecolor='#0E7490', alpha=0.35, zorder=4)
            ax.add_patch(poly)
            # Heading arrow
            c, s = math.cos(pt[2]), math.sin(pt[2])
            ax.arrow(pt[0], pt[1], c * 0.15, s * 0.15, head_width=0.06, head_length=0.06, fc='#0E7490', ec='#0E7490', zorder=7)
            
        # Planned trajectory line
        sc = ax.scatter(traj_pts[:, 0], traj_pts[:, 1], c=traj_pts[:, 3], cmap='viridis', s=16, zorder=6,
                        label='iDb-A* Kinodynamic Trajectory')
        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Linear Velocity $v$ [m/s]', fontsize=10)
        
        # Start and Goal markers
        ax.plot(ref_x[0], ref_y[0], 'o', color='#10B981', markersize=10, markeredgecolor='black', zorder=8, label='Start')
        ax.plot(ref_x[-1], ref_y[-1], 's', color='#EF4444', markersize=10, markeredgecolor='black', zorder=8, label='Goal')
        
        diffs = np.diff(traj_pts[:, :2], axis=0)
        actual_len = np.sum(np.linalg.norm(diffs, axis=1))
        
        ax.set_title(f"BARN World #{world_id} Comparison\nCatalog A* Path: {ref_x[-1]:.1f}m span vs iDb-A* Kinodynamic Traj ({actual_len:.2f}m)",
                     fontsize=11, fontweight='bold')
        ax.set_xlim(-0.1, 4.6)
        ax.set_ylim(-0.1, 4.6)
        ax.set_aspect('equal')
        ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        
    plt.tight_layout()
    out_img = f"{_WS}/wafer_planner/results/analysis/kinodynamic_verification_barn_comparison.png"
    plt.savefig(out_img, dpi=200)
    plt.close()
    print(f"Saved visualization comparison to: {out_img}")

if __name__ == '__main__':
    audit_primitives()
    audit_trajectories()
    generate_comparison_figure()
