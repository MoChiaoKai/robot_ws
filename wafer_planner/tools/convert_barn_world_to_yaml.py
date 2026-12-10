#!/usr/bin/env python3
"""
Convert BARN world file (Gazebo .world) to Dynobench YAML environment format.
Usage:
    python3 convert_barn_world_to_yaml.py <world_index>
Example:
    python3 convert_barn_world_to_yaml.py 0
    python3 convert_barn_world_to_yaml.py 5
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import sys
import os
import xml.etree.ElementTree as ET
import yaml

def convert_world(world_idx):
    barn_world_path = f"{_WS}/wafer_planner/data/BARN_dataset/world_files/world_{world_idx}.world"
    if not os.path.exists(barn_world_path):
        print(f"Error: {barn_world_path} not found!")
        return None

    tree = ET.parse(barn_world_path)
    models = tree.getroot().find('world').findall('model')

    obstacles = []
    for m in models:
        if m.get('name') != 'ground_plane':
            pose = [float(x) for x in m.find('pose').text.split()[:2]]
            obstacles.append({
                'type': 'box',
                'center': [round(pose[0], 4), round(pose[1], 4)],
                'size': [0.15, 0.15]
            })

    out_dir = f"{_WS}/wafer_planner/data/envs/jackal"
    os.makedirs(out_dir, exist_ok=True)

    data = {
        'name': f'jackal-barn_world_{world_idx}',
        'environment': {
            'min': [-4.5, 0.0],
            'max': [0.0, 10.5],
            'obstacles': obstacles
        },
        'robots': [{
            'type': 'jackal',
            'start': [-2.25, 3.0, 1.5708, 0.0, 0.0], # x, y, yaw, v, w
            'goal': [-2.25, 10.0, 1.5708, 0.0, 0.0]  # x, y, yaw, v, w
        }]
    }

    out_path = os.path.join(out_dir, f'barn_world_{world_idx}.yaml')
    with open(out_path, 'w') as f:
        f.write(f'# BARN Dataset World {world_idx} Environment for Dynobench / Dynoplan\n')
        f.write(f'# Converted from {barn_world_path}\n')
        f.write('# Coordinates: Gazebo World Frame (Jackal standard start: x=-2.25, y=3.0, yaw=pi/2)\n\n')
        yaml.dump(data, f, sort_keys=False, default_flow_style=None)

    print(f"Successfully generated {out_path} with {len(obstacles)} obstacles.")
    return out_path

if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    convert_world(idx)
