"""基元庫比較: 同一條任務、不同庫的 db-A* 粗略路線 (藍 = 前進, 紅 = 倒車 v < -0.05). 每列一條任務, 每欄一個庫.
用法: python3 plot_libs.py out.png <任務> [<任務> ...]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import glob
import math
import sys

import matplotlib
import numpy as np
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

WP = f'{_WS}/wafer_planner'
R = f'{WP}/results/benchmarks/fabmaps/libcmp2'
LIBS = [('distmatch_quota_b0_n1000', 'BARN quota b0'), ('fabmatch_quota_b0_n1000', 'fab quota b0'),
        ('fabmatch_quota_b1_n1000', 'fab quota b1')]
out, tasks = sys.argv[1], sys.argv[2:]
env = {t: (glob.glob(f'{WP}/data/envs/fabmaps/*/{t}.yaml') + glob.glob(f'{WP}/data/envs/fab/{t}.yaml'))[0] for t in tasks}
e0 = yaml.safe_load(open(env[tasks[0]]))
W, H = e0['environment']['max']
fig, axes = plt.subplots(len(tasks), len(LIBS), figsize=(len(LIBS) * W / 3.2, len(tasks) * H / 3.2 + 0.5), squeeze=False)
for i, t in enumerate(tasks):
    e = yaml.safe_load(open(env[t]))
    r = e['robots'][0]
    for j, (lib, name) in enumerate(LIBS):
        ax = axes[i, j]
        for o in e['environment']['obstacles']:
            (cx, cy), (sx, sy) = o['center'], o['size']
            ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fc='0.6', lw=0))
        for p, c in ((r['start'], 'tab:green'), (r['goal'], 'k')):
            ax.arrow(p[0], p[1], 0.5 * math.cos(p[2]), 0.5 * math.sin(p[2]), width=0.08, color=c)
        try:
            d = yaml.load(open(f'{R}/{lib}/{t}_traj.yaml'), Loader=yaml.CSafeLoader)
            S = np.array(d['states'])
            seg = np.stack([S[:-1, :2], S[1:, :2]], 1)
            rev = S[:-1, 3] < -0.05
            ax.add_collection(LineCollection(seg, colors=np.where(rev[:, None], [[0.84, 0.15, 0.16, 1]],
                                                                  [[0.12, 0.47, 0.71, 1]]), linewidths=1.8))
            L = np.linalg.norm(np.diff(S[:, :2], axis=0), axis=1)
            ttl = f'{name}: {t}\nT {(len(S) - 1) * 0.1:.1f} s, reverse {L[rev].sum():.1f}/{L.sum():.1f} m'
        except FileNotFoundError:
            ttl = f'{name}: {t}\nno solution'
        ax.set_title(ttl, fontsize=8)
        ax.set_xlim(0, e['environment']['max'][0])
        ax.set_ylim(0, e['environment']['max'][1])
        ax.set_aspect('equal')
        ax.tick_params(labelsize=6)
fig.savefig(out, dpi=70, bbox_inches='tight')
