"""畫工廠任務的軌跡: 灰 = 障礙物, 虛線 = 粗略路線, 實線 = 精修結果 (紅點 = 碰撞處). 用法: plot_traj.py out.png method src [tasks...]"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import sys, glob, math, yaml, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, f'{_WS}/wafer_planner/online')
WP = f'{_WS}/wafer_planner'
D = f'{WP}/results/analysis/fab_skeleton'
out, method, srcs = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
tasks = sys.argv[4:] or ['clean', 'cnc', 'design', 'electronics', 'finishing', 'metalworking', 'wood']
e = yaml.safe_load(open(f'{WP}/data/envs/fab/fab1_cnc.yaml'))
obs = e['environment']['obstacles']
def inside(p, m=0.0):
    for o in obs:
        (cx, cy), (sx, sy) = o['center'], o['size']
        if abs(p[0]-cx) <= sx/2+m and abs(p[1]-cy) <= sy/2+m: return True
    return False
fig, axes = plt.subplots(len(srcs), 1, figsize=(13, 9*len(srcs)))
axes = np.atleast_1d(axes)
cols = plt.cm.tab10.colors
for ax, src in zip(axes, srcs):
    for o in obs:
        (cx, cy), (sx, sy) = o['center'], o['size']
        ax.add_patch(Rectangle((cx-sx/2, cy-sy/2), sx, sy, fc='0.6', lw=0))
    for i, t in enumerate(tasks):
        env = f'fab1_{t}'
        try:
            S = np.array(yaml.load(open(f'{D}/coarse/{src}_{env}_traj.yaml'), Loader=yaml.CSafeLoader)['states'])
            ax.plot(S[:, 0], S[:, 1], '--', color=cols[i], lw=1)
            X = np.load(f'{D}/traj/{method}_{src}_{env}.npy')
        except Exception:
            continue
        ax.plot(X[:, 0], X[:, 1], '-', color=cols[i], lw=1.8, label=t)
        bad = np.array([x[:2] for x in X if inside(x[:2], 0.0)])
        if len(bad): ax.plot(bad[:, 0], bad[:, 1], 'r.', ms=6)
        r = yaml.safe_load(open(f'{WP}/data/envs/fab/{env}.yaml'))['robots'][0]
        g = r['goal']; ax.arrow(g[0], g[1], 0.4*math.cos(g[2]), 0.4*math.sin(g[2]), width=0.05, color='k')
    ax.set_title(f'{method} / {src}'); ax.set_xlim(0, 28.4); ax.set_ylim(0, 19.7); ax.set_aspect('equal'); ax.legend(fontsize=8)
fig.savefig(out, dpi=75, bbox_inches='tight')
