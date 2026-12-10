"""畫一張圖上 8 條任務的軌跡, 三欄 = 骨架 dbastar (BARN 庫)、dbastar_fab (工廠庫 fabmatch_quota_b1)、grid.
灰 = 障礙物, 虛線 = 粗略路線, 實線 = 精修結果 (粗 = 通過檢查, 細 = 沒通過), 綠箭頭 = 起點, 黑箭頭 = 終點.
用法: python3 plot_traj.py out.png <ddp|mbd> <圖, 例如 wh3a 或 fab1>
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import glob
import math
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


WP = f'{_WS}/wafer_planner'
D = f'{WP}/results/analysis/fab_maps'
out, method, mp = sys.argv[1:4]
envs = sorted(glob.glob(f'{WP}/data/envs/fabmaps/*/fm_{mp}_g*.yaml') + glob.glob(f'{WP}/data/envs/fab/{mp}_*.yaml'))
res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{D}/{method}.csv') + glob.glob(f'{D}/{method}_w*.csv'))])
ok = {(r.src, r.map): str(r.verified) == 'True' for r in res.itertuples()}
e = yaml.safe_load(open(envs[0]))
W, H = e['environment']['max']
SRCS = ('dbastar', 'dbastar_fab', 'grid')
fig, axes = plt.subplots(1, 3, figsize=(3 * W / 2.5 + 1, H / 2.5 + 1))
cols = plt.cm.tab10.colors
for ax, src in zip(axes, SRCS):
    for o in e['environment']['obstacles']:
        (cx, cy), (sx, sy) = o['center'], o['size']
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fc='0.6', lw=0))
    n_ok = 0
    for i, f in enumerate(envs):
        t = os.path.basename(f)[:-5]
        r = yaml.safe_load(open(f))['robots'][0]
        s, g = r['start'], r['goal']
        ax.arrow(s[0], s[1], 0.4 * math.cos(s[2]), 0.4 * math.sin(s[2]), width=0.06, color='tab:green')
        ax.arrow(g[0], g[1], 0.4 * math.cos(g[2]), 0.4 * math.sin(g[2]), width=0.06, color='k')
        cf = f'{D}/coarse/{src}_{t}_traj.yaml'
        if os.path.exists(cf):
            S = np.array(yaml.load(open(cf), Loader=yaml.CSafeLoader)['states'])
            ax.plot(S[:, 0], S[:, 1], '--', color=cols[i % 10], lw=0.8)
        tf = f'{D}/traj/{method}_{src}_{t}.npy'
        if os.path.exists(tf):
            X = np.load(tf)
            good = ok.get((src, t), False)
            n_ok += good
            ax.plot(X[:, 0], X[:, 1], '-', color=cols[i % 10], lw=2.2 if good else 0.9,
                    label=f"{t.split('_')[-1]} {'✓' if good else '✗'}")
    ax.set_title(f'{method.upper()} / {src} skeleton: {mp} pass {n_ok}/{len(envs)}', fontsize=9)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect('equal')
    ax.legend(fontsize=6, loc='upper right')
fig.savefig(out, dpi=70, bbox_inches='tight')
