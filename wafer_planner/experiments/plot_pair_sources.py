#!/usr/bin/env python3
"""
畫 distmatch 三種起終點對來源 (真實片段 / 合成 / 靜止) 的實際例子, 每個例子都在起點座標系 (起點在原點、朝 +x):
  灰色虛線  真實片段: 訓練解的原始片段 (只取頭尾當起終點, 中間不用)
            合成 / 靜止: sample_pairs.py 假設 (v, ω) 線性變化積分出來的路徑 (加擾動前)
  黑色箭頭  起點與 (加擾動後的) 終點
  彩色實線  main_primitives mode 0 + mode 1 最佳化出來的基元 (藍 = 前進, 紅 = 倒車 v < -0.05)
做法: 用同樣的亂數重抽一次起終點對 (同 trace_pool_sources.py, 檢查和 pairs/ 一樣), 記下真實片段的原始片段與靜止的子類型;
      all_im.bin 依順序對齊回起終點對.
輸出 docs/figures/pair_sources_examples.png
用法: python3 plot_pair_sources.py [--seed 3]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

WP = f'{_WS}/wafer_planner'
sys.path.insert(0, f'{WP}/offline/distmatch')
import sample_pairs as sp  # noqa: E402
from dedup_library import BUILD, LD, MODELS, PRIMS  # noqa: E402
from postprocess import canon_states  # noqa: E402

plt.rcParams['font.family'] = 'Noto Sans CJK JP'   # matplotlib 只認得 ttc 的第一個字型名稱; 繁中字都有
POOL = f'{PRIMS}/chunks_distmatch'


def replay():
    """照 sample_pairs.main (16000 對, seed 1, seg 0.40, static 0.15) 重抽, 多記細節."""
    rng = np.random.default_rng(1)
    smp = sp.Sampler(np.load(f'{sp.OUT}/train_states.npz'), rng)
    rows, info = [], []
    for _ in range(16000):
        u = rng.random()
        if u < 0.40:
            X = smp.trajs[smp.rng.integers(len(smp.trajs))]
            T = int(smp.rng.integers(sp.T_MIN, sp.T_MAX + 1))
            i = int(smp.rng.integers(0, len(X) - T))
            P = sp.to_frame(X[[i, i + T]], X[i])
            x0, x1 = P[0], P[1]
            d = dict(kind='seg', path=sp.to_frame(X[i:i + T + 1], X[i]))
        elif u < 0.55:
            r = int(rng.integers(3))
            x0, x1, T = smp.syn(rest_start=r in (0, 2), rest_goal=r in (1, 2))
            d = dict(kind='static', r=r)
        else:
            x0, x1, T = smp.syn()
            d = dict(kind='syn')
        x0[3:5] = sp.slip_clip(*x0[3:5]); x1[3:5] = sp.slip_clip(*x1[3:5])
        d.update(x0=x0.copy(), x1=x1.copy(), T=T)
        th = rng.uniform(-np.pi, np.pi)
        x0, x1 = sp.rotate(x0, th), sp.rotate(x1, th)
        rows.append(np.r_[x0, x1, T]); info.append(d)
    rows = np.array(rows)
    diff = max(np.abs(np.loadtxt(f'{POOL}/pairs/pairs_c{c}.txt') - rows[c::10]).max() for c in range(10))
    assert diff < 1e-5, diff
    return rows, info


def load_parents(rows):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['cp', f'{POOL}/all_im.bin', tmp], check=True)
        subprocess.run([f'{BUILD}/main_primitives', '--dynamics', 'jackal', '--models_base_path', MODELS,
                        '--mode_gen_id', '11', '--in_file', f'{tmp}/all_im.bin'], check=True,
                       stdout=subprocess.DEVNULL, env=dict(os.environ, LD_LIBRARY_PATH=LD))
        par = yaml.load(open(f'{tmp}/all_im.bin.p0.yaml'), Loader=yaml.CSafeLoader)
    order = np.concatenate([np.arange(c, len(rows), 10) for c in range(10)])
    out, a = {}, 0
    for p in par:
        x = np.array(p['states'][0], float)
        while np.abs(rows[order[a], 2:5] - x[2:5]).max() >= 2e-5:
            a += 1
        out[int(order[a])] = canon_states(np.array(p['states'], float))
        a += 1
    return out


def ramp_path(v0, w0, v1, w1, T, pose=(0.0, 0.0, 0.0)):
    x, y, th = pose
    P = [(x, y)]
    for k in range(T):
        a = k / T
        v, w = (1 - a) * v0 + a * v1, (1 - a) * w0 + a * w1
        x += sp.DT * v * np.cos(th); y += sp.DT * v * np.sin(th); th += sp.DT * w
        P.append((x, y))
    return np.array(P), th


def assumed_path(d):
    """合成 / 靜止: sample_pairs.syn 假設的路徑 (加擾動前). 兩端靜止的原地轉向沒有路徑."""
    x0, x1, T = d['x0'], d['x1'], d['T']
    if d['kind'] == 'static' and d['r'] == 2:
        if np.hypot(x1[0], x1[1]) < 0.1:
            return None
        return None                                            # 短距離移動的中間 (v, ω) 沒有存下來, 不畫
    P, _ = ramp_path(x0[3], x0[4], x1[3], x1[4], T)
    return P


def arrow(ax, x, y, th, L, **kw):
    ax.annotate('', xy=(x + L * np.cos(th), y + L * np.sin(th)), xytext=(x, y),
                arrowprops=dict(arrowstyle='-|>', lw=1.6, **kw))


def draw(ax, d, X, title):
    if d['kind'] == 'seg':
        ax.plot(d['path'][:, 0], d['path'][:, 1], '--', color='0.6', lw=1.4)
    else:
        P = assumed_path(d)
        if P is not None:
            ax.plot(P[:, 0], P[:, 1], '--', color='0.6', lw=1.4)
    if X is not None:
        rev = X[:, 3] < -0.05
        for k in range(len(X) - 1):
            ax.plot(X[k:k + 2, 0], X[k:k + 2, 1], '-', color='tab:red' if rev[k] else 'tab:blue', lw=2.2)
    x0, x1 = d['x0'], d['x1']
    pts = [np.zeros((1, 2)), x1[None, :2]] + ([X[:, :2]] if X is not None else [])
    if d['kind'] == 'seg':
        pts.append(d['path'][:, :2])
    pts = np.vstack(pts)
    L = 0.15 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 0.1)      # 箭頭長度隨圖的大小調整
    arrow(ax, 0, 0, 0, L, color='k')
    ax.plot(0, 0, 'ko', ms=4)
    arrow(ax, x1[0], x1[1], x1[2], L, color='k')
    ax.plot(x1[0], x1[1], 'ks', ms=4, mfc='w')
    n = len(X) - 1 if X is not None else 0
    rate = n / d['T']
    ax.set_title(f"{title}\n起點 (v, ω) = ({x0[3]:+.2f}, {x0[4]:+.2f})  終點 ({x1[3]:+.2f}, {x1[4]:+.2f}), "
                 f"終點朝向 {np.degrees(x1[2]):+.0f}°\n"
                 f"參考 T = {d['T']} 步 → 基元 {n} 步 (≈{rate:.1f}T, {n * 0.1:.1f} s)", fontsize=8.5)
    ax.set_aspect('equal', adjustable='datalim')
    ax.margins(0.25)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--out', default=f'{WP}/docs/figures/pair_sources_examples.png')
    args = ap.parse_args()
    rows, info = replay()
    prim = load_parents(rows)
    rng = np.random.default_rng(args.seed)
    idx = np.array([i for i in range(len(info)) if i in prim])
    K = lambda i: info[i]['kind']  # noqa: E731
    disp = lambda i: np.hypot(info[i]['x1'][0], info[i]['x1'][1])  # noqa: E731
    v0, v1 = (lambda i: info[i]['x0'][3]), (lambda i: info[i]['x1'][3])
    pick = lambda c: int(rng.choice([i for i in idx if c(i)]))  # noqa: E731
    rows_spec = [
        ('真實片段', [
            ('前進', lambda i: K(i) == 'seg' and v0(i) > 0.2 and v1(i) > 0.2 and disp(i) > 0.6),
            ('前進', lambda i: K(i) == 'seg' and v0(i) > 0.2 and v1(i) > 0.2 and disp(i) > 0.6),
            ('倒車', lambda i: K(i) == 'seg' and v0(i) < -0.2 and v1(i) < -0.2),
            ('片段中換檔 (起終點反向)', lambda i: K(i) == 'seg' and v0(i) * v1(i) < -0.02)]),
        ('合成', [
            ('前進', lambda i: K(i) == 'syn' and v0(i) > 0.2 and disp(i) > 0.6),
            ('前進', lambda i: K(i) == 'syn' and v0(i) > 0.2 and disp(i) > 0.6),
            ('前進、慢速', lambda i: K(i) == 'syn' and 0.05 < v0(i) < 0.2),
            ('倒車', lambda i: K(i) == 'syn' and v0(i) < -0.2)]),
        ('靜止', [
            ('起點靜止', lambda i: K(i) == 'static' and info[i]['r'] == 0 and disp(i) > 0.25),
            ('終點靜止', lambda i: K(i) == 'static' and info[i]['r'] == 1 and disp(i) > 0.25),
            ('兩端靜止：原地轉向', lambda i: K(i) == 'static' and info[i]['r'] == 2 and disp(i) < 0.06
             and abs(info[i]['x1'][2]) > 1.0),
            ('兩端靜止：短距離移動', lambda i: K(i) == 'static' and info[i]['r'] == 2 and disp(i) > 0.25)]),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(15, 11.5))
    for r, (src, cols) in enumerate(rows_spec):
        for c, (lab, cond) in enumerate(cols):
            i = pick(cond)
            draw(axes[r, c], info[i], prim.get(i), f'{src}｜{lab}')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls='--', color='0.6', label='真實片段: 訓練解原本的路徑 / 合成、靜止: 假設的 (v, ω) 線性變化路徑'),
               Line2D([], [], color='tab:blue', lw=2.2, label='最佳化出的基元 (前進)'),
               Line2D([], [], color='tab:red', lw=2.2, label='最佳化出的基元 (倒車)'),
               Line2D([], [], marker='o', color='k', ls='', label='起點 (箭頭 = 朝向)'),
               Line2D([], [], marker='s', color='k', mfc='w', ls='', label='目標終點 (箭頭 = 朝向)')]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=9, frameon=False)
    fig.suptitle('distmatch 起終點對的三種來源（起點座標系，單位 m）', fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print('->', args.out)


if __name__ == '__main__':
    main()
