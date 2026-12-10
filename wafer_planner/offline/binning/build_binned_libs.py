#!/usr/bin/env python3
"""
依 (v, w) 分桶建立 GPU 友善的基元庫 (SE(2) 標準形式: 起點 x=y=yaw=0)。

候選池
  dm   distmatch 標準形式 + 碰撞過濾後 (chunks_distmatch/canon_free.yaml)
  old  舊 long/short 庫標準形式 + 同樣的碰撞過濾 (wafer_planner/data/primitives/pools/old_pool_free.yaml)
  每桶優先用 dm; dm 不夠才用 old 補 (只用來補高速等稀疏區)

方案 (總數 N 相同, 7 x 9 = 63 桶)
  Q  分位數桶: v 依訓練狀態分位數切 7 段, 每段內 w 再依分位數切 9 段 -> 每桶被用到的機率相同;
     每桶容量 N/63
  H  混合: 均勻桶邊界 (v [-2,2] 7 段, w [-4,4] 9 段);
     容量 = 保底 floor + 依 sqrt(訓練頻率) 分配剩餘名額, 皆為 32 的倍數
  U  不分桶 baseline: distmatch 排序後的前 N 條 (只輸出, 不挑選)

桶內挑選
  依掃掠半徑 R 分 3 級 (<=0.6, 0.6-1.0, >1.0 m) 各取約 1/3, 不足的名額讓給其他級;
  含 (v,w)=(0,0) 的桶保留 10% 給靜止基元 (起點或終點靜止);
  每級內做 farthest-point (Jackal 距離, 起點 v,w + 終點 x,y,yaw,v,w);
  桶內順序 = 靜止與各級輪流交錯, 各自依 farthest-point 挑選順序。

檔案順序
  依 (桶內名次 + 0.5) / 桶容量 排序, 讓任何前綴都按比例涵蓋每一桶
  (iDb-A* 從前 500 條開始逐輪加倍)。GPU 載入時再依桶分組、桶內依 R 排序即可。
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, f'{_WS}/wafer_planner/offline/distmatch')
from postprocess import load, save, wrap  # noqa: E402

WS = _WS
DM_POOL = f'{WS}/wafer_planner/data/primitives/chunks_distmatch/canon_free.yaml'
DM_SORTED = f'{WS}/wafer_planner/data/primitives/chunks_distmatch/sorted_top.bin.p0.yaml'
OLD_POOL = f'{WS}/wafer_planner/data/primitives/pools/old_pool_free.yaml'
TRAIN = f'{WS}/wafer_planner/data/training/train_states.npz'
NV, NW = 7, 9
V_MAX, W_MAX = 2.0, 4.0
R_BODY = 0.333
R_CLASSES = (0.6, 1.0)
WARP = 32


def feats(P, src):
    S = np.array([p['states'][0] for p in P], float)
    G = np.array([p['states'][-1] for p in P], float)
    R = np.array([np.max(np.hypot(*(np.array(p['states'], float)[:, :2]).T)) for p in P]) + R_BODY
    rest = lambda X: (np.abs(X[:, 3]) < 0.05) & (np.abs(X[:, 4]) < 0.1)
    return dict(P=P, S=S, G=G, R=R, static=rest(S) | rest(G), src=np.array([src] * len(P)))


def cat(a, b):
    return {k: (a[k] + b[k] if k == 'P' else np.concatenate([a[k], b[k]])) for k in a}


def uniform_edges():
    v = np.linspace(-V_MAX, V_MAX, NV + 1)
    w = np.tile(np.linspace(-W_MAX, W_MAX, NW + 1), (NV, 1))
    return v, w


def quantile_edges(T):
    v = np.quantile(T[:, 0], np.linspace(0, 1, NV + 1))
    v[0], v[-1] = -V_MAX, V_MAX
    v = np.maximum.accumulate(v + np.arange(NV + 1) * 1e-6)
    w = np.zeros((NV, NW + 1))
    for i in range(NV):
        m = (T[:, 0] >= v[i]) & (T[:, 0] < v[i + 1]) if i < NV - 1 else (T[:, 0] >= v[i])
        row = np.quantile(T[m, 1], np.linspace(0, 1, NW + 1))
        row[0], row[-1] = -W_MAX, W_MAX
        w[i] = np.maximum.accumulate(row + np.arange(NW + 1) * 1e-6)
    return v, w


def bin_ids(vw, v_edges, w_edges):
    iv = np.clip(np.searchsorted(v_edges, vw[:, 0], side='right') - 1, 0, NV - 1)
    iw = np.array([np.clip(np.searchsorted(w_edges[a], b, side='right') - 1, 0, NW - 1)
                   for a, b in zip(iv, vw[:, 1])])
    return iv * NW + iw


def jdist(F, i, J):
    """Jackal 距離 (起點 v,w + 終點): 主項 i 對多個 J."""
    S, G = F['S'], F['G']
    d = np.hypot(G[J, 0] - G[i, 0], G[J, 1] - G[i, 1]) + 0.5 * np.abs(wrap(G[J, 2] - G[i, 2]))
    d += 0.2 * (np.abs(G[J, 3] - G[i, 3]) + np.abs(G[J, 4] - G[i, 4]))
    d += 0.2 * (np.abs(S[J, 3] - S[i, 3]) + np.abs(S[J, 4] - S[i, 4]))
    return d


def farthest(F, idx, k):
    idx = np.asarray(idx)
    if k >= len(idx):
        return list(idx)
    disp = np.hypot(F['G'][idx, 0], F['G'][idx, 1])
    sel = [idx[np.argmax(disp)]]
    dmin = jdist(F, sel[0], idx)
    for _ in range(k - 1):
        j = idx[np.argmax(dmin)]
        sel.append(j)
        dmin = np.minimum(dmin, jdist(F, j, idx))
    return sel


def pick_bin(F, cand, cap, has_zero):
    """cand: 候選索引; 回傳挑到的索引 (靜止與各級輪流交錯)."""
    dm = cand[F['src'][cand] == 'dm']
    old = cand[F['src'][cand] == 'old']
    base = dm if len(dm) >= cap else np.concatenate([dm, old])
    lists = []
    if has_zero:
        st = base[F['static'][base]]
        lists.append(farthest(F, st, min(len(st), int(round(0.1 * cap)))))
    chosen = [i for l in lists for i in l]
    rest = np.setdiff1d(base, chosen)
    cls = np.digitize(F['R'][rest], R_CLASSES)
    groups = [rest[cls == c] for c in range(3)]
    need = cap - len(chosen)
    quota = [0, 0, 0]
    # 先平均分, 不足的名額讓給還有剩的級
    while need > 0:
        open_ = [c for c in range(3) if quota[c] < len(groups[c])]
        if not open_:
            break
        share = max(1, need // len(open_))
        for c in open_:
            add = min(share, len(groups[c]) - quota[c], need)
            quota[c] += add
            need -= add
            if need == 0:
                break
    for c in range(3):
        lists.append(farthest(F, groups[c], quota[c]))
    out = []
    for k in range(max((len(l) for l in lists), default=0)):
        out += [l[k] for l in lists if k < len(l)]
    return np.array(out, int)


def capacities_hybrid(freq, avail, N, floor):
    nb = len(freq)
    cap = np.minimum(np.full(nb, floor), avail // WARP * WARP)
    cap = np.where(avail < WARP, avail, cap)  # 連一個 warp 都湊不滿: 全拿
    w = np.sqrt(freq.astype(float))
    left = N - cap.sum()
    while left >= WARP:
        room = (cap + WARP <= avail)
        if not room.any():
            break
        score = np.where(room, w / (cap + 1.0), -1)  # 依權重 / 已分配量 輪流加一個 warp
        b = int(np.argmax(score))
        cap[b] += WARP
        left -= WARP
    return cap


def capacities_equal(avail, N):
    per = N // (NV * NW) // WARP * WARP or WARP
    return np.where(avail >= per, per, np.where(avail >= WARP, avail // WARP * WARP, avail))


def write_bins(path, v, w):
    with open(path, 'w') as f:
        f.write(f'{NV} {NW}\n' + ' '.join(f'{e:.6f}' for e in v) + '\n')
        for row in w:
            f.write(' '.join(f'{e:.6f}' for e in row) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, default=4032)
    ap.add_argument('--floor', type=int, default=32)
    ap.add_argument('--out', default=f'{WS}/wafer_planner/data/primitives/binning')
    args = ap.parse_args()

    T = np.load(TRAIN)['states'][:, 3:5]
    F = cat(feats(load(DM_POOL), 'dm'), feats(load(OLD_POOL), 'old'))
    print(f"pool: dm {np.sum(F['src'] == 'dm')} + old {np.sum(F['src'] == 'old')}")

    stats = {}
    for name, (v, w) in dict(H=uniform_edges(), Q=quantile_edges(T)).items():
        b_pool = bin_ids(F['S'][:, 3:5], v, w)
        b_train = bin_ids(T, v, w)
        nb = NV * NW
        freq = np.bincount(b_train, minlength=nb)
        avail = np.bincount(b_pool, minlength=nb)
        avail_dm = np.bincount(b_pool[F['src'] == 'dm'], minlength=nb)
        cap = capacities_hybrid(freq, avail, args.N, args.floor) if name == 'H' \
            else capacities_equal(avail, args.N)
        sel, key = [], []
        for b in range(nb):
            iv, iw = divmod(b, NW)
            has_zero = v[iv] <= 0 < v[iv + 1] and w[iv][iw] <= 0 < w[iv][iw + 1]
            got = pick_bin(F, np.where(b_pool == b)[0], int(cap[b]), has_zero)
            sel += list(got)
            key += list((np.arange(len(got)) + 0.5) / max(len(got), 1))
        sel = np.array(sel)[np.argsort(np.array(key), kind='stable')]
        os.makedirs(f'{args.out}/bin{name}', exist_ok=True)
        lib = f'{args.out}/bin{name}/jackal_primitives_{args.N}_bin{name}.yaml'
        save([F['P'][i] for i in sel], lib)
        write_bins(f'{args.out}/bin{name}.bins', v, w)
        stats[name] = dict(
            n=int(len(sel)), cap=cap.tolist(), freq=freq.tolist(), avail=avail.tolist(),
            avail_dm=avail_dm.tolist(),
            bins_under_warp=int(np.sum(cap % WARP != 0)),
            bins_filled_with_old=int(np.sum(avail_dm < cap)),
            frac_old=float(np.mean(F['src'][sel] == 'old')),
            frac_static=float(np.mean(F['static'][sel])),
            R_median=float(np.median(F['R'][sel])),
            v_edges=v.tolist(), w_edges=w.tolist())
        print(f"bin{name}: {len(sel)} prims, cap min/med/max {cap.min()}/{int(np.median(cap))}/{cap.max()}, "
              f"bins not multiple of 32: {stats[name]['bins_under_warp']}, "
              f"bins needing old pool: {stats[name]['bins_filled_with_old']}, old {stats[name]['frac_old']:.1%}, "
              f"static {stats[name]['frac_static']:.1%}")

    # U: distmatch 排序後前 N 條 (不分桶)
    U = load(DM_SORTED)[:args.N]
    os.makedirs(f'{args.out}/binU', exist_ok=True)
    save(U, f'{args.out}/binU/jackal_primitives_{args.N}_binU.yaml')
    SU = np.array([p['states'][0] for p in U], float)
    v, w = uniform_edges()
    occ = np.bincount(bin_ids(SU[:, 3:5], v, w), minlength=NV * NW)
    stats['U'] = dict(n=len(U), occupancy_uniform=occ.tolist())
    print(f"binU: {len(U)} prims, uniform-bin occupancy min/med/max {occ.min()}/{int(np.median(occ))}/{occ.max()}, "
          f"bins <32: {np.sum(occ < 32)}")
    write_bins(f'{args.out}/binU.bins', v, w)
    json.dump(stats, open(f'{args.out}/build_stats.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
