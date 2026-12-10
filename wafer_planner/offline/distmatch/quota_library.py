#!/usr/bin/env python3
"""
起點區域限額 + 航向分層排序的基元庫 (distmatch 生成的改良, 想法 1 + 3).

原本 distmatch: 起點 (v, ω) 照訓練解的分佈抽, 常見區域生出幾百條基元, 每個節點能接上 100～200 條候選
(long 只有 38～48 條); 排序在航向 = 0 的標準形式下做, 最後才隨機轉航向, 所以前 N 條的航向是隨機的.

這裡從同一個基元池 (chunks_distmatch/canon_free.yaml: 優化 + split + 碰撞過濾後的 25722 條標準形式基元)
重新挑選與排序:
  名額格   航向 H 等分 x 起點 (v, ω) 格 (v 每 dv、ω 每 dw, 以 0 為中心).
  權重     格 c 的權重 = q_c^β, q_c = 訓練解狀態落在 (v, ω) 格 c 的比例 (航向不分, 各航向相同).
           β = 1 照比例 (= 只做排序, 想法 3); β = 0.5 壓平 (想法 1 + 3); β = 0 有出現的格一律平均.
           訓練解沒出現過、但池裡有基元的格, 權重 = unseen (預設 0.5) x 最小的非零權重;
           --unseen 0 則不給名額 (輸出 distmatch_quota_seen_b<β>).
  輪流填   每一步挑 (已選數 + 1) / 權重 最小的格 (D'Hondt), 所以任何前 N 條都是按權重分好的小庫.
  格內挑選 標準形式下, 和這格已選基元的距離 max(起點距離, 終點距離) 最大的那條 (farthest-point);
           距離超過 cap 的都算「一樣不同」, 其中隨機挑 (--tiebreak random, 長度分佈跟池子一樣).
           (--tiebreak free 改挑訓練地圖上不碰撞比例較高的: 會偏向很短的基元, 位移中位數 0.2 m, 不建議.)
           航向在格內均勻亂數. 和全庫已選的基元起點、終點都在 r 以內 (去重, 同 dedup_library) 就跳過.
  池子先去掉起點到終點加權距離 <= min_prog 的基元 (終點會被合併回出發的節點, 白做; 池中約 4%).
所有起點都在原點 (平移不變), 給只有平移不變的規劃器用.
--se2: 旋轉版. 規劃器開 rotation_invariance (data/models_se2/jackal.yaml), 基元會被轉到節點的航向, 所以不分航向 (H = 1)、
       基元保持航向 0 的標準形式, 去重也在標準形式下做. 同一個庫開旋轉後每個節點的候選約多 10 倍, 所以庫只要約 1/10 大.
--random_yaw: 消融 (去掉航向分層, 想法 3): 名額格 (H x (v, ω) 格)、權重、格內挑選都不變, 只把航向從「該格的航向區間內
             隨機」改成「[-π, π) 任意隨機」(= 原本 distmatch 的隨機轉航向). 輸出 distmatch_quota_ryaw_b<β>.

輸出 data/primitives/<name>/jackal_primitives_<N>_<name>.bin, 前 N 條 = 挑選順序的前 N 條 (各 N 巢狀).
--drop seg: 消融, 從同一個池拿掉真實片段來的基元 (不重新生成, 所以沒有重新生成的雜訊).
用法: python3 quota_library.py --beta 0.5 [--name distmatch_quota_b0.5] [--total 10000] [--counts 500 1000 ...] [--pool chunks_<DM_TYPE>]
                               [--drop seg]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import heapq
import json
import os
import subprocess
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dedup_library import BUILD, LD, MODELS, PRIMS, W, jdist, save_yaml  # noqa: E402
from postprocess import se2  # noqa: E402

TRAIN = f'{_WS}/wafer_planner/data/training/train_states.npz'
COUNTS = (500, 1000, 2000, 3000, 4000, 5000, 8000, 10000)


def cell(v, w, dv, dw):
    return list(zip(np.round(np.asarray(v) / dv).astype(int), np.round(np.asarray(w) / dw).astype(int)))


def order(P, prefer, q_states, beta, H, dv, dw, r, cap, total, seed, yaw_mode='strat', unseen=0.5):
    """prefer: 每條基元在「一樣不同」時的優先度 (0～1, 越大越先挑)."""
    rng = np.random.default_rng(seed)
    S = np.array([p['states'][0] for p in P], float)            # 標準形式起點 (0, 0, 0, v, ω)
    G = np.array([p['states'][-1] for p in P], float)           # 標準形式終點
    cells = cell(S[:, 3], S[:, 4], dv, dw)
    members = {}
    for i, c in enumerate(cells):
        members.setdefault(c, []).append(i)
    qc = {}
    for c in cell(q_states[:, 3], q_states[:, 4], dv, dw):
        qc[c] = qc.get(c, 0) + 1 / len(q_states)
    wts = {c: qc[c] ** beta for c in members if c in qc}
    if unseen > 0:
        floor = unseen * min(wts.values())
        wts.update({c: floor for c in members if c not in wts})
    else:                                                       # 訓練解沒出現過的格不給名額
        members = {c: idx for c, idx in members.items() if c in wts}

    # 每個名額格 (h, c): 池中候選 = members[c], 各自到本格已選基元的最小距離
    slots = {}
    heap = []
    for h in range(H):
        for c, idx in members.items():
            slots[(h, c)] = dict(idx=np.array(idx), mind=np.full(len(idx), np.inf), avail=np.ones(len(idx), bool), n=0)
    for k, s in enumerate(rng.permutation(len(slots))):
        key = list(slots)[s]
        heapq.heappush(heap, (1 / wts[key[1]], k, key))
    tie = len(slots)

    picked, yaws, starts, ends = [], [], np.zeros((0, 5)), np.zeros((0, 5))
    while heap and len(picked) < total:
        _, _, key = heapq.heappop(heap)
        sl = slots[key]
        h = key[0]
        ok = False
        while sl['avail'].any():
            score = np.where(sl['avail'], np.minimum(sl['mind'], cap) * 1e3 + prefer[sl['idx']], -np.inf)
            j = int(np.argmax(score))
            i = sl['idx'][j]
            sl['avail'][j] = False
            if yaw_mode == 'canon':
                yaw = 0.0
            elif yaw_mode == 'random':
                yaw = rng.uniform(-np.pi, np.pi)
            else:
                yaw = (h + rng.uniform()) * 2 * np.pi / H - np.pi
            X = se2(np.array(P[i]['states'], float), (0.0, 0.0, yaw))
            if len(picked) and (np.maximum(jdist(X[:1], starts), jdist(X[-1:], ends)) <= r).any():
                continue
            ok = True
            break
        if not ok:
            continue                                            # 這格沒有可用的了
        picked.append(i)
        yaws.append(yaw)
        starts = np.vstack([starts, X[:1]])
        ends = np.vstack([ends, X[-1:]])
        d = np.maximum(jdist(S[i:i + 1], S[sl['idx']]), jdist(G[i:i + 1], G[sl['idx']]))[0]
        sl['mind'] = np.minimum(sl['mind'], d)
        sl['n'] += 1
        tie += 1
        heapq.heappush(heap, ((sl['n'] + 1) / wts[key[1]], tie, key))
        if len(picked) % 20000 == 0:
            print(f'已挑 {len(picked)} 條', flush=True)
    stats = dict(n_pool=len(P), n_cells=len(members), n_slots=len(slots), n_picked=len(picked),
                 weights={f'{c[0] * dv:+.1f},{c[1] * dw:+.1f}': round(w, 4) for c, w in sorted(wts.items())})
    return picked, yaws, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--name', default=None)
    ap.add_argument('--H', type=int, default=16, help='航向等分數')
    ap.add_argument('--se2', action='store_true',
                    help='旋轉版: 規劃器開 rotation_invariance (data/models_se2), 基元保持航向 0 的標準形式, 不分航向 (H = 1)')
    ap.add_argument('--unseen', type=float, default=0.5,
                    help='訓練解沒出現過的格的權重 = unseen x 最小的非零權重; 0 = 不給名額')
    ap.add_argument('--random_yaw', action='store_true',
                    help='消融 (去掉航向分層): 名額格與挑選流程不變 (H 格), 只把航向從「該格的航向區間內」改成 [-π, π) 任意隨機')
    ap.add_argument('--dv', type=float, default=0.4)
    ap.add_argument('--dw', type=float, default=0.8)
    ap.add_argument('--r', type=float, default=0.4, help='去重半徑 (同 dedup_library)')
    ap.add_argument('--cap', type=float, default=0.8, help='格內 farthest-point 距離上限')
    ap.add_argument('--tiebreak', choices=['random', 'free'], default='random')
    ap.add_argument('--min_prog', type=float, default=0.4, help='起點到終點的加權距離下限')
    ap.add_argument('--total', type=int, default=10000)
    ap.add_argument('--counts', nargs='+', type=int, default=list(COUNTS))
    ap.add_argument('--write_all', action='store_true', help='另外輸出整個庫 (N = 實際挑到的條數, 例如 --total 很大時的上限)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train', default=TRAIN, help='訓練解狀態 (權重 q 用; 工廠庫用 data/training_fab/train_states.npz)')
    ap.add_argument('--pool', default='chunks_distmatch',
                    help='基元池所在的中間檔資料夾 (data/primitives/ 底下, 生成腳本的 chunks_<DM_TYPE>)')
    ap.add_argument('--drop', nargs='+', default=[], choices=['seg', 'syn', 'static', 'split'],
                    help='消融: 從同一個池拿掉這些來源的基元 (先跑 trace_pool_sources.py), 不重新生成; '
                         '其餘基元的亂數 tiebreak 和完整池時相同')
    args = ap.parse_args()
    yaw_mode = 'canon' if args.se2 else 'random' if args.random_yaw else 'strat'
    if yaw_mode == 'canon':
        args.H = 1
    tag = {'canon': '_se2', 'random': '_ryaw', 'strat': ''}[yaw_mode]
    if args.unseen == 0:
        tag += '_seen'
    name = args.name or f'distmatch_quota{tag}_b{args.beta:g}'
    out = f'{PRIMS}/{name}'
    os.makedirs(out, exist_ok=True)
    with open(f'{PRIMS}/{args.pool}/canon_free.yaml') as f:
        P = yaml.load(f, Loader=yaml.CSafeLoader)
    ff = np.load(f'{PRIMS}/{args.pool}/canon_free.yaml.free_frac.npy')
    free = ff[ff >= 0.1]                                        # canon_free = free_frac >= 0.1 的那些, 順序不變
    assert len(free) == len(P), (len(free), len(P))
    S = np.array([p['states'][0] for p in P], float)
    G = np.array([p['states'][-1] for p in P], float)
    dth = np.abs(np.arctan2(np.sin(G[:, 2] - S[:, 2]), np.cos(G[:, 2] - S[:, 2])))
    prog = (W[0] * np.hypot(G[:, 0] - S[:, 0], G[:, 1] - S[:, 1]) + W[1] * dth
            + W[2] * np.abs(G[:, 3] - S[:, 3]) + W[3] * np.abs(G[:, 4] - S[:, 4]))
    keep = prog > args.min_prog
    P, free = [p for p, k in zip(P, keep) if k], free[keep]
    prefer = free if args.tiebreak == 'free' else np.random.default_rng(args.seed + 1).random(len(P))
    if args.drop:
        kinds = np.load(f'{PRIMS}/{args.pool}/canon_free.yaml.kinds.npy')[keep]
        sel = ~np.isin(kinds, args.drop)
        P, free, prefer = [p for p, k in zip(P, sel) if k], free[sel], prefer[sel]
        print(f'drop {args.drop}: 池 {len(sel)} -> {len(P)} 條', flush=True)
    q = np.load(args.train)['states']
    picked, yaws, stats = order(P, prefer, q, args.beta, args.H, args.dv, args.dw, args.r, args.cap, args.total, args.seed,
                                yaw_mode, args.unseen)
    stats['n_removed_min_prog'] = int((~keep).sum())
    print(json.dumps({k: v for k, v in stats.items() if k != 'weights'}), flush=True)
    with open(f'{out}/{name}.json', 'w') as f:
        json.dump(dict(vars(args), **stats), f, indent=1)
    lib = [dict(states=se2(np.array(P[i]['states'], float), (0.0, 0.0, y)).tolist(), actions=P[i]['actions'])
           for i, y in zip(picked, yaws)]
    counts = sorted(set(args.counts) | ({len(lib)} if args.write_all else set()))
    for N in counts:
        if N > len(lib):
            break
        y = f'{out}/jackal_primitives_{N}_{name}.yaml'
        b = f'{out}/jackal_primitives_{N}_{name}.bin'
        save_yaml(lib[:N], y)
        subprocess.run([f'{BUILD}/main_primitives', '--dynamics', 'jackal', '--models_base_path', MODELS,
                        '--mode_gen_id', '12', '--in_file', y, '--out_file', b], check=True,
                       stdout=subprocess.DEVNULL, env=dict(os.environ, LD_LIBRARY_PATH=LD))
        os.remove(y)
        print(f'N={N} -> {b}', flush=True)


if __name__ == '__main__':
    main()
