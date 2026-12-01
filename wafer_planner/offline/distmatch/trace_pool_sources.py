#!/usr/bin/env python3
"""
把 distmatch 基元池 (chunks_<type>/canon_free.yaml) 的每條基元追回它的起終點對來源 (seg 真實片段 / syn 合成 / static 靜止).
  1. 每一對的來源: pairs/kinds.npy (sample_pairs.py 11-10 之後會寫); 沒有的話 (舊的池) 用同樣的參數重跑舊版
     sample_pairs.py 的抽樣 (亂數固定), 並檢查和 pairs/pairs_c*.txt 一樣.
  2. all_im.bin (各 chunk 優化後的基元依 c0..c9 串接, 每個 chunk 內照 pairs_c<c>.txt 的順序, 優化失敗的對被跳過)
     依順序和起終點對對齊 (起點 (yaw, v, ω) 相同).
  3. 池中每條基元是 all_im 某條基元切出來的一段 (split), 所以 (v, ω) 序列是父基元 (v, ω) 序列的連續一段
     ((v, ω) 不受 canon 的平移旋轉影響), 用這個找回父基元.
輸出 chunks_<type>/canon_free.yaml.kinds.npy (和 canon_free.yaml 同順序).
用法: python3 trace_pool_sources.py [--pool chunks_distmatch] [--n 16000 --frac_seg 0.40 --frac_static 0.15 --seed 1]
"""
import argparse
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sample_pairs as sp  # noqa: E402
from dedup_library import BUILD, LD, MODELS, PRIMS  # noqa: E402


def load(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.CSafeLoader)


def pair_kinds(args):
    """照 sample_pairs.main 的流程重抽一次, 回傳 (rows, kinds)."""
    rng = np.random.default_rng(args.seed)
    smp = sp.Sampler(np.load(f'{sp.OUT}/train_states.npz'), rng)
    rows, kinds = [], []
    for _ in range(args.n):
        u = rng.random()
        if u < args.frac_seg:
            x0, x1, T = smp.seg(); k = 'seg'
        elif u < args.frac_seg + args.frac_static:
            r = rng.integers(3)
            x0, x1, T = smp.syn(rest_start=r in (0, 2), rest_goal=r in (1, 2)); k = 'static'
        else:
            x0, x1, T = smp.syn(); k = 'syn'
        x0[3:5] = sp.slip_clip(*x0[3:5]); x1[3:5] = sp.slip_clip(*x1[3:5])
        th = rng.uniform(-np.pi, np.pi)
        x0, x1 = sp.rotate(x0, th), sp.rotate(x1, th)
        rows.append(np.r_[x0, x1, T]); kinds.append(k)
    return np.array(rows), np.array(kinds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', default='chunks_distmatch')
    ap.add_argument('--n', type=int, default=16000)
    ap.add_argument('--chunks', type=int, default=10)
    ap.add_argument('--frac_seg', type=float, default=0.40)
    ap.add_argument('--frac_static', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    d = f'{PRIMS}/{args.pool}'

    if os.path.exists(f'{d}/pairs/kinds.npy'):
        kinds = np.load(f'{d}/pairs/kinds.npy')
        rows = np.zeros((len(kinds), 11))
        for c in range(args.chunks):
            rows[c::args.chunks] = np.loadtxt(f'{d}/pairs/pairs_c{c}.txt')
        print('起終點對的來源 (pairs/kinds.npy):', {k: int((kinds == k).sum()) for k in ('seg', 'syn', 'static')})
    else:
        rows, kinds = pair_kinds(args)
        diff = max(np.abs(np.loadtxt(f'{d}/pairs/pairs_c{c}.txt') - rows[c::args.chunks]).max() for c in range(args.chunks))
        print(f'重抽的起終點對和 pairs/ 的最大差 {diff:.1e}', {k: int((kinds == k).sum()) for k in ('seg', 'syn', 'static')})
        assert diff < 1e-5

    with tempfile.TemporaryDirectory() as tmp:                 # bintoyaml 會把 yaml 寫在 bin 旁邊, 所以先複製
        subprocess.run(['cp', f'{d}/all_im.bin', tmp], check=True)
        subprocess.run([f'{BUILD}/main_primitives', '--dynamics', 'jackal', '--models_base_path', MODELS,
                        '--mode_gen_id', '11', '--in_file', f'{tmp}/all_im.bin'], check=True,
                       stdout=subprocess.DEVNULL, env=dict(os.environ, LD_LIBRARY_PATH=LD))
        par = []
        for k in range(100):
            if not os.path.exists(f'{tmp}/all_im.bin.p{k}.yaml'):
                break
            par += load(f'{tmp}/all_im.bin.p{k}.yaml')

    st = np.array([p['states'][0] for p in par], float)
    order = np.concatenate([np.arange(c, len(rows), args.chunks) for c in range(args.chunks)])
    j, a, worst = [], 0, 0.0
    for x in st:
        while (dd := np.abs(rows[order[a], 2:5] - x[2:5]).max()) >= 2e-5:
            a += 1
        j.append(order[a]); worst = max(worst, dd); a += 1
    pkind = kinds[np.array(j)]
    print(f'all_im {len(par)} 條對齊到起終點對 (跳過 {a - len(par)} 對優化失敗的), 起點最大差 {worst:.1e}')

    VW = [np.array(p['states'], float)[:, 3:5] for p in par]
    K = 3
    key = lambda x: tuple(np.round(x, 3).ravel())  # noqa: E731
    idx = defaultdict(list)
    for pi, X in enumerate(VW):
        for i in range(len(X) - K + 1):
            idx[key(X[i:i + K])].append((pi, i))
    pool = load(f'{d}/canon_free.yaml')
    out = []
    for q in pool:
        Y = np.array(q['states'], float)[:, 3:5]
        hits = {pkind[pi] for pi, i in idx.get(key(Y[:K]), [])
                if i + len(Y) <= len(VW[pi]) and np.abs(VW[pi][i:i + len(Y)] - Y).max() < 1e-6}
        out.append(hits.pop() if len(hits) == 1 else '?')
    out = np.array(out)
    print(f'池 {len(pool)} 條:', {k: int((out == k).sum()) for k in ('seg', 'split', 'syn', 'static', '?')}, '(? = 找不到或多於一種來源)')
    np.save(f'{d}/canon_free.yaml.kinds.npy', out)


if __name__ == '__main__':
    main()
