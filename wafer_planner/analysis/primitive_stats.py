#!/usr/bin/env python3
"""
分析 slip 版基元庫 (wafer_planner/data/primitives) 的長度、多樣性、重複度，
並用 original_libs benchmark 的離散解 (DB-A* *_traj.yaml / iDb-A* trajraw-*.yaml) 反查實際使用的基元。
輸出: wafer_planner/results/analysis/original_libs/

選項 (預設行為與原本相同: long/short 全部 10000 條, 輸出到 v3/):
  --libs long short distmatch   要分析的庫 (long/short 由 chunks 讀, 其他類型讀
                                primitives/<kind>/jackal_primitives_10000_<kind>.bin
                                 的 bintoyaml 輸出)
  --n 1000                      只取每個庫的前 N 條 (= 規劃器實際用 N 條時的庫)
  --se2                         以 SE(2) 不變 (rotation_invariance: true) 的觀點
                                計算覆蓋 / 冗餘: 起點 yaw 不算距離, 終點取相對起點座標
  --out DIR
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse, glob, os, re, json, collections, subprocess
import numpy as np
import yaml
from scipy.spatial import cKDTree

WS = _WS
CH = f"{WS}/wafer_planner/data/primitives/chunks"
BENCH = f"{WS}/wafer_planner/results/benchmarks/original_libs"
OUT = f"{WS}/wafer_planner/results/analysis/original_libs"
L = yaml.CLoader
SE2 = False


def load_lib(kind, n=None):
    prims = []
    if os.path.exists(f"{CH}/{kind}_c0_im.bin.yaml"):
        for c in range(10):
            with open(f"{CH}/{kind}_c{c}_im.bin.yaml") as f:
                prims += yaml.load(f, Loader=L)
    else:
        # bintoyaml 會寫在輸入檔旁邊 -> 用 cache/ 裡的 symlink, 不在庫目錄留檔
        src = f"{WS}/wafer_planner/data/primitives/{kind}/jackal_primitives_10000_{kind}.bin"
        b = f"{WS}/wafer_planner/results/analysis/cache/{kind}_10000.bin"
        os.makedirs(os.path.dirname(b), exist_ok=True)
        if not os.path.exists(b):
            os.symlink(src, b)
        if not os.path.exists(b + ".p0.yaml") or \
                os.path.getmtime(b + ".p0.yaml") < os.path.getmtime(src):
            subprocess.run([f"{WS}/third_party/dynoplan/build/main_primitives", "--mode_gen_id", "11",
                            "--dynamics", "jackal", "--models_base_path",
                            f"{WS}/wafer_planner/data/models/", "--in_file", b],
                           check=True, stdout=subprocess.DEVNULL,
                           env=dict(os.environ, LD_LIBRARY_PATH=f"/opt/openrobots/lib:{WS}/third_party/crocoddyl_install/lib"))
        with open(b + ".p0.yaml") as f:
            prims = yaml.load(f, Loader=L)
    return prims[:n] if n else prims


def canon(X):
    # 起點座標系 (x=y=yaw=0)
    X = np.array(X, float)
    c, s = np.cos(X[0, 2]), np.sin(X[0, 2])
    d = X[:, :2] - X[0, :2]
    Y = X.copy()
    Y[:, 0] = c * d[:, 0] + s * d[:, 1]
    Y[:, 1] = -s * d[:, 0] + c * d[:, 1]
    Y[:, 2] = wrap(X[:, 2] - X[0, 2])
    return Y


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def features(prims):
    rows = []
    for p in prims:
        X = np.array(p["states"])
        n = len(X)
        dxy = X[-1, :2] - X[0, :2]
        seg = np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1)
        # 在起點航向座標系下的位移 (旋轉不變表示)
        th0 = X[0, 2]
        c, s = np.cos(-th0), np.sin(-th0)
        loc = np.array([c * dxy[0] - s * dxy[1], s * dxy[0] + c * dxy[1]])
        rows.append(dict(
            n=n, T=(n - 1) * 0.1, disp=np.linalg.norm(dxy), path=seg.sum(),
            th0=th0, v0=X[0, 3], w0=X[0, 4], th1=X[-1, 2], v1=X[-1, 3], w1=X[-1, 4],
            dth=wrap(X[-1, 2] - th0), lx=loc[0], ly=loc[1],
            vmean=np.mean(np.abs(X[:, 3])), vmax=np.max(np.abs(X[:, 3])),
            rev=bool(np.any(X[:, 3] < -0.05) and np.any(X[:, 3] > 0.05)),
            back=bool(np.mean(X[:, 3]) < 0),
            vw=np.max(np.abs(X[:, 3] * X[:, 4])),
            gx=X[-1, 0], gy=X[-1, 1]))
    return rows


def arr(rows, k):
    return np.array([r[k] for r in rows], dtype=float)


def state_emb(th, v, w):
    # 依 jackal distance 權重 (yaw 0.5, v 0.2, w 0.2) 嵌入, yaw 用 (cos,sin) 近似 so2 距離
    # SE(2) 模式: 套用時 yaw 由 offset 決定, 不再是距離的一部分
    if SE2:
        return np.c_[0.2 * v, 0.2 * w]
    return np.c_[0.5 * np.cos(th), 0.5 * np.sin(th), 0.2 * v, 0.2 * w]


def traj_emb(prims, K=10):
    # 軌跡形狀: 重取樣 K 點 (x,y,yaw) -> 向量, 用於找「形狀幾乎相同」的基元
    E = []
    for p in prims:
        X = canon(p["states"]) if SE2 else np.array(p["states"])
        t = np.linspace(0, len(X) - 1, K)
        xs = np.interp(t, np.arange(len(X)), X[:, 0])
        ys = np.interp(t, np.arange(len(X)), X[:, 1])
        th = np.interp(t, np.arange(len(X)), np.unwrap(X[:, 2]))
        E.append(np.r_[xs, ys, 0.5 * np.cos(th), 0.5 * np.sin(th)])
    return np.array(E)


# ------------------------------------------------------------------ 使用量反查
def build_index(libs):
    items, keys = [], []
    for kind, prims in libs.items():
        for i, p in enumerate(prims):
            A = np.array(p["actions"])
            if len(A) < 2:
                continue
            items.append((kind, i, A))
            keys.append(A[:2].ravel())
    return cKDTree(np.array(keys)), items


def match_solution(acts, idx):
    tree, items = idx
    acts = np.array(acts)
    used, i, miss = [], 0, 0
    while i < len(acts) - 1:
        best = None
        for c in tree.query_ball_point(acts[i:i + 2].ravel(), r=5e-4):
            kind, pid, A = items[c]
            m = len(A)
            if i + m <= len(acts) and np.allclose(acts[i:i + m], A, atol=1e-4):
                if best is None or m > len(best[2]):
                    best = (kind, pid, A)
        if best is None:
            i += 1; miss += 1
        else:
            used.append((best[0], best[1]))
            i += len(best[2])
    return used, miss


def main():
    global OUT, SE2
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", nargs="+", default=["long", "short"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--se2", action="store_true")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    OUT, SE2 = args.out, args.se2
    os.makedirs(OUT, exist_ok=True)
    libs = {k: load_lib(k, args.n) for k in args.libs}
    feats = {k: features(v) for k, v in libs.items()}
    summary = {}

    # 1) 長度 / 範圍統計
    for k, rows in feats.items():
        s = {}
        for key in ("n", "T", "disp", "path", "dth", "vmean", "vw"):
            a = np.abs(arr(rows, key)) if key == "dth" else arr(rows, key)
            s[key] = dict(min=a.min(), p10=np.percentile(a, 10), med=np.median(a),
                          p90=np.percentile(a, 90), max=a.max(), mean=a.mean())
        s["n_hist"] = dict(collections.Counter(arr(rows, "n").astype(int)))
        s["frac_reverse_gear_change"] = np.mean([r["rev"] for r in rows])
        s["frac_mostly_backward"] = np.mean([r["back"] for r in rows])
        s["frac_disp_lt_0.2"] = np.mean(arr(rows, "disp") < 0.2)
        s["frac_start_nearly_stopped"] = np.mean((np.abs(arr(rows, "v0")) < 0.2) & (np.abs(arr(rows, "w0")) < 0.4))
        summary[k] = s

    # 2) 多樣性: 起點狀態覆蓋 (DB-A* 只有 x,y 平移不變, 能否接上取決於 yaw,v,w)
    for k, rows in feats.items():
        S = state_emb(arr(rows, "th0"), arr(rows, "v0"), arr(rows, "w0"))
        G = state_emb(arr(rows, "th1") - (arr(rows, "th0") if SE2 else 0), arr(rows, "v1"), arr(rows, "w1"))
        tS = cKDTree(S)
        d, _ = tS.query(S, k=2)
        summary[k]["start_nn_dist_med"] = float(np.median(d[:, 1]))
        # 對每個基元終點, 有多少基元的起點在 delta 半徑內 (=可接續的分支數)
        # 位置不用比 (平移不變), 只比 yaw/v/w 的部分, delta=0.8 時 yaw+v+w 也要 <=0.8
        for delta in (0.3, 0.5, 0.8):
            cnt = np.array([len(c) for c in tS.query_ball_point(G, r=delta)])
            summary[k][f"successors_r{delta}"] = dict(
                med=float(np.median(cnt)), p10=float(np.percentile(cnt, 10)),
                zero=float(np.mean(cnt == 0)))
        # 3) 近似重複: 起點相近 且 軌跡形狀相近
        E = traj_emb(libs[k])
        tE = cKDTree(E)
        dE, nn = tE.query(E, k=2)
        summary[k]["shape_nn_dist_med"] = float(np.median(dE[:, 1]))
        for thr in (0.1, 0.2, 0.3):
            pairs = tE.query_pairs(r=thr)
            # 貪婪去重: 保留代表點數
            keep = np.ones(len(E), bool)
            for i, j in sorted(pairs):
                if keep[i] and keep[j]:
                    keep[j] = False
            summary[k][f"dedup_keep_r{thr}"] = int(keep.sum())
        np.save(f"{OUT}/{k}_shape_nn.npy", dE[:, 1])

    # 3b) 規劃器度量下的冗餘: 起點距離 <= r 且 (相對)終點距離 <= r 視為同一個基元
    def jdist(A, B):  # A:(n,5) B:(m,5) -> (n,m) jackal distance
        dp = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
        dy = np.abs(wrap(A[:, None, 2] - B[None, :, 2]))
        return dp + 0.5 * dy + 0.2 * np.abs(A[:, None, 3] - B[None, :, 3]) + 0.2 * np.abs(A[:, None, 4] - B[None, :, 4])
    for k in libs:
        P = libs[k]
        if SE2:
            P = [dict(states=canon(p["states"])) for p in P]
        S = np.array([p["states"][0] for p in P]); G = np.array([p["states"][-1] for p in P])
        n = len(P); B = 1000
        for r in (0.1, 0.2, 0.4):
            keep = np.ones(n, bool)
            for a in range(0, n, B):
                D = np.maximum(jdist(S[a:a + B], S), jdist(G[a:a + B], G))
                for ii in range(D.shape[0]):
                    i = a + ii
                    if keep[i]:
                        nb = np.where(D[ii] <= r)[0]
                        keep[nb[nb > i]] = False
            summary[k][f"planner_dedup_keep_r{r}"] = int(keep.sum())

    # 4) 實際使用 (original_libs benchmark) -- 只有 original_libs benchmark 跑過的庫 (long/short) 有意義
    bench_libs = {k: v for k, v in libs.items() if k in ("long", "short")}
    if not bench_libs or args.n:
        finish(summary, feats)
        return
    idx = build_index(bench_libs)
    usage = collections.Counter()
    per_run = []
    files = sorted(glob.glob(f"{BENCH}/dbastar/*/*_traj.yaml")) + \
        sorted(glob.glob(f"{BENCH}/idbastar/*/*trajraw-0.yaml"))
    for fn in files:
        m = re.search(r"/(dbastar|idbastar)/(barn\d)/(long|short|mixed)_(\d+)_r(\d)", fn)
        alg, mp, typ, N, r = m.groups()
        with open(fn) as f:
            d = yaml.load(f, Loader=L)
        if not d or not d.get("actions"):
            continue
        used, miss = match_solution(d["actions"], idx)
        for u in used:
            usage[u] += 1
        per_run.append(dict(alg=alg, map=mp, type=typ, N=int(N), rep=int(r),
                            n_used=len(used), n_unique=len(set(used)), miss_steps=miss,
                            n_actions=len(d["actions"]), used=[f"{a}:{b}" for a, b in used]))
    json.dump(per_run, open(f"{OUT}/usage_per_run.json", "w"))

    perN = collections.defaultdict(set)
    for r in per_run:
        for u in r["used"]:
            perN[(r["alg"], r["type"], r["N"])].add(u)
    summary["usage_per_lib"] = {f"{a}|{t}|{N}": dict(unique=len(v), frac=len(v) / N)
                                for (a, t, N), v in sorted(perN.items())}
    miss_by_alg = collections.defaultdict(lambda: [0, 0])
    for r in per_run:
        miss_by_alg[r["alg"]][0] += r["miss_steps"]; miss_by_alg[r["alg"]][1] += r["n_actions"]
    summary["miss_frac_by_alg"] = {a: v[0] / v[1] for a, v in miss_by_alg.items()}

    distinct = collections.defaultdict(set)
    for (kind, pid), c in usage.items():
        distinct[kind].add(pid)
    summary["usage"] = dict(
        solution_files=len(per_run),
        total_prim_instances=int(sum(usage.values())),
        distinct_long=len(distinct["long"]), distinct_short=len(distinct["short"]),
        unmatched_steps=int(sum(r["miss_steps"] for r in per_run)),
        top10=[(f"{k[0]}:{k[1]}", c) for k, c in usage.most_common(10)],
    )
    # 被用到的基元與全體的特徵比較
    for kind in bench_libs:
        ids = sorted(distinct[kind])
        if not ids:
            continue
        rows = feats[kind]
        sub = [rows[i] for i in ids]
        summary["usage"][f"{kind}_used_vs_all"] = {
            key: dict(used_med=float(np.median(np.abs(arr(sub, key)))),
                      all_med=float(np.median(np.abs(arr(rows, key)))))
            for key in ("n", "disp", "path", "vmean", "dth", "v0", "w0")}
        summary["usage"][f"{kind}_used_ids_max"] = int(max(ids))
    with open(f"{OUT}/usage_counts.csv", "w") as f:
        f.write("kind,id,count,n,disp,path,v0,w0,dth\n")
        for (kind, pid), c in usage.most_common():
            r = feats[kind][pid]
            f.write(f"{kind},{pid},{c},{r['n']},{r['disp']:.3f},{r['path']:.3f},{r['v0']:.3f},{r['w0']:.3f},{r['dth']:.3f}\n")

    finish(summary, feats)


def conv(o):
    if isinstance(o, dict):
        return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def finish(summary, feats):
    json.dump(conv(summary), open(f"{OUT}/summary.json", "w"), indent=1, ensure_ascii=False)
    np.save(f"{OUT}/feats.npy", {k: v for k, v in feats.items()}, allow_pickle=True)
    print(json.dumps(conv(summary), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
