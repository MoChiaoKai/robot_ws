#!/usr/bin/env python3
"""
基元對 BARN 地圖的「可用性」:
  取 original_libs benchmark 所有解軌跡經過的狀態 (= 規劃器實際會走到的狀態分佈),
  對每個狀態 s, 一個基元 p 「可套用」= jackal 距離(yaw,v,w 部分) <= delta*alpha = 0.4
  (x,y 平移不變, 不旋轉); 「可用」= 可套用 且 平移到 s 後整條不碰撞。
輸出 wafer_planner/results/analysis/original_libs/map_relevance.json 與 per-primitive 計數。

選項 (預設與原本相同):
  --libs long short distmatch  --n N (只取前 N 條)  --out DIR
  --se2  以 rotation_invariance: true 的規劃器評估: 「可套用」只比 (v,w)
         (0.2|dv| + 0.2|dw| <= 0.4), 擺放時基元先轉到起點座標系再旋轉到 s 的 yaw
注意: 這裡的經過狀態來自 original_libs benchmark 在測試地圖上的解, 只用於「評估」, 不用於生成。
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse, glob, json, os, sys
import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt

WS = _WS
CH = f"{WS}/wafer_planner/data/primitives/chunks"
BENCH = f"{WS}/wafer_planner/results/benchmarks/original_libs"
ENVS = f"{WS}/wafer_planner/data/envs/jackal"
OUT = f"{WS}/wafer_planner/results/analysis/original_libs"
L = yaml.CLoader
RES = 0.02
R_APPLY = 0.4
N_VISIT = 400  # 每張地圖抽樣的經過狀態數
rng = np.random.default_rng(0)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from primitive_stats import load_lib as _load_lib, canon  # noqa: E402


def load_lib(kind, n=None):
    return [np.array(p["states"], float) for p in _load_lib(kind, n)]


def edt_map(env):
    e = yaml.load(open(f"{ENVS}/{env}.yaml"), Loader=L)["environment"]
    lo, hi = np.array(e["min"]), np.array(e["max"])
    shape = np.ceil((hi - lo) / RES).astype(int)
    free = np.ones(shape, bool)
    for o in e["obstacles"]:
        c, s = np.array(o["center"]), np.array(o["size"])
        a = np.floor((c - s / 2 - lo) / RES).astype(int)
        b = np.ceil((c + s / 2 - lo) / RES).astype(int)
        free[max(a[0], 0):b[0], max(a[1], 0):b[1]] = False
    # 邊界外視為障礙: 補一圈
    free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = False
    return distance_transform_edt(free) * RES, lo, shape


def collides(D, lo, shape, X):
    # 車體 0.508x0.43 用兩個圓覆蓋: 圓心沿車身 ±0.127, 半徑 0.25
    pts = []
    for off in (-0.127, 0.127):
        pts.append(X[..., :2] + off * np.stack([np.cos(X[..., 2]), np.sin(X[..., 2])], -1))
    P = np.stack(pts, -2)  # (..., 2, 2)
    ij = np.floor((P - lo) / RES).astype(int)
    out = (ij[..., 0] < 0) | (ij[..., 1] < 0) | (ij[..., 0] >= shape[0]) | (ij[..., 1] >= shape[1])
    ij[..., 0] = np.clip(ij[..., 0], 0, shape[0] - 1)
    ij[..., 1] = np.clip(ij[..., 1], 0, shape[1] - 1)
    d = D[ij[..., 0], ij[..., 1]]
    bad = out | (d < 0.25)
    return bad.reshape(bad.shape[0], -1).any(1)


def visited_states(env):
    S = []
    for fn in glob.glob(f"{BENCH}/dbastar/{env}/*_traj.yaml") + \
            glob.glob(f"{BENCH}/idbastar/{env}/*trajraw-*.yaml") + \
            glob.glob(f"{BENCH}/idbastar/{env}/*trajopt-*.yaml"):
        d = yaml.load(open(fn), Loader=L)
        if d and d.get("states"):
            S.append(np.array(d["states"]))
    S = np.concatenate(S)
    return S[rng.choice(len(S), size=min(N_VISIT, len(S)), replace=False)]


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", nargs="+", default=["long", "short"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--se2", action="store_true")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    libs = {k: load_lib(k, args.n) for k in args.libs}
    if args.se2:
        libs = {k: [canon(p) for p in v] for k, v in libs.items()}
    res = {}
    for kind, prims in libs.items():
        n = len(prims)
        S0 = np.array([p[0] for p in prims])
        # 依長度分組 padding 以向量化
        maxlen = max(len(p) for p in prims)
        PAD = np.stack([np.vstack([p, np.repeat(p[-1:], maxlen - len(p), 0)]) for p in prims])
        applicable = np.zeros(n, int)
        usable = np.zeros(n, int)
        per_map = {}
        for env in ("barn0", "barn4", "barn5"):
            D, lo, shape = edt_map(env)
            # 每個庫都用同一組經過狀態 (原版共用一個 rng, 各庫抽到的狀態不同)
            rng.bit_generator.state = np.random.default_rng(int(env[4:])).bit_generator.state
            V = visited_states(env)
            app_m = np.zeros(n, int); use_m = np.zeros(n, int)
            for s in V:
                dist = 0.2 * np.abs(S0[:, 3] - s[3]) + 0.2 * np.abs(S0[:, 4] - s[4])
                if not args.se2:
                    dist += 0.5 * np.abs(wrap(S0[:, 2] - s[2]))
                idx = np.where(dist <= R_APPLY)[0]
                app_m[idx] += 1
                if len(idx) == 0:
                    continue
                X = PAD[idx].copy()
                if args.se2:
                    c, sn = np.cos(s[2]), np.sin(s[2])
                    x, y = X[..., 0].copy(), X[..., 1].copy()
                    X[..., 0], X[..., 1] = c * x - sn * y, sn * x + c * y
                    X[..., 2] = X[..., 2] + s[2]
                X[..., :2] += s[:2]
                ok = ~collides(D, lo, shape, X)
                use_m[idx[ok]] += 1
            applicable += app_m; usable += use_m
            per_map[env] = dict(
                visited_samples=len(V),
                mean_applicable_per_state=float(app_m.sum() / len(V)),
                mean_usable_per_state=float(use_m.sum() / len(V)),
                frac_lib_never_applicable=float(np.mean(app_m == 0)),
                frac_lib_never_usable=float(np.mean(use_m == 0)),
                visited_speed_med=float(np.median(np.abs(V[:, 3]))),
                visited_w_med=float(np.median(np.abs(V[:, 4]))),
                visited_speed_p90=float(np.percentile(np.abs(V[:, 3]), 90)),
                visited_w_p90=float(np.percentile(np.abs(V[:, 4]), 90)))
        res[kind] = dict(per_map=per_map,
                         frac_never_applicable_all_maps=float(np.mean(applicable == 0)),
                         frac_never_usable_all_maps=float(np.mean(usable == 0)),
                         start_speed_med=float(np.median(np.abs(S0[:, 3]))),
                         start_w_med=float(np.median(np.abs(S0[:, 4]))))
        np.save(f"{OUT}/{kind}_usable_counts.npy", usable)
        np.save(f"{OUT}/{kind}_applicable_counts.npy", applicable)
    json.dump(res, open(f"{OUT}/map_relevance.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
