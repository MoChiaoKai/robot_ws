#!/usr/bin/env python3
"""
安全走廊 + 最小 jerk 曲線 (MINCO 類): 用 db-A* 的路線切走廊, 用它的時間分配, 解一個 QP 得到平滑軌跡.

為什麼   db-A* 給的不只是路線形狀: 每個 state 都帶時間. 走廊法最難的就是「每段分多少時間」,
         這裡直接用 db-A* 的時間 (乘上 rate). 每個粗略 state 長一個無障礙的軸對齊方塊,
         軌跡在對應的時刻必須落在方塊裡 -> 繞法 (homotopy) 與時間都跟著 db-A*.
表示     平坦輸出 p(t) = (x, y), 分段 7 次多項式 (中間每段約 0.5 s, 頭尾各一段 end_t 長的直線段), 段間 C^4 連續
成本     ∫ |p'''|^2 + rho |p''''|^2   (線 jerk ~ p''' 切向, 角 jerk ~ p'''' 法向)
約束     起點: p = 起點, p' = p'' = 0, p''' 沿起始航向 (向前), p'''' 與 p^(5) 的法向分量 = 0 (起步不轉)
         終點: p = 終點, p' = p'' = p''' = 0, 從終點航向進場, p'''' 與 p^(5) 的法向分量 = 0
         走廊: 第 j 個粗略 state 對應的時刻 (取最近的 dt 格點), p 落在它的方塊內
               (多級膨脹: 窄道裡用較小的膨脹半徑, 不縮成一個點; 不切段時倒車片段不放方塊)
         速度、加速度上限 (八邊形線性近似; 加速度上限也涵蓋側滑); jerk 不放進 QP, 和 DDP 一樣做 rate 搜尋, 由 check 判定
序列 QP  平坦輸出在低速時轉向幾乎不花成本, 但換算成角 jerk (~ 法向 4 階導數 / v) 很大;
         db-A* 基元又有原地轉 (平坦輸出做不到). 所以解 scp_iters 輪: 用上一輪的航向 / 速度線性化,
         加上角 jerk 主項的二次成本, 並要求中段沿航向的速度 >= v_min
轉換     在 dt = 0.1 取樣, 每一步的航向 = 這一步的弦方向, v = 弦長 / dt -> 位置精確落在曲線上;
         a、alpha、jerk 由差分得到, 再用 Refiner.dynamics_raw rollout (與其他方法同一個模型, 沒有 gap)
離散 SQP 曲線的 jerk 成本只是近似 (低速轉向在曲線上便宜, 換算成角 jerk 很貴). 以曲線的取樣位置為初始值,
         在與 check 相同的離散模型上直接最佳化取樣位置 (DiscSQP):
           成本 Σ (線 jerk / 5)^2 + (角 jerk / 10)^2 (= 評估指標)
           jerk、v、w、a、alpha、側滑上限與車體到障礙物距離 -> 線性化 + 彈性鬆弛; 走廊、起終點航向 -> 硬約束
           Gauss-Newton + 依局部速度加權的近端項 (信賴域), 只接受 merit 下降的步
         曲線 QP 在短時間下無解時, 先拿掉上限 (再不行連走廊) 解一條初始曲線, 上限交給 SQP
終端     與 mppi_ms 相同的 settle (煞車 + 原地轉向) 收尾
時間     與公平 DDP 相同: 粗略時長乘上 rates (由短到長), 取第一個通過全部檢查的
檢查     mppi_refine.check

用法
  .venv_gpu/bin/python corridor_minjerk.py --env barn5 --coarse <*_traj.yaml>
"""
import argparse
import math
import time
from math import factorial

import numpy as np
import osqp
import scipy.sparse as sp
import torch
import yaml

from mppi_refine import (A_MAX, ALPHA_MAX, DT, J_A_MAX, J_AL_MAX, MU_G, V_MAX, W_MAX, Refiner, Sdf, check,
                         clearance, metrics)
from mppi_ms import MS_W, RATES, settle

DEG = 7
NC = DEG + 1
CW = dict(rho=0.05, r_infl=(0.26, 0.20, 0.14), box_max=0.5, piece_t=0.5, end_t=0.3, align=100.0, align_t=1.0, cont=4, v_frac=0.9, a_frac=0.9,
          scp_iters=3, v_min=0.3, v_floor=0.2, ang_w1=1.0, ang_w2=1.0,
          j_frac=0.9, box_v_min=0.05, dep_dist=0.3, rot_tol=0.05,
          split=False, stop_v=0.1, stop_rot=0.3, min_seg=0.15, tmin_margin=1.3,
          sqp=True, sqp_iters=40, sqp_frac=0.9, sqp_margin=0.03, sqp_mu=100.0, sqp_rho=1e3, sqp_rho_min=1.0,
          sqp_tol=1e-4, sqp_active=0.3, sqp_vref=1.0)
OCT = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]    # 八邊形內近似 |.| <= 上限


# ------------------------------------------------------------------ 走廊
class Corridor:
    """自由空間 = 中心到障礙物距離 > r_infl 的格點; 從種子點往四個方向長出最大的軸對齊方塊.
    r_infl 可以是由大到小的多個等級: 用種子點所在的最大等級長方塊 (窄道裡用小的, 不要縮成一個點);
    走廊只負責繞法, 車體不撞由離散 SQP 的距離約束負責."""

    def __init__(self, sdf, r_infl, box_max):
        self.lo, self.res = sdf.lo, sdf.res
        self.S = []
        for r in np.atleast_1d(r_infl):
            free = (sdf.D.numpy() > r).astype(np.int32)
            S = np.zeros((free.shape[0] + 1, free.shape[1] + 1), np.int64)      # 積分影像
            S[1:, 1:] = free.cumsum(0).cumsum(1)
            self.S.append(S)
        self.nx, self.ny = sdf.D.shape
        self.cap = int(round(box_max / self.res))

    def _full(self, i0, i1, j0, j1):
        S = self.S[self.lv]
        n = (i1 - i0 + 1) * (j1 - j0 + 1)
        return S[i1 + 1, j1 + 1] - S[i0, j1 + 1] - S[i1 + 1, j0] + S[i0, j0] == n

    def box(self, p):
        i = int(round((p[0] - self.lo[0]) / self.res))
        j = int(round((p[1] - self.lo[1]) / self.res))
        i = min(max(i, 0), self.nx - 1)
        j = min(max(j, 0), self.ny - 1)
        for self.lv in range(len(self.S)):
            if self._full(i, i, j, j):
                break
        else:                                      # 種子點本身太貼近障礙: 只給一點點空間 (db-A* 已確認車體可通過)
            e = 0.02
            return np.array([p[0] - e, p[1] - e]), np.array([p[0] + e, p[1] + e])
        i0 = i1 = i
        j0 = j1 = j
        grow = True
        while grow:
            grow = False
            if i0 > 0 and i - i0 < self.cap and self._full(i0 - 1, i0 - 1, j0, j1):
                i0 -= 1; grow = True
            if i1 < self.nx - 1 and i1 - i < self.cap and self._full(i1 + 1, i1 + 1, j0, j1):
                i1 += 1; grow = True
            if j0 > 0 and j - j0 < self.cap and self._full(i0, i1, j0 - 1, j0 - 1):
                j0 -= 1; grow = True
            if j1 < self.ny - 1 and j1 - j < self.cap and self._full(i0, i1, j1 + 1, j1 + 1):
                j1 += 1; grow = True
        lo = self.lo + self.res * np.array([i0, j0])
        hi = self.lo + self.res * np.array([i1, j1])
        return lo, hi


# ------------------------------------------------------------------ 分段多項式
def basis(s, r, h):
    """第 r 階導數的基底 (局部時間 s = tau / h ∈ [0, 1], 係數乘上 h^-r)."""
    b = np.zeros(NC)
    for k in range(r, NC):
        b[k] = factorial(k) / factorial(k - r) * s ** (k - r)
    return b / h ** r


def hess(r, h):
    """∫_0^h |d^r p / dt^r|^2 dt 對單段係數的 Hessian."""
    Q = np.zeros((NC, NC))
    for k in range(r, NC):
        for l in range(r, NC):
            ck = factorial(k) / factorial(k - r)
            cl = factorial(l) / factorial(l - r)
            Q[k, l] = ck * cl / (k + l - 2 * r + 1)
    return Q * h / h ** (2 * r)


class Spline:
    def __init__(self, C, H):
        self.C, self.H = C, np.asarray(H)            # C (M, 2, NC), H 各段時長
        self.t0 = np.r_[0.0, np.cumsum(self.H)[:-1]]

    def locate(self, t):
        i = int(np.clip(np.searchsorted(self.t0, t, side='right') - 1, 0, len(self.H) - 1))
        return i, min(max((t - self.t0[i]) / self.H[i], 0.0), 1.0)

    def __call__(self, t, r=0):
        t = np.atleast_1d(t)
        out = np.zeros((len(t), 2))
        for n in range(len(t)):
            i, s = self.locate(t[n])
            out[n] = self.C[i] @ basis(s, r, self.H[i])
        return out


def pieces(T, w):
    """各段時長: 頭尾各一段短直線段 (end_t), 中間均分 (約 piece_t)."""
    e = min(w['end_t'], T / 4)
    m = max(1, int(round((T - 2 * e) / w['piece_t'])))
    return np.r_[e, np.full(m, (T - 2 * e) / m), e]


def solve_qp(p0, th0, p1, th1, T, boxes, w, ref=None):
    """回傳 Spline 或 None (QP 無解). ref = 上一輪的曲線 (序列 QP: 在它的航向 / 速度附近線性化)."""
    H = pieces(T, w)
    M = len(H)
    nv = M * 2 * NC
    loc = Spline(np.zeros((M, 2, NC)), H).locate

    def idx(i, d):
        return (i * 2 + d) * NC

    P = sp.block_diag([w.get('jerk_w', 1.0) * hess(3, H[i]) + w['rho'] * hess(4, H[i]) + 1e-9 * np.eye(NC)
                       for i in range(M) for _ in range(2)]).toarray()
    rows, lo, hi = [], [], []

    def add(coef, l, u):
        """coef: dict {var index start: row vector (NC)}."""
        r = np.zeros(nv)
        for k, v in coef.items():
            r[k:k + NC] += v
        rows.append(r); lo.append(l); hi.append(u)

    def along(i, s, r, vec):
        return {idx(i, 0): vec[0] * basis(s, r, H[i]), idx(i, 1): vec[1] * basis(s, r, H[i])}

    h0 = np.array([math.cos(th0), math.sin(th0)]); n0 = np.array([-h0[1], h0[0]])
    h1 = np.array([math.cos(th1), math.sin(th1)]); n1 = np.array([-h1[1], h1[0]])
    last = M - 1
    # 對準: 起步後 / 進場前 align_t 秒內懲罰 ∫ (n . p')^2 (法向速度)
    # 平坦輸出的 jerk 成本不在乎「低速時轉向」, 但低速轉向換算成角 jerk 很大 -> 要在還有速度時先對準航向
    for t in np.linspace(0, T, int(T / 0.02) + 1):
        for n_, ok in ((n0, t <= w['align_t']), (n1, t >= T - w['align_t'])):
            if not ok:
                continue
            i, s = loc(t)
            g = np.zeros(nv)
            for d in range(2):
                g[idx(i, d):idx(i, d) + NC] = n_[d] * basis(s, 1, H[i])
            P += w['align'] * 0.02 * np.outer(g, g)
    # 序列 QP: 用上一輪的航向 h、法向 n、速度 v 線性化
    #   角 jerk 主項 w'' ~ (n . p'''') / v, w' ~ (n . p''') / v -> 二次成本 (直接壓低速時的急轉)
    #   中段 (上一輪速度超過 v_min 之後、再降到 v_min 之前) 要求沿航向的速度 h . p' >= v_min (不准停下來急轉)
    vmin_rows = []
    if ref is not None:
        ts = np.arange(DT, T - DT / 2, DT)
        d1 = ref(ts, 1)
        vr = np.linalg.norm(d1, axis=1)
        fast = np.where(vr >= w['v_min'])[0]
        for k, t in enumerate(ts):
            if vr[k] < 1e-3:
                continue
            hh = d1[k] / vr[k]
            nn = np.array([-hh[1], hh[0]])
            i, s = loc(t)
            vf = max(vr[k], w['v_floor'])
            for r, wt in ((3, w['ang_w1']), (4, w['ang_w2'])):
                g = np.zeros(nv)
                for d in range(2):
                    g[idx(i, d):idx(i, d) + NC] = nn[d] * basis(s, r, H[i]) / vf
                P += wt * DT * np.outer(g, g)
            if len(fast) and fast[0] <= k <= fast[-1]:
                vmin_rows.append((along(i, s, 1, hh), w['v_min']))
    P = sp.csc_matrix(P)
    for coef, vm in vmin_rows:
        add(coef, vm, np.inf)
    for d in range(2):
        add({idx(0, d): basis(0, 0, H[0])}, p0[d], p0[d])
        add({idx(last, d): basis(1, 0, H[last])}, p1[d], p1[d])
        for r in (1, 2):
            add({idx(0, d): basis(0, r, H[0])}, 0, 0)
        for r in (1, 2, 3):
            add({idx(last, d): basis(1, r, H[last])}, 0, 0)
    # 起點: p''' 沿 h0 向前; 更高階導數法向 = 0 -> 第一段直線
    add(along(0, 0, 3, h0), 0, np.inf)
    for r in range(3, NC):
        add(along(0, 0, r, n0), 0, 0)
    # 終點: 從 h1 方向進場 -> p''''(T) = -c h1 (c >= 0); 更高階導數法向 = 0 -> 最後一段直線
    add(along(last, 1, 4, h1), -np.inf, 0)
    for r in range(4, NC):
        add(along(last, 1, r, n1), 0, 0)
    # 段間連續
    for i in range(M - 1):
        for d in range(2):
            for r in range(w['cont'] + 1):
                add({idx(i, d): basis(1, r, H[i]), idx(i + 1, d): -basis(0, r, H[i + 1])}, 0, 0)
    # 走廊
    for t, (blo, bhi) in boxes:
        i, s = loc(t)
        for d in range(2):
            add({idx(i, d): basis(s, 0, H[i])}, blo[d], bhi[d])
    # 速度、加速度、jerk 上限 (每 dt 檢查一次; 八邊形: d . p^(r) <= lim * cos(pi/8) 保證 |p^(r)| <= lim)
    # 加速度上限同時涵蓋側滑: |v w| = 側向加速度 <= |p''| <= A_MAX < mu g
    lims = ((1, w['v_frac'] * V_MAX), (2, w['a_frac'] * A_MAX), (3, w['j_frac'] * J_A_MAX))
    for t in np.arange(0, T + 1e-9, DT):
        i, s = loc(t)
        for r, lim in lims:
            b = basis(s, r, H[i])
            for cx, cy in OCT:
                add({idx(i, 0): cx * b, idx(i, 1): cy * b}, -np.inf, lim * math.cos(math.pi / 8))
    A = sp.csc_matrix(np.array(rows))
    prob = osqp.OSQP()
    prob.setup(P, np.zeros(nv), A, np.array(lo), np.array(hi), verbose=False, eps_abs=1e-7, eps_rel=1e-7,
               max_iter=200000, polishing=True)
    res = prob.solve()
    if res.info.status not in ('solved', 'solved inaccurate'):
        return None
    return Spline(res.x.reshape(M, 2, NC), H)


# ------------------------------------------------------------------ 曲線 -> jerk 控制
def to_controls(spl, x0, T):
    """取樣後每一步的航向 = 弦方向, v = 弦長 / dt (位置精確落在曲線上, 晚一步: 起點 v = 0);
    a、alpha 由差分得到 -> jerk. 回傳 U (N + 1, 2)."""
    N = int(round(T / DT))
    q = spl(np.arange(N + 1) * DT)
    q[0] = x0[:2]
    r = np.vstack([q[:1], q])                    # r_0 = r_1 = 起點
    ch = np.diff(r, axis=0)                      # (N + 1, 2)
    th = np.zeros(N + 2); v = np.zeros(N + 2)
    th[0] = th[1] = x0[2]
    hd = np.array([math.cos(x0[2]), math.sin(x0[2])])
    v[1] = ch[1] @ hd / DT
    for k in range(2, N + 1):
        a = math.atan2(ch[k, 1], ch[k, 0])
        th[k] = th[k - 1] + math.atan2(math.sin(a - th[k - 1]), math.cos(a - th[k - 1]))
        v[k] = np.linalg.norm(ch[k]) / DT
    th[N + 1] = th[N]
    w = np.zeros(N + 2)
    w[1:N] = np.diff(th[1:N + 1]) / DT
    a = np.r_[0.0, np.diff(v) / DT]
    al = np.r_[0.0, np.diff(w) / DT]
    U = np.c_[np.diff(a), np.diff(al)] / DT
    return U


def rollout(x0, U):
    X = [torch.tensor(x0, dtype=torch.float32)[None]]
    Ut = torch.tensor(U, dtype=torch.float32)
    for k in range(len(U)):
        X.append(Refiner.dynamics_raw(X[-1], Ut[k:k + 1]))
    return torch.cat(X).numpy()


# ------------------------------------------------------------------ 離散 SQP 精修
# 變數 = 取樣位置 r_k (k = 0..N+1; r_0 = r_1 = 起點 (v_0 = 0, 晚一步), r_{N+1} = 終點).
# 航向 = 弦方向 -> v、w、a、alpha、jerk 都是 r 的精確函數, 與 rollout / check 用的離散模型完全相同 (沒有近似).
# 最後多一步把 a、alpha 歸零 (終點完全靜止).
def disc_traj(R, th0):
    """R (N+2, 2) float64 -> dict: 狀態序列 (N+3 個, 含歸零那一步) 與控制 (N+2 個)."""
    z1 = R.new_zeros(1)
    ch = R[1:] - R[:-1]                                   # 弦 ch_0..ch_N (ch_0 = 0)
    hd = torch.stack([torch.cos(th0), torch.sin(th0)])
    v = torch.cat([z1, (ch[1] @ hd)[None] / DT, torch.sqrt((ch[2:] ** 2).sum(1) + 1e-14) / DT, z1])
    prev = torch.cat([hd[None], ch[2:-1]])
    nxt = ch[2:]
    cr, dt_ = prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0], (prev * nxt).sum(1)
    ok = cr ** 2 + dt_ ** 2 > 1e-24                       # 弦長為 0 (停住) 時 atan2(0, 0) 的梯度沒有定義
    rel = torch.atan2(torch.where(ok, cr, 0.0), torch.where(ok, dt_, 1.0))   # θ_k - θ_{k-1}, k = 2..N
    om = torch.cat([z1, rel / DT, z1, z1])
    th = th0 + torch.cat([z1, z1, torch.cumsum(rel, 0), rel.sum()[None]])
    a = torch.cat([z1, torch.diff(v) / DT, z1])           # 最後一個 = 歸零那一步
    al = torch.cat([z1, torch.diff(om) / DT, z1])
    ua, ual = torch.diff(a) / DT, torch.diff(al) / DT
    return dict(x=torch.cat([R[:, 0], R[-1:, 0]]), y=torch.cat([R[:, 1], R[-1:, 1]]), th=torch.cat([th, th[-1:]]),
                v=torch.cat([v, z1]), w=torch.cat([om, z1]), a=a, al=al, ua=ua, ual=ual)


class DiscSQP:
    """min Σ (u_a / J_a)^2 + (u_alpha / J_alpha)^2
       s.t. 上限 (jerk、v、w、a、alpha、側滑)、車體到障礙物距離 >= margin  -> 線性化, 彈性鬆弛 (L1 懲罰)
            走廊方塊、起點 / 終點航向 -> 線性, 硬約束
       Gauss-Newton + 近端項 (信賴域), 只接受 merit (成本 + mu * 違規) 下降的步."""

    def __init__(self, sdf, x0, goal, R0, boxes_k, w, j_max):
        self.sdf = sdf
        self.th0 = torch.tensor(float(x0[2]), dtype=torch.float64)
        self.start, self.goal = np.asarray(x0[:2], float), np.asarray(goal[:2], float)
        self.th1 = float(goal[2])
        self.N = len(R0) - 2
        self.boxes_k = boxes_k                                 # [(k, lo, hi)]
        self.w = w
        f = w['sqp_frac']
        # (名稱, 下限, 上限, 正規化尺度)
        self.lims = [('ua', -f * j_max[0], f * j_max[0], j_max[0]), ('ual', -f * j_max[1], f * j_max[1], j_max[1]),
                     ('v', -0.02, f * V_MAX, V_MAX), ('w', -f * W_MAX, f * W_MAX, W_MAX),
                     ('a', -f * A_MAX, f * A_MAX, A_MAX), ('al', -f * ALPHA_MAX, f * ALPHA_MAX, ALPHA_MAX),
                     ('vw', -f * MU_G, f * MU_G, MU_G), ('clear', w['sqp_margin'], np.inf, 0.05),
                     ('thT', -0.03, 0.03, 0.1)]                # 終點航向誤差 (最後幾條弦為 0 時, 弦方向約束管不到)
        self.j_max = j_max
        self.z = torch.tensor(R0[2:-1].reshape(-1), dtype=torch.float64)

    def full(self, z):
        mid = z.reshape(-1, 2)
        s = torch.tensor(self.start, dtype=torch.float64)[None]
        g = torch.tensor(self.goal, dtype=torch.float64)[None]
        return torch.cat([s, s, mid, g])

    def outputs(self, z):
        d = disc_traj(self.full(z), self.th0)
        d['vw'] = d['v'] * d['w']
        d['clear'] = clearance(self.sdf, d['x'], d['y'], d['th'])
        e = d['th'][-1:] - self.th1
        d['thT'] = torch.atan2(torch.sin(e), torch.cos(e))
        res = torch.cat([d['ua'] / self.j_max[0], d['ual'] / self.j_max[1]])
        con = torch.cat([d[n] / sc for n, _, _, sc in self.lims])
        return torch.cat([res, con]), d

    def bounds(self):
        lo, hi = [], []
        n = self.N + 3
        for name, l, u, sc in self.lims:
            m = n - 1 if name in ('ua', 'ual') else 1 if name == 'thT' else n
            lo.append(np.full(m, l / sc)); hi.append(np.full(m, u / sc))
        return np.concatenate(lo), np.concatenate(hi)

    def merit(self, z):
        with torch.no_grad():
            y, _ = self.outputs(z)
        nr = 2 * (self.N + 2)
        r, c = y[:nr].numpy(), y[nr:].numpy()
        lo, hi = self.bounds()
        viol = np.maximum(lo - c, 0) + np.maximum(c - hi, 0)
        return float(r @ r), float(viol.sum())

    def solve(self, iters=40):
        w = self.w
        mu, rho = w['sqp_mu'], w['sqp_rho']
        lo, hi = self.bounds()
        nr = 2 * (self.N + 2)
        cost, viol = self.merit(self.z)
        hist = [(cost, viol)]
        n = len(self.z)
        for it in range(iters):
            y0, _ = self.outputs(self.z)
            J = torch.func.jacfwd(lambda z: self.outputs(z)[0])(self.z)
            y0, J = y0.detach().numpy(), np.nan_to_num(J.detach().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
            r0, Jr = y0[:nr], J[:nr]
            c0, Jc = y0[nr:], J[nr:]
            # 只保留目前違規或接近邊界的約束 (其餘不會在一步內被跨過, 省 QP 大小)
            near = ((c0 - lo) < w['sqp_active']) | ((hi - c0) < w['sqp_active'])
            ci = np.where(near)[0]
            m = len(ci)
            # 變數 [delta (n), s (m)]
            # 近端項依局部弦長加權: 低速 / 停住的點, 位置稍動航向就劇變 (線性化不準) -> 步長要小
            Rz = self.full(self.z).numpy()
            chl = np.linalg.norm(np.diff(Rz, axis=0), axis=1)
            loc_len = np.minimum(chl[1:-1], chl[2:])                 # r_2..r_N 前後兩條弦的較短者
            sc = np.clip(loc_len / (w['sqp_vref'] * DT), 1e-2, 1.0)
            Pd = 2 * Jr.T @ Jr + 2 * rho * np.diag(np.repeat(1.0 / sc ** 2, 2))
            P = sp.block_diag([sp.csc_matrix(Pd), sp.csc_matrix((m, m))], format='csc')
            q = np.r_[2 * Jr.T @ r0, np.full(m, mu)]
            rows, l, u = [], [], []
            if m:
                G = sp.csc_matrix(Jc[ci])
                I = sp.identity(m, format='csc')
                rows += [sp.hstack([G, -I]), sp.hstack([G, I])]
                l += [np.full(m, -np.inf), lo[ci] - c0[ci]]
                u += [hi[ci] - c0[ci], np.full(m, np.inf)]
                rows.append(sp.hstack([sp.csc_matrix((m, n)), I]))
                l.append(np.zeros(m)); u.append(np.full(m, np.inf))
            lin, ll, lu = self.linear_rows(n)
            rows.append(sp.hstack([lin, sp.csc_matrix((lin.shape[0], m))]))
            l.append(ll); u.append(lu)
            A = sp.vstack(rows, format='csc')
            prob = osqp.OSQP()
            try:
                prob.setup(P, q, A, np.concatenate(l), np.concatenate(u), verbose=False, eps_abs=1e-6, eps_rel=1e-6,
                           max_iter=20000, polishing=False)
                res = prob.solve()
            except Exception:
                res = None
            if res is None or res.info.status not in ('solved', 'solved inaccurate'):
                rho *= 10
                if rho > 1e10:
                    break
                continue
            dz = torch.tensor(res.x[:n])
            nc, nv_ = self.merit(self.z + dz)
            if nc + mu * nv_ < cost + mu * viol - 1e-9:
                gain = (cost + mu * viol) - (nc + mu * nv_)
                self.z = self.z + dz
                cost, viol = nc, nv_
                rho = max(rho / 3, w['sqp_rho_min'])
                hist.append((cost, viol))
                if gain < w['sqp_tol'] * max(cost, 1e-3) and viol < 1e-6:
                    break
            else:
                rho *= 10
                if rho > 1e10:
                    break
        return hist

    def linear_rows(self, n):
        """起點弦沿起始航向、終點弦沿終點航向 (向前); 走廊方塊. 全部寫成對 delta 的約束."""
        rows, lo, hi = [], [], []
        Z = self.z.numpy().reshape(-1, 2)
        th0 = float(self.th0)
        hd, n0 = np.array([math.cos(th0), math.sin(th0)]), np.array([-math.sin(th0), math.cos(th0)])
        h1, n1 = np.array([math.cos(self.th1), math.sin(self.th1)]), np.array([-math.sin(self.th1), math.cos(self.th1)])

        def row(i, vec):
            r = np.zeros(n)
            r[2 * i:2 * i + 2] = vec
            return r
        # r_2 - r_1: n0 . = 0, hd . >= 0   (z 的第 0 個點是 r_2)
        c2 = Z[0] - self.start
        rows += [row(0, n0), row(0, hd)]
        lo += [-n0 @ c2, -hd @ c2]; hi += [-n0 @ c2, np.inf]
        # 終點 - r_N: n1 . = 0, h1 . >= 0   (z 的最後一個點是 r_N)
        cN = self.goal - Z[-1]
        rows += [row(len(Z) - 1, -n1), row(len(Z) - 1, -h1)]
        lo += [-n1 @ cN, -h1 @ cN]; hi += [-n1 @ cN, np.inf]
        for k, blo, bhi in self.boxes_k:
            i = k - 2
            if 0 <= i < len(Z):
                for d in range(2):
                    e = np.zeros(2); e[d] = 1
                    rows.append(row(i, e)); lo.append(blo[d] - Z[i, d]); hi.append(bhi[d] - Z[i, d])
        return sp.csc_matrix(np.array(rows)), np.array(lo, float), np.array(hi, float)

    def trajectory(self):
        with torch.no_grad():
            _, d = self.outputs(self.z)
        X = torch.stack([d[k] for k in ('x', 'y', 'th', 'v', 'w', 'a', 'al')], 1).numpy()
        U = torch.stack([d['ua'], d['ual']], 1).numpy()
        return X, U


# ------------------------------------------------------------------ 依 db-A* 的停點切段
def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def stop_points(S, w):
    """db-A* 要停下來的地方: (1) 原地轉 = |v| < stop_v 的連續片段且航向變化 > stop_rot, (2) 換檔點. 回傳 index.
    起點、終點的片段不算 (起點由出發前的原地轉處理, 終點由 settle 處理); 太近的停點 (< min_seg) 只留第一個."""
    slow = np.abs(S[:, 3]) < w['stop_v']
    th = np.unwrap(S[:, 2])
    out, j, n = [], 0, len(S)
    while j < n:
        if not slow[j]:
            j += 1
            continue
        k = j
        while k + 1 < n and slow[k + 1]:
            k += 1
        if j > 0 and k < n - 1 and abs(th[k] - th[j]) > w['stop_rot']:
            out.append((j + k) // 2)
        j = k + 1
    # 換檔點: 前進 <-> 倒車, 路線在這裡折返; 只能前進的車要停下來原地調頭
    moving = np.where(~slow)[0]
    for a, b in zip(moving[:-1], moving[1:]):
        if np.sign(S[a, 3]) != np.sign(S[b, 3]):
            out.append((a + b + 1) // 2)
    keep, last = [], S[0, :2]
    for m in sorted(set(out)):
        if np.linalg.norm(S[m, :2] - last) >= w['min_seg'] and np.linalg.norm(S[-1, :2] - S[m, :2]) >= w['min_seg']:
            keep.append(m)
            last = S[m, :2]
    return keep


def departure(S, ja, jb, p, q, w):
    """從 p 出發的方向: 指向這一段裡第一個離 p 超過 d 的粗略點 (d = dep_dist, 最多為整段長的一半)."""
    d = min(w['dep_dist'], 0.5 * np.linalg.norm(q - p))
    for j in range(ja + 1, jb + 1):
        if np.linalg.norm(S[j, :2] - p) > d:
            return math.atan2(S[j, 1] - p[1], S[j, 0] - p[0])
    return math.atan2(q[1] - p[1], q[0] - p[0])


def arrival(S, ja, jb, p, q, w):
    """到達 q 的方向: 從這一段裡最後一個離 q 超過 d 的粗略點指向 q."""
    d = min(w['dep_dist'], 0.5 * np.linalg.norm(q - p))
    for j in range(jb - 1, ja - 1, -1):
        if np.linalg.norm(S[j, :2] - q) > d:
            return math.atan2(q[1] - S[j, 1], q[0] - S[j, 0])
    return math.atan2(q[1] - p[1], q[0] - p[0])


def seg_timing(S, ja, jb, rate, goal=None):
    """這一段的時長 = db-A* 的時間乘上 rate. 最後一段: db-A* 的終點只在終點附近 (還帶著速度),
    補一段進場時間 (以末速度等減速走完剩下的距離 2 d / v, 至少 0.6 s); 中間段補 0.3 s 停下來."""
    Tc = rate * (jb - ja) * DT
    if goal is not None:
        d = float(np.linalg.norm(S[jb, :2] - goal[:2]))
        tail = max(0.6, 2 * d / max(abs(S[jb, 3]) / rate, 0.3))
    else:
        tail = 0.3
    return max(1.0, round((Tc + tail) / DT) * DT), Tc


def s_curve_time(L, V, A, J):
    """直線上靜止 -> 靜止走 L 的最短時間 (速度、加速度、jerk 上限下的 S 曲線)."""
    def ramp(v):                     # 0 -> v 的時間
        return 2 * math.sqrt(v / J) if v <= A * A / J else v / A + A / J

    if V * ramp(V) <= L:             # 加速到 V、等速、減速 (加速段走 v t / 2, 減速段相同)
        return 2 * ramp(V) + (L - V * ramp(V)) / V
    lo, hi = 0.0, V
    for _ in range(50):
        v = 0.5 * (lo + hi)
        lo, hi = (v, hi) if v * ramp(v) < L else (lo, v)
    return 2 * ramp(lo)


def rotate(x, target, w):
    """原地轉到 target (與終端控制器相同的精確 jerk 受限 S 曲線). 回傳 rollout (第一列 = x)."""
    err = wrap(target - x[2])
    seq = Refiner._rot_plan(err, MS_W['rot_jerk'] * J_AL_MAX, 0.5 * W_MAX) if abs(err) > w['rot_tol'] else None
    if not seq:
        return x[None]
    return rollout(x, np.c_[np.zeros(len(seq)), seq])


def at_rest(X):
    """曲線段結束時 v、w 已為 0, 但 a、alpha 還有一點殘值: 多走一步把它們歸零."""
    x = X[-1]
    if abs(x[5]) < 1e-9 and abs(x[6]) < 1e-9:
        return X
    return np.vstack([X, rollout(x, np.array([[-x[5] / DT, -x[6] / DT]]))[1:]])


def solve_seg(p0, th0, p1, th1, T, boxes, w):
    spl = solve_qp(p0, th0, p1, th1, T, boxes, w)
    for _ in range(w['scp_iters'] if spl is not None else 0):
        nxt = solve_qp(p0, th0, p1, th1, T, boxes, w, ref=spl)
        if nxt is None:
            break
        spl = nxt
    return spl


def build(x0, S, goal, B, stops, rate, w, sdf=None, j_max=(J_A_MAX, J_AL_MAX), log=None, T_fix=None, path=None):
    """起點 -> 停點 1 -> ... -> 終點: 每段先原地轉到出發方向, 再走一條靜止到靜止的走廊最小 jerk 曲線.
    回傳整條 rollout (n, 7), 或 None (某一段 QP 無解).
    path = list: 另外放入曲線本身每一步的位置 (與回傳的列對齊; 開迴路 rollout 被上限截斷時會偏離曲線, 這個不會)."""
    X, x = [x0[None]], x0
    if path is not None:
        path.append(np.asarray(x0, float)[None, :2])
    idx = [0] + stops + [len(S) - 1]
    for k in range(len(idx) - 1):
        ja, jb = idx[k], idx[k + 1]
        last = k == len(idx) - 2
        q = goal[:2] if last else S[jb, :2]
        Xr = rotate(x, departure(S, ja, jb, x[:2], q, w), w)
        X.append(Xr[1:])
        x = Xr[-1].astype(float)
        if path is not None:
            path.append(np.repeat(x[None, :2], len(Xr) - 1, 0))
        th1 = goal[2] if last else arrival(S, ja, jb, x[:2], q, w)
        if T_fix is not None:
            # 指定時長 (與 DDP 在同一個時域下比較): db-A* 的時間線性對應到 [0, T_fix - 進場時間]
            T, span = T_fix, max((jb - ja) * DT, DT)
            d = float(np.linalg.norm(S[jb, :2] - q))
            tail = min(max(0.6, 2 * d / max(abs(S[jb, 3]) * span / T_fix, 0.3)), 0.3 * T_fix)
            rate, sc = (T_fix - tail) / span, 1.0
        else:
            T, Tc = seg_timing(S, ja, jb, rate, goal if last else None)
            # db-A* 是加速度控制、停點也沒真的停下 -> 短段給的時間在 jerk 上限下做不到; 至少給 S 曲線最短時間 x tmin_margin
            L = float(np.sum(np.linalg.norm(np.diff(np.vstack([x[:2], S[ja + 1:jb + 1, :2], q]), axis=0), axis=1)))
            Tmin = w['tmin_margin'] * s_curve_time(L, w['v_frac'] * V_MAX, w['a_frac'] * A_MAX, w['j_frac'] * J_A_MAX)
            T0 = T
            T = max(T, math.ceil(Tmin / DT) * DT)
            sc = T / T0                                  # 時長拉長時, 走廊的時刻等比例拉長
        js = range(ja + 1, jb + 1 if last else jb)
        # 切段時每段只有一個方向 (換檔點都是段界), 倒車片段的位置也能用; 不切段時倒車片段會逼曲線來回走, 只用前進的
        vj = np.abs(S[:, 3]) if stops else S[:, 3]
        # 方塊放在 dt 格點上 (與離散 SQP 同一組時刻); 同一格點有多個 db-A* 狀態時只留時間最近的
        grid = {}
        for j in js:
            if vj[j] >= w['box_v_min']:
                t = (j - ja) * DT * rate * sc
                kk = int(round(t / DT))
                if kk not in grid or abs(t - kk * DT) < grid[kk][0]:
                    grid[kk] = (abs(t - kk * DT), B[j])
        boxes = [(kk * DT, b) for kk, (_, b) in sorted(grid.items())]
        spl = solve_seg(x[:2], x[2], q, th1, T, boxes, w)
        if spl is None and w['sqp'] and sdf is not None:
            # 時間短時, 帶上限的曲線 QP 可能無解; 上限交給離散 SQP (彈性鬆弛), 這裡只要一條初始曲線:
            # 先拿掉上限與 v_min, 再不行連走廊也拿掉 (SQP 的走廊是硬約束, 第一步就會拉回方塊)
            loose = dict(w, v_frac=50.0, a_frac=50.0, j_frac=50.0, scp_iters=0)
            spl = solve_seg(x[:2], x[2], q, th1, T, boxes, loose) or solve_seg(x[:2], x[2], q, th1, T, [], loose)
        if spl is None:
            return None
        if w['sqp'] and sdf is not None:
            # 離散 SQP: 曲線的解當初始值, 在與 check 相同的離散模型上壓 jerk、滿足所有上限與距離
            N = int(round(T / DT))
            qs = spl(np.arange(N + 1) * DT)
            qs[0], qs[-1] = x[:2], q
            opt = DiscSQP(sdf, x, np.r_[q, th1], np.vstack([qs[:1], qs]),
                          [(int(round(t / DT)) + 1, blo, bhi) for t, (blo, bhi) in boxes], w, j_max)
            hist = opt.solve(w['sqp_iters'])
            if log is not None:
                log.append(dict(seg=k, iters=len(hist) - 1, cost0=round(hist[0][0], 2), viol0=round(hist[0][1], 3),
                                cost=round(hist[-1][0], 2), viol=round(hist[-1][1], 4)))
            Xs = rollout(x, opt.trajectory()[1])
            if path is not None:
                path.append(Xs[1:, :2])
        else:
            Xs = at_rest(rollout(x, to_controls(spl, x, T)))
            if path is not None:
                # to_controls 的位置晚一步: 狀態 k = 曲線在 (k - 1) dt 的點; at_rest 多的一步停在終點
                q = spl(np.arange(int(round(T / DT)) + 1) * DT)
                q[0] = x[:2]
                path.append(np.vstack([q, np.repeat(q[-1:], len(Xs), 0)])[:len(Xs) - 1])
        X.append(Xs[1:])
        x = Xs[-1].astype(float)
    return np.vstack(X)


# ------------------------------------------------------------------ 主流程
def refine_corridor(env, coarse, j_max=(J_A_MAX, J_AL_MAX), rates=RATES, w=None, horizon=None):
    """依 rates (由短到長) 求解, 回傳第一個全部通過的; 都不通過就回傳違規項目最少的 (與 refine_ddp 相同).
    horizon = n: 不做 rate 搜尋, 輸出總長固定為 n 步 (與 DDP 的 n 步時域對齊; 不切段, 不做起步原地轉)."""
    w = dict(CW, **(w or {}))
    sdf = Sdf(env)
    cor = Corridor(sdf, w['r_infl'], w['box_max'])
    S = np.asarray(coarse['states'], float)
    x0 = np.r_[sdf.start[:5], 0.0, 0.0]
    goal = sdf.goal
    B = [cor.box(s[:2]) for s in S]
    stops = stop_points(S, w) if w['split'] else []
    best, total, tried = None, 0.0, []
    if horizon is not None:
        # 離散軌跡比曲線多兩步 (起點晚一步 + 最後歸零一步)
        stops, rates, T_fix = [], (None,), (horizon - 2) * DT
        w['rot_tol'] = np.inf
    else:
        T_fix = None
    for rate in rates:
        t0 = time.time()
        log = []
        X = build(x0, S, goal, B, stops, rate, w, sdf=sdf, j_max=j_max, log=log, T_fix=T_fix)
        if X is None:
            tried.append(dict(rate=rate, ok=False, n_bad=99, note='qp infeasible'))
            continue
        X = settle(X, sdf, j_max, term_jerk=MS_W['term_jerk'], rot_jerk=MS_W['rot_jerk'])
        wall = time.time() - t0
        total += wall
        ok, res = check(X, env, sdf, j_max)
        n_bad = sum(not v for v in res.values())
        tried.append(dict(rate=rate, n=len(X) - 1, ok=ok, n_bad=n_bad, wall=round(wall, 2),
                          bad=[k for k, v in res.items() if not v], sqp=log))
        if best is None or n_bad < best[0]:
            best = (n_bad, rate, X, res)
        if ok:
            break
    if best is None:
        raise RuntimeError('QP infeasible for all rates')
    n_bad, rate, X, res = best
    info = dict(verified=n_bad == 0, rate=rate, wall_s=round(total, 2), n_solves=len(tried), n_stops=len(stops),
                tried=tried, **res)
    return X, X[1:, 5:7], info, sdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', required=True)
    ap.add_argument('--coarse', required=True)
    args = ap.parse_args()
    coarse = yaml.load(open(args.coarse), Loader=yaml.CSafeLoader)
    X, U, info, sdf = refine_corridor(args.env, coarse)
    m = metrics(X[:, :5], U, sdf, sdf.goal)
    print(info['verified'], info['rate'], info['tried'])
    print(m)


if __name__ == '__main__':
    main()
