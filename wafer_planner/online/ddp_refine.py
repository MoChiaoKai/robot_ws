#!/usr/bin/env python3
"""
公平的 DDP 對照組 (Crocoddyl BoxFDDP, Python 介面): 和 mppi_refine 同一個模型、同一套約束, 只換求解器.

模型   與 mppi_refine 相同: state = [x, y, yaw, v, w, a, alpha], control = [jerk_a, jerk_alpha], dt = 0.1
       jerk 上限 = BoxFDDP 的控制量硬邊界 (與 MPPI 相同, 是硬限制)
約束   DDP 只能處理控制量的邊界, 其餘寫成懲罰 (Gauss-Newton 殘差):
         碰撞 + 安全距離   relu(margin - clearance)    clearance 與 mppi_refine 相同 (車體外框點 + 中心點)
         側滑               relu(|v w| - 0.98 mu g)
         不倒車             relu(-v)
         v, w, a, alpha 上限
終端   位置、航向對齊, v = w = a = alpha = 0 (與 MPPI 的終端集合相同)
時間   DDP 是固定時域: 依粗略路線時長乘上 rates (由短到長) 逐一求解,
       取第一個通過全部檢查的 (最短時間); 都不通過就回傳違規最少的那個.
輸出檢查與 MPPI 相同: 終端公差、側滑、不倒車、速度/加速度上限、精確連續碰撞驗證 (verify_collision).

需要 crocoddyl 的 Python 介面: .venv_croc/bin/python
"""
import math
import time

import crocoddyl
import numpy as np

from mppi_refine import (A_MAX, ALPHA_MAX, DT, FP, J_A_MAX, J_AL_MAX, MU_G, R_CENTER, R_PT, TERM_TOL, V_MAX,
                         W_MAX, Sdf, check, verify_collision)

FPN = FP.numpy().astype(float)          # (m, 2) 車體外框點 (車體座標)

DDP_W = dict(jerk=0.02, turn=0.05, obstacle=2e3, margin=0.05, slip=1e3, reverse=1e3, bounds=1e3,
             goal_pos=2e3, goal_th=1e3, goal_rest=2e3)
RATES = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5)


class SdfNp:
    """mppi_refine.Sdf 的 numpy 版 (單一狀態查詢 + 解析梯度), 給 DDP 的 calcDiff 用."""

    def __init__(self, sdf):
        self.D = sdf.D.numpy().astype(float)
        self.lo, self.res = sdf.lo, sdf.res
        self.Gx, self.Gy = np.gradient(self.D, self.res)
        self.nx, self.ny = self.D.shape

    def query(self, px, py):
        fx = np.clip((px - self.lo[0]) / self.res, 0, self.nx - 1.001)
        fy = np.clip((py - self.lo[1]) / self.res, 0, self.ny - 1.001)
        i, j = fx.astype(int), fy.astype(int)
        a, b = fx - i, fy - j

        def bil(G):
            return ((1 - a) * (1 - b) * G[i, j] + a * (1 - b) * G[i + 1, j] +
                    (1 - a) * b * G[i, j + 1] + a * b * G[i + 1, j + 1])
        return bil(self.D), bil(self.Gx), bil(self.Gy)

    def clearance(self, x, y, th):
        """回傳 (clearance, d/d(x, y, th)); 與 mppi_refine.clearance 相同的定義 (取最小的那一點)."""
        c, s = math.cos(th), math.sin(th)
        px = np.r_[x + c * FPN[:, 0] - s * FPN[:, 1], x]
        py = np.r_[y + s * FPN[:, 0] + c * FPN[:, 1], y]
        d, gx, gy = self.query(px, py)
        d = d - np.r_[np.full(len(FPN), R_PT), R_CENTER]
        k = int(np.argmin(d))
        if k < len(FPN):
            fx, fy = FPN[k]
            dth = gx[k] * (-s * fx - c * fy) + gy[k] * (c * fx - s * fy)
        else:
            dth = 0.0
        return d[k], np.array([gx[k], gy[k], dth])


def step(x, u):
    """與 mppi_refine.Refiner.dynamics_raw 相同 (不含 clamp; 上限改成懲罰)."""
    px, py, th, v, w, a, al = x
    na, nal = a + DT * u[0], al + DT * u[1]
    return np.array([px + DT * v * math.cos(th), py + DT * v * math.sin(th), th + DT * w,
                     v + DT * na, w + DT * nal, na, nal])


def step_jac(x, u):
    _, _, th, v, _, _, _ = x
    Fx = np.eye(7)
    Fx[0, 2], Fx[0, 3] = -DT * v * math.sin(th), DT * math.cos(th)
    Fx[1, 2], Fx[1, 3] = DT * v * math.cos(th), DT * math.sin(th)
    Fx[2, 4] = DT
    Fx[3, 5], Fx[4, 6] = DT, DT
    Fu = np.zeros((7, 2))
    Fu[5, 0], Fu[6, 1] = DT, DT
    Fu[3, 0], Fu[4, 1] = DT * DT, DT * DT
    return Fx, Fu


def hinge(z):
    return max(z, 0.0), (1.0 if z > 0 else 0.0)


class RunModel(crocoddyl.ActionModelAbstract):
    """Gauss-Newton: cost = 0.5 |r|^2, Lx = Jx^T r, Lxx = Jx^T Jx."""

    def __init__(self, sdfn, w, j_max):
        crocoddyl.ActionModelAbstract.__init__(self, crocoddyl.StateVector(7), 2, 0)
        self.sdfn, self.w = sdfn, w
        self.u_lb = -np.array(j_max, float)
        self.u_ub = np.array(j_max, float)

    def residual(self, x, u):
        w = self.w
        r, Jx, Ju = [], [], []

        def add(val, gx=None, gu=None, wt=1.0):
            s = math.sqrt(wt)
            r.append(s * val)
            Jx.append(s * (gx if gx is not None else np.zeros(7)))
            Ju.append(s * (gu if gu is not None else np.zeros(2)))

        e = np.eye(7)
        add(u[0], gu=np.array([1.0, 0]), wt=w['jerk'])
        add(u[1], gu=np.array([0, 1.0]), wt=0.5 * w['jerk'])
        add(x[4], gx=e[4], wt=w['turn'])
        d, g = self.sdfn.clearance(x[0], x[1], x[2])
        h, dh = hinge(w['margin'] - d)
        add(h, gx=-dh * np.r_[g, 0, 0, 0, 0], wt=w['obstacle'])
        vw = x[3] * x[4]
        h, dh = hinge(abs(vw) - 0.98 * MU_G)
        add(h, gx=dh * math.copysign(1, vw) * (x[4] * e[3] + x[3] * e[4]), wt=w['slip'])
        h, dh = hinge(-x[3])
        add(h, gx=-dh * e[3], wt=w['reverse'])
        # 懲罰從 0.99 倍上限開始 (懲罰式的最佳解會略為越線, 與側滑用 0.98 mu g 同理)
        for i, lim in ((3, V_MAX), (4, W_MAX), (5, A_MAX), (6, ALPHA_MAX)):
            h, dh = hinge(abs(x[i]) - 0.99 * lim)
            add(h, gx=dh * math.copysign(1, x[i]) * e[i], wt=w['bounds'])
        return np.array(r), np.array(Jx), np.array(Ju)

    def calc(self, data, x, u=None):
        if u is None:
            u = np.zeros(2)
        data.xnext = step(x, u)
        r, _, _ = self.residual(x, u)
        data.cost = 0.5 * float(r @ r)

    def calcDiff(self, data, x, u=None):
        if u is None:
            u = np.zeros(2)
        data.Fx, data.Fu = step_jac(x, u)
        r, Jx, Ju = self.residual(x, u)
        data.Lx, data.Lu = Jx.T @ r, Ju.T @ r
        data.Lxx, data.Luu, data.Lxu = Jx.T @ Jx, Ju.T @ Ju, Jx.T @ Ju


class TermModel(crocoddyl.ActionModelAbstract):
    def __init__(self, goal, w):
        crocoddyl.ActionModelAbstract.__init__(self, crocoddyl.StateVector(7), 2, 0)
        self.goal, self.w = goal, w

    def residual(self, x):
        w, g = self.w, self.goal
        dth = math.atan2(math.sin(x[2] - g[2]), math.cos(x[2] - g[2]))
        sp, st, sr = math.sqrt(w['goal_pos']), math.sqrt(w['goal_th']), math.sqrt(w['goal_rest'])
        r = np.array([sp * (x[0] - g[0]), sp * (x[1] - g[1]), st * dth,
                      sr * x[3], sr * x[4], sr * x[5], sr * x[6]])
        J = np.diag([sp, sp, st, sr, sr, sr, sr])
        return r, J

    def calc(self, data, x, u=None):
        data.xnext = x.copy()
        r, _ = self.residual(x)
        data.cost = 0.5 * float(r @ r)

    def calcDiff(self, data, x, u=None):
        r, J = self.residual(x)
        data.Fx = np.eye(7)
        data.Lx, data.Lxx = J.T @ r, J.T @ J


def init_guess(coarse, x0, n):
    """把粗略路線依弧長時間縮放成 n 步: 位置/航向內插, v、w、a、alpha 由差分得到."""
    S = np.asarray(coarse['states'], float)
    th = np.unwrap(S[:, 2])
    t_old = np.linspace(0, 1, len(S))
    t_new = np.linspace(0, 1, n + 1)
    X = np.zeros((n + 1, 7))
    X[:, 0] = np.interp(t_new, t_old, S[:, 0])
    X[:, 1] = np.interp(t_new, t_old, S[:, 1])
    X[:, 2] = np.interp(t_new, t_old, th)
    X[0, :2], X[0, 2] = x0[:2], x0[2]
    X[:-1, 3] = np.hypot(np.diff(X[:, 0]), np.diff(X[:, 1])) / DT
    X[:-1, 4] = np.diff(X[:, 2]) / DT
    X[0, 3:5] = x0[3:5]
    X[:-1, 5] = np.diff(X[:, 3]) / DT
    X[:-1, 6] = np.diff(X[:, 4]) / DT
    X[0, 5:7] = 0.0
    U = np.diff(X[:, 5:7], axis=0) / DT
    return [x for x in X], [u for u in U]


def refine_ddp(env, coarse, j_max=(J_A_MAX, J_AL_MAX), rates=RATES, max_iter=200, w=None):
    """依 rates (由短到長) 求解, 回傳第一個全部通過的; 都不通過就回傳違規項目最少的 (時長較短者優先)."""
    sdf = Sdf(env)
    sdfn = SdfNp(sdf)
    w = dict(DDP_W if w is None else w)
    x0 = np.r_[sdf.start[:5], 0.0, 0.0]
    goal = np.r_[sdf.goal[:5], 0.0, 0.0]
    T0 = (len(coarse['states']) - 1) * DT
    best, total = None, 0.0
    tried = []
    for rate in rates:
        n = max(10, int(round(rate * T0 / DT)))
        runs = [RunModel(sdfn, w, j_max) for _ in range(n)]
        prob = crocoddyl.ShootingProblem(x0, runs, TermModel(goal, w))
        solver = crocoddyl.SolverBoxFDDP(prob)
        xs, us = init_guess(coarse, x0, n)
        t0 = time.time()
        solver.solve(xs, us, max_iter, False)
        wall = time.time() - t0
        total += wall
        # 用求解後的控制量重新 rollout (FDDP 可能留有 gap)
        X = [x0]
        for u in solver.us:
            X.append(step(X[-1], np.asarray(u)))
        X = np.array(X)
        ok, res = check(X, env, sdf, j_max)
        n_bad = sum(not v for v in res.values())
        tried.append(dict(rate=rate, n=n, ok=ok, n_bad=n_bad, iters=solver.iter, wall=round(wall, 2)))
        cand = (n_bad, rate, X, res)
        if best is None or n_bad < best[0]:
            best = cand
        if ok:
            break
    n_bad, rate, X, res = best
    info = dict(verified=n_bad == 0, rate=rate, wall_s=round(total, 2), n_solves=len(tried),
                tried=tried, **res)
    return X, X[1:, 5:7], info, sdf
