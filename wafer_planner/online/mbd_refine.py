#!/usr/bin/env python3
"""
Model-Based Diffusion (MBD; Pan, Yi, Shi, Qu, NeurIPS 2024) 精修 db-A* 的粗略路線, 全程在 GPU 上取樣.

想法     把「最佳軌跡」看成一個分布 p_0(Y) ∝ exp(-J(Y) / λ) 的眾數, Y = 整條 jerk 控制序列.
         擴散模型: 前向過程把 Y 逐步加雜訊 Y_i ~ N(sqrt(ᾱ_i) Y_0, (1 - ᾱ_i) I);
         反向過程從純雜訊一步步去噪回 p_0. 一般的擴散模型要用資料「訓練」分數函數 ∇ log p_i;
         MBD 不訓練, 因為我們有動力學模型與成本, 可以直接用蒙地卡羅估計分數:
           ∇ log p_i(Y_i) = (sqrt(ᾱ_i) E[Y_0 | Y_i] - Y_i) / (1 - ᾱ_i)
           E[Y_0 | Y_i] ≈ Σ_j w_j Y_0^j,  Y_0^j ~ N(Y_i / sqrt(ᾱ_i), σ_i^2 I),  σ_i^2 = (1 - ᾱ_i) / ᾱ_i
           w_j ∝ p_0(Y_0^j) ∝ exp(-J(Y_0^j) / λ)   (J 要 rollout 才算得出來 -> 動力學一定滿足)
         代回 DDPM 的反向一步, 化簡後就是: 「在目前的估計 Ȳ 附近以 σ_i 取樣, 依成本加權平均」,
         而 σ_i 由擴散的雜訊排程決定 (從大到小). 也就是一個全時域、雜訊有原則地退火的取樣最佳化.
示範引導 MBD 可以用「動力學上不可行的示範」引導 (論文 4.3 節): 每條樣本的對數權重取
         max(任務分數, 貼近示範的分數) (兩者都先標準化). 早期樣本很亂、任務分數都很差,
         貼近 db-A* 的樣本拿到權重 -> 繞法跟著 db-A*; 後期樣本都可行了, 任務分數接手.
         這裡的示範 = db-A* 的位置 (依時間縮放到時域上; 它有 gap, 但只拿來比距離, 不 rollout).
模型     與 mppi_refine 相同: state = [x, y, yaw, v, w, a, alpha], control = jerk, dt = 0.1;
         jerk 先正規化到 [-1, 1] 再截斷 (= 硬上限); v、w、a、alpha 上限由 rollout 截斷
成本     與多段射擊 MPPI 相同的每步成本 (碰撞、安全距離、側滑、倒車、jerk、jerk 變化、轉彎)
         + 終端 (位置、航向、靜止)
終端投影 v、a、ω、α、航向都是 jerk 的線性累加 (只有位置不是) -> 每個樣本投影到「最後一步 a = v = 0,
         α = ω = 0, 航向 = 目標」的子空間 (proj). 不投影時 MBD 結束還帶著 ~0.17 m/s、航向差 0.2-0.8 rad,
         settle 要多花 2.5-3.5 s 煞車、原地轉. 目標航向取離初始解終點航向最近的 goal_th + 2πk (pick_target;
         db-A* 的累積轉角常多出 ±2π, 會逼 MBD 繞圈). 之後仍用 mppi_ms 的 settle 收尾 (投影後通常只多 0-1 步)
初始解   走廊 QP 曲線的位置, 用閉迴路純追蹤 (track_init) 轉成 jerk (開迴路會被上限截斷而發散), 從雜訊尺度 start_sigma
         開始去噪 (SDEdit); 曲線無解時從零完整擴散
時間     與公平 DDP 相同: 粗略時長乘上 rates (由短到長), 取第一個通過全部檢查的
檢查     mppi_refine.check

用法
  .venv_gpu/bin/python mbd_refine.py --env barn5 --coarse <*_traj.yaml>
"""
import argparse
import math
import time

import numpy as np
import torch
import yaml

from mppi_refine import A_MAX, ALPHA_MAX, DT, J_A_MAX, J_AL_MAX, MU_G, V_MAX, W_MAX, Sdf, check, clearance, metrics
import corridor_minjerk as C
from mppi_ms import RATES, rollout, settle

# 2026-11-05 平滑化調參 (results/analysis/mppi/mbd_smooth/README.md): jerk 8->16, djerk 0.5->4, margin 0.05->0.10
# (舊值 = cfg 'base'). noise_ks > 0 (相關雜訊) 實測讓角 jerk +55%, 預設關閉.
# 2026-11-06 初始解修正 (同一份 README): init_track (閉迴路追蹤曲線, 不再開迴路發散) + th_select (終點航向不多繞圈)
# + start_sigma 0.2->0.5 (cfg 'trk_s5'; 舊值 = cfg 'j16m10d4'). init_pick (多個初始解依成本挑) 未驗證, 預設關閉.
MBD_W = dict(collision=1e4, obstacle=2e3, margin=0.10, slip=1e3, reverse=1e3, jerk=16.0, djerk=4.0, turn=0.05,
             goal_pos=2e4, goal_th=1e4, goal_rest=2e4, ang_w=0.5,
             n_diffuse=500, beta0=1e-4, beta1=1e-2, K=2048, temp=0.1,
             demo=True, demo_frac=0.7, knot=1, init='spline', start_sigma=0.5, scale_q=0.1,
             proj=True, tmin_margin=1.3, loose_init=True,
             term_jerk=0.3, rot_jerk=0.5, noise_ks=0.0, init_track=True, th_select=True, init_pick=False)


def terminal_map(n, s0, heading):
    """積分鏈的終點對 jerk 是線性的 (不計截斷): 回傳 c0 (r,), A (r, n), 終點 = c0 + A u.
    線: a' = a + dt u, v' = v + dt a'          -> 終點 [a, v]
    角: α' = α + dt u, ω' = ω + dt α', θ' = θ + dt ω (舊的 ω)  -> 終點 [α, ω, θ]."""
    U = np.vstack([np.zeros(n), np.eye(n)])        # 第 0 列 = 零輸入 (自由響應), 其餘 = 單位脈衝
    if heading:
        th, om, al = (np.full(n + 1, s0[i]) for i in range(3))
        for k in range(n):
            th = th + DT * om
            al = al + DT * U[:, k]
            om = om + DT * al
        F = np.c_[al, om, th]
    else:
        v, a = np.full(n + 1, s0[0]), np.full(n + 1, s0[1])
        for k in range(n):
            a = a + DT * U[:, k]
            v = v + DT * a
        F = np.c_[a, v]
    return F[0], (F[1:] - F[0]).T


def demo_path(S, goal, n, rate):
    """db-A* 的位置依時間縮放到 n 步 (n + 1 個點). db-A* 只到終點附近 (還帶著速度),
    時域的最後一段 (rate 縮放後剩下的時間) 從它的終點直線內插到終點."""
    Tc = rate * (len(S) - 1) * DT
    t = np.arange(n + 1) * DT
    tj = np.linspace(0, Tc, len(S))
    P = np.c_[np.interp(t, tj, S[:, 0]), np.interp(t, tj, S[:, 1])]
    tail = t > Tc
    if tail.any():
        f = ((t[tail] - Tc) / max(t[-1] - Tc, 1e-9))[:, None]
        P[tail] = (1 - f) * S[-1, :2] + f * np.asarray(goal[:2])
    return P


def track_init(x0, R, j_max, kx=1.0, la=0.35, la_v=0.4, wn=4.0, zeta=0.9, v_turn=0.4, w_cap=3.0):
    """閉迴路追蹤參考位置 R (n + 1, 2; 狀態 k 的參考) -> jerk U (n, 2).
    走廊曲線的 jerk 直接開迴路 rollout 時, 一碰到 v / a / ω / α 上限就被截斷, 航向誤差三次積分後發散
    (17 條裡 7 條偏離 > 0.5 m, 原地轉好幾圈, 終點航向 -14 ~ -41 rad) -> MBD 從一條垃圾初始解出發.
    這裡改用純追蹤 (pure pursuit), 只往前開 (check 不准倒車): 前視點 = 參考路線上 (時間 k 之後) 距離 L_d 的點;
    速度 = 參考速度 + 沿線誤差回饋, 乘上 max(cos 方向差, 0) (方向差大時先減速轉向); 前視點在後方時以 w_cap 轉向.
    內迴路 (v -> a -> jerk, ω -> α -> jerk) 是臨界阻尼的二階追蹤, jerk 截在上限. 跟不上時只是落後 / 切彎, 不會發散."""
    v_r = np.r_[np.linalg.norm(np.diff(R, axis=0), axis=1) / DT, 0.0]
    a_r = np.r_[np.diff(v_r) / DT, 0.0]
    n, s, U = len(R) - 1, np.array(x0, float), []
    for k in range(n):
        x, y, th, v, w, a, al = s
        Ld = la + la_v * v_r[k]
        j = k
        while j < n and math.hypot(R[j, 0] - x, R[j, 1] - y) < Ld:
            j += 1
        dx, dy = R[j, 0] - x, R[j, 1] - y
        dist = math.hypot(dx, dy)
        e = math.atan2(dy, dx) - th
        e = math.atan2(math.sin(e), math.cos(e))
        vd = max(v_r[k] + kx * (math.cos(th) * (R[k, 0] - x) + math.sin(th) * (R[k, 1] - y)), 0.0) * max(math.cos(e), 0.0)
        if j == n and dist < 0.05:
            wd = 0.0
        else:
            se = math.sin(e) if math.cos(e) >= 0 else math.copysign(1.0, e)
            wd = float(np.clip(2 * max(vd, v_turn) * se / max(dist, Ld), -w_cap, w_cap))
        u = np.array([np.clip(wn ** 2 * (vd - v) - 2 * zeta * wn * (a - a_r[k]), -j_max[0], j_max[0]),
                      np.clip(wn ** 2 * (wd - w) - 2 * zeta * wn * al, -j_max[1], j_max[1])])
        # 與 mppi_refine.Refiner.dynamics_raw 相同的離散模型
        na = np.clip(a + DT * u[0], -A_MAX, A_MAX)
        nal = np.clip(al + DT * u[1], -ALPHA_MAX, ALPHA_MAX)
        s = np.array([x + DT * v * math.cos(th), y + DT * v * math.sin(th), th + DT * w,
                      np.clip(v + DT * na, -V_MAX, V_MAX), np.clip(w + DT * nal, -W_MAX, W_MAX), na, nal])
        U.append(u)
    return np.array(U)


def robust(c, q):
    """成本 -> 穩健的標準化分數: 0 = 最好的樣本, 1 = 第 q 分位數 (只讓前段的樣本拿到權重)."""
    cmin = c.min()
    return (c - cmin) / (torch.quantile(c, q) - cmin).clamp(min=1e-9)


class MBD:
    def __init__(self, sdf, x0, goal, demo, n, w, j_max, seed=0, device='cuda', th_ref=None):
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.sdf, self.w, self.n = sdf, w, n
        self.jm = torch.tensor(j_max, dtype=torch.float32, device=self.dev)
        self.x0 = torch.tensor(x0, dtype=torch.float32, device=self.dev)
        self.goal = torch.tensor(goal[:2], dtype=torch.float32, device=self.dev)
        self.goal_th = float(goal[2])
        self.demo = torch.tensor(demo, dtype=torch.float32, device=self.dev)
        # 控制點 (每 knot 步一個, 線性內插) -> jerk; knot = 1 就是每步一個
        p = w['knot']
        self.m = m = n // p + 1
        t = torch.arange(n, dtype=torch.float32) / p
        self.W = torch.clamp(1 - (t[:, None] - torch.arange(m, dtype=torch.float32)[None]).abs(), min=0).to(self.dev)
        # 雜訊排程 (與論文相同的線性 beta)
        betas = torch.linspace(w['beta0'], w['beta1'], w['n_diffuse'], dtype=torch.float64)
        self.alphas = 1 - betas
        self.abar = torch.cumprod(self.alphas, 0)
        self.sigmas = torch.sqrt((1 - self.abar) / self.abar)
        # 相關雜訊: 取樣雜訊沿時間用高斯核 (標準差 noise_ks 個控制點) 平滑, 核的平方和 = 1 -> 每點變異數不變.
        # 白雜訊的加權平均會留下逐步跳動的 jerk; 平滑雜訊只在低頻方向搜尋 (同 KMPPI 的想法)
        self.ker = None
        if w['noise_ks'] > 0:
            r = int(math.ceil(3 * w['noise_ks']))
            k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / w['noise_ks']) ** 2)
            self.ker = (k / k.square().sum().sqrt()).to(self.dev)
        if w['proj']:
            # 終點靜止 + 航向對準是 jerk 的線性等式 -> 每個樣本投影到滿足它的子空間 (最小範數修正)
            # 終點 = c0 + G Y,  G = A (jm W);  Y <- Y - G^T (G G^T)^-1 (G Y - (目標 - c0))
            Wn = self.W.double().cpu().numpy()
            self.P = []
            for c, s0 in ((0, (x0[3], x0[5])), (1, (x0[2], x0[4], x0[6]))):
                c0, A = terminal_map(n, s0, heading=c == 1)
                G = A @ Wn * float(j_max[c])
                M = G.T @ np.linalg.inv(G @ G.T)
                self.P.append([torch.tensor(a, dtype=torch.float32, device=self.dev) for a in (G, M, c0)])
            # 目標航向 = 離 th_ref (粗略路線累積轉角後的終點航向) 最近的 goal_th + 2πk (不多繞圈)
            ref = x0[2] if th_ref is None else th_ref
            self.th_target = self.th_dbastar = self.goal_th + 2 * math.pi * round((ref - self.goal_th) / (2 * math.pi))

    def pick_target(self, Y, select=True):
        """目標航向要選 goal_th + 2πk 的哪一圈. 舊做法取離 db-A* 累積轉角最近的那圈, 但 db-A* 有原地轉圈 / 倒車時
        會多出 ±2π、4π (17 條在 9 個 rate 下 147 次裡錯 45 次), 投影就逼 MBD 多繞 1-2 圈.
        select = True: 改取離初始解 (track_init) 終點航向 π 以內的圈 (錯 6/147, 都是差約 ±π、兩邊都只轉半圈的情形);
        有兩圈時各自把初始解投影過去 rollout, 取任務成本低的. (不能拿成本在所有圈之間挑: 投影後的初始解成本
        不代表 MBD 的結果, 實測 barn5 會挑到多繞一圈的.) select = False: db-A* 那圈.
        回傳 (成本, 目標航向), 並設定 th_target."""
        cands = {self.th_dbastar}
        if select:
            X = rollout(self.x0[None], self.controls(Y[None]))
            th_end = float(X[0, -1, 2])
            k0 = (th_end - self.goal_th) / (2 * math.pi)
            cands = {self.goal_th + 2 * math.pi * k for k in (math.floor(k0), math.ceil(k0))
                     if abs(self.goal_th + 2 * math.pi * k - th_end) < math.pi + 0.5}
        best = None
        for t in sorted(cands):
            self.th_target = t
            Yp = self.project(Y)
            U = self.controls(Yp[None])
            J = float(self.cost(rollout(self.x0[None], U), U)[0])
            if best is None or J < best[0]:
                best = (J, t)
        self.th_target = best[1]
        return best

    def project(self, Y):
        """Y (..., m, 2) -> 終點 a = v = 0, α = ω = 0, θ = 目標航向.
        與截斷 [-1, 1] 交替做幾次 (兩個凸集的交替投影); 截到很多時仍會略有誤差, 由 settle 收尾."""
        if not self.w['proj']:
            return Y
        for _ in range(3):
            out = []
            for c, (G, M, c0) in enumerate(self.P):
                tgt = torch.zeros_like(c0)
                if c == 1:
                    tgt[2] = self.th_target
                r = torch.einsum('rm,...m->...r', G, Y[..., c]) - (tgt - c0)
                out.append(Y[..., c] - torch.einsum('mr,...r->...m', M, r))
            Y = torch.clamp(torch.stack(out, -1), -1.0, 1.0)
        return Y

    def controls(self, Y):
        """Y (..., m, 2) ∈ [-1, 1] -> jerk (..., n, 2)."""
        return torch.einsum('nk,...kc->...nc', self.W, Y) * self.jm

    def cost(self, X, U):
        """X (B, n + 1, 7), U (B, n, 2) -> 任務成本 (B,)."""
        w = self.w
        x, y, th, v, om = (X[:, 1:, i] for i in range(5))
        d = clearance(self.sdf, x, y, th)
        c = w['collision'] * ((d < 0).float() + self.sdf.out_of_bounds(x, y))
        c = c + w['obstacle'] * torch.relu(w['margin'] - d) ** 2
        c = c + w['slip'] * torch.relu(torch.abs(v * om) - 0.98 * MU_G) ** 2
        c = c + w['reverse'] * (torch.relu(-v) + 10 * torch.relu(-v) ** 2)
        c = c + w['turn'] * om ** 2
        c = c + w['jerk'] * (U[..., 0] ** 2 + w['ang_w'] * U[..., 1] ** 2)
        dU = torch.diff(U, dim=1, prepend=torch.zeros_like(U[:, :1]))
        c = c + w['djerk'] * (dU[..., 0] ** 2 + w['ang_w'] * dU[..., 1] ** 2)
        xe = X[:, -1]
        ct = w['goal_pos'] * ((xe[:, :2] - self.goal) ** 2).sum(1)
        ct = ct + w['goal_th'] * (1 - torch.cos(xe[:, 2] - self.goal_th))
        ct = ct + w['goal_rest'] * (xe[:, 3:7] ** 2).sum(1)
        return c.sum(1) + ct

    def demo_dist(self, X):
        """與 db-A* 示範的平均位置距離平方 (B,)."""
        return ((X[:, :, :2] - self.demo[None]) ** 2).sum(-1).mean(1)

    def init_from(self, U):
        """初始 jerk (n, 2) -> 控制點 (最小平方擬合)."""
        Y = torch.tensor(U, dtype=torch.float32, device=self.dev) / self.jm
        return torch.clamp(torch.linalg.lstsq(self.W, Y).solution, -1.0, 1.0)

    def run(self, log=None, Y_init=None):
        w, K, Nd = self.w, self.w['K'], self.w['n_diffuse']
        if Y_init is None:
            Ybar = torch.zeros(self.m, 2, device=self.dev)    # 論文: 從先驗的平均 (0) 開始, 由最大雜訊去噪
            i_start = Nd - 1
        else:
            # 部分加噪 (SDEdit): 有一條不錯的初始解時, 從雜訊尺度 <= start_sigma 的那一步開始去噪
            Ybar = Y_init
            i_start = int((self.sigmas <= w['start_sigma']).nonzero().max())
            if w['proj'] and w['th_select']:
                self.pick_target(Ybar)
        Ybar = self.project(Ybar)
        best_J, best_Y = math.inf, Ybar
        for i in range(i_start, 0, -1):
            # 1) 在目前的估計附近, 以這一步的雜訊尺度取樣 Y_0 的候選 (截斷 = jerk 硬上限)
            eps = torch.randn(K, self.m, 2, device=self.dev, generator=self.gen)
            if self.ker is not None:
                r = (len(self.ker) - 1) // 2
                e = torch.randn(K * 2, 1, self.m + 2 * r, device=self.dev, generator=self.gen)
                eps = torch.nn.functional.conv1d(e, self.ker.view(1, 1, -1)).view(K, 2, self.m).transpose(1, 2)
            Y0 = self.project(torch.clamp(Ybar[None] + float(self.sigmas[i]) * eps, -1.0, 1.0))
            Y0[0] = Ybar                                       # 保留目前的估計當一個候選
            # 2) rollout -> 任務成本 (動力學一定滿足)
            U = self.controls(Y0)
            X = rollout(self.x0[None].expand(K, 7), U)
            J = self.cost(X, U)
            # 3) 對數權重. 論文用 (J - 平均) / 標準差; 但這裡撞牆的樣本成本可到 1e7, 標準差被離群值撐大,
            #    好樣本之間的差距被壓平 (權重接近平均, 平均值隨機漂移, 越修越差).
            #    改用穩健的尺度: (J - 最小) / (第 scale_q 分位數 - 最小)
            logp = -robust(J, w['scale_q'])
            # 前 demo_frac 的步驟再與「貼近示範」取較大者 (論文的示範引導)
            if w['demo'] and i > (1 - w['demo_frac']) * Nd:
                logp = torch.maximum(logp, -robust(self.demo_dist(X), w['scale_q']))
            # 保留整個過程中成本最低的樣本 (最後回傳它; 結果不會比初始解差)
            jb = int(J.argmin())
            if float(J[jb]) < best_J:
                best_J, best_Y = float(J[jb]), Y0[jb].clone()
            wt = torch.softmax(logp / w['temp'], 0)
            # 4) E[Y_0 | Y_i] 的蒙地卡羅估計; 代回 DDPM 反向一步後, 新的估計 Ȳ_{i-1} 就是這個加權平均
            Ybar = self.project(torch.einsum('k,kmc->mc', wt, Y0))
            if log is not None and (i % 20 == 1 or i == i_start):
                log.append(dict(step=i, sigma=round(float(self.sigmas[i]), 3), J_min=round(float(J.min()), 1),
                                J_mean=round(float(J.mean()), 1), ess=round(float(1 / (wt ** 2).sum()), 1)))
        # 最後的平均 vs 過程中最好的樣本: 取成本低的
        U = self.controls(torch.stack([Ybar, best_Y]))
        X = rollout(self.x0[None].expand(2, 7), U)
        k = int(self.cost(X, U).argmin())
        return X[k].cpu().numpy()


def refine_mbd(env, coarse, j_max=(J_A_MAX, J_AL_MAX), rates=RATES, w=None, seed=0, device=None, horizon=None):
    """依 rates (由短到長) 求解, 回傳第一個全部通過的; 都不通過就回傳違規項目最少的 (與 refine_ddp 相同).
    horizon = n: 不做 rate 搜尋, 時域固定 n 步 (與另一個方法在同一個到達時間下比較; settle 通常只多 0-1 步)."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    w = dict(MBD_W, **(w or {}))
    sdf = Sdf(env)                                   # CPU: 終端控制器、檢查、指標
    sdf_dev = Sdf(env).to(device)                    # 取樣用
    S = np.asarray(coarse['states'], float)
    x0 = np.r_[sdf.start[:5], 0.0, 0.0]
    T0 = (len(S) - 1) * DT
    d_end = float(np.linalg.norm(S[-1, :2] - sdf.goal[:2]))
    th_ref = x0[2] + float(np.diff(np.unwrap(S[:, 2])).sum())        # db-A* 累積轉角後的終點航向
    if w['init'] == 'spline':
        cor = C.Corridor(sdf, C.CW['r_infl'], C.CW['box_max'])
        B = [cor.box(s[:2]) for s in S]
    best, total, tried = None, 0.0, []
    kw = {}
    if horizon is not None:
        rates, kw = (None,), dict(T_fix=horizon * DT)
    for rate in rates:
        t0 = time.time()
        U0 = R = None
        src = 'none'
        if w['init'] == 'spline':
            # 初始解: 走廊 QP 曲線 (db-A* 的繞法與時間, 毫秒級的凸 QP) 轉成的 jerk 序列; 時域跟著它
            cw = dict(C.CW, sqp=False, rot_tol=np.inf, tmin_margin=w['tmin_margin'])
            path, src = [], 'spline'
            Xs = C.build(x0, S, sdf.goal, B, [], rate, cw, path=path, **kw)
            if Xs is None and w['loose_init']:
                # 帶上限的曲線 QP 無解 (時間短): 拿掉上限, 只要一條初始曲線 (上限交給 MBD 的 rollout 與成本)
                path, src = [], 'loose'
                Xs = C.build(x0, S, sdf.goal, B, [], rate, dict(cw, v_frac=50.0, a_frac=50.0, j_frac=50.0, scp_iters=0),
                             path=path, **kw)
            if Xs is None:
                src = 'none'
            else:
                U0, R = np.diff(Xs[:, 5:7], axis=0) / DT, np.vstack(path)
                if horizon is not None:                  # 曲線多出的 at_rest 一步截掉 (終端投影會讓它停住)
                    U0 = np.vstack([U0, np.zeros((max(0, horizon - len(U0)), 2))])[:horizon]
        if horizon is not None:
            n = horizon
            # 示範的時間縮放: db-A* 對應到時域扣掉進場時間 (與走廊曲線的固定時長模式相同)
            tail = min(max(0.6, 2 * d_end / max(abs(S[-1, 3]), 0.3)), 0.3 * n * DT)
            rate = max(n * DT - tail, DT) / T0
        elif U0 is not None:
            n = len(U0)
        else:
            # 時域 = db-A* 時間 × rate + 進場時間 (db-A* 只到終點附近, 還帶著速度)
            tail = max(0.6, 2 * d_end / max(abs(S[-1, 3]) / rate, 0.3))
            n = max(10, int(round((rate * T0 + tail) / DT)))
        demo = demo_path(S, sdf.goal, n, rate)
        cands = []                                       # 候選初始解 (名稱, jerk)
        if w['init_track']:
            # 閉迴路追蹤曲線的位置產生初始 jerk; 開迴路的曲線 jerk 會發散 (見 track_init).
            # 曲線無解時仍從零完整擴散 (實測比追 db-A* 示範的 jerk 低: barn4 5000 / 10000 線 jerk 1.04 vs 1.4)
            if R is not None:
                cands.append((src, track_init(x0, np.vstack([R, np.repeat(R[-1:], n + 1, 0)])[:n + 1], j_max)))
            if w['init_pick']:
                cands.append(('demo', track_init(x0, demo, j_max)))
        if U0 is not None and (not cands or w['init_pick']):
            cands.append((src + ('_ol' if w['init_track'] else ''), U0))
        log = []
        opt = MBD(sdf_dev, x0, sdf.goal, demo, n, w, j_max, seed=seed, device=device, th_ref=th_ref)
        Y0 = None
        if len(cands) > 1 and w['proj']:
            # 多個初始解: 各自 (選圈數後) 投影、rollout, 取任務成本最低的
            sc = [(opt.pick_target(opt.init_from(U), w['th_select']), name, U) for name, U in cands]
            (_, opt.th_target), src, U0 = min(sc, key=lambda z: z[0][0])
            Y0 = opt.init_from(U0)
        elif cands:
            src, U0 = cands[0]
            Y0 = opt.init_from(U0)
        X = opt.run(log, Y0)
        X = settle(X, sdf, j_max, term_jerk=w['term_jerk'], rot_jerk=w['rot_jerk'])
        if device != 'cpu':
            torch.cuda.synchronize()
        wall = time.time() - t0
        total += wall
        ok, res = check(X, env, sdf, j_max)
        n_bad = sum(not v for v in res.values())
        tried.append(dict(rate=rate, n=n, ok=ok, n_bad=n_bad, wall=round(wall, 2), init=src,
                          th_target=round(getattr(opt, 'th_target', np.nan), 2),
                          bad=[k for k, v in res.items() if not v], log=log))
        if best is None or n_bad < best[0]:
            best = (n_bad, rate, X, res)
        if ok:
            break
    n_bad, rate, X, res = best
    info = dict(verified=n_bad == 0, rate=rate, wall_s=round(total, 2), n_solves=len(tried), tried=tried, **res)
    return X, X[1:, 5:7], info, sdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', required=True)
    ap.add_argument('--coarse', required=True)
    args = ap.parse_args()
    coarse = yaml.load(open(args.coarse), Loader=yaml.CSafeLoader)
    X, U, info, sdf = refine_mbd(args.env, coarse)
    m = metrics(X[:, :5], U, sdf, sdf.goal)
    print(info['verified'], info['rate'], [(t['rate'], t['bad'], t['wall']) for t in info['tried']])
    print(m)


if __name__ == '__main__':
    main()
