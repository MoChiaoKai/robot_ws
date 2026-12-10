#!/usr/bin/env python3
"""
多段射擊 MPPI (multiple-shooting MPPI): 在粗略路線的每一段各自取樣, 再把段與段之間的 gap 縫起來.

為什麼   db-A* 的粗略路線每個 state 都有一個 control, 但基元之間有 gap (δ 公差),
         從起點照 control 一路推會偏很遠 (barn4 N=1000 偏 7.9 m). 所以不從起點推,
         而是把每個粗略 state 當成一段的起點, 在它和它的 control 附近取樣.

模型     與 mppi_refine 相同: state = [x, y, yaw, v, w, a, alpha], control = [jerk_a, jerk_alpha], dt = 0.1
變數     路線切成 M 段, 每段 L 步; 第 i 段 = 起點 S_i (7 維)
         jerk = 整條路線共用的控制點 G (每 p 步一個, 線性內插) -> 段與段之間 jerk 連續
         第 i 段用到 G[i q .. i q + q] (q = L / p), 交界的控制點由相鄰兩段共用 (更新取平均)
         初始化: S_i = 粗略路線 (依時間縮放後) 的 state, G = 粗略路線 control 換算成 jerk 後的最小平方擬合
取樣     每段 K 個樣本: 起點加擾動 dS (第 0 段固定在起點) + 這段的控制點加擾動
成本     每步: 碰撞 + 安全距離、側滑、倒車、jerk、jerk 變化、轉彎
         段間: 這段的終點 vs 下一段的起點 (defect), 這段的起點 vs 上一段的終點; 權重由小到大 (逐步縫合)
         最後一段: 終點位置、航向、靜止 (v = w = a = alpha = 0)
更新     (1) Jacobi: 所有段平行做 MPPI 加權平均 (GPU 上就是一個大 batch)
         (2) Gauss-Seidel: 由前往後, 每段起點設成上一段的實際終點; 一次看 2 段調控制點, 只確定第 1 段
             -> 輸出是一條從起點連續 rollout 的軌跡 (沒有 gap)
終端     取樣只能讓終點接近靜止; 用 mppi_refine 的確定性終端控制器 (煞車 + 一次規劃的原地轉向) 收尾
時間     與公平 DDP 相同: 粗略時長乘上 rates (由短到長) 逐一嘗試, 取第一個通過全部檢查的
檢查     mppi_refine.check (終端公差、側滑、不倒車、上限、jerk、精確連續碰撞)

裝置     有 CUDA 就在 GPU 上取樣 (GTX 1060 需要支援 sm_61 的 PyTorch: .venv_gpu)

用法
  .venv_gpu/bin/python mppi_ms.py --env barn5 --coarse <*_traj.yaml>
"""
import argparse
import math
import time

import numpy as np
import torch
import yaml

from mppi_refine import (A_MAX, ALPHA_MAX, DEFAULT_W, DT, J_A_MAX, J_AL_MAX, MU_G, RefPath, Refiner, Sdf, check,
                         clearance, metrics)

MS_W = dict(collision=1e4, obstacle=2e3, margin=0.05, slip=1e3, reverse=1e3, jerk=8.0, djerk=0.5, turn=0.05,
            defect0=100.0, defect1=1e5, goal_pos=2e4, goal_th=1e4, goal_rest=2e4,
            lam=0.1, decay_end=0.1, gs_noise=0.5, gs_lam=0.1, term_jerk=0.3, rot_jerk=0.5)
RATES = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5)
DEF_SCALE = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1])     # defect 各維的權重 (a, alpha 較寬鬆)
SIG_S = torch.tensor([0.05, 0.05, 0.05, 0.1, 0.1, 0.3, 0.5])      # 起點擾動 (x, y, yaw, v, w, a, alpha)


def rollout(S, U):
    """S (B, 7), U (B, L, 2) -> X (B, L + 1, 7)."""
    X = [S]
    for t in range(U.shape[1]):
        X.append(Refiner.dynamics_raw(X[-1], U[:, t]))
    return torch.stack(X, 1)


def init_from_coarse(coarse, x0, n):
    """把粗略路線 (states + actions) 依時間縮放成 n 步, 回傳 X (n + 1, 7), U (n, 2).
    位置、航向依時間內插; v、w 用粗略路線的值 × (原時長 / 新時長), a、alpha 用粗略路線的 control × 比例平方."""
    S = np.asarray(coarse['states'], float)
    N = len(S) - 1
    A = np.asarray(coarse.get('actions', np.zeros((N, 2))), float)
    k = N / n                                         # 時間壓縮比 (> 1 代表比粗略路線快)
    t_old = np.arange(N + 1)
    t_new = np.linspace(0, N, n + 1)
    X = np.zeros((n + 1, 7))
    X[:, 0] = np.interp(t_new, t_old, S[:, 0])
    X[:, 1] = np.interp(t_new, t_old, S[:, 1])
    X[:, 2] = np.interp(t_new, t_old, np.unwrap(S[:, 2]))
    X[:, 3] = np.interp(t_new, t_old, S[:, 3]) * k
    X[:, 4] = np.interp(t_new, t_old, S[:, 4]) * k
    Aa = np.vstack([[0.0, 0.0], A])                  # 第 j 個 state 的加速度 = 第 j-1 步的 control
    X[:, 5] = np.interp(t_new, t_old, Aa[:, 0]) * k * k
    X[:, 6] = np.interp(t_new, t_old, Aa[:, 1]) * k * k
    X[:, 5] = np.clip(X[:, 5], -A_MAX, A_MAX)
    X[:, 6] = np.clip(X[:, 6], -ALPHA_MAX, ALPHA_MAX)
    X[0] = x0
    U = np.diff(X[:, 5:7], axis=0) / DT
    return X, U


class MSRefiner:
    """jerk 以整條路線共用的控制點 G 表示 (每 p 步一個, 線性內插): 段與段之間的 jerk 連續.
    第 i 段用到控制點 G[i q : i q + q + 1] (q = L / p); 交界的控制點由相鄰兩段共用, 兩段的更新取平均."""

    def __init__(self, sdf, coarse, n, w=None, j_max=(J_A_MAX, J_AL_MAX), K=1024, L=10, p=5,
                 sig_u=0.3, seed=0, device='cpu'):
        assert L % p == 0
        self.dev = torch.device(device)
        g = torch.Generator(device=self.dev)
        g.manual_seed(seed)
        self.gen = g
        self.sdf, self.w, self.L, self.K, self.p = sdf, dict(MS_W if w is None else w), L, K, p
        self.q = q = L // p
        self.jm = torch.tensor(j_max, dtype=torch.float32, device=self.dev)
        self.M = M = int(math.ceil(n / L))
        n = M * L
        self.nG = nG = M * q + 1
        x0 = np.r_[sdf.start[:5], 0.0, 0.0]
        Xi, Ui = init_from_coarse(coarse, x0, n)
        # 全域內插矩陣 W (n, nG); 段內內插矩陣 (L, q + 1) 每段都相同
        t = torch.arange(n, dtype=torch.float32) / p
        W = torch.clamp(1 - (t[:, None] - torch.arange(nG, dtype=torch.float32)[None]).abs(), min=0)
        self.W = W.to(self.dev)
        self.Interp = W[:L, :q + 1].to(self.dev)
        G = torch.linalg.lstsq(W, torch.tensor(Ui, dtype=torch.float32)).solution     # 粗略路線 jerk 的最小平方擬合
        self.G = self._clip(G.to(self.dev))
        self.x0 = torch.tensor(x0, dtype=torch.float32, device=self.dev)
        self.S = torch.tensor(Xi[:-1:L], dtype=torch.float32, device=self.dev)      # (M, 7)
        self.goal = torch.tensor(sdf.goal[:2], dtype=torch.float32, device=self.dev)
        self.goal_th = float(sdf.goal[2])
        self.sig_u = sig_u * self.jm
        self.def_scale, self.sig_s = DEF_SCALE.to(self.dev), SIG_S.to(self.dev)
        # 第 i 段的控制點索引 (M, q + 1), 以及每個控制點被幾段共用
        self.idx = (torch.arange(M)[:, None] * q + torch.arange(q + 1)[None]).to(self.dev)
        self.cnt = torch.zeros(nG, device=self.dev).index_add_(0, self.idx.reshape(-1),
                                                               torch.ones(M * (q + 1), device=self.dev))

    def _clip(self, G):
        return torch.maximum(torch.minimum(G, self.jm), -self.jm)

    def seg_u(self, Gs):
        """控制點 (..., q + 1, 2) -> 段內 jerk (..., L, 2)."""
        return torch.einsum('lk,...kc->...lc', self.Interp, Gs)

    def _randn(self, *shape):
        return torch.randn(*shape, device=self.dev, generator=self.gen)

    # ------------------------------------------------------------ 成本
    def _running(self, X, U, u_prev):
        """X (B, L + 1, 7), U (B, L, 2), u_prev (B, 2) = 上一步的 jerk -> (B,)."""
        w = self.w
        x, y, th, v, om = (X[:, 1:, i] for i in range(5))
        d = clearance(self.sdf, x, y, th)
        c = w['collision'] * ((d < 0).float() + self.sdf.out_of_bounds(x, y))
        c = c + w['obstacle'] * torch.relu(w['margin'] - d) ** 2
        c = c + w['slip'] * torch.relu(torch.abs(v * om) - 0.98 * MU_G) ** 2
        c = c + w['reverse'] * (torch.relu(-v) + 10 * torch.relu(-v) ** 2)
        c = c + w['turn'] * om ** 2
        c = c + w['jerk'] * (U[..., 0] ** 2 + 0.5 * U[..., 1] ** 2)
        dU = torch.diff(torch.cat([u_prev[:, None], U], 1), dim=1)
        c = c + w['djerk'] * (dU[..., 0] ** 2 + 0.5 * dU[..., 1] ** 2)
        return c.sum(1)

    def _terminal(self, xe):
        w = self.w
        c = w['goal_pos'] * ((xe[:, :2] - self.goal) ** 2).sum(1)
        c = c + w['goal_th'] * (1 - torch.cos(xe[:, 2] - self.goal_th))
        return c + w['goal_rest'] * (xe[:, 3:7] ** 2).sum(1)

    def _defect(self, a, b, wdef):
        e = a - b
        e[..., 2] = torch.atan2(torch.sin(e[..., 2]), torch.cos(e[..., 2]))
        return wdef * ((e * self.def_scale) ** 2).sum(-1)

    def _weights(self, c, lam=None):
        """每段各自的 MPPI 權重; 溫度依成本分布自動調整 (c: (M, K))."""
        cmin = c.min(1, keepdim=True).values
        scale = (c.median(1, keepdim=True).values - cmin).clamp(min=1e-6)
        return torch.softmax(-(c - cmin) / ((lam or self.w['lam']) * scale), dim=1)

    # ------------------------------------------------------------ 更新
    def jacobi(self, iters=800):
        M, K, L, q = self.M, self.K, self.L, self.q
        for it in range(iters):
            frac = it / max(1, iters - 1)
            decay = 1.0 - (1.0 - self.w['decay_end']) * frac
            wdef = self.w['defect0'] * (self.w['defect1'] / self.w['defect0']) ** frac
            Gi = self.G[self.idx]                                    # (M, q + 1, 2)
            U = self.seg_u(Gi)                                       # (M, L, 2)
            E = rollout(self.S, U)[:, -1]                            # 名目終點 (M, 7)
            dG = self._randn(M, K, q + 1, 2) * self.sig_u * decay
            dS = self._randn(M, K, 7) * self.sig_s * decay
            dG[:, 0], dS[:, 0], dS[0] = 0.0, 0.0, 0.0                # 樣本 0 = 名目; 第 0 段起點固定
            Gs = self._clip(Gi[:, None] + dG)
            Us = self.seg_u(Gs)
            Ss = self.S[:, None] + dS
            X = rollout(Ss.reshape(-1, 7), Us.reshape(-1, L, 2)).reshape(M, K, L + 1, 7)
            u_prev = torch.cat([torch.zeros(1, 2, device=self.dev), U[:-1, -1]], 0)[:, None].expand(M, K, 2)
            c = self._running(X.reshape(-1, L + 1, 7), Us.reshape(-1, L, 2), u_prev.reshape(-1, 2)).reshape(M, K)
            # 起點 vs 上一段的名目終點; 終點 vs 下一段的名目起點 (最後一段改成終端成本)
            c[1:] = c[1:] + self._defect(Ss[1:], E[:-1, None], wdef)
            c[:-1] = c[:-1] + self._defect(X[:-1, :, -1], self.S[1:, None], wdef)
            c[-1] = c[-1] + self._terminal(X[-1, :, -1])
            wt = self._weights(c)
            dGi = torch.einsum('mk,mkjc->mjc', wt, Gs - Gi[:, None])
            acc = torch.zeros_like(self.G).index_add_(0, self.idx.reshape(-1), dGi.reshape(-1, 2))
            self.G = self._clip(self.G + acc / self.cnt[:, None])
            self.S = self.S + torch.einsum('mk,mkd->md', wt, Ss - self.S[:, None])
            self.S[0] = self.x0

    def gauss_seidel(self, sweeps=2, iters=60, window=2):
        """由前往後掃: 起點 = 上一段的實際終點; 一次看 window 段 (對準第 i + window 段的起點或終端),
        但只確定第 i 段 -> 輸出連續 (沒有 gap). 只看一段會把誤差一路往後推而發散."""
        K, q, L = self.K, self.q, self.L
        wdef = self.w['defect1']
        for _ in range(sweeps):
            start = self.x0
            for i in range(self.M):
                self.S[i] = start
                nw = min(window, self.M - i)
                g0 = i * q + (0 if i == 0 else 1)                    # 第 i 段的第 0 個控制點屬於上一段 (已固定)
                g1 = (i + nw) * q + 1
                Wd = self.W[i * L:(i + nw) * L, i * q:g1]             # 視窗內的內插矩陣
                u_prev = (self.seg_u(self.G[self.idx[i - 1]])[-1] if i > 0
                          else torch.zeros(2, device=self.dev))[None].expand(K, 2)
                for it in range(iters):
                    decay = self.w['gs_noise'] * (1.0 - 0.9 * it / max(1, iters - 1))
                    Gw = self.G[i * q:g1]
                    dG = self._randn(K, g1 - i * q, 2) * self.sig_u * decay
                    dG[0], dG[:, :g0 - i * q] = 0.0, 0.0
                    Gs = self._clip(Gw[None] + dG)
                    Us = torch.einsum('lk,skc->slc', Wd, Gs)
                    X = rollout(start[None].expand(K, 7), Us)
                    c = self._running(X, Us, u_prev)
                    if i + nw < self.M:
                        c = c + self._defect(X[:, -1], self.S[i + nw][None], wdef)
                    else:
                        c = c + self._terminal(X[:, -1])
                    wt = self._weights(c[None], self.w['gs_lam'])[0]
                    self.G[i * q:g1] = self._clip(Gw + torch.einsum('k,kjc->jc', wt, Gs - Gw[None]))
                start = rollout(start[None], self.seg_u(self.G[self.idx[i]])[None])[0, -1]

    def trajectory(self):
        """從起點連續 rollout 全部的 jerk -> (n + 1, 7) numpy."""
        U = self.W @ self.G
        return rollout(self.x0[None], U[None])[0].cpu().numpy()


# 終端控制器的設定 (與逐步 MPPI 最好的版本相同): jerk 上限 50%, 低速時一次規劃整段原地轉向
TERM_W = dict(DEFAULT_W, term_jerk=0.5, rot_plan=True)


def settle(X, sdf, j_max, max_steps=150, term_jerk=0.5, rot_jerk=1.0):
    """取樣只能讓終點「接近」靜止; 用 mppi_refine 的確定性終端控制器收尾:
    找最後一個「立刻煞車的停止點落在位置公差內」的時刻 (盡量保留取樣出來的平順減速與對準航向),
    從那裡改成煞車 + 原地轉向直到完全靜止."""
    ref = RefPath(X[:, :5].tolist(), sdf.goal)
    term = Refiner(sdf, ref, dict(TERM_W, term_jerk=term_jerk, rot_jerk=rot_jerk), samples=1, horizon=1, j_max=j_max)
    goal = torch.tensor(sdf.goal[:2], dtype=torch.float32)
    Xt = torch.tensor(X, dtype=torch.float32)
    k0 = len(X) - 1
    for k in range(len(X) - 1, -1, -1):
        if torch.linalg.norm(Xt[k, :2] - goal) >= 0.6:
            break
        sp = term._brake_stop_point(Xt[k])
        if torch.linalg.norm(sp[:2] - goal) <= 0.8 * TERM_W['goal_tol']:
            k0 = k
            break
    out = [Xt[i] for i in range(k0 + 1)]
    state, phase = Xt[k0], 'brake'
    for _ in range(max_steps):
        state = term._settle_step(state, phase)
        out.append(state)
        stopped = all(abs(float(state[i])) < 1e-4 for i in (3, 4, 5, 6))
        dth = math.atan2(math.sin(float(state[2]) - sdf.goal[2]), math.cos(float(state[2]) - sdf.goal[2]))
        if phase == 'brake' and stopped:
            if abs(dth) <= TERM_W['goal_th_tol']:
                break
            phase = 'rotate'
        elif phase == 'rotate' and abs(dth) <= 0.5 * TERM_W['goal_th_tol']:
            phase = 'brake'
    return torch.stack(out).numpy()


def refine_ms(env, coarse, j_max=(J_A_MAX, J_AL_MAX), rates=RATES, w=None, K=1024, L=10, p=5, jacobi_iters=800,
              gs_sweeps=2, gs_iters=60, seed=0, device=None):
    """依 rates (由短到長) 求解, 回傳第一個全部通過的; 都不通過就回傳違規項目最少的 (與 refine_ddp 相同)."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    sdf = Sdf(env)                                   # CPU: 終端控制器、檢查、指標
    sdf_dev = Sdf(env).to(device)                    # 取樣用
    T0 = (len(coarse['states']) - 1) * DT
    best, total, tried = None, 0.0, []
    for rate in rates:
        n = max(L, int(round(rate * T0 / DT)))
        t0 = time.time()
        r = MSRefiner(sdf_dev, coarse, n, w=w, j_max=j_max, K=K, L=L, p=p, seed=seed, device=device)
        r.jacobi(jacobi_iters)
        r.gauss_seidel(gs_sweeps, gs_iters)
        X = settle(r.trajectory(), sdf, j_max, term_jerk=r.w['term_jerk'], rot_jerk=r.w['rot_jerk'])
        if device != 'cpu':
            torch.cuda.synchronize()
        wall = time.time() - t0
        total += wall
        ok, res = check(X, env, sdf, j_max)
        n_bad = sum(not v for v in res.values())
        tried.append(dict(rate=rate, n=len(X) - 1, ok=ok, n_bad=n_bad, wall=round(wall, 2)))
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
    ap.add_argument('--out')
    args = ap.parse_args()
    with open(args.coarse) as f:
        coarse = yaml.load(f, Loader=yaml.CSafeLoader)
    X, U, info, sdf = refine_ms(args.env, coarse)
    m = metrics(X[:, :5], U, sdf, sdf.goal)
    print(json_safe(info))
    print(m)
    if args.out:
        with open(args.out, 'w') as f:
            yaml.safe_dump(dict(metrics=m, info=json_safe(info), states=X.tolist(), actions=U.tolist()), f)


def json_safe(d):
    return {k: (v if not isinstance(v, (np.bool_,)) else bool(v)) for k, v in d.items()}


if __name__ == '__main__':
    main()
