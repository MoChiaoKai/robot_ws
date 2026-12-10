#!/usr/bin/env python3
"""
MPPI 原型 (CPU, pytorch_mppi)：把 db-A* / iDb-A* 的粗略路線精修成可執行軌跡。

模型   Jackal 二階 unicycle (與 dynobench 相同, 顯式 Euler, dt = 0.1), 再往上積一階:
       state   = [x, y, yaw, v, w, a, alpha]
       control = [jerk_a, jerk_alpha]  (jerk 直接是控制量 -> jerk 上限是硬限制)
       |jerk_a| <= J_A_MAX, |jerk_alpha| <= J_AL_MAX, |a| <= 4.905, |alpha| <= 8, |v| <= 2, |w| <= 4

成本 (每步)
  jerk       jerk 是控制量 (硬上限) + 輕微 jerk_a^2 + 0.5 jerk_alpha^2 懲罰
  brake      |v| 超過 sqrt(2 a_brake d_goal) 的部分 (接近終點自然減速, 不形成屏障)
終點條件   位置 <= 0.2 m、航向 <= 0.1 rad、|v| <= 0.01、|ω| <= 0.02 (數值上的完全靜止)
終端控制   預估「立刻煞車」的停止點落在 0.8 × 位置公差內時, 切換成確定性控制器:
           (1) jerk 上限內最快把 v、ω 煞到 0  (2) 原地轉向到目標航向 (v = 0, 不移動位置)
           (3) 再煞停一次 -> 結束時 v = ω = a = α = 0 (數值 < 1e-4)
  obstacle   車體外框每 0.05 m 取點 (每點半徑 0.025 m) + 中心點 (半徑 0.18 m) 的 SDF 求最小 clearance:
             clearance < 0 或中心超出地圖範圍給大懲罰, clearance < margin 給二次懲罰
             (地圖邊界不當障礙物, 與 dynoplan 一致)
  track      到粗略路線的最近距離
  progress   沿粗略路線的弧長進度 (越前面越好)
  slip       |v w| 超過 0.98 mu g 的部分 (二次, 大權重)
  jerk       ((a - a_prev) / dt)^2 + ((alpha - alpha_prev) / dt)^2
  reverse    v < 0 的部分 (倒車)
  turn       w^2 (曲折度代理)
terminal     剩餘弧長 + 到終點距離 + 終點速度

執行   receding horizon：每步 command() 一次, 用同一個模型往前推一步, 到終點附近
       (位置 < 0.2 m 且 |v| < 0.15) 或超過最大步數就停止。

安全保證
  jerk       控制量就是 jerk, 上下限 = 硬限制
  側滑/倒車  safety_filter: 預估「以最大 jerk 煞車」後的 v, w; 會違反就改成煞車方向的 jerk
             (與 jerk 上限一致; --soft_slip / --allow_reverse 可關閉)
  碰撞       輸出前以精確的長方形對方塊相交測試 (每 1 cm) 驗證; 不通過就加大安全距離重試,
             仍不通過則回報失敗 (不輸出未驗證的軌跡)

用法
  python3 mppi_refine.py --env barn5 --coarse <*_traj.yaml> [--out out.yaml]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import yaml
from pytorch_mppi import KMPPI, MPPI, SMPPI
from pytorch_mppi.mppi import RBFKernel

WS = _WS
ENVS = f'{WS}/wafer_planner/data/envs/jackal'
ENVS_TEST = f'{WS}/wafer_planner/data/envs/barn_test'   # 260 張 BARN 測試地圖 (barn0/4/5 兩邊都有, 內容相同)
ENVS_FAB = f'{WS}/wafer_planner/data/envs/fab'          # 工廠平面圖轉出的地圖 (tools/floorplan_to_env.py)
ENVS_FABMAPS = [f'{WS}/wafer_planner/data/envs/fabmaps/{s}' for s in ('test', 'train')]   # 公開工廠類地圖 (tools/gridmap_to_env.py)


def env_file(env):
    for d in (ENVS, ENVS_TEST, ENVS_FAB, *ENVS_FABMAPS):
        f = f'{d}/{env}.yaml'
        if os.path.exists(f):
            return f
    return f'{ENVS_TEST}/{env}.yaml'


DT = 0.1
A_MAX, ALPHA_MAX, V_MAX, W_MAX = 4.905, 8.0, 2.0, 4.0
J_A_MAX, J_AL_MAX = 5.0, 10.0   # jerk 上限 [m/s^3], [rad/s^3] (預設值, 依晶圓廠規格調整)
MU_G = 0.6 * 9.81
# 車體 0.508 x 0.43 m: 外框上每 0.05 m 取一點 (每點半徑 0.025 m) + 中心點 (半徑 0.18 m)
L_HALF, W_HALF = 0.254, 0.215
R_PT, R_CENTER = 0.025, 0.18


def footprint_points(step=0.05):
    pts = []
    for x in np.arange(-L_HALF, L_HALF + 1e-9, step):
        pts += [(x, -W_HALF), (x, W_HALF)]
    for y in np.arange(-W_HALF + step, W_HALF - 1e-9, step):
        pts += [(-L_HALF, y), (L_HALF, y)]
    pts += [(L_HALF, -W_HALF), (L_HALF, W_HALF)]
    return np.unique(np.round(np.array(pts), 4), axis=0)


FP = torch.tensor(footprint_points(), dtype=torch.float32)  # (m, 2)


# ------------------------------------------------------------------ 地圖
class Sdf:
    """到最近障礙方塊或邊界的精確距離, 在網格上取樣, 雙線性插值."""

    def __init__(self, env, res=0.02):
        e = yaml.safe_load(open(env_file(env)))
        E = e['environment']
        self.lo = np.array(E['min'], float)
        self.hi = np.array(E['max'], float)
        self.res = res
        xs = np.arange(self.lo[0], self.hi[0] + 1e-9, res)
        ys = np.arange(self.lo[1], self.hi[1] + 1e-9, res)
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        # 只算到障礙物的距離; 地圖邊界只限制車體中心 (與 dynoplan 一致)
        D = np.full(X.shape, 10.0)
        for o in E['obstacles']:
            c, s = np.array(o['center']), np.array(o['size'])
            dx = np.maximum(np.abs(X - c[0]) - s[0] / 2, 0)
            dy = np.maximum(np.abs(Y - c[1]) - s[1] / 2, 0)
            D = np.minimum(D, np.hypot(dx, dy))
        self.D = torch.tensor(np.maximum(D, 0), dtype=torch.float32)
        self.nx, self.ny = self.D.shape
        rob = e['robots'][0]
        self.start = np.array(rob['start'], float)
        self.goal = np.array(rob['goal'], float)

    def __call__(self, P):
        """P (..., 2) -> (...) 距離 (超出地圖為 0)."""
        fx = (P[..., 0] - self.lo[0]) / self.res
        fy = (P[..., 1] - self.lo[1]) / self.res
        fx = fx.clamp(0, self.nx - 1.001)
        fy = fy.clamp(0, self.ny - 1.001)
        i, j = fx.long(), fy.long()
        a, b = fx - i, fy - j
        D = self.D
        d = ((1 - a) * (1 - b) * D[i, j] + a * (1 - b) * D[i + 1, j] +
             (1 - a) * b * D[i, j + 1] + a * b * D[i + 1, j + 1])
        return d

    def to(self, device):
        """把距離網格搬到 device (GPU 版的多段射擊 MPPI 用)."""
        self.D = self.D.to(device)
        return self

    def out_of_bounds(self, x, y):
        return ((x < self.lo[0]) | (x > self.hi[0]) | (y < self.lo[1]) | (y > self.hi[1])).float()


def clearance(sdf, x, y, yaw):
    """車體到障礙物的保守距離 (< 0 代表碰撞): min(外框點 sdf - R_PT, 中心 sdf - R_CENTER)."""
    c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
    fp = FP if FP.device == x.device else FP.to(x.device)
    px = x[..., None] + c * fp[:, 0] - s * fp[:, 1]
    py = y[..., None] + s * fp[:, 0] + c * fp[:, 1]
    d_pts = sdf(torch.stack([px, py], -1)).min(-1).values - R_PT
    d_c = sdf(torch.stack([x, y], -1)) - R_CENTER
    return torch.minimum(d_pts, d_c)


# ------------------------------------------------------------------ 粗略路線
class RefPath:
    def __init__(self, states, goal):
        S = np.array(states, float)
        P = np.vstack([S[:, :2], goal[None, :2]])
        # 航向: 有給就用粗略路線的 yaw (否則用切線方向), 終點用目標航向
        if S.shape[1] >= 3 and np.ptp(S[:, 2]) > 0:
            Y = np.unwrap(np.r_[S[:, 2], goal[2]])
        else:
            d = np.diff(P, axis=0)
            Y = np.unwrap(np.r_[np.arctan2(d[:, 1], d[:, 0]), goal[2]])
        # 去掉重複點, 依弧長重新取樣 (每 5 cm)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        keep = np.concatenate([[True], seg > 1e-6])
        P, s, Y = P[keep], s[keep], Y[keep]
        ss = np.arange(0, s[-1] + 1e-9, 0.05)
        self.P = torch.tensor(np.c_[np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])], dtype=torch.float32)
        # 最後 1 m 內把參考航向線性混到目標航向 (粗略路線的終點航向只在 δ 公差內)
        yy = np.interp(ss, s, Y)
        gy = goal[2] + 2 * np.pi * np.round((yy[-1] - goal[2]) / (2 * np.pi))
        blend = np.clip(1 - (ss[-1] - ss) / 1.0, 0, 1)
        self.Y = torch.tensor((1 - blend) * yy + blend * gy, dtype=torch.float32)
        self.s = torch.tensor(ss, dtype=torch.float32)
        self.length = float(ss[-1])

    def nearest(self, xy, lo=0, hi=None):
        """xy (N, 2) -> (最近距離, 該點弧長)；只在路線索引 [lo, hi) 內找 (避免跳到折返的另一段)."""
        P = self.P[lo:hi]
        d = torch.cdist(xy, P)
        dmin, idx = d.min(dim=1)
        return dmin, self.s[lo:hi][idx], idx + lo


# ------------------------------------------------------------------ MPPI
class Refiner:
    def __init__(self, sdf, ref, w, samples=1000, horizon=30, sigma=None, lam=1.0, seed=0,
                 j_max=(J_A_MAX, J_AL_MAX), hard_slip=True, no_reverse=True, variant='mppi', smooth=None):
        """variant
          mppi   每步獨立取樣 jerk (白雜訊)
          smppi  取樣 jerk 的變化率 (snap) 再積分成 jerk, 並懲罰相鄰 jerk 差 (Kim et al. 2022)
                 smooth = dict(snap_sigma=(s_a, s_al) [jerk/s], w=action-diff 權重)
          kmppi  只取樣 n 個控制點, 用 RBF kernel 內插成整段 jerk (Miura et al. 2024)
                 smooth = dict(n=控制點數, kernel_sigma=kernel 寬度 [步])
        """
        self.j_max = j_max
        self.variant = variant
        # min_filter: 安全濾波只做最小修改 (否則直接打到 jerk 上限)
        # term_jerk: 終端控制器使用的 jerk 上限比例 (1 = 時間最佳的最大 jerk 煞車)
        self.min_filter = bool(w.get('min_filter', False))
        self.term_jerk = float(w.get('term_jerk', 1.0))
        # rot_plan: 終端低速時一次規劃整段原地轉向 (jerk 限制下精確停在目標航向); rot_jerk: 轉向用的 jerk 比例 (相對於 term_jerk)
        self._plan = []
        smooth = smooth or {}
        self.hard_slip, self.no_reverse = hard_slip, no_reverse
        if sigma is None:
            sigma = (0.5 * j_max[0], 0.5 * j_max[1])
        self.sdf, self.ref, self.w = sdf, ref, w
        self.window = (0, None)
        self.goal_t = torch.tensor(sdf.goal[:2], dtype=torch.float32)
        self.goal_th = float(sdf.goal[2])
        torch.manual_seed(seed)
        jm = torch.tensor(j_max, dtype=torch.float32)
        common = dict(num_samples=samples, horizon=horizon, lambda_=lam, terminal_state_cost=self.terminal_cost)
        if variant == 'smppi':
            snap = torch.tensor(smooth.get('snap_sigma', (2.0 * j_max[0], 2.0 * j_max[1])), dtype=torch.float32)
            self.mppi = SMPPI(self.dynamics, self.running_cost, 7, noise_sigma=torch.diag(snap ** 2),
                              u_min=-4 * snap, u_max=4 * snap, action_min=-jm, action_max=jm,
                              w_action_seq_cost=smooth.get('w', 0.1), delta_t=DT, **common)
        elif variant == 'kmppi':
            self.mppi = KMPPI(self.dynamics, self.running_cost, 7,
                              noise_sigma=torch.diag(torch.tensor(sigma, dtype=torch.float32) ** 2),
                              u_min=-jm, u_max=jm, num_support_pts=smooth.get('n', 6),
                              kernel=RBFKernel(sigma=smooth.get('kernel_sigma', 3.0)), **common)
        else:
            self.mppi = MPPI(self.dynamics, self.running_cost, 7,
                             noise_sigma=torch.diag(torch.tensor(sigma, dtype=torch.float32) ** 2),
                             u_min=-jm, u_max=jm, **common)

    def safety_filter(self, s, u):
        """jerk 有上限時的「提前煞車」濾波器 (保證側滑與不倒車, 且不破壞 jerk 上限).

        對每個樣本預估: 下一步之後若立刻以最大 jerk 把加速度煞到 0, v 與 w 最終會到哪
        (v_stop = v' + a'|a'| / (2 J), 同理 w)。若會違反
          不倒車:  v_stop < 0                    -> 線 jerk 改為 +J_A (把 a 往正推)
          側滑:    max(|v'|,|v_stop|) * |w_stop| > 0.98 mu g -> 角 jerk 改為往減小 |w| 的方向
        """
        ja, jal = u[:, 0].clone(), u[:, 1].clone()
        jA, jAL = self.j_max
        v, w, a, al = s[:, 3], s[:, 4], s[:, 5], s[:, 6]

        def predict(ja_, jal_):
            na = (a + DT * ja_).clamp(-A_MAX, A_MAX)
            nal = (al + DT * jal_).clamp(-ALPHA_MAX, ALPHA_MAX)
            nv = (v + DT * na).clamp(-V_MAX, V_MAX)
            nw = (w + DT * nal).clamp(-W_MAX, W_MAX)
            v_stop = nv + na * na.abs() / (2 * jA)
            w_stop = nw + nal * nal.abs() / (2 * jAL)
            return nv, v_stop, w_stop

        def slip_bad(ja_, jal_):
            nv, v_stop, w_stop = predict(ja_, jal_)
            return torch.maximum(nv.abs(), v_stop.abs()) * w_stop.abs() > 0.98 * MU_G, w_stop

        def nudge(x, target, bad_fn):
            """最小介入: 從 x 往 target 依序試 1/8, 2/8, ..., 1, 取第一個不違反的 (都不行就用 target)."""
            out, todo = x.clone(), bad_fn(x)
            for t in torch.linspace(0.125, 1.0, 8):
                if not todo.any():
                    break
                c = x + t * (target - x)
                ok = todo & ~bad_fn(torch.where(todo, c, out))
                out = torch.where(ok, c, out)
                todo = todo & ~ok
            return torch.where(todo, target, out)

        if self.no_reverse:
            if self.min_filter:
                ja = nudge(ja, torch.full_like(ja, jA), lambda j: predict(j, jal)[1] < 0)
            else:
                _, v_stop, _ = predict(ja, jal)
                ja = torch.where(v_stop < 0, torch.full_like(ja, jA), ja)
        if self.hard_slip:
            _, w_stop = slip_bad(ja, jal)
            jal_t = -torch.sign(w_stop) * jAL
            if self.min_filter:
                jal = nudge(jal, jal_t, lambda j: slip_bad(ja, j)[0])
            else:
                bad, _ = slip_bad(ja, jal)
                jal = torch.where(bad, jal_t, jal)
            # 角 jerk 已用到最大仍不夠時, 線 jerk 也往減速方向
            brake = -torch.sign(v) * jA
            if self.no_reverse:
                brake = torch.where(v > 0, brake, torch.zeros_like(brake))
            if self.min_filter:
                ja = nudge(ja, brake, lambda j: slip_bad(j, jal)[0])
            else:
                bad, _ = slip_bad(ja, jal)
                ja = torch.where(bad, brake, ja)
        return torch.stack([ja, jal], dim=1)

    def dynamics(self, s, u):
        return self.dynamics_raw(s, self.safety_filter(s, u))

    @staticmethod
    def dynamics_raw(s, u):
        x, y, th, v, w, a, al = (s[:, i] for i in range(7))
        na = (a + DT * u[:, 0]).clamp(-A_MAX, A_MAX)
        nal = (al + DT * u[:, 1]).clamp(-ALPHA_MAX, ALPHA_MAX)
        # 與 dynobench 一致: 位置用舊的 v, 速度用這一步的加速度
        nx_ = x + DT * v * torch.cos(th)
        ny_ = y + DT * v * torch.sin(th)
        nth = th + DT * w
        nv = (v + DT * na).clamp(-V_MAX, V_MAX)
        nw = (w + DT * nal).clamp(-W_MAX, W_MAX)
        return torch.stack([nx_, ny_, nth, nv, nw, na, nal], dim=1)

    def running_cost(self, s, u):
        w = self.w
        x, y, th, v, om = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4]
        c = torch.zeros_like(x)
        # jerk 已由控制量上限硬限制; 再加輕微懲罰讓它更平順
        c = c + w['jerk'] * (u[:, 0] ** 2 + 0.5 * u[:, 1] ** 2)
        # 煞車曲線: 容許速度 sqrt(2 a_brake d_goal), 只罰超過的部分 (不會在終點外形成屏障)
        dgoal = torch.linalg.norm(s[:, :2] - self.goal_t, dim=1)
        v_allow = torch.sqrt(2 * w['a_brake'] * dgoal)
        c = c + w['goal_speed'] * (torch.relu(torch.abs(v) - v_allow) ** 2 + 0.1 * torch.relu(torch.abs(om) - 2 * v_allow) ** 2)
        # 障礙物
        d = clearance(self.sdf, x, y, th)
        c = c + w['collision'] * ((d < 0).float() + self.sdf.out_of_bounds(x, y))
        c = c + w['obstacle'] * torch.relu(w['margin'] - d) ** 2
        # 追蹤粗略路線
        lo, hi = self.window
        dist, s_near, i_near = self.ref.nearest(torch.stack([x, y], -1), lo, hi)
        c = c + w['track'] * dist ** 2
        # 終點前 ref_heading_r (弧長) 內追蹤參考航向 -> 抵達時已對準, 不用原地轉向
        if w.get('ref_heading', 0.0) > 0:
            near = torch.relu(1 - (self.ref.length - s_near) / w.get('ref_heading_r', 2.0))
            c = c + w['ref_heading'] * near * (1 - torch.cos(th - self.ref.Y[i_near]))
        # 側滑
        c = c + w['slip'] * torch.relu(torch.abs(v * om) - 0.98 * MU_G) ** 2
        # 倒車與轉彎 (曲折度代理)
        c = c + w['reverse'] * torch.relu(-v)
        c = c + w['turn'] * om ** 2
        return c

    def terminal_cost(self, states, actions):
        w = self.w
        S = states[0]                       # (K, T, 7)
        U = actions[0]                      # (K, T, 2)
        last = S[:, -1]
        lo, hi = self.window
        _, s_last, _ = self.ref.nearest(last[:, :2], lo, hi)
        remain = self.ref.length - s_last
        dgoal = torch.linalg.norm(last[:, :2] - torch.tensor(self.sdf.goal[:2], dtype=torch.float32), dim=1)
        c = w['progress'] * remain + w['goal'] * dgoal
        # 只罰「預測終點已在終點附近」的航向誤差 (term_heading_r 內線性加權);
        # 權重最大 2 * term_heading, 小於前進獎勵 -> 不會讓停住不動比往前開更划算
        if w.get('term_heading', 0.0) > 0:
            near = torch.relu(1 - dgoal / w.get('term_heading_r', 0.5))
            c = c + w['term_heading'] * near * (1 - torch.cos(last[:, 2] - self.goal_th))
        return c

    # ---------------- 終端控制器 (確定性, 離散時間, jerk 上限內): 先煞停, 再原地轉向 ----------------
    # 不經過 safety_filter: 這裡的候選選擇本身就保證 v >= 0 (不倒車), 且低速下 |v w| 遠低於側滑上限.
    @staticmethod
    def _rest_value(x, a, jmax):
        """離散精確: 之後以最大 jerk 把加速度拉回 0, 回傳屆時的 x (速度或角速度)."""
        for _ in range(200):
            if abs(a) < 1e-12:
                break
            j = -math.copysign(min(jmax, abs(a) / DT), a)
            a += DT * j
            x += DT * a
        return x

    def _best_jerk(self, x, a, jmax, amax, target, keep_nonneg):
        """枚舉候選 jerk, 選「回到加速度 0 時」最接近 target 的 (keep_nonneg: 過程中 x 不得 < 0)."""
        best, best_j = None, 0.0
        # 候選: 41 個格點 + 「下一步剛好到 target」的精確解 (避免量化造成停不下來)
        j_exact = max(-jmax, min(jmax, ((target - x) / DT - a) / DT))
        for j in list(np.linspace(-jmax, jmax, 41)) + [j_exact]:
            a1 = min(amax, max(-amax, a + DT * j))
            x1 = x + DT * a1
            xf = self._rest_value(x1, a1, jmax)
            if keep_nonneg and (x1 < -1e-9 or xf < -1e-9):
                continue
            score = (abs(xf - target), abs(a1))
            if best is None or score < best:
                best, best_j = score, float(j)
        return best_j

    def _settle_step(self, state, phase):
        v, w, a, al = (float(state[i]) for i in (3, 4, 5, 6))
        jA, jAL = self.term_jerk * self.j_max[0], self.term_jerk * self.j_max[1]
        ja = self._best_jerk(v, a, jA, A_MAX, 0.0, keep_nonneg=self.no_reverse)
        if phase == 'brake' and self.w.get('rot_plan', False) and self._plan:
            jal = self._plan.pop(0)
        elif (phase == 'brake' and self.w.get('rot_plan', False) and abs(v) < self.w.get('rot_plan_v', 0.15)
              and abs(w) < 1e-3 and abs(al) < 1e-2):
            # 低速 (剩下的位移可忽略) 且 ω、α 已歸零: 一次規劃好整段原地轉向, 與線速度的煞車同時進行
            err = math.atan2(math.sin(self.goal_th - float(state[2])), math.cos(self.goal_th - float(state[2])))
            plan = self._rot_plan(err, self.w.get('rot_jerk', 1.0) * jAL, self.w.get('rot_w', W_MAX)) if abs(err) > 0.25 * self.w['goal_th_tol'] else None
            self._plan = plan or []
            jal = self._plan.pop(0) if self._plan else self._best_jerk(w, al, jAL, ALPHA_MAX, 0.0, keep_nonneg=False)
        elif phase == 'brake':
            jal = self._best_jerk(w, al, jAL, ALPHA_MAX, 0.0, keep_nonneg=False)
        elif self.w.get('rot_plan', False) and (self._plan or (abs(w) < 1e-3 and abs(al) < 1e-2)):
            if not self._plan:
                err = math.atan2(math.sin(self.goal_th - float(state[2])), math.cos(self.goal_th - float(state[2])))
                self._plan = self._rot_plan(err, self.w.get('rot_jerk', 1.0) * jAL, self.w.get('rot_w', W_MAX)) or [0.0]
            jal = self._plan.pop(0)
        else:
            # 原地轉向: 期望角速度 = sign(err) min(w_rot, sqrt(2 · 0.5 α_max · |err|))
            err = math.atan2(math.sin(self.goal_th - float(state[2])), math.cos(self.goal_th - float(state[2])))
            w_des = math.copysign(min(self.w.get('rot_w', 1.0), math.sqrt(2 * self.w.get('rot_a', 0.25) * abs(err))), err)
            jal = self._best_jerk(w, al, jAL, ALPHA_MAX, w_des, keep_nonneg=False)
        u = torch.tensor([[ja, jal]], dtype=torch.float32)
        return self.dynamics_raw(state[None], u)[0]

    @staticmethod
    def _rot_plan(err, jmax, w_cap):
        """靜止 -> 靜止的原地轉向 (離散時間精確): jerk 序列 +j (n 步), -j (2n 步), +j (n 步).
        動力學是線性的, 轉角 = j * c(n); 取最小的 n 使 |j| <= jmax 且 |ω| <= w_cap, 結束時 ω = α = 0."""
        for n in range(1, 60):
            seq = [1.0] * n + [-1.0] * (2 * n) + [1.0] * n
            th = w = al = 0.0
            wpk = alpk = 0.0
            for q in seq:
                al += DT * q
                th += DT * w
                w += DT * al
                wpk, alpk = max(wpk, abs(w)), max(alpk, abs(al))
            j = err / th
            if abs(j) <= jmax and abs(j) * wpk <= w_cap and abs(j) * alpk <= ALPHA_MAX:
                return [j * q for q in seq]
        return None

    def _brake_stop_point(self, state):
        """模擬終端煞車, 回傳停下時的狀態 (用來決定何時切換)."""
        saved = list(self._plan)
        s = state.clone()
        for _ in range(150):
            if all(abs(float(s[i])) < 1e-4 for i in (3, 4, 5, 6)):
                break
            s = self._settle_step(s, 'brake')
        self._plan = saved
        return s

    def run(self, x0, U_init=None, max_steps=600, log_every=0):
        if U_init is not None and len(U_init) > 1:
            # 粗略路線的加速度 -> jerk, 截在上限內, 當作 MPPI 的初始名目控制
            A = np.vstack([[0.0, 0.0], np.asarray(U_init, float)])
            J = np.clip(np.diff(A, axis=0) / DT, -np.array(self.j_max), np.array(self.j_max))
            T = self.mppi.T
            U = torch.zeros(T, 2)
            n = min(T, len(J))
            U[:n] = torch.tensor(J[:n], dtype=torch.float32)
            if self.variant == 'smppi':
                self.mppi.action_sequence = U          # SMPPI 的 U 是 snap, jerk 存在 action_sequence
            elif self.variant == 'kmppi':
                self.mppi.theta = U[self.mppi.Tk[0].round().long()].clone()
                self.mppi.U, _ = self.mppi.deparameterize_to_trajectory_single(self.mppi.theta)
            else:
                self.mppi.U = U
        state = torch.tensor(list(x0[:5]) + [0.0] * 2, dtype=torch.float32)
        goal = torch.tensor(self.sdf.goal[:2], dtype=torch.float32)
        X, Uo = [state[:5].numpy().copy()], []
        idx = 0
        t0 = time.time()
        reached = False
        phase = 'mppi'
        for k in range(max_steps):
            if phase != 'mppi':
                # 終端: 煞停 -> (航向不在公差內就) 原地轉向 -> 再煞停; 全部歸零且位置、航向在公差內才結束
                state = self._settle_step(state, phase)
                X.append(state[:5].numpy().copy())
                Uo.append(state[5:7].numpy().copy())
                stopped = all(abs(float(state[i])) < 1e-4 for i in (3, 4, 5, 6))
                dth = math.atan2(math.sin(float(state[2]) - self.goal_th), math.cos(float(state[2]) - self.goal_th))
                if phase == 'brake' and stopped:
                    if abs(dth) <= self.w['goal_th_tol'] and torch.linalg.norm(state[:2] - goal) <= self.w['goal_tol']:
                        reached = True
                        break
                    phase = 'rotate'
                elif phase == 'rotate' and abs(dth) <= 0.5 * self.w['goal_th_tol']:
                    phase = 'brake'
                continue
            # 切換條件: 立刻煞車的停止點落在終點位置公差內
            if torch.linalg.norm(state[:2] - goal) < 0.6:
                sp = self._brake_stop_point(state)
                if torch.linalg.norm(sp[:2] - goal) <= 0.8 * self.w['goal_tol']:
                    phase = 'brake'
                    continue
            # 只在目前位置附近的一段路線上找最近點 (路線長度約 4 s 的距離)
            _, _, ii = self.ref.nearest(state[None, :2], max(0, idx - 20), None)
            idx = int(ii[0])
            self.window = (max(0, idx - 20), min(len(self.ref.P), idx + 160))
            u = self.mppi.command(state)
            state = self.dynamics(state[None], u[None])[0]
            X.append(state[:5].numpy().copy())
            Uo.append(state[5:7].numpy().copy())   # 實際的加速度 (a, alpha)
            if log_every and k % log_every == 0:
                print(f'  step {k}: pos {state[0]:.2f},{state[1]:.2f} v {state[3]:.2f} idx {idx}/{len(self.ref.P)}')
            # 終端集合 (Problem Formulation 3.22): 位置、航向在公差內, 且 v、ω 在數值上為 0
            dth = math.atan2(math.sin(float(state[2]) - self.goal_th), math.cos(float(state[2]) - self.goal_th))
            if (torch.linalg.norm(state[:2] - goal) <= self.w['goal_tol'] and abs(dth) <= self.w['goal_th_tol']
                    and abs(float(state[3])) <= self.w['goal_v_tol'] and abs(float(state[4])) <= self.w['goal_w_tol']):
                reached = True
                break
        return np.array(X), np.array(Uo), reached, time.time() - t0


# ------------------------------------------------------------------ 碰撞驗證 (精確)
def rect_hits_boxes(x, y, yaw, boxes):
    """車體長方形 (L_HALF x W_HALF, 旋轉 yaw) 與軸對齊方塊 boxes (n, 4: cx, cy, hx, hy)
    是否相交 (分離軸定理, 精確)。回傳 bool."""
    c, s = math.cos(yaw), math.sin(yaw)
    ax = np.array([[c, s], [-s, c]])          # 車體的兩個軸
    p = np.array([x, y])
    d = boxes[:, :2] - p                      # (n, 2)
    # 軸 1, 2: 世界 x, y (方塊的軸)
    ext_rx = abs(c) * L_HALF + abs(s) * W_HALF
    ext_ry = abs(s) * L_HALF + abs(c) * W_HALF
    sep = (np.abs(d[:, 0]) > boxes[:, 2] + ext_rx) | (np.abs(d[:, 1]) > boxes[:, 3] + ext_ry)
    # 軸 3, 4: 車體的兩個軸
    for k, half in ((0, L_HALF), (1, W_HALF)):
        proj = np.abs(d @ ax[k])
        ext_b = boxes[:, 2] * abs(ax[k][0]) + boxes[:, 3] * abs(ax[k][1])
        sep |= proj > half + ext_b
    return bool(np.any(~sep))


def verify_collision(X, env, step=0.01):
    """沿軌跡 (含狀態之間的插值, 車體任一點移動 <= step) 精確檢查; 也檢查中心在地圖範圍內.
    回傳 (ok, 第一個碰撞的時間索引或 -1)."""
    E = yaml.safe_load(open(env_file(env)))['environment']
    boxes = np.array([[o['center'][0], o['center'][1], o['size'][0] / 2, o['size'][1] / 2]
                      for o in E['obstacles']], float)
    lo, hi = np.array(E['min']), np.array(E['max'])
    rmax = math.hypot(L_HALF, W_HALF)
    X = np.asarray(X, float)
    for k in range(len(X) - 1):
        a, b = X[k], X[k + 1]
        move = np.linalg.norm(b[:2] - a[:2]) + rmax * abs(b[2] - a[2])
        n = max(1, int(math.ceil(move / step)))
        for t in np.arange(0, n) / n:
            q = a + t * (b - a)
            if np.any(q[:2] < lo) or np.any(q[:2] > hi) or rect_hits_boxes(q[0], q[1], q[2], boxes):
                return False, k
    q = X[-1]
    if rect_hits_boxes(q[0], q[1], q[2], boxes):
        return False, len(X) - 1
    return True, -1


def refine_safe(env, coarse, w=None, samples=1000, horizon=30, j_max=(J_A_MAX, J_AL_MAX),
                hard_slip=True, no_reverse=True, margins=(0.05, 0.10, 0.15), max_steps=600, seed=0,
                variant='mppi', smooth=None):
    """MPPI + 精確碰撞驗證; 不通過就加大安全距離重試. 只回傳通過驗證的軌跡 (否則 ok=False)."""
    sdf = Sdf(env)
    ref = RefPath(coarse['states'], sdf.goal)
    total = 0.0
    for i, mg in enumerate(margins):
        ww = dict(DEFAULT_W if w is None else w, margin=mg)
        rf = Refiner(sdf, ref, ww, samples=samples, horizon=horizon, j_max=j_max,
                     hard_slip=hard_slip, no_reverse=no_reverse, seed=seed, variant=variant, smooth=smooth)
        X, U, reached, wall = rf.run(sdf.start, U_init=coarse.get('actions'), max_steps=max_steps)
        total += wall
        ok, k = verify_collision(X, env)
        if reached and ok:
            return X, U, dict(verified=True, attempts=i + 1, margin=mg, wall_s=round(total, 2)), sdf
    return X, U, dict(verified=False, attempts=len(margins), margin=mg, wall_s=round(total, 2),
                      reached_last=reached, collision_free_exact=ok), sdf


TERM_TOL = dict(pos=0.2, th=0.1, v=0.01, w=0.02)     # 與 DEFAULT_W 的 goal_*_tol 相同
REVERSE_TOL = 0.05   # 輕微倒車可接受 (v >= -0.05 m/s); 重點是 jerk


def check(X, env, sdf, j_max):
    """所有精修方法共用的輸出檢查 (X: (n, 7)). 回傳 (全部通過?, 各項結果)."""
    X = np.asarray(X)
    g = sdf.goal
    last = X[-1]
    dth = math.atan2(math.sin(last[2] - g[2]), math.cos(last[2] - g[2]))
    jerk = np.abs(np.diff(X[:, 5:7], axis=0)) / DT
    res = dict(
        term_ok=bool(np.hypot(*(last[:2] - g[:2])) <= TERM_TOL['pos'] and abs(dth) <= TERM_TOL['th']
                     and abs(last[3]) <= TERM_TOL['v'] and abs(last[4]) <= TERM_TOL['w']),
        slip_ok_all=bool(np.max(np.abs(X[:, 3] * X[:, 4])) <= MU_G + 1e-6),
        no_reverse=bool(X[:, 3].min() >= -REVERSE_TOL),
        bounds_ok=bool(np.all(np.abs(X[:, 3]) <= V_MAX + 1e-6) and np.all(np.abs(X[:, 4]) <= W_MAX + 1e-6)
                       and np.all(np.abs(X[:, 5]) <= A_MAX + 1e-6) and np.all(np.abs(X[:, 6]) <= ALPHA_MAX + 1e-6)),
        jerk_ok=bool(np.all(jerk[:, 0] <= j_max[0] + 1e-6) and np.all(jerk[:, 1] <= j_max[1] + 1e-6)),
        collision_free_exact=bool(verify_collision(X[:, :5], env)[0]),
    )
    return all(res.values()), res


# ------------------------------------------------------------------ 指標
def metrics(X, U, sdf, goal):
    X, U = np.asarray(X, float), np.asarray(U, float)
    out = {}
    out['duration_s'] = round((len(X) - 1) * DT, 2)
    seg = np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1)
    straight = np.linalg.norm(X[-1, :2] - X[0, :2])
    out['length_m'] = round(float(seg.sum()), 3)
    out['tortuosity'] = round(float(seg.sum() / max(straight, 1e-6)), 3)
    out['abs_turn_rad'] = round(float(np.sum(np.abs(np.diff(np.unwrap(X[:, 2]))))), 2)
    # 平均曲率 = 總轉角 / 路線長度 [rad/m] (不逐點算 ω/v, 原地轉向時 v = 0 不會發散)
    out['mean_curvature'] = round(float(np.sum(np.abs(np.diff(np.unwrap(X[:, 2])))) / max(seg.sum(), 1e-6)), 3)
    v = X[:, 3]
    sg = np.sign(v[np.abs(v) > 0.05])
    out['gear_changes'] = int(np.sum(sg[1:] != sg[:-1])) if len(sg) > 1 else 0
    out['reverse_dist_m'] = round(float(np.sum(seg[v[:-1] < -0.05])), 3)
    if len(U) > 1:
        J = np.abs(np.diff(U, axis=0)) / DT
        out['jerk_lin_max'] = round(float(J[:, 0].max()), 2)
        out['jerk_lin_rms'] = round(float(np.sqrt(np.mean(J[:, 0] ** 2))), 2)
        out['jerk_ang_max'] = round(float(J[:, 1].max()), 2)
        out['jerk_ang_rms'] = round(float(np.sqrt(np.mean(J[:, 1] ** 2))), 2)
    out['max_vw'] = round(float(np.max(np.abs(X[:, 3] * X[:, 4]))), 3)
    out['slip_ok'] = bool(out['max_vw'] <= MU_G + 1e-6)
    t = torch.tensor(X, dtype=torch.float32)
    d = clearance(sdf, t[:, 0], t[:, 1], t[:, 2]).numpy()
    out['min_clearance_m'] = round(float(d.min()), 3)
    out['collision_free'] = bool(d.min() >= -1e-3)
    out['goal_dist_m'] = round(float(np.linalg.norm(X[-1, :2] - goal[:2])), 3)
    return out


DEFAULT_W = dict(collision=1e4, obstacle=2e3, margin=0.05, track=20.0, slip=1e3,
                 reverse=5.0, turn=0.05, progress=20.0, goal=20.0, goal_speed=50.0, jerk=0.02,
                 a_brake=1.0,
                 goal_tol=0.2, goal_th_tol=0.1, goal_v_tol=0.01, goal_w_tol=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', required=True)
    ap.add_argument('--coarse', required=True, help='db-A* / iDb-A* 離散解 yaml (states, actions)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--samples', type=int, default=1000)
    ap.add_argument('--horizon', type=int, default=30)
    ap.add_argument('--max_steps', type=int, default=600)
    ap.add_argument('--weights', default='{}', help='JSON, 覆寫預設權重')
    ap.add_argument('--log_every', type=int, default=0)
    ap.add_argument('--j_max', default=f'{J_A_MAX},{J_AL_MAX}', help='jerk 上限 a,alpha')
    ap.add_argument('--soft_slip', action='store_true', help='側滑只當懲罰 (不用安全濾波器)')
    ap.add_argument('--allow_reverse', action='store_true', help='允許倒車')
    args = ap.parse_args()

    torch.set_num_threads(1)
    coarse = yaml.safe_load(open(args.coarse))
    w = dict(DEFAULT_W, **json.loads(args.weights))
    X, U, info, sdf = refine_safe(args.env, coarse, w, samples=args.samples, horizon=args.horizon,
                                  j_max=tuple(float(v) for v in args.j_max.split(',')),
                                  hard_slip=not args.soft_slip, no_reverse=not args.allow_reverse,
                                  max_steps=args.max_steps)
    m = metrics(X, U, sdf, sdf.goal)
    m.update(info)
    m.update(steps=len(U), coarse=args.coarse)
    print(json.dumps(m))
    if args.out:
        with open(args.out, 'w') as f:
            yaml.safe_dump(dict(metrics=m, weights=w, states=X.tolist(), actions=U.tolist()), f)


if __name__ == '__main__':
    main()
