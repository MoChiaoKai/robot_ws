#!/usr/bin/env python3
"""
步驟 2：依 BARN 訓練地圖解軌跡的經驗分佈，抽樣基元的起點 / 終點對，
寫成 main_primitives --mode_gen_id 0 --start_goal_file 可讀的格式：
    每行 "x0 y0 yaw0 v0 w0  x1 y1 yaw1 v1 w1  ref_time_steps"

三種來源：
  seg    從訓練解軌跡上直接截一段 [i, i+L]，以起點座標系表示
         (= 規劃器在 BARN 上真正需要的轉移)
  syn    起點 (v,w) 從經驗分佈重抽樣 (+小抖動)；決定行進方向 s 後，
         終點速度取同號 (不換檔)，終點位姿由 v、w 線性漸變的 rollout 得到
         再加上小擾動 -> 終點位移方向一定和速度方向一致
  static 靜止起點 / 靜止終點 / 兩端皆靜止 (原地轉向或短距離前進後退)

每一對用哪種來源 (--policy):
  quality  (v2, 11-10) 依訓練解這一段的品質決定. 每次從訓練解隨機取一段當錨點 (= 照訓練解的分佈), 依序問:
           1. 這段的起點或終點是靜止的 (|v| < 0.05、|ω| < 0.1)? -> static
              (每次規劃都要起步和停車, 但 24 條訓練解只有 48 段起停, 直接用會重複, 所以生錨點的變體, 靜止那端保持靜止)
           2. 這段是機動動作 (中途換檔, 或 jerk 超過 J_LIN / J_ANG, 或側滑 |v·ω| > μg)? -> syn
              (不照抄不符合需求的動作: 生錨點的變體, 起點 (v,ω) 相同 + 小抖動, 終點速度與起點同號, 不換檔)
           3. 否則 (乾淨的真實轉移) -> seg, 直接用它
           比例由訓練解決定, 約 65% seg / 31% syn / 4% static. 變體的抖動都是 1 倍 (不放大).
  split    (預設, 11-26; 論文: training-map-based primitive generation 的 boundary-state pair) 原則: 每一對都是訓練解上真實存在的「狀態 -> 狀態」轉移, 只有真實資料不夠時才合成.
           基元是用 BVP 從起點解到終點, 中間怎麼走由優化器決定, 所以只看兩端點, 不看這段中間的 jerk / 側滑.
           每次從訓練解隨機取一段當錨點 (同 quality), 依序問:
           1. 起點或終點是靜止的? -> static (同 quality: 起停的真實片段太少, 直接用會重複, 所以生變體)
           2. 兩端都在動且速度反號 (BVP 一定得換檔)? -> split: 在這段裡的換檔點 (速度過零處) 切開,
              隨機取前段 (起點 -> 第一個換檔點) 或後段 (最後一個換檔點 -> 終點), 兩端都是真實狀態.
              一個錨點只產生一對 (兩段都取的話換檔錨點的份量會加倍). 太短 (< T_MIN) 就往外側沿訓練解延長,
              不跨過另一個換檔點; 延長不了就換另一段, 兩段都不行就換錨點.
           3. 否則 -> seg, 直接用這段 (中途換檔又換回來的也一樣: BVP 不會照中間走)
  decision 舊版 decision maker (11-10, 依「新不新」決定). 每次從訓練解隨機取一段當錨點, 依序問:
           1. 這段真實的轉移, 和已經選的對都不重複 (起點、終點的加權距離都 > --dup_r)? -> seg, 直接用它
           2. 重複了 (真實資料在這附近已經用完) -> 生一個錨點的變體:
              錨點的起點或終點是靜止的 (|v| < 0.05、|ω| < 0.1) -> static (靜止那端保持靜止), 否則 -> syn
              變體 = 錨點兩端的 (v,w) 加抖動 (終點速度與起點同號), 終點位姿同 syn; 還是重複就加大抖動重試,
              試 --max_try 次都重複就換一個錨點
           三種來源的比例由訓練解決定 (約 12 / 85 / 3%). 結果: 變體多半放大到 5～7.6 倍抖動, 池裡換檔的基元
           10% -> 39%, N <= 2000 的庫 DDP cost 差 16～23% (results/analysis/source_policy), 不建議用.
  random   舊版: 每一對擲骰子, 照 --frac_seg / --frac_static 的固定比例 (其餘 = syn).
每一對的來源寫在 pairs/kinds.npy (和合併前的順序相同, 第 i 對在 pairs_c<i % chunks>.txt).

所有起點都旋轉到隨機 yaw，讓同一個庫在「只有平移不變」的規劃器設定下也能用；
開啟 rotation_invariance 時載入會自動轉回 yaw=0 的標準形式。

只讀取 train_solutions.py 的輸出 (已排除 barn0/4/5)。
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dedup_library import jdist  # noqa: E402

WS = _WS
OUT = f'{WS}/wafer_planner/data/training'
DT = 0.1
from robot_cfg import V_MAX, V_MIN, W_MAX  # noqa: E402  (12-06: 車型可換, 預設 Jackal 2.0 / -2.0 / 4.0)
MU_G = 0.6 * 9.81
REST_V, REST_W = 0.05, 0.1   # |v|、|ω| 都小於這個算靜止 (decision / quality 用來選 static)
J_LIN, J_ANG = 5.0, 10.0     # quality: jerk 上限 [m/s^3]、[rad/s^3] (同 online/mppi_refine.py 的 J_A_MAX / J_AL_MAX)
T_MIN, T_MAX = 10, 40  # ref_time_steps 範圍; 生成器先試 0.5*T, 實際長度約 0.5~2.5 s


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def slip_clip(v, w):
    # |v w| <= mu g (留 2% 餘量) ; 只縮 w，保留行進速度
    lim = 0.98 * MU_G
    if abs(v * w) > lim:
        w = np.sign(w) * lim / max(abs(v), 1e-9)
    return float(np.clip(v, V_MIN, V_MAX)), float(np.clip(w, -W_MAX, W_MAX))


def is_rest(x):
    return abs(x[3]) < REST_V and abs(x[4]) < REST_W


def zero_crossings(v):
    """一條訓練解的換檔點: 相鄰兩個「在動」(|v| > REST_V) 的取樣點速度反號時, 取兩者之間 |v| 最小的那一點."""
    mv = np.flatnonzero(np.abs(v) > REST_V)
    z = [p + int(np.argmin(np.abs(v[p:q + 1]))) for p, q in zip(mv[:-1], mv[1:]) if v[p] * v[q] < 0]
    return np.array(z, int)


def maneuver(W):
    """quality: 訓練解的一段 W (每列一個狀態) 不符合需求的原因 (換檔 / jerk / 側滑), 乾淨就回傳 None."""
    v, w = W[:, 3], W[:, 4]
    if v.max() > REST_V and v.min() < -REST_V:
        return 'gear'
    if np.abs(np.diff(v, 2)).max() / DT ** 2 > J_LIN or np.abs(np.diff(w, 2)).max() / DT ** 2 > J_ANG:
        return 'jerk'
    if np.abs(v * w).max() > MU_G:
        return 'slip'
    return None


def to_frame(X, x0):
    """把狀態 X 表示在 x0 (x, y, yaw) 的座標系."""
    X = np.array(X, float)
    c, s = np.cos(x0[2]), np.sin(x0[2])
    d = X[..., :2] - x0[:2]
    out = X.copy()
    out[..., 0] = c * d[..., 0] + s * d[..., 1]
    out[..., 1] = -s * d[..., 0] + c * d[..., 1]
    out[..., 2] = wrap(X[..., 2] - x0[2])
    return out


def rotate(X, th):
    """把以原點、yaw=0 為起點的狀態整體旋轉 th."""
    X = np.array(X, float)
    c, s = np.cos(th), np.sin(th)
    out = X.copy()
    out[..., 0] = c * X[..., 0] - s * X[..., 1]
    out[..., 1] = s * X[..., 0] + c * X[..., 1]
    out[..., 2] = wrap(X[..., 2] + th)
    return out


def ramp_rollout(v0, w0, v1, w1, T):
    """v, w 從 (v0,w0) 線性變到 (v1,w1) 的 unicycle rollout，回傳終點 (x,y,yaw)."""
    x = y = th = 0.0
    for k in range(T):
        a = k / T
        v = (1 - a) * v0 + a * v1
        w = (1 - a) * w0 + a * w1
        x += DT * v * np.cos(th)
        y += DT * v * np.sin(th)
        th += DT * w
    return x, y, wrap(th)


class Sampler:
    def __init__(self, data, rng, jitter_v=0.05, jitter_w=0.10):
        self.rng = rng
        S, tid = data['states'], data['traj_id']
        self.trajs = [S[tid == k] for k in np.unique(tid)]
        self.trajs = [X for X in self.trajs if len(X) > T_MAX + 1]
        self.VW = S[:, 3:5]
        moving = np.abs(self.VW[:, 0]) > 0.05
        self.p_fwd = float(np.mean(self.VW[moving, 0] > 0))
        self.jv, self.jw = jitter_v, jitter_w
        self.zeros = [zero_crossings(X[:, 3]) for X in self.trajs]

    def anchor(self):
        """錨點的位置 (第幾條訓練解, 起點 index, 步數); 亂數的抽法和 seg / seg_window 相同."""
        k = int(self.rng.integers(len(self.trajs)))
        T = int(self.rng.integers(T_MIN, T_MAX + 1))
        i = int(self.rng.integers(0, len(self.trajs[k]) - T))
        return k, i, T

    def vw(self, sign=None):
        """從經驗分佈抽 (v,w)；給定 sign 時只從同方向 (或幾乎靜止) 的狀態抽."""
        VW = self.VW
        if sign is not None:
            VW = VW[(np.sign(VW[:, 0]) == sign) | (np.abs(VW[:, 0]) < 0.05)]
        v, w = VW[self.rng.integers(len(VW))]
        v += self.rng.normal(0, self.jv)
        w += self.rng.normal(0, self.jw)
        if sign is not None:
            v = sign * abs(v)
        return slip_clip(v, w)

    def seg(self):
        X = self.trajs[self.rng.integers(len(self.trajs))]
        T = int(self.rng.integers(T_MIN, T_MAX + 1))
        i = int(self.rng.integers(0, len(X) - T))
        P = to_frame(X[[i, i + T]], X[i])
        return P[0], P[1], T

    def seg_window(self):
        """同 seg, 但回傳整段 (起點座標系) 給 quality 檢查."""
        X = self.trajs[self.rng.integers(len(self.trajs))]
        T = int(self.rng.integers(T_MIN, T_MAX + 1))
        i = int(self.rng.integers(0, len(X) - T))
        return to_frame(X[i:i + T + 1], X[i]), T

    def syn(self, rest_start=False, rest_goal=False):
        T = int(self.rng.integers(T_MIN, T_MAX + 1))
        v0, w0 = (0.0, 0.0) if rest_start else self.vw()
        if abs(v0) > 0.05:
            s = np.sign(v0)
        else:
            s = 1.0 if self.rng.random() < self.p_fwd else -1.0
        v1, w1 = (0.0, 0.0) if rest_goal else self.vw(sign=s)
        if rest_start and rest_goal:
            # 兩端靜止: 一半原地轉向, 一半短距離直行/弧線 (中途速度同號)
            if self.rng.random() < 0.5:
                x1, y1 = self.rng.normal(0, 0.03, 2)
                th1 = self.rng.uniform(-np.pi, np.pi)
            else:
                vm, wm = self.vw(sign=s)
                xm, ym, thm = ramp_rollout(0, 0, vm, wm, T // 2)
                X1 = ramp_rollout(vm, wm, 0, 0, T - T // 2)
                c, sn = np.cos(thm), np.sin(thm)
                x1 = xm + c * X1[0] - sn * X1[1]
                y1 = ym + sn * X1[0] + c * X1[1]
                th1 = wrap(thm + X1[2])
        else:
            x1, y1, th1 = ramp_rollout(v0, w0, v1, w1, T)
        # 小擾動 (位置 ~ 5% 位移 + 2cm, yaw 0.15 rad) 讓終點不只落在 ramp 曲線上
        d = np.hypot(x1, y1)
        x1 += self.rng.normal(0, 0.05 * d + 0.02)
        y1 += self.rng.normal(0, 0.05 * d + 0.02)
        th1 = wrap(th1 + self.rng.normal(0, 0.15))
        return (np.array([0, 0, 0, v0, w0], float),
                np.array([x1, y1, th1, v1, w1], float), T)

    def variant(self, a, b, T, scale=1.0):
        """錨點 a -> b (起點座標系, 訓練解上的一段) 的合成變體. 靜止的一端保持靜止 (= static), 其餘端點的 (v,w)
        加抖動 (scale 倍), 終點速度與起點同號 (不換檔); 終點位姿同 syn (ramp rollout + 小擾動, 也乘 scale)."""
        rs, rg = is_rest(a), is_rest(b)
        if rs and rg:                                           # 兩端都靜止: 同 static 的兩端靜止 (原地轉向 / 短距離)
            return self.syn(rest_start=True, rest_goal=True)
        jv, jw = scale * self.jv, scale * self.jw
        v0, w0 = (0.0, 0.0) if rs else slip_clip(a[3] + self.rng.normal(0, jv), a[4] + self.rng.normal(0, jw))
        if abs(v0) > 0.05:
            s = np.sign(v0)
        elif abs(b[3]) > 0.05:
            s = np.sign(b[3])
        else:
            s = 1.0 if self.rng.random() < self.p_fwd else -1.0
        v1, w1 = (0.0, 0.0) if rg else slip_clip(s * abs(b[3] + self.rng.normal(0, jv)), b[4] + self.rng.normal(0, jw))
        x1, y1, th1 = ramp_rollout(v0, w0, v1, w1, T)
        d = np.hypot(x1, y1)
        x1 += self.rng.normal(0, scale * (0.05 * d + 0.02))
        y1 += self.rng.normal(0, scale * (0.05 * d + 0.02))
        th1 = wrap(th1 + self.rng.normal(0, scale * 0.15))
        return (np.array([0, 0, 0, v0, w0], float),
                np.array([x1, y1, th1, v1, w1], float), T)


def decide(smp, n, dup_r, max_try):
    """--policy decision (見檔頭): 依訓練解決定每一對的來源. 回傳 ([(x0, x1, T, 來源)], 抽了幾個錨點)."""
    A, B = np.zeros((n, 5)), np.zeros((n, 5))
    out, draws = [], 0

    def dup(x0, x1):
        m = len(out)
        if m == 0:
            return False
        near = np.flatnonzero((np.abs(B[:m, 0] - x1[0]) <= dup_r) & (np.abs(B[:m, 1] - x1[1]) <= dup_r))  # 加權距離 >= |Δxy|
        if len(near) == 0:
            return False
        return bool((np.maximum(jdist(x0[None], A[near]), jdist(x1[None], B[near])) <= dup_r).any())

    while len(out) < n:
        a, b, T = smp.seg()                                     # 錨點: 照訓練解的分佈取一段
        draws += 1
        a[3:5] = slip_clip(*a[3:5]); b[3:5] = slip_clip(*b[3:5])
        if not dup(a, b):
            x0, x1, k = a, b, 'seg'                             # 1. 真實轉移還沒有 -> 直接用
        else:
            k = 'static' if is_rest(a) or is_rest(b) else 'syn'   # 2. 重複 -> 生變體, 靜止的錨點用 static
            for t in range(max_try):
                x0, x1, T = smp.variant(a, b, T, scale=1.5 ** t)
                if not dup(x0, x1):
                    break
            else:
                continue                                        # 變體都重複: 換一個錨點
        A[len(out)], B[len(out)] = x0, x1
        out.append((x0, x1, T, k))
    return out, draws


def decide_quality(smp, n):
    """--policy quality (見檔頭): 依訓練解這一段的品質決定來源. 回傳 ([(x0, x1, T, 來源)], {原因: 次數})."""
    out, why = [], {'rest': 0, 'gear': 0, 'jerk': 0, 'slip': 0, 'clean': 0}
    while len(out) < n:
        W, T = smp.seg_window()                                 # 錨點: 照訓練解的分佈取一段
        a, b = W[0].copy(), W[-1].copy()
        a[3:5] = slip_clip(*a[3:5]); b[3:5] = slip_clip(*b[3:5])
        r = 'rest' if is_rest(a) or is_rest(b) else (maneuver(W) or 'clean')
        why[r] += 1
        if r == 'clean':
            x0, x1, k = a, b, 'seg'                             # 3. 乾淨的真實轉移 -> 直接用
        else:
            x0, x1, T = smp.variant(a, b, T)                    # 1. 靜止 -> static; 2. 機動動作 -> syn
            k = 'static' if r == 'rest' else 'syn'
        out.append((x0, x1, T, k))
    return out, why


def decide_split(smp, n):
    """--policy split (見檔頭): 每一對都是訓練解上真實的狀態 -> 狀態. 回傳 ([(x0, x1, T, 來源)], {原因: 次數})."""
    out, why = [], {'rest': 0, 'gear': 0, 'clean': 0, 'gear_dropped': 0, 'gear_extended': 0}

    def real(X, p, q):
        P = to_frame(X[[p, q]], X[p])
        P[0, 3:5] = slip_clip(*P[0, 3:5]); P[1, 3:5] = slip_clip(*P[1, 3:5])
        return P[0], P[1], q - p

    while len(out) < n:
        k, i, T = smp.anchor()                                  # 錨點: 照訓練解的分佈取一段
        X, Z = smp.trajs[k], smp.zeros[k]
        j = i + T
        a, b = X[i], X[j]
        if is_rest(a) or is_rest(b):                            # 1. 靜止 -> static 變體
            why['rest'] += 1
            P = to_frame(X[[i, j]], X[i])
            P[0, 3:5] = slip_clip(*P[0, 3:5]); P[1, 3:5] = slip_clip(*P[1, 3:5])
            x0, x1, T = smp.variant(P[0], P[1], T)
            out.append((x0, x1, T, 'static'))
        elif abs(a[3]) > REST_V and abs(b[3]) > REST_V and a[3] * b[3] < 0:   # 2. 兩端反號 -> 在換檔點切開
            why['gear'] += 1
            v = X[:, 3]
            inside = Z[(Z >= i) & (Z <= j)]                   # 換檔在相鄰兩點之間時可能剛好落在端點上

            def one_way(p, q, s):                               # 整段沒有反向行駛, 兩端速度也不反號
                w = v[p:q + 1] * s
                return p >= 0 and q < len(X) and w[0] >= 0 and w[-1] >= 0 and not (w < -REST_V).any()

            pieces = []
            sa, sb = np.sign(a[3]), np.sign(b[3])
            q = int(inside[0])                                  # 前段: 起點 -> 第一個換檔點 (取過零前、同號的最後一點)
            while v[q] * sa < 0:
                q -= 1
            p = min(i, q - T_MIN)                               # 太短: 起點往前延長
            if one_way(p, q, sa):
                pieces.append((p, q, p != i))
            p = int(inside[-1])                                 # 後段: 最後一個換檔點 -> 終點 (取過零後、同號的第一點)
            while v[p] * sb < 0:
                p += 1
            q = max(j, p + T_MIN)                               # 太短: 終點往後延長
            if one_way(p, q, sb):
                pieces.append((p, q, q != j))
            if not pieces:
                why['gear_dropped'] += 1
                continue
            p, q, ext = pieces[int(smp.rng.integers(len(pieces)))]
            why['gear_extended'] += ext
            out.append((*real(X, p, q), 'split'))
        else:                                                   # 3. 同方向 -> seg
            why['clean'] += 1
            out.append((*real(X, i, j), 'seg'))
    return out, why


def place(x0, x1, rng):
    """轉到隨機起始航向 (見檔頭說明)."""
    th = rng.uniform(-np.pi, np.pi)
    x0, x1 = rotate(x0, th), rotate(x1, th)
    # 航向貼著 ±π (差 < 0.01) 時 main_primitives 生成過程會跨過 -π, 觸發 jackal.cpp 的 |yaw| <= π 檢查而整批中止
    # (2026-11-09 fabmatch 的 chunk 2 就是起點 -3.141588). 整組再轉 0.05 rad 避開; 之後 canon 會轉回標準形式, 形狀不變.
    while max(abs(x0[2]), abs(x1[2])) > np.pi - 0.01:
        x0, x1 = rotate(x0, 0.05), rotate(x1, 0.05)
    return x0, x1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=14000, help='number of pairs')
    ap.add_argument('--chunks', type=int, default=10)
    ap.add_argument('--policy', choices=['quality', 'split', 'decision', 'random'], default='split', help='每一對用哪種來源 (見檔頭)')
    ap.add_argument('--dup_r', type=float, default=0.3,
                    help='decision: 起點、終點的加權距離都 <= dup_r 算重複 (預設 = δ0.6 庫的去重半徑 δ/2)')
    ap.add_argument('--max_try', type=int, default=6, help='decision: 變體重複時加大抖動 (每次 1.5 倍) 重試的次數')
    ap.add_argument('--frac_seg', type=float, default=0.40, help='random: seg 的比例')
    ap.add_argument('--frac_static', type=float, default=0.15, help='random: static 的比例 (其餘 = syn)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--states', default=f'{OUT}/train_states.npz')
    ap.add_argument('--out_dir', default=f'{OUT}/pairs')
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    smp = Sampler(np.load(args.states), rng)
    os.makedirs(args.out_dir, exist_ok=True)

    rows, kinds = [], []
    if args.policy == 'random':                                 # 亂數順序和舊版相同 (舊的池可以照原參數重現)
        for _ in range(args.n):
            u = rng.random()
            if u < args.frac_seg:
                x0, x1, T = smp.seg(); k = 'seg'
            elif u < args.frac_seg + args.frac_static:
                r = rng.integers(3)
                x0, x1, T = smp.syn(rest_start=r in (0, 2), rest_goal=r in (1, 2)); k = 'static'
            else:
                x0, x1, T = smp.syn(); k = 'syn'
            x0[3:5] = slip_clip(*x0[3:5]); x1[3:5] = slip_clip(*x1[3:5])
            x0, x1 = place(x0, x1, rng)
            rows.append(np.r_[x0, x1, T]); kinds.append(k)
    else:
        if args.policy == 'quality':
            out, why = decide_quality(smp, args.n)
        elif args.policy == 'split':
            out, why = decide_split(smp, args.n)
        else:
            out, draws = decide(smp, args.n, args.dup_r, args.max_try)
        for x0, x1, T, k in out:
            x0, x1 = place(x0, x1, rng)
            rows.append(np.r_[x0, x1, T]); kinds.append(k)

    rows = np.array(rows)
    for c in range(args.chunks):
        np.savetxt(f'{args.out_dir}/pairs_c{c}.txt', rows[c::args.chunks],
                   fmt=['%.6f'] * 10 + ['%d'])
    kinds = np.array(kinds)
    np.save(f'{args.out_dir}/kinds.npy', kinds)
    gear = np.sign(rows[:, 3]) * np.sign(rows[:, 8]) < 0
    print(f'{len(rows)} pairs -> {args.out_dir} ({args.chunks} chunks), policy {args.policy}')
    print('  kinds:', {k: int((kinds == k).sum()) for k in ('seg', 'split', 'syn', 'static')})
    if args.policy == 'decision':
        print(f'  錨點 {draws} 個 (換掉 {draws - args.n} 個: 變體試 {args.max_try} 次都重複)')
    if args.policy == 'quality':
        print('  錨點的判定 (rest -> static, gear / jerk / slip -> syn, clean -> seg):', why)
    if args.policy == 'split':
        print('  錨點的判定 (rest -> static, gear -> split, clean -> seg):', why)
        T = rows[:, 10]
        for k in ('seg', 'split', 'static'):
            if (kinds == k).any():
                print(f'    {k}: T 中位數 {np.median(T[kinds == k]):.0f} 步, 範圍 {T[kinds == k].min():.0f}～{T[kinds == k].max():.0f}')
    print(f'  p_fwd={smp.p_fwd:.3f}  start |v| med={np.median(abs(rows[:, 3])):.3f} '
          f'|w| med={np.median(abs(rows[:, 4])):.3f}  '
          f'opposite start/goal v sign={gear.mean():.3f}')


if __name__ == '__main__':
    main()
