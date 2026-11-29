"""番外編 11: フィクションの慣性の制御（νアスラーダ AKF-0 のリフティングターン、docs/30）.

縁石で車体を浮かせ、空中でエフェクトファンを使って向きを変え、出口を向いて着地する（SAGA の風見ハヤト）。
公式の諸元（全長 4,701 mm・全幅 2,493 mm・全高 942.7 mm・車両重量 461 kg・2,160 馬力）を使い、
公表されていない量（ファン、車輪の慣性、空力、タイヤ）は幅を持たせた仮定にする。

見ること
  air  : 空中で向きを β 変えるのに要るファンのトルク・推力・動力（加速して止める bang-bang ／ 加速だけ）
  gyro : 6 輪の車輪の回転（角運動量）が、向きを変えるときに車体を横に転がす量と、その打ち消し
  land : 加速だけで着地したとき、タイヤで向きの回転を止める・横すべりを消す（止めるのは誰か）
  lap  : 90° の角と 180° のヘアピンで、普通の最速の線とリフティングターンの区間の時間（点の質量と摩擦の円）

実行: python bangai11_fiction.py [specs|check|air|gyro|land|lap|errors|sys|figure|all]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DD = ROOT / "data" / "bangai11"
DD.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "figures" / "field"
OUT.mkdir(parents=True, exist_ok=True)
G = 9.81
RHO = 1.225
D = np.radians

# ---------------------------------------------------------------- 30.1 公式の諸元と仮定（事前登録）
OFFICIAL = dict(  # 公式サイト SAGA TEAM（https://www.cyber-formula.net/saga/team/）の νアスラーダ AKF-0
    L=4.701, W=2.493, H=0.9427, m_car=461.0, P_ps=2160.0, v_top_kmh=685.0, layout="C.T.S・6WDS",
)
# 名目値, 統計の幅（一様の下限, 上限）。公表されていない量
NOM = dict(
    m_driver=(65.0, 60.0, 75.0),       # ドライバー（仮定）。車両重量 461 kg に含まないとする（系統誤差で含む場合）
    kI=(0.75, 0.6, 0.9),               # 慣性 = kI × 一様な箱の慣性（重いものが中心寄り）
    zc=(0.30, 0.25, 0.35),             # 重心の高さ [m]（見ない。記録だけ）
    Iw=(0.8, 0.5, 1.2),                # 車輪 1 本（タイヤ込み）の回転の慣性 [kg m^2]
    Rw=(0.33, 0.30, 0.36),             # 車輪の半径 [m]
    n_fan=(2, 2, 2),
    d_fan=(0.45, 0.35, 0.55),          # ファン 1 基の直径 [m]
    FM=(0.7, 0.6, 0.8),                # ファンの性能指数（理想の運動量理論に対する効率）
    r_fan=(1.8, 1.4, 2.1),             # 向きを変える偶力の腕 [m]（2 基を前後に置き、横向きに逆に吹く）
    mu=(1.6, 1.3, 1.9),                # タイヤの摩擦係数
    ClA=(3.0, 1.5, 4.5),               # 下向きの力の係数 × 面積 [m^2]
    CdA=(1.0, 0.7, 1.3),               # 空気抵抗 [m^2]
    eta=(0.9, 0.85, 0.95),             # 駆動の効率
    w=(14.0, 12.0, 16.0),              # コースの幅 [m]
    r_in=(10.0, 5.0, 20.0),            # 角の内側の縁の半径 [m]
    v_in=(70.0, 60.0, 80.0),           # 区間の入口の速さ [m/s]
    t_air_max=(0.6, 0.4, 0.8),         # 浮いていられる最長の時間 [s]（縁石の跳ね + ファンの持ち上げ。仮定）
    kick_p=(0.0, 0.0, 0.0),            # 縁石で跳ねたときの初めの横転の速さ [rad/s]（系統誤差で 0.5・1.0）
)
# 車輪の配置（6WDS。前 2・後ろ 4 と仮定。系統誤差で前 4・後ろ 2）: 前後の位置 [m], 左右の半分の幅 [m]
AXLES = dict(rear4=[(1.55, 2), (-0.95, 2), (-1.65, 2)], front4=[(1.65, 2), (0.95, 2), (-1.55, 2)])
HALF_TRACK = 1.0
# 空中の基準の場合（事前登録。lap の結果に依らない）
REF = dict(v=40.0, beta=D(90.0), t_air=0.5)
GATE = 150.0
CORNERS = (90.0, 180.0)


def params(draw=None, **over):
    p = {k: v[0] for k, v in NOM.items()}
    if draw is not None:
        p.update(draw)
    p.update(over)
    p.update(OFFICIAL)
    p["m"] = p["m_car"] + p["m_driver"]
    p["P"] = p["P_ps"] * 735.5 * p["eta"]
    p.setdefault("axles", "rear4")
    return p


def inertia(p):
    m, L, W, H, k = p["m"], p["L"], p["W"], p["H"], p["kI"]
    return np.array([k * m * (W**2 + H**2) / 12, k * m * (L**2 + H**2) / 12, k * m * (L**2 + W**2) / 12])


def wheels(p):
    pts = []
    for x, n in AXLES[p["axles"]]:
        for s in (+1, -1):
            pts.append((x, s * HALF_TRACK))
    pts = np.array(pts)
    pts[:, 0] -= pts[:, 0].mean()     # 事後（F132）: 6 輪の荷重の中心を重心に合わせる（同じ荷重なら車輪の中心 = 重心）
    return pts


def wheel_H(p, v):
    """車輪の角運動量（車体の左向き +y。前に転がる車輪は +y まわりに回る）."""
    return len(wheels(p)) * p["Iw"] * v / p["Rw"]


# ---------------------------------------------------------------- air: 向きを変えるファン
def fan_power(T_each, p):
    A = np.pi * p["d_fan"] ** 2 / 4
    return T_each**1.5 / np.sqrt(2 * RHO * A) / p["FM"]


def air_need(p, beta, t_air, mode="bang"):
    I = inertia(p)
    Mz = (4.0 if mode == "bang" else 2.0) * I[2] * beta / t_air**2
    T_each = Mz / (p["n_fan"] * p["r_fan"] / 1.0) if p["n_fan"] else np.inf   # 2 基の偶力: M = 2 T r
    Pf = p["n_fan"] * fan_power(T_each, p)
    Omega_land = 0.0 if mode == "bang" else 2 * beta / t_air
    return dict(Mz=Mz, T_each=T_each, T_over_W=T_each * p["n_fan"] / (p["m"] * G), P_fan=Pf,
                P_ratio=Pf / (p["P_ps"] * 735.5), Omega_land=Omega_land, Iz=I[2])


# ---------------------------------------------------------------- gyro: 車輪のジャイロを入れた空中の剛体
def _rot(w, dt):
    th = np.linalg.norm(w) * dt
    if th < 1e-12:
        return np.eye(3)
    k = w / np.linalg.norm(w)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def euler_angles(R):
    """R = Rz(yaw) Ry(pitch) Rx(roll) の yaw, pitch, roll."""
    yaw = np.arctan2(R[1, 0], R[0, 0])
    pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
    roll = np.arctan2(R[2, 1], R[2, 2])
    return yaw, pitch, roll


def air_sim(p, v, beta, t_air, mode="bang", counter="none", dt=1e-3, brake_frac=1.0):
    """空中の向き変え. counter: none | brake（車輪を止めて角運動量を逃がす） | fanroll（ファンで横転を打ち消す）
    | spread（車輪のブレーキを空中の時間いっぱいに広げる）.
    ファンの yaw トルクは事前に決めた形（bang: 前半 +M・後半 −M、accel: 全部 +M）。fanroll は横転のトルクを毎時刻打ち消す。
    """
    I = inertia(p)
    Iv = np.diag(I)
    need = air_need(p, beta, t_air, mode)
    M = need["Mz"]
    H0 = wheel_H(p, v)
    n = int(round(t_air / dt))
    R = np.eye(3)
    w = np.array([p["kick_p"], 0.0, 0.0])
    h = H0
    if counter == "brake":
        tb = 0.05 * t_air                  # 浮いた直後に 5 % の時間で止める
    elif counter == "spread":
        tb = t_air
    else:
        tb = None
    Mx_max = 0.0
    hist = []
    for i in range(n):
        t = i * dt

        def deriv(w, h, t):
            mz = M if (mode == "accel" or t < t_air / 2) else -M
            hd = 0.0
            if tb is not None and t < tb:
                hd = -brake_frac * H0 / tb
            hv = np.array([0.0, h, 0.0])
            tau = np.array([0.0, 0.0, mz]) - np.cross(w, Iv @ w + hv) - np.array([0.0, hd, 0.0])
            if counter == "fanroll":
                tau[0] += -(-np.cross(w, hv))[0]  # ジャイロの横転のトルクだけ打ち消す
            return np.linalg.solve(Iv, tau), hd

        k1, h1 = deriv(w, h, t)
        k2, h2 = deriv(w + 0.5 * dt * k1, h + 0.5 * dt * h1, t + 0.5 * dt)
        k3, h3 = deriv(w + 0.5 * dt * k2, h + 0.5 * dt * h2, t + 0.5 * dt)
        k4, h4 = deriv(w + dt * k3, h + dt * h3, t + dt)
        w_new = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        h = h + dt / 6 * (h1 + 2 * h2 + 2 * h3 + h4)
        R = R @ _rot(0.5 * (w + w_new), dt)
        w = w_new
        if counter == "fanroll":
            Mx_max = max(Mx_max, abs(w[2] * h))
        if i % 10 == 0:
            hist.append([t, *euler_angles(R), *w])
    yaw, pitch, roll = euler_angles(R)
    return dict(yaw=float(np.degrees(yaw)), pitch=float(np.degrees(pitch)), roll=float(np.degrees(roll)),
                w=[float(x) for x in w], H0=float(H0), Mx_fan_max=float(Mx_max),
                Mz=float(M), hist=np.array(hist))


def gyro_small_angle(p, v, beta, t_air):
    """小さい角の近似: 横転 = (H/Ix) ∫∫ Ω_z. bang-bang の Ω_z は三角形 → ∫0^T ψ(t) dt."""
    I = inertia(p)
    H = wheel_H(p, v)
    a = 4 * beta / t_air**2
    # ψ(t): 前半 a t^2/2、後半 β − a (T−t)^2/2 → ∫ψ dt = β T / 2
    return np.degrees(H / I[0] * beta * t_air / 2)


# ---------------------------------------------------------------- land: 着地してタイヤで止める
def land_sim(p, v, beta, Omega0, dt=2e-4, t_end=3.0, v_s=0.5, hist=None):
    """平面の 3 自由度（x, y, 向き）。着地の瞬間、車は出口（+x から β 回った向き）を向き、速度は元の向き（+x）。
    車輪は前後に自由に転がり（駆動・ブレーキなし）、横すべりにだけ摩擦（滑らかな飽和 v_s）。下向きの力は速さの 2 乗。
    出す量: 向きの行き過ぎ（目標の向き = β からの最大のずれ）、横すべりの角が 5° 未満になる時間と、その間に進んだ横の距離.
    """
    I = inertia(p)
    m = p["m"]
    wp = wheels(p)
    n = len(wp)
    psi = beta
    om = Omega0
    vel = np.array([v, 0.0])
    pos = np.zeros(2)
    over = 0.0
    t_slip = None
    t = 0.0
    while t < t_end:
        c, s = np.cos(psi), np.sin(psi)
        ex, ey = np.array([c, s]), np.array([-s, c])
        sp = np.linalg.norm(vel)
        N = (m * G + 0.5 * RHO * p["ClA"] * sp**2) / n
        F = np.zeros(2)
        Mz = 0.0
        for x, y in wp:
            r = x * ex + y * ey
            vi = vel + om * np.array([-r[1], r[0]])
            vlat = vi @ ey
            f = -p["mu"] * N * np.tanh(vlat / v_s) * ey
            F += f
            Mz += r[0] * f[1] - r[1] * f[0]
        F -= 0.5 * RHO * p["CdA"] * sp * vel
        vel = vel + F / m * dt
        om = om + Mz / I[2] * dt
        psi = psi + om * dt
        pos = pos + vel * dt
        over = max(over, psi - beta)
        if hist is not None and int(round(t / dt)) % 50 == 0:
            hist.append((t, pos[0], pos[1], psi))
        slip = np.arctan2(vel[1], vel[0]) - psi
        slip = (slip + np.pi) % (2 * np.pi) - np.pi
        if t_slip is None and abs(slip) < D(5.0) and t > 0.01:
            t_slip = t
            y_slip = float(pos @ np.array([-np.sin(beta), np.cos(beta)]))
        t += dt
        if t_slip is not None and t > t_slip + 0.3:
            break
    # 事後: 着地から止まる・滑りが消えるまでに、元の向き（+x）と出口の向き（β）に進んだ距離
    return dict(over_deg=float(np.degrees(over)), t_slip=t_slip, speed_end=float(np.linalg.norm(vel)),
                x_orig=float(pos[0]), t_end=float(t),
                y_slip=None if t_slip is None else y_slip)


# ---------------------------------------------------------------- lap: 区間の時間（準定常の点の質量）
class Track:
    """左に θ 曲がる角。内側の縁: y=0（x≤0）→ 中心 O=(0, r_in) の円弧 → 出口の直線。外側は w だけ外。"""

    def __init__(self, theta_deg, w, r_in, margin_in, margin_out):
        self.th = D(theta_deg)
        self.w, self.r = w, r_in
        self.O = np.array([0.0, r_in])
        self.mi, self.mo = margin_in, margin_out
        self.ex_dir = np.array([np.cos(self.th), np.sin(self.th)])
        # 出口の内側の縁の始まり
        self.P_ex = self.O + r_in * np.array([np.sin(self.th), -np.cos(self.th)])

    def offset(self, P):
        """内側の縁から外への距離（範囲の外は nan）. P: (N,2)."""
        P = np.atleast_2d(P)
        cand = np.full((len(P), 3), np.nan)
        # 入口の直線
        m1 = P[:, 0] <= 0
        cand[m1, 0] = -P[m1, 1]
        # 円弧の扇形
        rel = P - self.O
        ang = np.arctan2(rel[:, 0], -rel[:, 1])   # 入口の終わりで 0、θ で出口の始まり
        if self.th >= np.pi - 1e-9:
            ang = np.where(ang < -1e-9, ang + 2 * np.pi, ang)
        m2 = (ang >= 0) & (ang <= self.th)
        cand[m2, 1] = np.hypot(rel[m2, 0], rel[m2, 1]) - self.r
        # 出口の直線
        rel3 = P - self.P_ex
        along = rel3 @ self.ex_dir
        nrm = np.array([np.sin(self.th), -np.cos(self.th)])
        m3 = along >= 0
        cand[m3, 2] = rel3[m3] @ nrm
        # 内側の縁に一番近い部分を選ぶ
        a = np.where(np.isnan(cand), np.inf, np.abs(cand))
        j = np.argmin(a, axis=1)
        d = cand[np.arange(len(P)), j]
        return d

    def in_track(self, P):
        d = self.offset(P)
        return (d >= self.mi - 1e-6) & (d <= self.w - self.mo + 1e-6)

    def gate_start(self):
        return -GATE

    def end_reached(self, P):
        return (P - self.P_ex) @ self.ex_dir >= GATE


def build_path(track, x1, R1, phi1, Lc, R2, y0, ds):
    """入口の直線（y=y0）→ 半径 R1 で φ1 曲がる → 直線 Lc（空中。Lc=0 なら無し）→ 半径 R2 で残り曲がる → 出口の直線.
    戻り値: 点 (N,2)、曲率 (N)、空中か (N)、向き (N)."""
    pts, kap, air, hd = [], [], [], []
    P = np.array([-GATE, y0])
    psi = 0.0

    def add_straight(Lseg, is_air):
        nonlocal P
        n = max(1, int(np.ceil(Lseg / ds)))
        e = np.array([np.cos(psi), np.sin(psi)])
        for i in range(n):
            pts.append(P + e * (i * Lseg / n))
            kap.append(0.0)
            air.append(is_air)
            hd.append(psi)
        P = P + e * Lseg

    def add_arc(R, ang):
        nonlocal P, psi
        if ang <= 1e-9:
            return
        n = max(1, int(np.ceil(R * ang / ds)))
        C = P + R * np.array([-np.sin(psi), np.cos(psi)])
        for i in range(n):
            a = psi + ang * i / n
            pts.append(C + R * np.array([np.sin(a), -np.cos(a)]))
            kap.append(1.0 / R)
            air.append(False)
            hd.append(a)
        psi += ang
        P = C + R * np.array([np.sin(psi), -np.cos(psi)])

    add_straight(x1 + GATE, False)
    add_arc(R1, phi1)
    if Lc > 0:
        add_straight(Lc, True)
    add_arc(R2, track.th - phi1)
    # 出口の直線: 終わりの線まで
    e = np.array([np.cos(psi), np.sin(psi)])
    rem = GATE - (P - track.P_ex) @ track.ex_dir
    add_straight(max(rem, 0.0) / max(e @ track.ex_dir, 1e-3), False)
    return np.array(pts), np.array(kap), np.array(air), np.array(hd)


def qss_time(kap, air, ds_arr, p, v_in):
    """準定常（点の質量）: 摩擦の円 + 下向きの力 + 駆動の動力の上限 + 空気抵抗. 空中は抵抗だけ."""
    m, mu = p["m"], p["mu"]
    c = 0.5 * RHO * p["ClA"] / m
    dr = 0.5 * RHO * p["CdA"] / m
    n = len(kap)
    vlim = np.full(n, 200.0)
    k = np.abs(kap)
    msk = (k > mu * c) & ~air
    vlim[msk] = np.sqrt(mu * G / (k[msk] - mu * c))
    vf = np.empty(n)
    vf[0] = min(v_in, vlim[0])
    for i in range(n - 1):
        v = vf[i]
        if air[i]:
            a = -dr * v * v
        else:
            amax = mu * (G + c * v * v)
            alat = v * v * k[i]
            along = np.sqrt(max(amax * amax - alat * alat, 0.0))
            a = min(along, p["P"] / (m * max(v, 1.0))) - dr * v * v
        vf[i + 1] = min(np.sqrt(max(v * v + 2 * a * ds_arr[i], 1.0)), vlim[i + 1])
    vb = np.empty(n)
    vb[-1] = vf[-1]
    for i in range(n - 2, -1, -1):
        v = vb[i + 1]
        if air[i]:
            a = -dr * v * v                       # 空中は止められない（抵抗の分だけ）
        else:
            amax = mu * (G + c * v * v)
            alat = v * v * k[i]
            a = -np.sqrt(max(amax * amax - alat * alat, 0.0)) - dr * v * v
        vb[i] = min(np.sqrt(max(v * v - 2 * a * ds_arr[i], 1.0)), vlim[i])
    vv = np.minimum(vf, vb)
    if vv[0] < v_in - 1e-6:
        # 入口の速さで入ると止まり切れない → その分の罰（ブレーキを手前で始められないので不可）
        return np.inf, vv
    t = np.sum(ds_arr / (0.5 * (vv[:-1] + vv[1:])))
    return float(t), vv


def launch_phi(track, x1, R1, curb=0.25):
    """入口の直線の x1 から半径 R1 で曲がり、内側の縁石（内側の余白 + curb 以内）に最初に届く角 φ1（届かなければ None）."""
    y0 = -(track.w - track.mo)
    C = np.array([x1, y0 + R1])
    a = np.linspace(0, track.th, 721)
    P = C + R1 * np.stack([np.sin(a), -np.cos(a)], axis=1)
    d = track.offset(P)
    hit = np.where(np.isfinite(d) & (d <= track.mi + curb))[0]
    if len(hit) == 0 or hit[0] == 0:
        return None
    return float(a[hit[0]])


def evaluate(track, p, x, mode, ds, return_all=False):
    """x = (x1, R1, phi1, Lc, R2) / conv は (x1, R1, R2, phi1)・Lc=0."""
    x1, R1, phi1, Lc, R2 = x
    if R1 < 3 or R2 < 3 or phi1 < 0 or phi1 > track.th or Lc < 0:
        return np.inf, None
    y0 = -(track.w - track.mo)
    P, kap, air, hd = build_path(track, x1, R1, phi1, Lc, R2, y0, ds)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    if len(P) < 10:
        return np.inf, None
    gnd = ~air
    ok = track.in_track(P[gnd])
    pen = np.sum(~ok)
    if pen > 0:
        return 3e3 + pen, None
    if mode == "lift":
        ia = np.where(air)[0]
        if len(ia) == 0:
            return np.inf, None
        i0, i1 = ia[0], ia[-1] + 1
        d0 = track.offset(P[i0:i0 + 1])[0]
        if not (track.mi <= d0 <= track.mi + 0.5):       # 内側の縁石で跳ねる
            return 4e3, None
    t, vv = qss_time(kap, air, seg, p, p["v_in"])
    if not np.isfinite(t):
        return 2e3, None
    if mode == "lift":
        t_air = np.sum(seg[i0:i1] / vv[i0:i1])
        if t_air > p["t_air_max"]:
            return 1e3 + 10 * (t_air - p["t_air_max"]), None
    if return_all:
        info = dict(P=P, v=vv, air=air, hd=hd, t=t)
        if mode == "lift":
            info.update(t_air=float(t_air), v_launch=float(vv[i0]), beta=float(track.th - phi1),
                        chord=float(np.sum(seg[i0:i1])))
        return t, info
    return t, None


def nelder_mead(f, x0, steps, iters=400, tol=1e-5):
    n = len(x0)
    S = [np.array(x0, float)]
    for i in range(n):
        y = np.array(x0, float)
        y[i] += steps[i]
        S.append(y)
    F = [f(s) for s in S]
    for _ in range(iters):
        o = np.argsort(F)
        S = [S[i] for i in o]
        F = [F[i] for i in o]
        if abs(F[-1] - F[0]) < tol and np.isfinite(F[-1]):
            break
        c = np.mean(S[:-1], axis=0)
        xr = c + (c - S[-1])
        fr = f(xr)
        if fr < F[0]:
            xe = c + 2 * (c - S[-1])
            fe = f(xe)
            S[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            S[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * (S[-1] - c)
            fc = f(xc)
            if fc < F[-1]:
                S[-1], F[-1] = xc, fc
            else:
                S = [S[0]] + [S[0] + 0.5 * (s - S[0]) for s in S[1:]]
                F = [F[0]] + [f(s) for s in S[1:]]
    i = int(np.argmin(F))
    return S[i], F[i]


def optimize(theta, p, mode, ds=0.5, starts=None, n_best=3, check_only=False, require_cross=True):
    margin_in = HALF_W(p) - 0.5      # 内側の車輪は縁石に 0.5 m まで乗ってよい
    margin_out = HALF_W(p)
    tr = Track(theta, p["w"], p["r_in"], margin_in, margin_out)
    th = tr.th
    if mode == "conv":
        a = p["r_in"] + margin_in
        e = p["r_in"] + p["w"] - margin_out
        ch = np.cos(th / 2)
        R = (e - a * ch) / (1 - ch)
        s = R - a
        # 円の中心 C = O − s u（u: 二等分線の外向き）。入口の接点の x
        u = np.array([np.sin(th / 2), -np.cos(th / 2)])
        C = tr.O - s * u
        x1 = C[0]
        cands = [np.array([x1, R, th / 2, R])]
        # 事後（F131）: 1 つの円弧から始めると、2 つの半径の線（遅い頂点）を見落とす → 始点を格子で増やす
        for R1 in (20.0, 35.0, 50.0, 70.0):
            for R2 in (8.0, 12.0, 18.0, 25.0, 35.0, 50.0):
                for ff in (0.3, 0.5, 0.7):
                    for xs in np.linspace(-70, 0, 8):
                        cands.append(np.array([xs, R1, ff * th, R2]))

        def f(z):
            return evaluate(tr, p, (z[0], z[1], z[2], 0.0, z[3]), "conv", ds)[0]
        scored = sorted(((f(c), c) for c in cands), key=lambda a: a[0])
        best = None
        for fz0, z0 in scored[:n_best + 1]:
            z, fz = nelder_mead(f, z0, [3.0, 3.0, 0.1, 3.0], iters=500)
            if best is None or fz < best[1]:
                best = (z, fz)
        z = best[0]
        xx = (z[0], z[1], z[2], 0.0, z[3])
    else:
        def zfull(z):
            """z = (x1, R1, ΔL, R2): 空中の直線の長さ = 内側（縁石の内）を越えて、コースに戻るまでの長さ + ΔL."""
            ph = launch_phi(tr, z[0], z[1])
            if ph is None or z[2] < 0:
                return None
            y0 = -(tr.w - tr.mo)
            C = np.array([z[0], y0 + z[1]])
            P0 = C + z[1] * np.array([np.sin(ph), -np.cos(ph)])
            e = np.array([np.cos(ph), np.sin(ph)])
            ss = np.arange(0.0, 80.0, 0.1)
            d = tr.offset(P0 + ss[:, None] * e)
            inside = np.where(np.isfinite(d) & (d < tr.mi))[0]
            s_exit = 0.0
            if len(inside) == 0 and require_cross:
                return None                       # 事後（F131）: 内側を空中で越えない線はリフティングターンと呼ばない
            if len(inside):
                back = np.where((ss > ss[inside[0]]) & np.isfinite(d) & (d >= tr.mi))[0]
                if len(back) == 0:
                    return None
                s_exit = ss[back[0]]
            return np.array([z[0], z[1], ph, s_exit + z[2], z[3]])

        def f(z):
            zz = zfull(z)
            if zz is None:
                return 5e3
            return evaluate(tr, p, zz, "lift", ds)[0]
        best = None
        z0s = []
        for R1 in (20.0, 35.0, 50.0, 70.0):
            for x1 in np.linspace(-70, 0, 15):
                for Lc in (0.0, 2.0, 5.0, 10.0):
                    for R2 in (6.0, 10.0, 15.0, 25.0, 40.0):
                        z0 = np.array([x1, R1, Lc, R2])
                        if zfull(z0) is None:
                            continue
                        z0s.append((f(z0), z0))
        z0s.sort(key=lambda a: a[0])
        if check_only:
            codes = {}
            for fz0, _ in z0s:
                c = ("ok" if fz0 < 1e3 else "t_air" if fz0 < 2e3 else "stop" if fz0 < 3e3 else
                     "track" if fz0 < 4e3 else "launch")
                codes[c] = codes.get(c, 0) + 1
            return dict(n_starts=len(z0s), codes=codes)
        for fz0, z0 in z0s[:n_best]:
            z, fz = nelder_mead(f, z0, [2.0, 5.0, 1.5, 3.0], iters=500)
            if best is None or fz < best[1]:
                best = (z, fz)
        if best is not None:
            best = (zfull(best[0]), best[1])
        if best is None:
            return dict(t=np.inf)
        xx = tuple(best[0])
    t, info = evaluate(tr, p, xx, mode, ds, return_all=True)
    if info is None:
        return dict(t=float("inf"))
    out = dict(t=float(t), x=[float(v) for v in xx])
    for k in ("t_air", "v_launch", "beta", "chord"):
        if k in info:
            out[k] = info[k]
    out["v_min"] = float(np.min(info["v"]))
    out["_info"] = info
    return out


def HALF_W(p):
    return p["W"] / 2


# ---------------------------------------------------------------- コマンド
def cmd_specs():
    p = params()
    I = inertia(p)
    out = dict(official=OFFICIAL, m=p["m"], P_W=p["P_ps"] * 735.5, I=I.tolist(), H_ref=wheel_H(p, REF["v"]),
               wheels=wheels(p).tolist())
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def cmd_check():
    """計算の確かめ（事前登録の前に回してよい）."""
    p = params()
    res = {}
    # 1) ジャイロなし（車輪の回転 0）で bang-bang の yaw が β に届き、止まる
    p0 = params(Iw=1e-9)
    r = air_sim(p0, REF["v"], REF["beta"], REF["t_air"], "bang")
    res["yaw_no_gyro"] = r["yaw"]
    res["wz_end_no_gyro"] = r["w"][2]
    # 2) 小さい角の近似とジャイロの横転（小さい β で比べる）
    for b in (10.0, 90.0):
        r = air_sim(p, REF["v"], D(b), REF["t_air"], "bang")
        res[f"roll_beta{b:.0f}"] = (r["roll"], float(gyro_small_angle(p, REF["v"], D(b), REF["t_air"])))
    # 3) 刻みの半分
    r1 = air_sim(p, REF["v"], REF["beta"], REF["t_air"], "bang", dt=1e-3)
    r2 = air_sim(p, REF["v"], REF["beta"], REF["t_air"], "bang", dt=5e-4)
    res["dt_half_roll"] = (r1["roll"], r2["roll"])
    # 4) QSS: 直線だけで加速の動力の上限、半径一定の円で v = sqrt(mu g / (1/R − mu c))
    tr = Track(90.0, p["w"], p["r_in"], HALF_W(p) - 0.5, HALF_W(p))
    res["track_offsets"] = tr.offset(np.array([[-10, -5], [5, 5], [20, 40], [3.0, 12.0]])).tolist()
    kap = np.full(400, 1 / 50.0)
    air = np.zeros(400, bool)
    t, vv = qss_time(kap, air, np.full(399, 0.5), p, 30.0)
    c = 0.5 * RHO * p["ClA"] / p["m"]
    res["circle_v"] = (float(vv[200]), float(np.sqrt(p["mu"] * G / (1 / 50 - p["mu"] * c))))
    # 5) 普通の線の幾何（R の式）と最適化の結果
    for th in CORNERS:
        o1 = optimize(th, p, "conv", ds=0.5)
        o2 = optimize(th, p, "conv", ds=0.25)
        res[f"conv{th:.0f}"] = dict(t=o1["t"], t_half=o2["t"], x=o1["x"], vmin=o1["v_min"])
    # 5b) リフティングの線が作れるか（時間は見ない。事前登録の前なので、実行できる始点の数だけ）
    for th in CORNERS:
        res[f"lift{th:.0f}_starts"] = optimize(th, p, "lift", check_only=True)
    # 6) 着地: 横すべりなし・回転なしなら何も起きない
    r = land_sim(p, 40.0, 0.0, 0.0, t_end=0.5)
    res["land_zero"] = r
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    (DD / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    return res


def run_air(p):
    v, b, ta = REF["v"], REF["beta"], REF["t_air"]
    out = {}
    for mode in ("bang", "accel"):
        out[mode] = air_need(p, b, ta, mode)
    for counter in ("none", "brake", "spread", "fanroll"):
        r = air_sim(p, v, b, ta, "bang", counter)
        out[f"gyro_{counter}"] = {k: r[k] for k in ("yaw", "pitch", "roll", "Mx_fan_max", "H0")}
    r = air_sim(p, v, b, ta, "accel", "none")
    out["gyro_accel"] = {k: r[k] for k in ("yaw", "pitch", "roll")}
    # 事後（30.6）: 向きではなく「速度の向き」を空中で β 変えるのに要る横の力（ファンで押すとした場合）
    dv = 2 * v * np.sin(b / 2)
    F = p["m"] * dv / ta
    T_each = F / p["n_fan"]
    out["turn_velocity"] = dict(dv=dv, F=F, F_over_W=F / (p["m"] * G),
                                P_ratio=p["n_fan"] * fan_power(T_each, p) / (p["P_ps"] * 735.5))
    out["land_accel"] = land_sim(p, v, b, out["accel"]["Omega_land"])
    out["land_bang"] = land_sim(p, v, b, 0.0)
    return out


def cmd_air():
    p = params()
    out = run_air(p)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "air.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return out


def run_lap(p, ds=0.5):
    out = {}
    for th in CORNERS:
        c = optimize(th, p, "conv", ds)
        lf = optimize(th, p, "lift", ds)
        c.pop("_info", None)
        lf.pop("_info", None)
        out[f"{th:.0f}"] = dict(conv=c, lift=lf, dT=lf["t"] - c["t"])
    return out


def cmd_lap():
    p = params()
    t0 = time.time()
    out = run_lap(p)
    # 空中の向き変えを、lap で選ばれたリフティングの線（β, t_air, v）で
    for th in CORNERS:
        lf = out[f"{th:.0f}"]["lift"]
        if np.isfinite(lf["t"]):
            out[f"{th:.0f}"]["air_on_line"] = dict(need=air_need(p, lf["beta"], lf["t_air"], "bang"),
                                                   gyro={k: v for k, v in air_sim(p, lf["v_launch"], lf["beta"],
                                                                                   lf["t_air"], "bang").items()
                                                         if k in ("roll", "pitch", "yaw")})
    out["elapsed_s"] = time.time() - t0
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "lap.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return out


def draw(rng):
    d = {}
    for k, (nom, lo, hi) in NOM.items():
        if k in ("n_fan", "kick_p"):
            continue
        d[k] = float(rng.uniform(lo, hi))
    return d


def q(a):
    a = np.asarray([x for x in a if np.isfinite(x)])
    if len(a) == 0:
        return [np.nan] * 3
    return [float(np.percentile(a, 50)), float(np.percentile(a, 16)), float(np.percentile(a, 84))]


def cmd_errors(n_air=200, n_lap=60):
    rng = np.random.default_rng(7)
    rows = []
    t0 = time.time()
    for i in range(n_air):
        p = params(draw(rng))
        a = run_air(p)
        row = dict(P_ratio=a["bang"]["P_ratio"], T_over_W=a["bang"]["T_over_W"],
                   P_ratio_accel=a["accel"]["P_ratio"], roll_none=a["gyro_none"]["roll"],
                   pitch_brake=a["gyro_brake"]["pitch"], pitch_spread=a["gyro_spread"]["pitch"],
                   roll_brake=a["gyro_brake"]["roll"], over_accel=a["land_accel"]["over_deg"],
                   over_bang=a["land_bang"]["over_deg"], Mx_fan=a["gyro_fanroll"]["Mx_fan_max"],
                   Mz=a["bang"]["Mz"], x_orig_bang=a["land_bang"]["x_orig"],
                   speed_end_bang=a["land_bang"]["speed_end"])
        rows.append(row)
    air = {k: q([r[k] for r in rows]) for k in rows[0]}
    rng = np.random.default_rng(7)
    lrows = []
    for i in range(n_lap):
        p = params(draw(rng))
        L = run_lap(p)
        lrows.append({f"dT{th}": L[th]["dT"] for th in ("90", "180")})
        lrows[-1].update({f"Tc{th}": L[th]["conv"]["t"] for th in ("90", "180")})
    lap = {k: q([r[k] for r in lrows]) for k in lrows[0]}
    frac = {f"dT{th}_neg": float(np.mean([r[f"dT{th}"] < 0 for r in lrows])) for th in ("90", "180")}
    out = dict(air=air, lap=lap, frac=frac, n_air=n_air, n_lap=n_lap, elapsed_s=time.time() - t0)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "errors.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return out


def cmd_sys():
    cases = dict(
        nominal={},
        driver_incl=dict(m_driver=0.0),
        front4=dict(axles="front4"),
        kick05=dict(kick_p=0.5), kick10=dict(kick_p=1.0),
        kick05_left=dict(kick_p=-0.5),
        Iw_hi=dict(Iw=1.5), kI_box=dict(kI=1.0),
        fan_small=dict(d_fan=0.30), fan_r_short=dict(r_fan=1.0),
        mu_low=dict(mu=1.1), ClA_hi=dict(ClA=6.0),
    )
    out = {}
    for name, ov in cases.items():
        p = params(**ov)
        a = run_air(p)
        out[name] = dict(P_ratio=a["bang"]["P_ratio"], roll_none=a["gyro_none"]["roll"],
                         pitch_brake=a["gyro_brake"]["pitch"], over_accel=a["land_accel"]["over_deg"])
        if name in ("nominal", "driver_incl", "mu_low", "ClA_hi"):
            L = run_lap(p)
            out[name].update({f"dT{th}": L[th]["dT"] for th in ("90", "180")})
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "sys.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return out


def cmd_comp():
    """事後に足した計算の誤差: lap の刻みの半分、最適化の始点を増やす、空中の刻みの半分、着地の刻みの半分."""
    p = params()
    out = {}
    for th in CORNERS:
        r = {}
        for tag, kw in (("base", dict(ds=0.5)), ("ds_half", dict(ds=0.25)), ("more_starts", dict(ds=0.5, n_best=8))):
            c = optimize(th, p, "conv", **kw)
            lf = optimize(th, p, "lift", **kw)
            r[tag] = dict(conv=c["t"], lift=lf["t"], dT=lf["t"] - c["t"])
        out[f"{th:.0f}"] = r
    a1 = air_sim(p, REF["v"], REF["beta"], REF["t_air"], "bang", dt=1e-3)
    a2 = air_sim(p, REF["v"], REF["beta"], REF["t_air"], "bang", dt=5e-4)
    out["air_dt"] = [a1["roll"], a2["roll"], a1["pitch"], a2["pitch"]]
    l1 = land_sim(p, REF["v"], REF["beta"], 2 * REF["beta"] / REF["t_air"], dt=2e-4)
    l2 = land_sim(p, REF["v"], REF["beta"], 2 * REF["beta"] / REF["t_air"], dt=1e-4)
    out["land_dt"] = [l1["over_deg"], l2["over_deg"]]
    l3 = land_sim(p, REF["v"], REF["beta"], 2 * REF["beta"] / REF["t_air"], v_s=0.2)
    out["land_vs0.2"] = l3["over_deg"]
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "comp.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return out


def cmd_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "IPAGothic", "DejaVu Sans"]
    p = params()
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    ax = axs
    # (a) 空中の角度の時間変化（対策なし／ブレーキ／ファンで横転を消す）
    a = ax[0, 0]
    for counter, ls in (("none", "-"), ("brake", "--"), ("fanroll", ":")):
        r = air_sim(p, REF["v"], REF["beta"], REF["t_air"], "bang", counter)
        h = r["hist"]
        lab = dict(none="対策なし", brake="浮いた直後に車輪を止める", fanroll="ファンで横転を打ち消す")[counter]
        a.plot(h[:, 0], np.degrees(h[:, 1]), "C0" + ls, lw=1.2, label=f"向き（{lab}）" if counter == "none" else None)
        a.plot(h[:, 0], np.degrees(h[:, 3]), "C3" + ls, lw=1.2, label=f"横転 {lab}")
        a.plot(h[:, 0], np.degrees(h[:, 2]), "C2" + ls, lw=1.0, label=f"縦の傾き {lab}" if counter == "brake" else None)
    a.set_xlabel("浮いてからの時間 [s]")
    a.set_ylabel("角度 [°]")
    a.set_title(f"(a) 空中で 90° 向きを変える（{REF['v']*3.6:.0f} km/h、{REF['t_air']} s）")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
    # (b) 動力の比と浮いている時間
    a = ax[0, 1]
    ts = np.linspace(0.3, 1.0, 30)
    for b, col in ((45, "C1"), (90, "C0"), (135, "C4")):
        a.plot(ts, [air_need(p, D(b), t, "bang")["P_ratio"] for t in ts], col, label=f"β = {b}°（加速して止める）")
        a.plot(ts, [air_need(p, D(b), t, "accel")["P_ratio"] for t in ts], col + "--", lw=0.9)
    a.axhline(1.0, color="k", lw=0.8)
    a.text(0.31, 1.05, "エンジンの全部（2,160 馬力）", fontsize=8)
    a.set_yscale("log")
    a.set_xlabel("浮いている時間 [s]")
    a.set_ylabel("ファンの動力 ÷ エンジンの動力")
    a.set_title("(b) 向きを変えるファンの動力（破線: 加速だけ、止めるのはタイヤ）")
    a.legend(fontsize=7.5)
    a.grid(alpha=0.3, which="both")
    # (c) 着地のあとの滑り（出口を向いて着地、速度は元の向き）
    a = ax[0, 2]
    for b, col in ((30, "C2"), (45, "C1"), (60, "C4"), (90, "C3")):
        hh = []
        land_sim(p, REF["v"], D(b), 0.0, hist=hh)
        hh = np.array(hh)
        a.plot(hh[:, 1], hh[:, 2], col, label=f"β = {b}°（止めて着地）")
    hh = []
    land_sim(p, REF["v"], D(90), 2 * D(90) / REF["t_air"], hist=hh)
    hh = np.array(hh)
    a.plot(hh[:, 1], hh[:, 2], "k--", lw=0.9, label="β = 90°（加速だけ、回ったまま着地）")
    a.set_aspect("equal")
    a.set_xlabel("元の進む向き [m]")
    a.set_ylabel("横 [m]")
    a.set_title(f"(c) 着地のあとの重心の道（{REF['v']*3.6:.0f} km/h、タイヤは前後に転がる）")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
    # (c)(d) 線
    try:
        L = json.loads((DD / "lap.json").read_text())
    except FileNotFoundError:
        L = None
    for j, th in enumerate(CORNERS):
        a = ax[1, j]
        tr = Track(th, p["w"], p["r_in"], HALF_W(p) - 0.5, HALF_W(p))
        s = np.linspace(-60, 0, 50)
        a.plot(s, 0 * s, "k", lw=0.8)
        a.plot(s, -p["w"] + 0 * s, "k", lw=0.8)
        angs = np.linspace(0, tr.th, 60)
        for rr in (p["r_in"], p["r_in"] + p["w"]):
            a.plot(tr.O[0] + rr * np.sin(angs), tr.O[1] - rr * np.cos(angs), "k", lw=0.8)
        for off in (0.0, p["w"]):
            nrm = np.array([np.sin(tr.th), -np.cos(tr.th)])
            P0 = tr.P_ex + off * nrm
            P1 = P0 + 60 * tr.ex_dir
            a.plot([P0[0], P1[0]], [P0[1], P1[1]], "k", lw=0.8)
        for mode, col in (("conv", "C0"), ("lift", "C3")):
            o = optimize(th, p, mode)
            if not np.isfinite(o["t"]):
                continue
            info = o["_info"]
            P = info["P"]
            msk = (P[:, 0] > -60)
            a.plot(P[msk & ~info["air"], 0], P[msk & ~info["air"], 1], ".", color=col, ms=1.2)
            if mode == "lift":
                a.plot(P[info["air"], 0], P[info["air"], 1], "-", color="C1", lw=2.5, label="空中")
            a.plot([], [], color=col, label=f"{ {'conv': '普通の最速の線', 'lift': 'リフティングターン'}[mode]} {o['t']:.2f} s")
        a.set_aspect("equal")
        a.set_title(f"({'de'[j]}) {th:.0f}° の角の線（点の質量）")
        a.set_xlim(-60, 60 if th < 120 else 40)
        if th < 120:
            a.set_ylim(-20, 90)
        a.legend(fontsize=7.5, loc="best")
        a.grid(alpha=0.3)
    # (f) モンテカルロの区間の時間の差
    a = ax[1, 2]
    try:
        E = json.loads((DD / "errors.json").read_text())
        labs, med, lo, hi = [], [], [], []
        for th in ("90", "180"):
            m_, l_, h_ = E["lap"][f"dT{th}"]
            labs.append(f"{th}°")
            med.append(m_)
            lo.append(m_ - l_)
            hi.append(h_ - m_)
        a.bar(labs, med, yerr=[lo, hi], color=["C0", "C4"], capsize=6)
        a.axhline(0, color="k", lw=0.8)
        a.set_ylabel("T_lift − T_conv [s]（中央値と 16〜84 %）")
        a.set_title(f"(f) 区間の時間の差（{E['n_lap']} 回）: 正 = リフティングが遅い")
        a.grid(alpha=0.3, axis="y")
    except FileNotFoundError:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "bangai11_lifting_turn.png", dpi=130)
    print("saved", OUT / "bangai11_lifting_turn.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="all")
    a = ap.parse_args()
    cmds = dict(specs=cmd_specs, check=cmd_check, air=cmd_air, lap=cmd_lap, errors=cmd_errors, sys=cmd_sys, comp=cmd_comp,
                figure=cmd_figure)
    if a.cmd == "all":
        for k in ("specs", "check", "air", "lap", "errors", "sys", "figure"):
            cmds[k]()
    else:
        cmds[a.cmd]()


if __name__ == "__main__":
    main()
