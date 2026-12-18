"""Field33: 真骨彫風の足首と足指で、スクワット（下半身の段 15）.

ユーザーの依頼（2026-11-29）: 「今回は下半身ですのでスクワットからいきましょう」。
段階 32（field32_foot.py、docs/25）の足（R 1 枚の足、T 足指つき、A 真骨彫風の足首＋足指）で、歩くのではなく、その場で腰を落として戻す。
真骨彫はポーズの目標（腰を深く落としたときの足首、つま先での着地）。最初の試験として、ふつうのスクワットを選んだ（ユーザー）。

やり方（docs/26。26.1〜26.4 は回す前に書いた事前登録）
  計画   : 骨盤の高さを 0.85 m（足首から）→ 底 z_b → 止める → 戻す。逆運動学で、重心の水平位置を目標に合わせる（準静的）。重力の補償つき
  閉ループ: 10 ms ごとに DCM（重心＋速度/ω）のずれから骨盤を水平にずらす（段階 23 の足首の戦略、K 1、最大 6 cm）
  やり方 :
    flat  かかとを着けたまま。重心は足裏の中央の上
    lean  かかとを着けたまま、上体を前へ傾ける（β）。重心は足裏の中央の上
    hu    かかとを上げる（足指の付け根まわりに θ、足指は床に平ら）。重心を足指の面の上へ移してから上げる
手順
  tune  : 較正の組（別の乱数の種）で、足首の戦略の K {0, 0.25, 0.5, 1} から 1 つ選ぶ
  depth : 名目のロボットで底の高さを 1 cm ずつ下げ、届く一番深い底を探す（運動学・動力学）
  test  : 個体差（上体の重心のずれ・質量・摩擦・下ろす時間）48 体 ＋ 底で押す 60 通り。数値のアンサンブル（時間の刻み 2 通り）
  sys   : 足指のトルクの上限・硬さ、θ、足指の上の重心の位置、感覚の遅れ
実行: python field33_squat.py [check|tune|depth|test|sys|summary|figure]
"""
import os
os.environ.setdefault("MUJOCO_GL", "disable")
import json
import sys
import time
from multiprocessing import Pool

import mujoco
import numpy as np

import field21_walk as W
from common import DATA, FIG

T0 = time.time()
OUTD = DATA / "field33"
OUTD.mkdir(parents=True, exist_ok=True)
G = W.G
D, Rd = np.degrees, np.radians

FOOTS = {"R": None, "T": {"mtp": 0.08}, "A": {"mtp": 0.08, "sub": 0.03, "yaw": True}}   # 段階 32 と同じ
Z_TOP = 0.85                       # 立った骨盤の高さ（足首から）
X_MID = (W.TOE - W.HEEL) / 2       # 足裏の中央（足首から 2.5 cm 前）
XM = 0.08                          # 足指の付け根
X_TOE = 0.11                       # かかとを上げるときの重心の目標（足指の面 0.08〜0.15 の中、付け根寄り）
EPS_DT = [5e-4, 2.5e-4]            # 数値のアンサンブル: 時間の刻み

# 事前登録の設定（26.2）
CONF = {
    # 同じ深さ（底 0.65 m、どの足でも届く）で、足を替えただけの比べ
    "R-flat@65": ("R", dict(strat="flat", z_b=0.65)),
    "T-flat@65": ("T", dict(strat="flat", z_b=0.65)),
    "A-flat@65": ("A", dict(strat="flat", z_b=0.65)),
    # 深い（底 0.45 m、膝 120° くらい）: 上体を傾ける（足指なし）と、かかとを上げる（足指あり）
    "R-lean@45": ("R", dict(strat="lean", z_b=0.45, beta=40.0)),
    "T-hu@45": ("T", dict(strat="hu", z_b=0.45, th=35.0)),
    "A-hu@45": ("A", dict(strat="hu", z_b=0.45, th=35.0)),
    # 深く、足を開く（左右 ±0.20 m）。A はつま先を外へ 20°（足首のヨー）
    "T-hu-wide@45": ("T", dict(strat="hu", z_b=0.45, th=35.0, y_f=0.20)),
    "A-hu-wide-out@45": ("A", dict(strat="hu", z_b=0.45, th=35.0, y_f=0.20, psi=20.0)),
}


def sq_def(**kw):
    d = dict(strat="flat", z_b=0.65, T_d=1.0, T_h=1.0, T_s=0.8, th=0.0, beta=0.0, y_f=W.HIP_Y, psi=0.0, x_toe=X_TOE,
             t_pre=0.5, t_post=1.0)
    d.update(kw)
    return d


def minjerk(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u * u)


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class SRobot(W.Robot):
    """逆運動学を、上体の前傾 β・足の向き（ヨー ψ と、かかとを上げる θ）つきに広げたもの"""

    def __init__(self, c):
        super().__init__(c)
        m = self.m
        # 段階 34: 二重関節の膝。上の蝶番 kj を下の蝶番 kn と同じ角に結ぶ（膝の全体の角 = 2 × kn）
        self.kj = {sd: self.qa[f"kj{sd}"] for sd in "LR"} if "kjL" in self.qa else {}
        self.kjv = {sd: self.va[f"kj{sd}"] for sd in "LR"} if self.kj else {}
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.flesh = {sd: (gid(f"flt{sd}"), gid(f"flc{sd}")) for sd in "LR"} if gid("fltL") >= 0 else {}

    def flesh_dist(self, q):
        """腿の裏とふくらはぎの肉のあいだの距離（左右の小さい方。負なら重なり）"""
        if not self.flesh:
            return np.inf
        self.d.qpos[:] = q; mujoco.mj_kinematics(self.m, self.d)
        ft = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.m, self.d, g1, g2, 1.0, ft) for g1, g2 in self.flesh.values())

    def knee_total(self, q, sd="L"):
        return q[self.qa[f"kn{sd}"]] + (q[self.kj[sd]] if self.kj else 0.0)

    def ik_sq(self, root_xyz, beta, feet, Rts, toe_th, q0, iters=60):
        m, d = self.m, self.d
        q = q0.copy(); q[0:3] = root_xyz; q[3:7] = [np.cos(beta / 2), 0, np.sin(beta / 2), 0]
        jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        seg = self.seg; nj = len(seg); yaw = nj == 6
        for sd in self.toe:
            q[self.toe[sd]] = toe_th
        for sd in self.kj:
            q[self.kj[sd]] = q[self.qa[f"kn{sd}"]]
        err = 1.0
        for _ in range(iters):
            d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            err = 0.0
            for sd in "LR":
                p = d.site_xpos[self.site[sd]]; Rm = d.xmat[self.foot[sd]].reshape(3, 3); Rt = Rts[sd]
                eo = 0.5 * sum(np.cross(Rm[:, k], Rt[:, k]) for k in range(3))
                e = np.concatenate([np.asarray(feet[sd]) - p, eo])
                err = max(err, np.abs(e[:3]).max(), np.abs(e[3:6] if yaw else e[3:5]).max())
                mujoco.mj_jacSite(m, d, jacp, jacr, self.site[sd])
                cols = [self.va[f"{k}{sd}"] for k in seg]
                J = np.vstack([jacp[:, cols], jacr[:3 if yaw else 2, cols]])
                if self.kj:         # 二重関節: kn の列に kj の列を足す（2 つの蝶番を同じだけ回す）
                    ik_ = seg.index("kn"); vj = self.kjv[sd]
                    J[:, ik_] += np.r_[jacp[:, vj], jacr[:3 if yaw else 2, vj]]
                ee = np.concatenate([e[:3], e[3:6] if yaw else e[3:5]])
                dq = np.linalg.solve(J.T @ J + 1e-8 * np.eye(nj), J.T @ ee)
                for i, k in enumerate(seg):
                    a = self.qa[f"{k}{sd}"]; lo, hi = self.lim[f"{k}{sd}"]
                    q[a] = min(max(q[a] + min(max(dq[i], -0.3), 0.3), lo), hi)
                if self.kj:
                    q[self.kj[sd]] = q[self.qa[f"kn{sd}"]]
            if err < 1e-9:
                break
        return q, err < 1e-4

    def com_sq(self, root_z, beta, feet, Rts, toe_th, com_xy, q0, xy0):
        xy = np.array(xy0, float); q = q0; ok = False
        for _ in range(12):
            q, ok = self.ik_sq((xy[0], xy[1], root_z), beta, feet, Rts, toe_th, q)
            e = com_xy - self.com(q)[:2]; xy = xy + e
            if np.abs(e).max() < 1e-6:
                break
        q, ok = self.ik_sq((xy[0], xy[1], root_z), beta, feet, Rts, toe_th, q)
        return q, ok

    def static_torques2(self, q):
        """両足で支える準静的なトルク（最小ノルムの床反力）。足指は除く（サーボの並びの足指の分は 0）"""
        return self.static_torques(q, ("L", "R"))


def foot_targets(sq, th, ah):
    """足指の付け根（床の上の点）を固定して、足首の位置と足の向きを返す"""
    feet, Rts = {}, {}
    for sd, sg in (("L", 1), ("R", -1)):
        ps = np.deg2rad(sq["psi"]) * sg            # つま先を外へ（左足は +ヨー）
        Rt = Rz(ps) @ Ry(th)
        # 立った姿勢での足首の位置: (0, ±y_f, ah)。付け根はその前 XM（ヨーで回る）
        mtp = np.array([0.0, sg * sq["y_f"], 0.0]) + Rz(ps) @ np.array([XM, 0, 0])
        feet[sd] = mtp + Rt @ np.array([-XM, 0, W.ANK_H])
        Rts[sd] = Rt
    return feet, Rts


def plan_squat(c: W.Cfg, sq: dict, dt_plan=0.01):
    """時刻の並び: 立つ t_pre → （hu のみ）足圧中心を足指の上へ移す T_s → 下ろす T_d（hu は後ろ 70 % でかかとを上げる）→ 底で止める T_h
    → 戻す T_d → （hu のみ）足圧中心を戻す T_s → 立つ t_post。
    重心の水平の軌道は、足圧中心（ZMP）の目標から LIPM のプレビュー制御で作る（段階 21 と同じ。下ろす・戻すあいだの重心の水平位置は一定）"""
    rb = SRobot(c); ah = W.ANK_H
    hu = sq["strat"] == "hu"
    T_d, T_h = sq["T_d"], sq["T_h"]; T_s = sq["T_s"] if hu else 0.0
    t1 = sq["t_pre"] + T_s; t2 = t1 + T_d; t3 = t2 + T_h; t4 = t3 + T_d; T_end = t4 + T_s + sq["t_post"]
    t = np.arange(0, T_end, dt_plan)
    # 進み具合 u: 0（立つ）→ 1（底）。ph: 下ろす・戻すあいだの時刻の割合（かかとの角に使う）
    u = np.where(t < t1, 0.0, np.where(t < t2, minjerk((t - t1) / T_d), np.where(t < t3, 1.0, 1 - minjerk((t - t3) / T_d))))
    ph = np.clip(np.where(t < t2, (t - t1) / T_d, np.where(t < t3, 1.0, 1 - (t - t3) / T_d)), 0, 1)
    feet0, Rts0 = foot_targets(sq, 0.0, ah)
    cen = 0.5 * sum((feet0[sd] + Rts0[sd] @ np.array([X_MID, 0, 0]))[:2] for sd in "LR")
    dtoe = np.array([sq["x_toe"] - X_MID, 0.0]) * np.cos(Rd(sq["psi"]))
    if hu:
        sh = np.where(t < t2, minjerk((t - sq["t_pre"]) / T_s), minjerk(1 - (t - t4) / T_s))
    else:
        sh = np.zeros_like(t)
    zref = cen[None, :] + sh[:, None] * dtoe[None, :]
    q = rb.d.qpos.copy()
    q0, _ = rb.com_sq(ah + Z_TOP, 0.0, feet0, Rts0, 0.0, cen, q, np.zeros(2))
    zc = rb.com(q0)[2]
    com_xy, _ = W.preview_com(zref, dt_plan, zc, 1.6)
    xy = q0[0:2].copy(); q = q0
    Q, ok_all, tauff, Sens, comr, ths = [], True, [], [], [], []
    jn = servo_names(rb); adr = [rb.qa[j] for j in jn]; ix = [rb.joints.index(j) for j in jn]
    fmin = np.inf
    for k, tt in enumerate(t):
        zr = ah + Z_TOP + (sq["z_b"] - Z_TOP) * u[k]
        hs = sq.get("heel_start", 0.3)     # 段階 34 の事後の解析: かかとを上げ始める時刻の割合（既定 0.3 は段階 33 と同じ）
        th = Rd(sq["th"]) * minjerk((ph[k] - hs) / (1 - hs)) if hu else 0.0
        beta = Rd(sq["beta"]) * u[k] if sq["strat"] == "lean" else 0.0
        feet, Rts = foot_targets(sq, th, ah)
        q, ok = rb.com_sq(zr, beta, feet, Rts, th, com_xy[k], q, xy)
        xy = q[0:2].copy(); ok_all &= ok
        if rb.flesh:                # 段階 34: 腿とふくらはぎの肉が重ならないこと（重なる姿勢は計画できない）
            fd = rb.flesh_dist(q); fmin = min(fmin, fd); ok_all &= fd > 0
        Q.append(q.copy()); comr.append(rb.com(q)); ths.append(th)
        dl = 0.005; Sk = np.zeros((len(jn), 2))
        for ax_ in range(2):
            rx = q[0:3].copy(); rx[ax_] += dl
            q2, _ = rb.ik_sq(rx, beta, feet, Rts, th, q.copy())
            Sk[:, ax_] = (q2[adr] - q[adr]) / dl
        Sens.append(Sk)
        tauff.append(rb.static_torques2(q)[ix])
    Q = np.array(Q); comr = np.array(comr)
    return dict(rb=rb, t=t, Q=Q, ok=bool(ok_all), com=comr, zref=zref, tauff=np.array(tauff), S=np.array(Sens), th=np.array(ths),
                T_end=T_end, t_bot=(t2, t3), zmin=float(Q[:, 2].min()), flesh_min=float(fmin),
                knee_max=float(D(max(rb.knee_total(qq) for qq in Q))))


def servo_names(rb):
    """重力の補償と閉ループのずらしを入れるサーボ（脚の 10 個。二重関節なら上の蝶番も）"""
    return W.JOINTS + [f"kj{sd}" for sd in rb.kj]


def execute_squat(c: W.Cfg, sq: dict, P=None, record=False, K=1.0, dmax=0.06, dt_c=0.01, d_s=0.0, pert=None, push=None, z_off=0.0, lig=None, slip_sides="LR", probe=None):
    """probe: 段階 36。True なら、関節ごとの範囲の端（joint limit）の力・速さの最大・最初に端に当たった時刻、上体の加速度（G）を返す。
    pert: 実行するロボットだけに入れる個体差（計画は名目のロボット）。
    dict(dcx, dcy: 上体の重心のずれ [m], mt: 上体の質量の倍率, mu: 摩擦)"""
    if P is None:
        P = plan_squat(c, sq)
    rb = SRobot(c); m, d = rb.m, rb.d
    pert = pert or {}
    tr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    m.body_ipos[tr][0] += pert.get("dcx", 0.0); m.body_ipos[tr][1] += pert.get("dcy", 0.0)
    if "mt" in pert:
        m.body_mass[tr] *= pert["mt"]; m.body_inertia[tr] *= pert["mt"]
    if "mu" in pert:
        m.geom_friction[:, 0] = pert["mu"]
    if "jsolref" in pert:          # 段階 36: 範囲の端（関節の制限）の硬さ（MuJoCo の solref の時定数）
        m.jnt_solref[:, 0] = pert["jsolref"]
    mujoco.mj_setConst(m, d)
    jn = servo_names(rb)
    act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in jn]
    adr = [rb.qa[j] for j in jn]
    kact = [jn.index(j) for j in jn if j[:2] in ("kn", "kj")]
    extra_act, extra_adr = [], []
    for sd in "LR":
        if rb.arm:
            extra_act.append(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"sh{sd}")); extra_adr.append(rb.arm[sd])
    for j in rb.joints:
        if j not in jn:            # 足首のヨー・足指
            extra_act.append(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j)); extra_adr.append(rb.qa[j])
    kp = c.kp
    Qj = P["Q"][:, adr] + P["tauff"] / kp
    Qx = P["Q"][:, extra_adr] if extra_adr else None
    mujoco.mj_resetData(m, d); d.qpos[:] = P["Q"][0]; d.qpos[2] += 0.0005 + z_off; mujoco.mj_forward(m, d)
    # 段階 35: 靭帯（膝の蝶番が on [°] を超えると、超えた角の 2 乗に比例して戻すトルク＋粘り）。lig = dict(on={kn: °, kj: °}, k, c)
    lig_j = []
    if lig:
        for sd in "LR":
            for jn_ in ("kn", "kj"):
                if f"{jn_}{sd}" in rb.qa:
                    lig_j.append((rb.qa[f"{jn_}{sd}"], rb.va[f"{jn_}{sd}"], np.radians(lig["on"][jn_])))
    lig_peak = 0.0
    # 段階 35: lig["ff"] なら、計画の角での靭帯のトルクを、サーボの目標から差し引く（制御が自分の靭帯を知っている）
    if lig and lig.get("ff"):
        for a_, v_, on_ in lig_j:
            jnm = next(j for j in jn if rb.qa[j] == a_)
            ex_ = np.maximum(P["Q"][:, a_] - on_, 0.0)
            Qj[:, jn.index(jnm)] += lig["k"] * ex_ * ex_ / kp
    # 段階 35: 関節ごとの、範囲の端までの余裕の最小（実行中の実際の角）
    jmar = {j: np.inf for j in rb.joints}
    kmax_run = 0.0
    dtp = P["t"][1] - P["t"][0]
    om = np.sqrt(G / P["com"][0, 2])
    vref = np.gradient(P["com"][:, :2], dtp, axis=0)
    nc = max(1, int(round(dt_c / m.opt.timestep))); nds = int(round(d_s / dt_c))
    hist = []; corr = np.zeros(2); c_old = np.zeros(2); c_new = np.zeros(2); k_c = 0
    n = int(round(P["T_end"] / m.opt.timestep))
    tau_lim = c.tau; tilt_max = 0.0; fell = False; sat = 0.0
    toe_act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"tp{sd}") for sd in "LR"] if rb.toe else []
    fo = c.extra.get("foot") or {}
    tau_toe = fo.get("tau_toe", 60.0)
    toe_peak = 0.0; toe_sat = 0.0; knee_peak = 0.0; ank_peak = 0.0
    slip = 0.0
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    soles = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"sole{sd}") for sd in "LR"}
    rec = {k: [] for k in ("t", "root", "com", "cop", "tilt", "heel", "toe_tau", "knee", "ap", "corr")}
    c6 = np.zeros(6); emax = 0.0; zmin = 9.0; heel_max = 0.0
    kb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "knL")
    hw = (P["t_bot"][0] + 0.05, P["t_bot"][0] + 0.45)    # 段階 34: 底で止めた最初の 0.4 s（押す前）の足圧中心の振れ（F108）
    cop_hold = []; flesh_f = 0.0
    fl_ids = {g for pr in rb.flesh.values() for g in pr}
    if probe:                      # 段階 36
        jids = {j: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in rb.joints}
        jid2n = {v: k for k, v in jids.items()}
        pr_lim = {j: 0.0 for j in rb.joints}; pr_hit = {}; pr_w = {j: 0.0 for j in rb.joints}
        pr_srv = {j: 0.0 for j in jn}
        n10 = max(1, int(round(0.01 / m.opt.timestep))); v_hist = [d.qvel[0:3].copy()]; g_max = 0.0; g_t = np.nan
        LIM = mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    for k in range(n):
        tt = d.time
        i = min(int(tt / dtp), len(P["t"]) - 2); w = (tt - P["t"][i]) / dtp
        if k % nc == 0:
            mujoco.mj_subtreeVel(m, d)
            xi = d.subtree_com[1][:2] + d.subtree_linvel[1][:2] / om
            xr = (P["com"][i, :2] + vref[i] / om) * (1 - w) + (P["com"][i + 1, :2] + vref[i + 1] / om) * w
            hist.append(xi - xr)
            e = hist[-1 - nds] if len(hist) > nds else np.zeros(2)
            emax = max(emax, float(np.linalg.norm(hist[-1])))
            c_old = corr.copy(); c_new = np.clip(-K * e, -dmax, dmax); k_c = k
        # ずらしを 10 ms かけて直線でつなぐ（段ごとに変えると、深くしゃがんだときに膝・足首のトルクが ±250 N·m で振れた。26.5）
        corr = c_old + (c_new - c_old) * min(1.0, (k - k_c + 1) / nc)
        Sk = P["S"][i] * (1 - w) + P["S"][i + 1] * w
        d.ctrl[act] = Qj[i] * (1 - w) + Qj[i + 1] * w + Sk @ corr
        if Qx is not None:
            d.ctrl[extra_act] = Qx[i] * (1 - w) + Qx[i + 1] * w
        if push:
            d.xfrc_applied[1, :3] = np.r_[push["F"], 0.0] if push["t"] <= tt < push["t"] + push.get("dur", 0.1) else 0.0
        if lig_j:
            for a_, v_, on_ in lig_j:
                ex_ = d.qpos[a_] - on_
                tl = -(lig["k"] * ex_ * ex_ + lig.get("c", 0.0) * max(d.qvel[v_], 0.0)) if ex_ > 0 else 0.0
                d.qfrc_applied[v_] = tl; lig_peak = max(lig_peak, -tl)
        mujoco.mj_step(m, d)
        if probe:
            ne = d.nefc
            if ne:
                sel = np.nonzero(d.efc_type[:ne] == LIM)[0]
                for e_ in sel:
                    j_ = jid2n.get(int(d.efc_id[e_]))
                    if j_ is not None:
                        fv = abs(float(d.efc_force[e_])); pr_lim[j_] = max(pr_lim[j_], fv)
                        if fv > 1.0 and j_ not in pr_hit:
                            pr_hit[j_] = float(d.time)
            for j in rb.joints:
                pr_w[j] = max(pr_w[j], abs(float(d.qvel[rb.va[j]])))
            fa_ = d.actuator_force
            for ii, j in enumerate(jn):
                pr_srv[j] = max(pr_srv[j], abs(float(fa_[act[ii]])))
            v_hist.append(d.qvel[0:3].copy())
            if len(v_hist) > n10:
                a10 = (v_hist[-1] - v_hist[-1 - n10]) / (n10 * m.opt.timestep) + np.array([0, 0, G])
                gg = float(np.linalg.norm(a10)) / G
                if gg > g_max:
                    g_max, g_t = gg, float(d.time)
                if len(v_hist) > 4 * n10:
                    v_hist = v_hist[-n10 - 1:]
        if k % 10 == 0:
            for j in rb.joints:
                lo_, hi_ = rb.lim.get(j, (-np.inf, np.inf)) if j in rb.lim else np.radians(W.RANGES[j[:2]])
                qa_ = d.qpos[rb.qa[j]]; jmar[j] = min(jmar[j], qa_ - lo_, hi_ - qa_)
            kmax_run = max(kmax_run, max(rb.knee_total(d.qpos, sd) for sd in "LR"))
        Rm = d.xmat[1].reshape(3, 3); tilt = D(np.arccos(np.clip(Rm[2, 2], -1, 1)))
        # 上体を傾けるやり方では、計画の傾きからのずれを見る
        bq = P["Q"][i, 3:7]; tilt_p = D(2 * np.arccos(np.clip(abs(bq[0]), -1, 1)))
        tilt_e = abs(tilt - tilt_p); tilt_max = max(tilt_max, tilt_e)
        zmin = min(zmin, d.qpos[2])
        f = d.actuator_force
        sat += m.opt.timestep * np.any(np.abs(f[act]) >= 0.999 * tau_lim)
        knee_peak = max(knee_peak, float(np.abs(f[act][kact]).max())); ank_peak = max(ank_peak, float(np.abs(f[act][[3, 8]]).max()))
        if toe_act:
            tp_ = float(np.abs(f[toe_act]).max()); toe_peak = max(toe_peak, tp_)
            toe_sat += m.opt.timestep * (tp_ >= 0.999 * tau_toe)
        if k % 20 == 0:
            # 足の滑り: 足指の付け根の床の上の点（足の箱の、床に着いている面）の水平の動き
            for sd in slip_sides:      # 段階 35: 片足で立つときは、立つ足だけ（上げた足の動きは滑りではない）
                bid = rb.toe and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"toe{sd}")
                if rb.toe:
                    pm = d.xpos[bid][:2]
                else:
                    pm = (d.site_xpos[rb.site[sd]] + d.xmat[rb.foot[sd]].reshape(3, 3) @ np.array([XM, 0, -W.ANK_H]))[:2]
                key = f"m{sd}"
                if key not in rec:
                    rec[key] = pm.copy()
                slip = max(slip, float(np.linalg.norm(pm - rec[key])))
            # かかとの浮き（かかとの角の高さ）
            hz = max(float((d.site_xpos[rb.site[sd]] + d.xmat[rb.foot[sd]].reshape(3, 3) @ np.array([-W.HEEL, 0, -W.ANK_H]))[2]) for sd in "LR")
            if P["th"][i] < 1e-6:
                heel_max = max(heel_max, hz)
        if k % 20 == 0 and fl_ids:
            for ci in range(d.ncon):
                cc = d.contact[ci]
                if cc.geom1 in fl_ids and cc.geom2 in fl_ids:
                    mujoco.mj_contactForce(m, d, ci, c6); flesh_f = max(flesh_f, float(abs(c6[0])))
        if (record or hw[0] <= tt < hw[1]) and k % 20 == 0:
            F = np.zeros(3); Mo = np.zeros(3)
            for ci in range(d.ncon):
                cc = d.contact[ci]
                if floor not in (cc.geom1, cc.geom2):
                    continue
                mujoco.mj_contactForce(m, d, ci, c6)
                fw = cc.frame.reshape(3, 3).T @ c6[:3]
                if cc.geom1 != floor:
                    fw = -fw
                F += fw; Mo += np.cross(cc.pos, fw)
            cop = np.array([-Mo[1] / F[2], Mo[0] / F[2]]) if F[2] > 1e-3 else np.array([np.nan, np.nan])
            if hw[0] <= tt < hw[1]:
                cop_hold.append(cop[0])
        if record and k % 20 == 0:
            rec["t"].append(tt); rec["root"].append(d.qpos[0:3].copy()); rec["com"].append(d.subtree_com[1].copy())
            rec["cop"].append(cop); rec["tilt"].append(tilt); rec["heel"].append(hz)
            rec["toe_tau"].append(f[toe_act].copy() if toe_act else np.zeros(2))
            rec["knee"].append(rb.knee_total(d.qpos)); rec["ap"].append(d.qpos[rb.qa["apL"]]); rec["corr"].append(corr.copy())
            if record == "geom":       # 絵のための形と、関節ごとのトルク（番外編 16）。計算の結果は変えない
                rec.setdefault("geoms", []).append([[int(m.geom_type[g]), [float(v) for v in m.geom_size[g]], [float(v) for v in d.geom_xpos[g]],
                                                      [float(v) for v in d.geom_xmat[g]]] for g in range(m.ngeom) if m.geom_bodyid[g] > 0])
                rec.setdefault("act", []).append({j: (float(f[act[n]]), float(tau_lim[n]) if np.ndim(tau_lim) else float(tau_lim))
                                                  for n, j in enumerate(jn)})
                rec.setdefault("q", []).append({j: float(D(d.qpos[rb.qa[j]])) for j in rb.joints})
        if tilt_e > 45 or not np.isfinite(d.qpos).all() or d.qpos[2] < P["zmin"] - 0.3:
            fell = True; break
    mujoco.mj_subtreeVel(m, d)
    cend = d.subtree_com[1][:2]
    com_err = float(np.linalg.norm(cend - P["com"][-1, :2])) if not fell else np.inf
    depth_ok = zmin <= P["zmin"] + 0.02
    out = dict(fell=fell, tilt_max=float(tilt_max), com_err=com_err, zmin=float(zmin), plan_zmin=P["zmin"], plan_ok=P["ok"],
               slip=slip, heel_max=heel_max, toe_peak=toe_peak, toe_sat=float(toe_sat), knee_peak=knee_peak, ank_peak=ank_peak,
               sat_s=float(sat), dcm_max=emax, cop_std_hold=float(np.nanstd(cop_hold)) if cop_hold else np.nan, flesh_f=flesh_f,
               knee_max=P.get("knee_max", np.nan), flesh_min=P.get("flesh_min", np.inf),
               lig_peak=lig_peak, knee_run_max=float(D(kmax_run)), jmargin={j: float(D(v)) for j, v in jmar.items()})
    out["ok"] = bool(P["ok"] and not fell and tilt_max < 15 and com_err < 0.05 and depth_ok and slip < 0.02)
    if probe:
        out["probe"] = dict(lim=pr_lim, hit=pr_hit, w=pr_w, srv=pr_srv, g_max=g_max, g_t=g_t, t_end=float(d.time))
    if record:
        out["rec"] = {k: np.array(v) for k, v in rec.items() if k in ("t", "root", "com", "cop", "tilt", "heel", "toe_tau", "knee", "ap", "corr")}
        for k in ("geoms", "act", "q"):
            if k in rec:
                out["rec"][k] = rec[k]
    return out


def make_cfg(foot, dt=5e-4, foot_over=None, knee=None):
    ex = {"arms": {"A": 0.0}}
    if knee:
        ex["knee"] = knee
    if foot:
        ex["foot"] = {**foot, **(foot_over or {})}
    return W.Cfg(extra=ex, dt=dt)


# ---- 試験の組（事前登録 26.2。乱数の種を固定） ----------------------------------------------
def test_items(seed=33, n_ind=48, n_rep=5):
    """試験の組: seed 33（48 体・押し 60）。較正の組: seed 7（16 体・押し 24）"""
    rng = np.random.default_rng(seed)
    ind = [dict(dcx=float(rng.uniform(-0.03, 0.03)), dcy=float(rng.uniform(-0.01, 0.01)), mt=float(rng.uniform(0.9, 1.1)),
                mu=float(rng.uniform(0.5, 1.0)), T_d=float(rng.uniform(0.5, 1.5))) for _ in range(n_ind)]
    pushes = []
    for dn, (dx, dy) in {"fwd": (1, 0), "back": (-1, 0), "lat": (0, 1)}.items():
        for f in (100, 200, 300, 400):
            for r in range(n_rep):
                pushes.append(dict(dir=dn, F=f, dx=dx, dy=dy, ind=int(rng.integers(0, n_ind))))
    return ind, pushes


KS = [0.0, 0.25, 0.5, 1.0]


def k_sel():
    """較正で選んだ足首の戦略の K（tune の前は 1.0）"""
    f = OUTD / "tune.json"
    return json.load(open(f))["K"] if f.exists() else 1.0


def run_item(a):
    """a = (タグ, 設定の名前, 足の上書き, sq の上書き, 個体, 押し, dt, 実行の引数)"""
    tag, cname, fover, sover, ind, push, dt, ekw = a
    fk, sqd, *kx = CONF[cname]
    sq = sq_def(**{**sqd, **(sover or {})})
    if ind and "T_d" in ind:
        sq["T_d"] = ind["T_d"]
    c = make_cfg(FOOTS[fk], dt, fover, kx[0] if kx else None)
    t0 = time.time()
    try:
        P = plan_squat(c, sq)
        pu = None
        if push:
            tb = 0.5 * (P["t_bot"][0] + P["t_bot"][1])
            pu = dict(t=tb, F=[push["dx"] * push["F"], push["dy"] * push["F"]], dur=0.1)
        o = execute_squat(c, sq, P, pert={k: ind[k] for k in ("dcx", "dcy", "mt", "mu")} if ind else None, push=pu, **(ekw or {}))
    except Exception as e:  # noqa: BLE001
        o = dict(ok=False, fell=True, err=str(e))
    o.pop("rec", None)
    return dict(tag=tag, sec=time.time() - t0, **{k: v for k, v in o.items() if not isinstance(v, np.ndarray)})


def pool_map(jobs):
    with Pool(4) as p:
        return p.map(run_item, jobs, chunksize=1)


def test_jobs(label, cname, fover=None, sover=None, ekw=None, cal=False):
    ind, pushes = test_items(7, 16, 2) if cal else test_items()
    ekw = {"K": k_sel(), **(ekw or {})}
    out = []
    for dt in ([EPS_DT[0]] if cal else EPS_DT):
        for i, iv in enumerate(ind):
            out.append(((label, "ind", i, dt), cname, fover, sover, iv, None, dt, ekw))
        for j, pu in enumerate(pushes):
            iv = {**ind[pu["ind"]], "T_d": 1.0}
            out.append(((label, f"push_{pu['dir']}", j, dt), cname, fover, sover, iv, pu, dt, ekw))
    return out


def summarize(rr, cal=False):
    items = {}
    for r in rr:
        items.setdefault(json.dumps(r["tag"][1:3]), {})[str(r["tag"][3])] = r
    mean = {k: float(np.mean([v["ok"] for v in vv.values()])) for k, vv in items.items()}
    ki = [k for k in mean if json.loads(k)[0] == "ind"]; kp = [k for k in mean if json.loads(k)[0] != "ind"]
    agg = lambda key: float(np.nanmean([v.get(key, np.nan) for vv in items.values() for v in vv.values()]))
    out = dict(ind=float(np.mean([mean[k] for k in ki])), push=float(np.mean([mean[k] for k in kp])), items=mean,
               members={str(e): {k: bool(vv[str(e)]["ok"]) for k, vv in items.items() if str(e) in vv} for e in EPS_DT},
               flip=float(np.mean([len({v["ok"] for v in vv.values()}) > 1 for vv in items.values()])),
               sec=float(np.mean([r["sec"] for r in rr])), n_err=sum(1 for r in rr if r.get("err")),
               toe_peak=agg("toe_peak"), toe_sat=agg("toe_sat"), knee_peak=agg("knee_peak"), ank_peak=agg("ank_peak"),
               heel_max=agg("heel_max"), slip=agg("slip"), dcm_max=agg("dcm_max"),
               fails={kk: int(sum(1 for r in rr if not r["ok"] and r.get(kk))) for kk in ("fell",)})
    out["score"] = 0.5 * (out["ind"] + out["push"])
    nf = [r for r in rr if not r.get("fell", True)]
    out["toe_ok_frac"] = float(np.mean([r.get("toe_peak", 0.0) < 0.999 * 60.0 for r in nf])) if nf else float("nan")
    pl = (test_items(7, 16, 2) if cal else test_items())[1]
    for dn in ("fwd", "back", "lat"):
        out[dn] = {str(f): float(np.mean([mean[k] for k in kp if json.loads(k)[0] == f"push_{dn}" and pl[json.loads(k)[1]]["F"] == f]))
                   for f in (100, 200, 300, 400)}
    return out


# ---- 実行の各段 ---------------------------------------------------------------------------
def check():
    """実装の確かめ（回す前に見てよいもの）: 逆運動学の収束・足の向き・名目の 1 本ずつ"""
    for cname, (fk, sqd) in CONF.items():
        sq = sq_def(**sqd); c = make_cfg(FOOTS[fk])
        t0 = time.time(); P = plan_squat(c, sq); tp = time.time() - t0
        ib = int(np.argmin(P["Q"][:, 2])); rb = P["rb"]; q = P["Q"][ib]
        jd = {j: round(float(D(q[rb.qa[j]])), 1) for j in ("hpL", "knL", "apL", "arL") + (("tpL",) if rb.toe else ()) + (("ayL",) if "ayL" in rb.qa else ())}
        print(f"{cname:18s} 計画 ok={P['ok']} ({tp:.1f} s) 底の骨盤 {P['zmin']:.3f}  底の関節角 {jd}", flush=True)


def tune():
    """較正の組（seed 7、16 体＋押し 24、時間の刻み 5e-4 の 1 本）で、足首の戦略の K を 1 つ選ぶ（8 つの設定の点の平均が一番高いもの。同じなら小さい K）"""
    jobs = []
    for K in KS:
        for cname in CONF:
            jobs += test_jobs(f"{cname}|{K}", cname, ekw={"K": K}, cal=True)
    res = pool_map(jobs)
    out = {}; mean = {}
    for K in KS:
        sc = []
        for cname in CONF:
            o = summarize([r for r in res if r["tag"][0] == f"{cname}|{K}"], cal=True)
            out[f"{cname}|{K}"] = {k: o[k] for k in ("ind", "push", "score", "toe_peak", "knee_peak", "slip")}
            sc.append(o["score"])
            print(f"  K {K:4.2f} {cname:18s} 個体 {o['ind']:.3f} 押し {o['push']:.3f} 点 {o['score']:.3f}", flush=True)
        mean[str(K)] = float(np.mean(sc))
        print(f"  K {K:4.2f} 平均の点 {mean[str(K)]:.3f}", flush=True)
    best = max(KS, key=lambda K: (round(mean[str(K)], 9), -K))
    print(f"  選んだ K: {best}")
    json.dump(dict(grid=out, mean=mean, K=best), open(OUTD / "tune.json", "w"), indent=1)


def depth_scan():
    """名目のロボット（個体差なし）で、底の高さを 1 cm ずつ下げる。計画（運動学）と、実行（動力学）"""
    jobs = []
    for cname in ("R-flat@65", "T-flat@65", "A-flat@65", "R-lean@45", "T-hu@45", "A-hu@45"):
        for zb in np.round(np.arange(0.80, 0.299, -0.01), 2):
            for dt in EPS_DT:
                jobs.append(((cname, float(zb), dt), cname, None, {"z_b": float(zb)}, None, None, dt, {"K": k_sel()}))
    res = pool_map(jobs)
    out = {}
    for cname in sorted({r["tag"][0] for r in res}):
        rr = sorted([r for r in res if r["tag"][0] == cname], key=lambda r: -r["tag"][1])
        kin = [r["tag"][1] for r in rr if r.get("plan_ok")]
        dyn = {str(dt): [r["tag"][1] for r in rr if r["ok"] and r["tag"][2] == dt] for dt in EPS_DT}
        # 一番深く届いた底（そこまで連続して届いたもの）
        def deepest(lst, allz):
            best = None
            for z in allz:
                if z in lst:
                    best = z
                else:
                    break
            return best
        allz = sorted({r["tag"][1] for r in rr}, reverse=True)
        out[cname] = dict(kin=deepest(kin, allz), dyn={k: deepest(v, allz) for k, v in dyn.items()},
                          rows=[{k: r.get(k) for k in ("tag", "ok", "plan_ok", "fell", "zmin", "tilt_max", "com_err", "slip", "heel_max", "toe_peak", "knee_peak", "sat_s")} for r in rr])
        print(f"  {cname:12s} 運動学で届く底 {out[cname]['kin']}  動力学で届く底 {out[cname]['dyn']}", flush=True)
    json.dump(out, open(OUTD / "depth.json", "w"), indent=1)


def test():
    jobs = []
    for cname in CONF:
        jobs += test_jobs(cname, cname)
    res = pool_map(jobs)
    out = {}
    for cname in CONF:
        out[cname] = summarize([r for r in res if r["tag"][0] == cname])
        o = out[cname]
        print(f"  {cname:18s} 個体 {o['ind']:.3f}  押し {o['push']:.3f}  点 {o['score']:.3f}  入れ替わり {o['flip']:.3f}  足指のピーク {o['toe_peak']:.1f} N·m  1 本 {o['sec']:.1f} s  エラー {o['n_err']}", flush=True)
    json.dump(out, open(OUTD / "test.json", "w"), indent=1)


def best_deep():
    t = json.load(open(OUTD / "test.json"))
    return max(("T-hu@45", "A-hu@45"), key=lambda k: t[k]["score"])


def sys_runs():
    bl = best_deep(); fk, sqd = CONF[bl]
    print(f"  系統を見る設定: {bl}")
    jobs = []
    jobs += test_jobs("tau_toe250", bl, {"tau_toe": 250.0})
    jobs += test_jobs("tau_toe30", bl, {"tau_toe": 30.0})
    jobs += test_jobs("kp_toe×1/3", bl, {"kp_toe": 1e3})
    jobs += test_jobs("kp_toe×3", bl, {"kp_toe": 9e3})
    jobs += test_jobs("th-10", bl, None, {"th": sqd["th"] - 10})
    jobs += test_jobs("th+10", bl, None, {"th": sqd["th"] + 10})
    jobs += test_jobs("x_toe-2cm", bl, None, {"x_toe": X_TOE - 0.02})
    jobs += test_jobs("x_toe+2cm", bl, None, {"x_toe": X_TOE + 0.02})
    jobs += test_jobs("d_s20", bl, None, None, {"d_s": 0.02})
    jobs += test_jobs("R-lean_d_s20", "R-lean@45", None, None, {"d_s": 0.02})
    jobs += test_jobs("K×2", bl, None, None, {"K": 2 * k_sel()} if k_sel() > 0 else {"K": 0.25})
    res = pool_map(jobs)
    out = dict(best=bl)
    for lab in sorted({r["tag"][0] for r in res}):
        out[lab] = summarize([r for r in res if r["tag"][0] == lab])
        print(f"  {lab:14s} 個体 {out[lab]['ind']:.3f}  押し {out[lab]['push']:.3f}  点 {out[lab]['score']:.3f}  足指 {out[lab]['toe_peak']:.1f}", flush=True)
    json.dump(out, open(OUTD / "sys.json", "w"), indent=1)


# ---- 判定（項目のブートストラップ） --------------------------------------------------------
def boot_diff(a, b, key=None, n=4000, seed=1):
    """対の差 b − a（同じ項目どうし）。個体と押しを別々にブートストラップ"""
    rng = np.random.default_rng(seed)
    ki = sorted(k for k in a["items"] if json.loads(k)[0] == "ind")
    kp = sorted(k for k in a["items"] if json.loads(k)[0] != "ind" and (key is None or json.loads(k)[0] in key))
    di = np.array([b["items"][k] - a["items"][k] for k in ki]); dp = np.array([b["items"][k] - a["items"][k] for k in kp])
    est = dict(ind=di.mean(), push=dp.mean(), score=0.5 * (di.mean() + dp.mean()))
    bs = {"ind": [], "push": [], "score": []}
    for _ in range(n):
        x = di[rng.integers(0, len(di), len(di))].mean(); y = dp[rng.integers(0, len(dp), len(dp))].mean()
        bs["ind"].append(x); bs["push"].append(y); bs["score"].append(0.5 * (x + y))
    return {k: (float(est[k]), float(np.std(bs[k]))) for k in est}


def member_diff(a, b, eps, key=None, n=4000, seed=2):
    """アンサンブルの 1 本（時間の刻み eps）だけでの点の差と、その SE（26.4 の計算の誤差の決まり）。key があれば押しのその方向だけ"""
    e = str(eps); rng = np.random.default_rng(seed)
    ki = sorted(k for k in a["members"][e] if json.loads(k)[0] == "ind")
    kp = sorted(k for k in a["members"][e] if json.loads(k)[0] != "ind" and (key is None or json.loads(k)[0] in key))
    di = np.array([b["members"][e][k] - a["members"][e][k] for k in ki], float); dp = np.array([b["members"][e][k] - a["members"][e][k] for k in kp], float)
    if key is not None:
        est = dp.mean(); bs = [dp[rng.integers(0, len(dp), len(dp))].mean() for _ in range(n)]
    else:
        est = 0.5 * (di.mean() + dp.mean())
        bs = [0.5 * (di[rng.integers(0, len(di), len(di))].mean() + dp[rng.integers(0, len(dp), len(dp))].mean()) for _ in range(n)]
    return float(est), float(np.std(bs))


def downgrade(a, b, key=None):
    (d1, s1), (d2, s2) = member_diff(a, b, EPS_DT[0], key), member_diff(a, b, EPS_DT[1], key)
    return d1, d2, abs(d1 - d2) > 2 * np.hypot(s1, s2)


def summary():
    if (OUTD / "depth.json").exists():
        dd = json.load(open(OUTD / "depth.json"))
        print("=== 届く一番深い底（骨盤の高さ、足首から m） ===")
        for k, v in dd.items():
            print(f"  {k:12s} 運動学 {v['kin']}  動力学 {v['dyn']}")
    if not (OUTD / "test.json").exists():
        return
    t = json.load(open(OUTD / "test.json"))
    print("=== 試験（個体 48、押し 60、アンサンブル 2 本の平均） ===")
    for k, o in t.items():
        print(f"  {k:18s} 個体 {o['ind']:.3f}  押し {o['push']:.3f}  点 {o['score']:.3f}  入れ替わり {o['flip']:.3f}  "
              f"前 {o['fwd']}  後ろ {o['back']}  横 {o['lat']}  足指 {o['toe_peak']:.1f} N·m（上限で {o['toe_sat']:.3f} s）  膝 {o['knee_peak']:.0f}  かかと {o['heel_max']*1000:.1f} mm")
    pairs = [("R-flat@65", "T-flat@65"), ("R-flat@65", "A-flat@65"), ("T-hu@45", "A-hu@45"), ("R-lean@45", "T-hu@45"), ("R-lean@45", "A-hu@45"),
             ("T-hu-wide@45", "A-hu-wide-out@45"), ("T-hu@45", "T-hu-wide@45")]
    print("=== 対の差（b − a）: 個体 / 押し / 点  [2 本それぞれの点の差] ===")
    for a, b in pairs:
        r = boot_diff(t[a], t[b])
        d1, d2, dg = downgrade(t[a], t[b])
        print(f"  {b} − {a}: {r['ind'][0]:+.3f}±{r['ind'][1]:.3f} / {r['push'][0]:+.3f}±{r['push'][1]:.3f} / {r['score'][0]:+.3f}±{r['score'][1]:.3f}  [{d1:+.3f} / {d2:+.3f}{' 格下げ' if dg else ''}]")
    for a, b, ks in (("T-hu-wide@45", "A-hu-wide-out@45", ("push_fwd", "push_back")), ("T-hu-wide@45", "A-hu-wide-out@45", ("push_lat",)),
                     ("R-lean@45", "T-hu@45", ("push_back",)), ("R-lean@45", "T-hu@45", ("push_fwd",)), ("T-hu@45", "T-hu-wide@45", ("push_lat",))):
        r = boot_diff(t[a], t[b], key=ks)
        d1, d2, dg = downgrade(t[a], t[b], ks)
        print(f"  {'+'.join(ks)} だけ {b} − {a}: {r['push'][0]:+.3f}±{r['push'][1]:.3f}  [{d1:+.3f} / {d2:+.3f}{' 格下げ' if dg else ''}]")
    # H3: 倒れなかった項目のうち、足指のトルクの最大が 60 N·m 未満の割合
    for k in ("T-hu@45", "A-hu@45"):
        if "toe_ok_frac" in t[k]:
            print(f"  {k}: 倒れなかった項目で足指 < 60 N·m の割合 {t[k]['toe_ok_frac']:.3f}")
    if (OUTD / "sys.json").exists():
        s = json.load(open(OUTD / "sys.json")); bl = s["best"]
        print(f"=== 系統（{bl} を基準に） ===")
        for k, o in s.items():
            if k in ("best",):
                continue
            base = t["R-lean@45"] if k.startswith("R-lean") else t[bl]
            r = boot_diff(base, o)
            print(f"  {k:14s} 個体 {o['ind']:.3f}  押し {o['push']:.3f}  点の差 {r['score'][0]:+.3f}±{r['score'][1]:.3f}  足指 {o['toe_peak']:.1f} N·m 上限で {o['toe_sat']:.3f} s")


def figure():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    # (a) 時間の記録: 名目の 3 つのやり方
    for cname, col in (("A-flat@65", "C0"), ("R-lean@45", "C2"), ("A-hu@45", "C3")):
        fk, sqd = CONF[cname]; sq = sq_def(**sqd); c = make_cfg(FOOTS[fk])
        P = plan_squat(c, sq); o = execute_squat(c, sq, P, record=True, K=k_sel()); r = o["rec"]
        ax[0, 0].plot(r["t"], r["root"][:, 2], col, label=cname)
        ax[0, 1].plot(r["t"], r["cop"][:, 0], col, label=f"{cname} CoP"); ax[0, 1].plot(r["t"], r["com"][:, 0], col, ls=":", lw=1)
        ax[0, 2].plot(r["t"], D(r["knee"]), col, label=f"{cname} knee"); ax[0, 2].plot(r["t"], D(r["ap"]), col, ls="--", lw=1)
    ax[0, 0].set_ylabel("m"); ax[0, 0].set_title("(a) pelvis height above floor (nominal robot)"); ax[0, 0].legend(fontsize=7)
    ax[0, 1].axhline(XM, color="k", lw=0.5); ax[0, 1].axhline(W.TOE, color="k", lw=0.5); ax[0, 1].axhline(-W.HEEL, color="k", lw=0.5)
    ax[0, 1].set_title("(b) CoP x (solid), CoM x (dotted); lines: heel / MTP / toe tip", fontsize=9); ax[0, 1].legend(fontsize=7)
    ax[0, 2].set_title("(c) knee (solid), ankle pitch (dashed) [deg]"); ax[0, 2].legend(fontsize=7)
    for a_ in ax[0]:
        a_.set_xlabel("t [s]")
    if (OUTD / "depth.json").exists():
        dd = json.load(open(OUTD / "depth.json"))
        names = list(dd)
        kin = [Z_TOP - (dd[k]["kin"] or Z_TOP) for k in names]
        dyn = [np.mean([Z_TOP - (v or Z_TOP) for v in dd[k]["dyn"].values()]) for k in names]
        x = np.arange(len(names))
        ax[1, 0].bar(x - 0.2, kin, 0.4, label="kinematic (IK feasible)"); ax[1, 0].bar(x + 0.2, dyn, 0.4, label="dynamic (success, mean of 2 dt)")
        ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels([n.split("@")[0] for n in names], rotation=30, fontsize=8)
        ax[1, 0].set_ylabel("squat depth from 0.85 m [m]"); ax[1, 0].set_title("(d) deepest reachable bottom (nominal)"); ax[1, 0].legend(fontsize=7)
    if (OUTD / "test.json").exists():
        t = json.load(open(OUTD / "test.json")); names = list(t); x = np.arange(len(names))
        ax[1, 1].bar(x - 0.2, [t[k]["ind"] for k in names], 0.4, label="48 individuals")
        ax[1, 1].bar(x + 0.2, [t[k]["push"] for k in names], 0.4, label="60 pushes at bottom")
        ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels([n.replace("@", "\n@") for n in names], rotation=0, fontsize=6)
        ax[1, 1].set_ylim(0, 1.05); ax[1, 1].set_title("(e) held-out success rate (K=0.5, 2-dt ensemble)"); ax[1, 1].legend(fontsize=7)
        for k, mk in (("R-lean@45", "o"), ("T-hu@45", "s"), ("A-hu@45", "^"), ("A-hu-wide-out@45", "D")):
            for dn, ls in (("fwd", "-"), ("back", "--"), ("lat", ":")):
                ax[1, 2].plot([100, 200, 300, 400], [t[k][dn][str(f)] for f in (100, 200, 300, 400)], marker=mk, ls=ls, label=f"{k.split('@')[0]} {dn}")
        ax[1, 2].set_xlabel("push force [N] (0.1 s)"); ax[1, 2].set_title("(f) push at deep bottom (0.45 m)"); ax[1, 2].legend(fontsize=5, ncol=2)
    fig.tight_layout()
    out = FIG / "field" / "field33_squat.png"; fig.savefig(out, dpi=130); print(f"  図: {out}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": check, "tune": tune, "depth": depth_scan, "test": test, "sys": sys_runs, "summary": summary, "figure": figure}[cmd]()
    print(f"[{time.time() - T0:.0f} s]")
