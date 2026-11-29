"""番外編 10: 長さの違う 2 本の武器を両手で振る負荷（アギト トリニティフォーム、docs/29）.

右手にフレイムセイバー（約 0.91 m、柄の端を握る）、左手にストームハルバード（約 1.65 m、両端に刃、真ん中を握る）。
腕は片側 8 自由度（肩 sy・se・sr、肘 el、前腕 pr、手首 wf・wd）。MuJoCo の逆動力学で関節のトルクと、
足（床）に要る力・モーメントを出す。胴体を固定する場合（判定の主）と、胴体が縦の軸まわりに回れる場合（trunk）。

実行: python bangai10_trinity.py [photo|check|tmin|pair|trunk|ambac|errors|sys|figure|all]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

os.environ.setdefault("MUJOCO_GL", "disable")
import mujoco  # noqa: E402

import bangai03_axel_arms as A  # noqa: E402
from common import DATA, ROOT  # noqa: E402

OUT = ROOT / "figures" / "field"
OUT.mkdir(parents=True, exist_ok=True)
DD = DATA / "bangai10"
DD.mkdir(parents=True, exist_ok=True)
D = np.radians
G = 9.81

# ---------------------------------------------------------------- 29.1 武器（写真からの推定、事前登録）
PHOTO = dict(
    img_px=(2576, 1932),
    saber_grip_px=60.0, saber_len_px=1710.0,
    halb_shaft_px=70.0, halb_shaft_len_px=1960.0, halb_blade_visible_px=376.0,
    grip_cm=3.2, grip_cm_sd=0.4, halb_shaft_cm=3.4, meas_frac=0.03,
    blade_m=0.35, blade_m_halfrange=0.10,
)
MASS = dict(prop=dict(saber=(0.6, 0.4, 0.9), halb=(1.2, 0.8, 1.8)),
            real=dict(saber=(1.3, 1.1, 1.6), halb=(3.0, 2.3, 3.8)),
            # 事後（29.12）: アルミの刃・アルミのパイプの柄で作った場合（ユーザーの提案、2026-11-30。重さは公表されていない）
            alu=dict(saber=(0.85, 0.7, 1.0), halb=(1.65, 1.4, 1.9)))


def photo_dims():
    p = PHOTO
    s_scale = p["saber_grip_px"] / p["grip_cm"]            # px/cm
    h_scale = p["halb_shaft_px"] / p["halb_shaft_cm"]
    Ls = p["saber_len_px"] / s_scale / 100
    shaft = p["halb_shaft_len_px"] / h_scale / 100
    Lh = shaft + 2 * p["blade_m"]
    rel = np.hypot(p["grip_cm_sd"] / p["grip_cm"], p["meas_frac"])
    dLh = np.hypot(shaft * rel, 2 * p["blade_m_halfrange"])
    return dict(L_saber=Ls, dL_saber=Ls * rel, shaft=shaft, dshaft=shaft * rel, L_halb=Lh, dL_halb=dLh,
                blade_visible_m=p["halb_blade_visible_px"] / h_scale / 100, ratio=Lh / Ls,
                rel_scale_err=rel, bracket_ratio=1.1)


def nominal_params(mass_case="prop"):
    d = photo_dims()
    return dict(H=1.70, M=65.0, suit=5.0, arm_armor=0.0, str_scale=1.0,
                L_s=d["L_saber"], m_s=MASS[mass_case]["saber"][0], fs=(0.25, 0.25, 0.50),
                L_h=d["L_halb"], m_h=MASS[mass_case]["halb"][0], fb_h=0.21, fh=0.50, grip_off_h=0.0,
                mu=0.6, stance=0.40, K=500.0, zeta=0.7, hill=False, wrist180=False, sy_scale=1.0, fa_scale=1.0)


def sample_params(rng, mass_case="prop"):
    """統計の誤差（29.5）: 寸法・質量・配分・体格・筋力."""
    p = nominal_params(mass_case)
    d = photo_dims()
    k = rng.normal(1.0, PHOTO["grip_cm_sd"] / PHOTO["grip_cm"])          # 握りの太さの基準（両方の武器で同じ向き）
    p["L_s"] = d["L_saber"] * k * rng.normal(1, PHOTO["meas_frac"])
    p["L_h"] = d["shaft"] * k * rng.normal(1, PHOTO["meas_frac"]) + 2 * rng.uniform(0.25, 0.45)
    p["m_s"] = rng.uniform(*MASS[mass_case]["saber"][1:])
    p["m_h"] = rng.uniform(*MASS[mass_case]["halb"][1:])
    g, gd = 0.25 + rng.uniform(-0.1, 0.1), 0.25 + rng.uniform(-0.1, 0.1)
    p["fs"] = (g, gd, 1 - g - gd)
    p["fh"] = 0.5 + rng.uniform(-0.1, 0.1)
    p["H"] = rng.uniform(1.65, 1.75)
    p["M"] = rng.uniform(60.0, 70.0)
    p["str_scale"] = max(0.5, rng.normal(1.0, 0.2))
    return p


def weapon_points(kind, L, m, frac, grip_off=0.0, fb=0.21, n=80):
    """武器の軸（手の局所 +x）に沿った点の質量. 原点は握りの中心."""
    u = (np.arange(n) + 0.5) / n
    w = np.zeros(n)
    if kind == "saber":
        g, gd, b = frac
        seg = [(0.0, 0.24, g), (0.24, 0.33, gd), (0.33, 1.0, b)]
        x0 = -0.12 * L
    else:   # halb: 両端の刃 fb ずつ、柄は fh=frac
        fh = frac
        seg = [(0.0, fb, (1 - fh) / 2), (fb, 1 - fb, fh), (1 - fb, 1.0, (1 - fh) / 2)]
        x0 = -0.5 * L + grip_off
    for a, b_, f in seg:
        sel = (u >= a) & (u < b_)
        w[sel] = f / sel.sum()
    x = x0 + u * L
    return x, w * m


def weapon_inertial(kind, p):
    if kind == "saber":
        x, mm = weapon_points("saber", p["L_s"], p["m_s"], p["fs"])
    else:
        x, mm = weapon_points("halb", p["L_h"], p["m_h"], p["fh"], p["grip_off_h"], p["fb_h"])
    m = mm.sum()
    xc = (x * mm).sum() / m
    r2 = 0.03 ** 2
    Ixx = m * r2
    Iyy = Izz = (mm * (x - xc) ** 2).sum() + m * r2 / 2
    return dict(m=m, xc=xc, I=(Ixx, Iyy, Izz), tip=x[-1] + 0.5 * (x[1] - x[0]),
                tail=x[0] - 0.5 * (x[1] - x[0]), I_grip=(mm * x ** 2).sum())


# ---------------------------------------------------------------- 29.2 体と腕
JN = ["sy", "se", "sr", "el", "pr", "wf", "wd"]   # wd: 正が尺屈（両腕とも）。sy: 上から見て反時計回りが正


def body_params(p):
    B = A.load_body(A.REF["body"], p["H"], p["M"], 0.0, dI_frac=0.0)
    return B


def build_xml(p, trunk="fixed", weapons=("R", "L")):
    """trunk='fixed': 体を自由な関節で床の中心に置き、qfrc_inverse の最初の 6 つが床からの力・モーメント.
    trunk='yaw': 腰から上が縦の軸まわりに回れる（下半身は世界に固定）."""
    B = body_params(p)
    S = B["seg"]
    hipH = B["hipH"]
    zc7 = B["H"] - S["head"]["len"] - hipH      # 腰の関節の中心から
    zsh = zc7 - B["sh_below"]
    mt, mh = S["trunk"]["mass"] + p["suit"], S["head"]["mass"]
    Lt, Lh = S["trunk"]["len"], S["head"]["len"]
    ct = zc7 - S["trunk"]["com"] * Lt
    ch = zc7 + (1 - S["head"]["com"]) * Lh

    def diag(seg, m=None):
        L, r = seg["len"], seg["r"]
        m = seg["mass"] if m is None else m
        return np.array([m * (r[1] * L) ** 2, m * (r[0] * L) ** 2, m * (r[2] * L) ** 2])
    zt = (mt * ct + mh * ch) / (mt + mh)
    It = diag(S["trunk"], mt) + diag(S["head"]) + np.array([1, 1, 0]) * (mt * (ct - zt) ** 2 + mh * (ch - zt) ** 2)
    ml = 2 * (S["thigh"]["mass"] + S["shank"]["mass"] + S["foot"]["mass"])
    zl = hipH * 0.55
    wsh = B["wsh"]
    arms = []
    for side, sg in (("L", 1), ("R", -1)):
        ua, fa, hd = S["upperarm"], S["forearm"], S["hand"]
        fam = fa["mass"] + p["arm_armor"]
        fa_in = dict(fa, mass=fam)
        grip = 0.42 * hd["len"]
        wtxt = ""
        if side in weapons:
            kind = "saber" if side == "R" else "halb"
            w = weapon_inertial(kind, p)
            wtxt = (f'<body name="wp{side}" pos="0 0 {-grip:.5f}"><inertial pos="{w["xc"]:.5f} 0 0" mass="{w["m"]:.5f}" '
                    f'diaginertia="{w["I"][0]:.6e} {w["I"][1]:.6e} {w["I"][2]:.6e}"/>'
                    f'<site name="tip{side}" pos="{w["tip"]:.5f} 0 0"/><site name="tail{side}" pos="{w["tail"]:.5f} 0 0"/></body>')
        arms.append(f"""
      <body name="ua{side}" pos="0 {sg * wsh:.5f} {zsh:.5f}">
        <joint name="sy{side}" type="hinge" axis="0 0 1"/>
        <joint name="se{side}" type="hinge" axis="0 -1 0"/>
        <joint name="sr{side}" type="hinge" axis="0 0 1"/>
        {A._inertial(ua, 0.0)}
        <body name="fa{side}" pos="0 0 {-ua['len']:.5f}">
          <joint name="el{side}" type="hinge" axis="0 -1 0"/>
          <joint name="pr{side}" type="hinge" axis="0 0 1"/>
          {A._inertial(fa_in, 0.0)}
          <body name="hd{side}" pos="0 0 {-fa['len']:.5f}">
            <joint name="wf{side}" type="hinge" axis="1 0 0"/>
            <joint name="wd{side}" type="hinge" axis="0 1 0"/>
            {A._inertial(hd, 0.0)}
            <site name="grip{side}" pos="0 0 {-grip:.5f}"/>
            {wtxt}
          </body>
        </body>
      </body>""")
    upper = f"""
      <inertial pos="0 0 {zt:.6f}" mass="{mt + mh:.6f}" diaginertia="{It[0]:.6e} {It[1]:.6e} {It[2]:.6e}"/>
      {''.join(arms)}"""
    if trunk == "fixed":
        # 床の中心に原点。脚の質量も同じ剛体に（止まっているので重さだけ効く）
        mtot = mt + mh + ml
        zc = ((mt + mh) * (zt + hipH) + ml * zl) / mtot
        wb = f"""
    <body name="base" pos="0 0 0">
      <freejoint name="root"/>
      <inertial pos="0 0 {zc:.6f}" mass="{mtot:.6f}" diaginertia="5 5 1"/>
      <body name="up" pos="0 0 {hipH:.5f}">{''.join(arms)}</body>
    </body>"""
    else:
        wb = f"""
    <body name="up" pos="0 0 {hipH:.5f}">
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      {upper}
    </body>"""
    xml = f"""<mujoco model="trinity">
  <option timestep="0.001" gravity="0 0 {-G}"/>
  <compiler angle="radian"/>
  <worldbody>{wb}
  </worldbody>
</mujoco>"""
    info = dict(B=B, W=(B["M"] + p["suit"] + 2 * p["arm_armor"] + (p["m_s"] if "R" in weapons else 0)
                        + (p["m_h"] if "L" in weapons else 0)) * G, hipH=hipH, zsh=zsh, wsh=wsh)
    return xml, info


# ---------------------------------------------------------------- 29.5 上限
TQ_PER_KG = dict(flex=1.14, ext=1.23, er=0.56, ir=0.72, elf=50.8 / 74.2, ele=49.85 / 74.2)
TQ_ABS = dict(sup=12.0, pron=9.0, wflex=12.2, wext=7.1, rad=11.0, uln=9.5)
ROMD = dict(se=(-60, 168.8), el=(0, 144.6), sr_ir=70, sr_er=90, pron=80, sup=85, wflex=80, wext=70, rad=20, uln=35)


def limits(p, side):
    """関節ごとの (正の向きの上限, 負の向きの上限) [N·m]. 正負は MuJoCo の関節の向き."""
    M, s = p["M"], p["str_scale"]
    sh = lambda k: TQ_PER_KG[k] * M * s  # noqa: E731
    # sy: 右腕は正（反時計回り）が水平内転、左腕は正が水平外転。内転=屈曲の値、外転=伸展の値（代用）
    hadd, habd = sh("flex") * p["sy_scale"], sh("ext") * p["sy_scale"]
    sy = (hadd, habd) if side == "R" else (habd, hadd)
    se = (sh("flex") * p["sy_scale"], sh("ext") * p["sy_scale"])
    sr = (sh("ir"), sh("er")) if side == "R" else (sh("er"), sh("ir"))
    el = (sh("elf"), sh("ele"))
    f = p["fa_scale"] * s
    pr = (TQ_ABS["pron"] * f, TQ_ABS["sup"] * f) if side == "R" else (TQ_ABS["sup"] * f, TQ_ABS["pron"] * f)
    wf = (TQ_ABS["wflex"] * f, TQ_ABS["wext"] * f) if side == "R" else (TQ_ABS["wext"] * f, TQ_ABS["wflex"] * f)
    wd = (TQ_ABS["uln"] * f, TQ_ABS["rad"] * f)
    return dict(sy=sy, se=se, sr=sr, el=el, pr=pr, wf=wf, wd=wd)


def hill(omega, wmax=12.0):
    """速さで筋力が落ちる割合（系統誤差用、求心性）. 60°/s で 1 に規格化."""
    def f(w):
        w = np.clip(w, 0, 0.95 * wmax)
        return (1 - w / wmax) / (1 + w / (0.25 * wmax))
    return f(np.abs(omega)) / f(D(60))


# ---------------------------------------------------------------- 29.3 動き
def minjerk(t, t0, T):
    tau = np.clip((t - t0) / T, 0, 1)
    inside = ((t >= t0) & (t <= t0 + T)).astype(float)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    sd = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / T * inside
    sdd = (60 * tau - 180 * tau**2 + 120 * tau**3) / T**2 * inside
    return s, sd, sdd


def arm_plan(motion, side, mirror=False, k=1.0):
    """関節の (始め, 終わり) [rad]. mirror: B の左腕（時計回り）. k: 振りの大きさの倍率（中点まわり）."""
    q0 = dict(sy=0.0, se=0.0, sr=0.0, el=D(20), pr=0.0, wf=0.0, wd=0.0)
    q1 = dict(q0)
    if motion in ("A", "B"):
        ccw = not mirror
        # 親指（武器の +x）を振りの後ろ側へ: sr 30° と前腕 60° で 90° 回す（向きは check で確かめる）
        rot = -1.0 if ccw else 1.0
        for q in (q0, q1):
            q["se"] = D(90)
            q["sr"] = rot * D(30)
            q["pr"] = rot * D(60)
        if side == "R":
            a0, a1 = -80, 40
        else:
            a0, a1 = (-40, 80) if ccw else (80, -40)
        mid, half = (a0 + a1) / 2, (a1 - a0) / 2 * k
        q0["sy"], q1["sy"] = D(mid - half), D(mid + half)
        q0["wd"], q1["wd"] = -D(20) * k + D(7.5) * (1 - k), D(35) * k + D(7.5) * (1 - k)
    elif motion == "C":
        q0["se"], q1["se"] = D(160), D(20)
        q0["wd"], q1["wd"] = -D(20), D(35)
    return q0, q1


def trajectory(motion, side, T, t, mirror=False, k=1.0, delay=0.0, snap=0.3, snap_amp=1.0):
    q0, q1 = arm_plan(motion, side, mirror, k)
    if snap_amp != 1.0:      # 事後（29.6）: 手首のスナップの大きさ。0 なら手首は振りの間ずっと始めの角度の中点
        mwd = 0.5 * (q0["wd"] + q1["wd"])
        q0["wd"], q1["wd"] = mwd + (q0["wd"] - mwd) * snap_amp, mwd + (q1["wd"] - mwd) * snap_amp
    q, qd, qdd = {}, {}, {}
    for j in JN:
        if j == "wd":
            s, sd, sdd = minjerk(t, delay + snap * T, (1 - snap) * T)
        else:
            s, sd, sdd = minjerk(t, delay, T)
        dq = q1[j] - q0[j]
        q[j], qd[j], qdd[j] = q0[j] + dq * s, dq * sd, dq * sdd
    return q, qd, qdd


class Sim:
    def __init__(self, p, trunk="fixed", weapons=("R", "L")):
        self.p = p
        xml, self.info = build_xml(p, trunk, weapons)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.trunk = trunk
        self.adr = {}
        for side in "LR":
            for j in JN:
                jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j + side)
                self.adr[j + side] = (self.m.jnt_qposadr[jid], self.m.jnt_dofadr[jid])
        self.sites = {nm: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, nm)
                      for nm in ("tipR", "tailR", "tipL", "tailL", "gripR", "gripL")}

    def set_state(self, qs, i, base=None):
        d = self.d
        d.qpos[:] = 0
        d.qvel[:] = 0
        d.qacc[:] = 0
        if self.trunk == "fixed":
            d.qpos[3] = 1.0
        for side, (q, qd, qdd) in qs.items():
            for j in JN:
                a, v = self.adr[j + side]
                d.qpos[a], d.qvel[v], d.qacc[v] = q[j][i], qd[j][i], qdd[j][i]
        if base is not None:
            d.qpos[0], d.qvel[0], d.qacc[0] = base

    def inverse(self, qs, t, sides=("R", "L")):
        """胴体を固定. 関節のトルク・床の力とモーメント（床の中心まわり）・切っ先の位置."""
        n = len(t)
        tau = {s + j: np.zeros(n) for s in "LR" for j in JN}
        F = np.zeros((n, 3))
        Mo = np.zeros((n, 3))
        tips = {nm: np.zeros((n, 3)) for nm in self.sites}
        for i in range(n):
            self.set_state(qs, i)
            mujoco.mj_inverse(self.m, self.d)
            f = self.d.qfrc_inverse
            for side in "LR":
                for j in JN:
                    tau[side + j][i] = f[self.adr[j + side][1]]
            F[i], Mo[i] = f[0:3], f[3:6]
            for nm, sid in self.sites.items():
                tips[nm][i] = self.d.site_xpos[sid]
        return dict(tau=tau, F=F, M=Mo, tips=tips)


TPAD = 0.15
DT = 0.002


def tgrid(T, dt=DT, tail=TPAD):
    return np.arange(-TPAD, T + tail + 1e-9, dt)


def plans(motion, T, t, sides=("R", "L"), k=1.0, delay=0.0, snap_amp=1.0):
    qs = {}
    for side in sides:
        mirror = (motion == "B" and side == "L")
        if side == "L":
            qs["L"] = trajectory(motion, "L", T, t, mirror, k, delay, snap_amp=snap_amp)
        else:
            qs["R"] = trajectory(motion, "R", T, t, mirror, snap_amp=snap_amp)
    # 動かさない腕は体の横に下げて武器を前に向けて持つ（静止）
    for side in "LR":
        if side not in qs:
            z = np.zeros_like(t)
            qs[side] = ({j: z + (D(20) if j == "el" else 0.0) for j in JN}, {j: z for j in JN}, {j: z for j in JN})
    return qs


def evaluate(p, motion, T, sides=("R", "L"), dt=DT, sim=None, k=1.0, delay=0.0):
    """判定（29.3）の中身. ratio: 関節のトルク / 上限 の最大（腕ごと）、足のモーメント・CoP."""
    sim = sim or Sim(p, "fixed", weapons=("R", "L"))
    t = tgrid(T + max(delay, 0), dt)
    qs = plans(motion, T, t, sides, k, delay, p.get("snap_amp", 1.0))
    r = sim.inverse(qs, t)
    out = dict(T=T)
    worst = {}
    for side in "LR":
        lim = limits(p, side)
        wr, wj = 0.0, None
        for j in JN:
            tq = r["tau"][side + j]
            pos, neg = lim[j]
            if p.get("hill"):
                h = hill(qs[side][1][j])
                pos, neg = pos * h, neg * h
            ratio = np.maximum(tq / pos, -tq / neg)
            mx = float(ratio.max())
            if mx > wr:
                wr, wj = mx, j
        worst[side] = (wr, wj)
    out["ratio"] = {s: worst[s][0] for s in "LR"}
    out["limit_joint"] = {s: worst[s][1] for s in "LR"}
    Fz = r["F"][:, 2]
    W = Fz.mean()
    M = r["M"]
    out["Mz_max"] = float(np.abs(M[:, 2]).max())
    st = p["stance"] / 2
    W0 = sim.info["W"]
    out["Mcap"] = p["mu"] * W0 * (st + 0.08)
    xcop = -M[:, 1] / Fz
    ycop = M[:, 0] / Fz
    out["cop_x"] = (float(xcop.min()), float(xcop.max()))
    out["cop_y"] = (float(ycop.min()), float(ycop.max()))
    ok_cop = (xcop.min() >= -0.08) and (xcop.max() <= 0.18) and (np.abs(ycop).max() <= st + 0.05)
    out["ok_cop"] = bool(ok_cop)
    tipv = {}
    for nm in ("tipR", "tipL", "tailL"):
        v = np.gradient(r["tips"][nm], dt, axis=0)
        tipv[nm] = float(np.linalg.norm(v, axis=1).max())
    out["tip_speed"] = tipv
    active = [s for s in sides]
    out["ok_arms"] = all(out["ratio"][s] <= 1.0 for s in active)
    out["ok"] = bool(out["ok_arms"] and out["Mz_max"] <= out["Mcap"] and ok_cop)
    out["W"] = float(W)
    out["_r"] = r
    out["_t"] = t
    out["_qs"] = qs
    return out


def rom_check(motion, side, mirror=False):
    q0, q1 = arm_plan(motion, side, mirror)
    bad = []
    for q in (q0, q1):
        if not (D(ROMD["se"][0]) <= q["se"] <= D(ROMD["se"][1])):
            bad.append("se")
        if not (0 <= q["el"] <= D(ROMD["el"][1])):
            bad.append("el")
        if not (-D(ROMD["rad"]) - 1e-9 <= q["wd"] <= D(ROMD["uln"]) + 1e-9):
            bad.append("wd")
        if abs(q["pr"]) > D(min(ROMD["pron"], ROMD["sup"])) + 1e-9:
            bad.append("pr")
        if abs(q["sr"]) > D(ROMD["sr_ir"]):
            bad.append("sr")
    return bad


T_GRID = np.round(np.arange(0.15, 1.2001, 0.01), 3)


def t_min(p, motion, sides, sim=None, key="ok", coarse=0.05, Tmax=1.20):
    """判定を満たす最小の T（それより長い T も全部満たすもの）. 粗く探してから 0.01 s で詰める."""
    sim = sim or Sim(p, "fixed")
    cache = {}

    def ok(T):
        T = round(T, 3)
        if T not in cache:
            e = evaluate(p, motion, T, sides, sim=sim)
            cache[T] = e[key] if key != "arms" else e["ok_arms"]
        return cache[T]
    grid = np.round(np.arange(Tmax, 0.149, -coarse), 3)
    if not ok(Tmax):
        return None
    last_ok = Tmax
    for T in grid[1:]:
        if ok(T):
            last_ok = T
        else:
            break
    T = last_ok
    while T - 0.01 >= 0.15 - 1e-9 and ok(T - 0.01):
        T = round(T - 0.01, 3)
    return float(T)


# ---------------------------------------------------------------- 29.4 胴体の揺れ
def trunk_sim(p, motion, T, sides=("R", "L"), k=1.0, delay=0.0, dt=0.001, tail=0.6):
    sim = Sim(p, "yaw")
    m, d = sim.m, sim.d
    t = np.arange(-TPAD, T + max(delay, 0) + tail + 1e-9, dt)
    qs = plans(motion, T, t, sides, k, delay, p.get("snap_amp", 1.0))
    # 縦の軸まわりの慣性（腕を最初の姿勢で）から C を決める
    sim.set_state(qs, 0, base=(0, 0, 1.0))
    mujoco.mj_inverse(m, d)
    f1 = d.qfrc_inverse[0]
    sim.set_state(qs, 0, base=(0, 0, 0.0))
    mujoco.mj_inverse(m, d)
    Iz = f1 - d.qfrc_inverse[0]
    K = p["K"]
    C = 2 * p["zeta"] * np.sqrt(K * Iz)
    Mcap = p["mu"] * sim.info["W"] * (p["stance"] / 2 + 0.08)
    th, om = 0.0, 0.0
    TH = np.zeros(len(t))
    TAU = np.zeros(len(t))
    tipR = np.zeros((len(t), 3))
    tipL = np.zeros((len(t), 3))
    for i in range(len(t)):
        tau = float(np.clip(-K * th - C * om, -Mcap, Mcap))
        sim.set_state(qs, i, base=(th, om, 1.0))
        mujoco.mj_inverse(m, d)
        f1 = d.qfrc_inverse[0]
        sim.set_state(qs, i, base=(th, om, 0.0))
        mujoco.mj_inverse(m, d)
        f0 = d.qfrc_inverse[0]
        a = (tau - f0) / (f1 - f0)    # qfrc(a) = f0 + Iz(q) a。Iz は腕の姿勢で 2 倍近く変わる（check）ので毎回求める
        TH[i], TAU[i] = th, tau
        tipR[i] = d.site_xpos[sim.sites["tipR"]]
        tipL[i] = d.site_xpos[sim.sites["tipL"]]
        om += a * dt
        th += om * dt
    # 切っ先のブレ：胴体の回りがないときの位置との差（水平）
    def dev(tip):
        c, s = np.cos(-TH), np.sin(-TH)
        x0 = c * tip[:, 0] - s * tip[:, 1]
        y0 = s * tip[:, 0] + c * tip[:, 1]
        return float(np.hypot(tip[:, 0] - x0, tip[:, 1] - y0).max())
    return dict(t=t, theta=TH, tau=TAU, th_max=float(np.abs(TH).max()), dev_R=dev(tipR), dev_L=dev(tipL),
                Iz=float(Iz), C=float(C), Mcap=float(Mcap), sat=float(np.mean(np.abs(TAU) >= Mcap - 1e-9)))


# ---------------------------------------------------------------- 実行
def save(name, obj):
    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    json.dump(conv(obj), open(DD / f"{name}.json", "w"), indent=1, ensure_ascii=False)


def run_photo():
    d = photo_dims()
    res = dict(dims=d)
    for case in ("prop", "real"):
        p = nominal_params(case)
        res[case] = dict(saber=weapon_inertial("saber", p), halb=weapon_inertial("halb", p))
    for case in ("prop", "real"):
        s, h = res[case]["saber"], res[case]["halb"]
        print(f"{case}: saber m {s['m']:.2f} CoM {s['xc']:+.3f} m I_grip {s['I_grip']:.4f} | "
              f"halb m {h['m']:.2f} CoM {h['xc']:+.3f} I_grip {h['I_grip']:.4f}  ratio {h['I_grip'] / s['I_grip']:.2f}")
    print({k: round(v, 3) for k, v in d.items()})
    save("photo", res)
    return res


def run_check():
    """計算の確認: 向き、可動域、MuJoCo と手の式、時間の刻み、Iz の変化."""
    p = nominal_params("prop")
    res = {}
    sim = Sim(p, "fixed")
    # (1) 親指（武器の軸）の向き: A・B の始めと終わり、切っ先が振りの後ろ側にあるか
    for motion in ("A", "B", "C"):
        for side in "RL":
            mirror = motion == "B" and side == "L"
            t = np.array([0.0, 1.0])
            qs = plans(motion, 1.0, t, sides=(side,))
            out = []
            for i in range(2):
                sim.set_state(qs, i)
                mujoco.mj_kinematics(sim.m, sim.d)
                g = sim.d.site_xpos[sim.sites["grip" + side]].copy()
                tp = sim.d.site_xpos[sim.sites["tip" + side]].copy()
                out.append(dict(grip=g.round(3).tolist(), tip=tp.round(3).tolist()))
            res[f"dir_{motion}{side}"] = dict(poses=out, rom_bad=rom_check(motion, side, mirror))
            print(motion, side, out, "ROM bad:", rom_check(motion, side, mirror))
    # (2) MuJoCo と手の式: 腕を水平にして sy だけ一定の角加速度 → sy のトルク = I_sy α（重力は縦の軸に効かない）
    t = np.arange(0, 0.2, DT)
    z = np.zeros_like(t)
    qd = {j: z.copy() for j in JN}
    qdd = {j: z.copy() for j in JN}
    q = {j: z.copy() for j in JN}
    q["se"] = z + D(90)
    qdd["sy"] = z + 10.0
    qs = {"R": (q, qd, qdd), "L": ({j: z.copy() for j in JN}, qd, {j: z.copy() for j in JN})}
    r = sim.inverse(qs, t[:1])
    # 手の式: 腕と武器の点の質量を縦の軸まわりに足す
    B = body_params(p)
    S = B["seg"]
    ua, fa, hd = S["upperarm"], S["forearm"], S["hand"]
    w = weapon_inertial("saber", p)
    # 腕は水平・前向き、武器は手の +x → 上向き（se 90° で +x→+z）なので縦の軸からの距離は手の位置
    rs = lambda seg, x0: seg["mass"] * ((x0 + seg["com"] * seg["len"]) ** 2 + (seg["r"][0] * seg["len"]) ** 2)  # noqa: E731
    I_hand = (rs(ua, 0) + rs(fa, ua["len"]) + rs(hd, ua["len"] + fa["len"]))
    xg = ua["len"] + fa["len"] + 0.42 * hd["len"]
    I_w = w["m"] * (xg ** 2) + w["I"][0]
    res["mj_vs_hand"] = dict(mj=float(r["tau"]["Rsy"][0]), hand_noelbow=float((I_hand + I_w) * 10.0),
                             note="肘 20° の曲げで手の式とずれる分は el=0 で比べる")
    q["el"] = z
    r = sim.inverse(qs, t[:1])
    res["mj_vs_hand"]["mj_el0"] = float(r["tau"]["Rsy"][0])
    print("MuJoCo vs hand:", res["mj_vs_hand"])
    # (3) 時間の刻み
    for motion in ("A", "B", "C"):
        e1 = evaluate(p, motion, 0.4, sim=sim, dt=DT)
        e2 = evaluate(p, motion, 0.4, sim=sim, dt=DT / 2)
        res[f"dt_{motion}"] = dict(r1=e1["ratio"], r2=e2["ratio"], Mz1=e1["Mz_max"], Mz2=e2["Mz_max"])
        print(motion, "dt check", e1["ratio"], e2["ratio"], e1["Mz_max"], e2["Mz_max"])
    # (4) trunk: Iz の変化（腕を広げた姿勢と閉じた姿勢）
    s2 = Sim(p, "yaw")
    for motion in ("A", "B"):
        t = np.array([0.0, 0.4])
        qs = plans(motion, 0.4, t)
        Izs = []
        for i in range(2):
            vals = []
            for a in (0.0, 1.0):
                s2.set_state(qs, i, base=(0, 0, a))
                mujoco.mj_inverse(s2.m, s2.d)
                vals.append(s2.d.qfrc_inverse[0])
            Izs.append(vals[1] - vals[0])
        res[f"Iz_{motion}"] = Izs
        print(motion, "Iz start/end", Izs)
    save("check", res)
    return res


def run_tmin(mass_case="prop", p=None, tag=None, quiet=False):
    p = p or nominal_params(mass_case)
    sim = Sim(p, "fixed")
    res = {}
    for motion in ("A", "C"):
        for sides, nm in ((("R",), "saber"), (("L",), "halb")):
            T = t_min(p, motion, sides, sim=sim, key="arms")
            e = evaluate(p, motion, T, sides, sim=sim) if T else None
            res[f"{motion}_{nm}"] = dict(T=T, limit_joint=e["limit_joint"] if e else None,
                                         tip=e["tip_speed"] if e else None, Mz=e["Mz_max"] if e else None,
                                         Mcap=e["Mcap"] if e else None)
            # 上限で止まる直前の関節: T を 0.01 短くしたときにはみ出す関節
            if T and T > 0.15:
                e2 = evaluate(p, motion, T - 0.01, sides, sim=sim)
                res[f"{motion}_{nm}"]["binding"] = e2["limit_joint"]["R" if nm == "saber" else "L"]
                res[f"{motion}_{nm}"]["ratio_below"] = e2["ratio"]
            if not quiet:
                print(mass_case, motion, nm, res[f"{motion}_{nm}"])
    if tag:
        save(tag, res)
    return res


def run_pair(mass_case="prop", p=None, tag=None, quiet=False, tm=None):
    """A・B・C を共通の T = max(単独の T_min) で両手で振る. H2・H3."""
    p = p or nominal_params(mass_case)
    sim = Sim(p, "fixed")
    tm = tm or run_tmin(mass_case, p, quiet=True)
    res = dict(tmin=tm)
    for motion in ("A", "B", "C"):
        key = "A" if motion == "B" else motion
        Ts, Th = tm[f"{key}_saber"]["T"], tm[f"{key}_halb"]["T"]
        Tc = max(x for x in (Ts, Th, 0.15) if x is not None) if (Ts and Th) else 1.2
        both = evaluate(p, motion, Tc, ("R", "L"), sim=sim)
        hal = evaluate(p, motion, Tc, ("L",), sim=sim)
        sab = evaluate(p, motion, Tc, ("R",), sim=sim)
        Tboth = t_min(p, motion, ("R", "L"), sim=sim, key="ok")
        res[motion] = dict(T=Tc, Mz=both["Mz_max"], Mz_halb=hal["Mz_max"], Mz_saber=sab["Mz_max"], Mcap=both["Mcap"],
                           cop_x=both["cop_x"], cop_y=both["cop_y"], ok=both["ok"], ratio=both["ratio"],
                           T_both_ok=Tboth)
        if not quiet:
            print(mass_case, motion, {k: v for k, v in res[motion].items()})
    if tag:
        save(tag, res)
    return res


def ambac_search(p, T, ks=np.round(np.arange(0.2, 1.2001, 0.05), 3), ds=np.round(np.arange(-0.2, 0.2001, 0.02), 3)):
    best = None
    grid = np.zeros((len(ks), len(ds)))
    for i, k in enumerate(ks):
        for j, dl in enumerate(ds):
            r = trunk_sim(p, "B", T, k=k, delay=dl * T, tail=0.4)
            grid[i, j] = r["th_max"]
            if best is None or r["th_max"] < best[0]:
                best = (r["th_max"], k, dl, r["dev_R"])
    return dict(best=dict(th=best[0], k=best[1], delta=best[2], dev_R=best[3]), grid=grid, ks=ks, ds=ds)


def run_trunk(mass_case="prop", p=None, tag=None, quiet=False, pair=None, do_ambac=True):
    p = p or nominal_params(mass_case)
    pair = pair or run_pair(mass_case, p, quiet=True)
    res = {}
    for motion in ("A", "B"):
        T = pair[motion]["T"]
        r = trunk_sim(p, motion, T)
        rh = trunk_sim(p, motion, T, sides=("L",))
        rs = trunk_sim(p, motion, T, sides=("R",))
        res[motion] = dict(T=T, th=r["th_max"], dev_R=r["dev_R"], dev_L=r["dev_L"], sat=r["sat"],
                           th_halb_only=rh["th_max"], dev_R_by_halb=rh["dev_R"], th_saber_only=rs["th_max"],
                           dev_L_by_saber=rs["dev_L"], Iz=r["Iz"])
        if not quiet:
            print(mass_case, "trunk", motion, res[motion])
    if do_ambac:
        T = pair["B"]["T"]
        a = ambac_search(p, T)
        res["ambac"] = dict(best=a["best"], th_B=res["B"]["th"], dev_R_B=res["B"]["dev_R"],
                            reduction=1 - a["best"]["th"] / res["B"]["th"], grid=a["grid"], ks=a["ks"], ds=a["ds"])
        if not quiet:
            print(mass_case, "ambac", res["ambac"]["best"], "reduction", res["ambac"]["reduction"])
    if tag:
        save(tag, res)
    return res


def run_main():
    t0 = time.time()
    out = {}
    for case in ("prop", "real"):
        tm = run_tmin(case, tag=f"tmin_{case}")
        pr = run_pair(case, tag=f"pair_{case}", tm=tm)
        tr = run_trunk(case, tag=f"trunk_{case}", pair=pr)
        out[case] = dict(tmin=tm, pair=pr, trunk=tr)
    print(f"main {time.time() - t0:.0f} s")
    return out


def _one(args):
    seed, case, i = args
    rng = np.random.default_rng([seed, i])
    p = sample_params(rng, case)
    try:
        tm = run_tmin(case, p, quiet=True)
        pr = run_pair(case, p, quiet=True, tm=tm)
        tr = run_trunk(case, p, quiet=True, pair=pr, do_ambac=False)
        # AMBAC は粗い格子（統計用）
        a = ambac_search(p, pr["B"]["T"], ks=np.round(np.arange(0.2, 1.2001, 0.1), 3),
                         ds=np.round(np.arange(-0.2, 0.2001, 0.05), 3))
        tr["ambac"] = dict(best=a["best"], reduction=1 - a["best"]["th"] / tr["B"]["th"])
        return dict(i=i, p={k: v for k, v in p.items()}, tmin=tm, pair=pr, trunk=tr)
    except Exception as ex:   # noqa: BLE001
        return dict(i=i, error=repr(ex))


def run_errors(case="prop", n=200, seed=7, workers=4):
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(workers) as pool:
        rows = pool.map(_one, [(seed, case, i) for i in range(n)], chunksize=2)
    save(f"mc_{case}", dict(rows=rows, n=n, seed=seed))
    print(f"errors {case} {time.time() - t0:.0f} s, failed {sum('error' in r for r in rows)}")
    return rows


SYS_VARIANTS = dict(
    sy_lo=dict(sy_scale=0.7), sy_hi=dict(sy_scale=1.3), fa_lo=dict(fa_scale=0.7), fa_hi=dict(fa_scale=1.3),
    hill=dict(hill=True), armor=dict(arm_armor=0.3), grip10=dict(grip_off_h=0.10), grip20=dict(grip_off_h=0.20),
    mu04=dict(mu=0.4), mu08=dict(mu=0.8), stance30=dict(stance=0.30), stance55=dict(stance=0.55),
    K200=dict(K=200.0), K1500=dict(K=1500.0),
    snap0=dict(snap_amp=0.0), snap05=dict(snap_amp=0.5),     # 事後（29.6）
)


def run_sys(case="prop"):
    base = nominal_params(case)
    res = {}
    for nm, ch in SYS_VARIANTS.items():
        p = dict(base, **ch)
        tm = run_tmin(case, p, quiet=True)
        pr = run_pair(case, p, quiet=True, tm=tm)
        tr = run_trunk(case, p, quiet=True, pair=pr, do_ambac=False)
        res[nm] = dict(tmin=tm, pair=pr, trunk=tr)
        print(case, nm, "T_s", tm["A_saber"]["T"], "T_h", tm["A_halb"]["T"], "MzA", round(pr["A"]["Mz"], 1),
              "Mcap", round(pr["A"]["Mcap"], 1), "devR_A", round(tr["A"]["dev_R"] * 100, 2))
    save(f"sys_{case}", res)
    return res


def _q(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return [float(np.percentile(x, 16)), float(np.median(x)), float(np.percentile(x, 84))] if len(x) else None


def _verdict(vals, ok):
    """29.5 の決まり: 中央値で判定、16〜84 % の全体が同じ側なら強い支持."""
    q = _q(vals)
    if q is None:
        return dict(q=None, verdict="判定できない")
    if ok(q[1]):
        v = "強い支持" if (ok(q[0]) and ok(q[2])) else "支持"
    else:
        v = "支持しない"
    return dict(q=q, verdict=v)


def mc_metrics(rows):
    big = 9.99   # T_min が 1.2 s を超える（格子の外）
    T = lambda r, k: (r["tmin"][k]["T"] or big)  # noqa: E731
    m = dict(
        T_s=[T(r, "A_saber") for r in rows], T_h=[T(r, "A_halb") for r in rows],
        Tc_s=[T(r, "C_saber") for r in rows], Tc_h=[T(r, "C_halb") for r in rows],
        ratio=[T(r, "A_halb") / T(r, "A_saber") for r in rows],
        H2=[r["pair"]["A"]["Mz"] / r["pair"]["A"]["Mcap"] for r in rows],
        H3=[r["pair"]["B"]["Mz"] / r["pair"]["B"]["Mz_halb"] for r in rows],
        H4_red=[r["trunk"]["ambac"]["reduction"] for r in rows],
        H4_dev=[r["trunk"]["ambac"]["best"]["dev_R"] for r in rows],
        H4_k=[r["trunk"]["ambac"]["best"]["k"] for r in rows],
        H5=[r["trunk"]["A"]["dev_R"] for r in rows],
        TbA=[r["pair"]["A"]["T_both_ok"] or big for r in rows],
        TbB=[r["pair"]["B"]["T_both_ok"] or big for r in rows],
        TbC=[r["pair"]["C"]["T_both_ok"] or big for r in rows],
        tip_s=[r["tmin"]["A_saber"]["tip"]["tipR"] if r["tmin"]["A_saber"]["tip"] else None for r in rows],
        tip_h=[r["tmin"]["A_halb"]["tip"]["tailL"] if r["tmin"]["A_halb"]["tip"] else None for r in rows],
    )
    from collections import Counter
    m["bind_s"] = dict(Counter(r["tmin"]["A_saber"].get("binding") for r in rows))
    m["bind_h"] = dict(Counter(r["tmin"]["A_halb"].get("binding") for r in rows))
    return m


def run_summary():
    out = {}
    for case in ("prop", "real"):
        f = DD / f"mc_{case}.json"
        if not f.exists():
            continue
        rows = [r for r in json.load(open(f))["rows"] if "error" not in r]
        m = mc_metrics(rows)
        res = dict(n=len(rows), q={k: _q(v) for k, v in m.items() if isinstance(v, list)},
                   bind_s=m["bind_s"], bind_h=m["bind_h"])
        if case == "prop":
            res["H1"] = _verdict(m["ratio"], lambda x: x >= 1.3)
            hb = m["bind_h"].get("wd", 0) / len(rows)
            sb = m["bind_s"].get("sy", 0) / len(rows)
            res["H1b"] = dict(halb_wd=hb, saber_sy=sb)
            res["H2"] = _verdict(m["H2"], lambda x: x > 0.5)
            res["H3"] = _verdict(m["H3"], lambda x: x >= 0.5)
            both = [a if d < 0.02 else 0.0 for a, d in zip(m["H4_red"], m["H4_dev"])]
            res["H4"] = _verdict(both, lambda x: x >= 0.7)
            res["H5"] = _verdict(m["H5"], lambda x: x >= 0.02)
        else:
            res["H6"] = _verdict(m["T_h"], lambda x: x > 0.6)
        out[case] = res
        print(case, json.dumps({k: v for k, v in res.items() if k != "q"}, ensure_ascii=False))
        for k, v in res["q"].items():
            print("   ", k, None if v is None else [round(x, 3) for x in v])
    save("summary", out)
    return out


def run_posthoc():
    """事後（29.6）: real のハルバードの最速（3 s まで延ばす）と、手首のスナップの有無."""
    res = {}
    for case in ("prop", "real"):
        p = nominal_params(case)
        sim = Sim(p, "fixed")
        for amp in (1.0, 0.5, 0.0):
            q = dict(p, snap_amp=amp)
            for mot in ("A", "C"):
                for sides, nm in ((("R",), "saber"), (("L",), "halb")):
                    T = t_min(q, mot, sides, sim=sim, key="arms", Tmax=3.0)
                    e2 = evaluate(q, mot, T - 0.01, sides, sim=sim) if T and T > 0.15 else None
                    bind = e2["limit_joint"]["R" if nm == "saber" else "L"] if e2 else None
                    e = evaluate(q, mot, T, sides, sim=sim) if T else None
                    tip = (e["tip_speed"]["tipR"] if nm == "saber" else e["tip_speed"]["tailL"]) if e else None
                    res[f"{case}_{mot}_{nm}_snap{amp}"] = dict(T=T, binding=bind, tip=tip)
                    print(case, mot, nm, "snap", amp, T, bind, None if tip is None else round(tip, 1))
    save("posthoc", res)
    return res


def run_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "IPAGothic", "DejaVu Sans"]
    p = nominal_params("prop")
    pr = json.load(open(DD / "pair_prop.json"))
    tr = json.load(open(DD / "trunk_prop.json"))
    summ = json.load(open(DD / "summary.json")) if (DD / "summary.json").exists() else {}
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    c_s, c_h = "#c0392b", "#2e6db4"
    # (a) 質量の配分
    a = ax[0, 0]
    for kind, col, case, ls in (("saber", c_s, "prop", "-"), ("halb", c_h, "prop", "-"), ("saber", c_s, "real", "--"), ("halb", c_h, "real", "--")):
        q = nominal_params(case)
        if kind == "saber":
            x, mm = weapon_points("saber", q["L_s"], q["m_s"], q["fs"])
        else:
            x, mm = weapon_points("halb", q["L_h"], q["m_h"], q["fh"], 0.0, q["fb_h"])
        w = weapon_inertial(kind, q)
        a.step(x, mm / (x[1] - x[0]), where="mid", color=col, ls=ls,
               label=f"{'セイバー' if kind == 'saber' else 'ハルバード'} {case}: {w['m']:.1f} kg, I(握り) {w['I_grip']:.2f} kg m²")
    a.axvline(0, color="k", lw=0.8)
    a.set_xlabel("握りの中心からの距離 [m]")
    a.set_ylabel("線密度 [kg/m]")
    a.set_title("(a) 写真から推定した武器（握り = 0）")
    a.legend(fontsize=7.5)
    # (b) 最速の時間
    a = ax[0, 1]
    labels, vals, errs, cols = [], [], [], []
    for case in ("prop", "real"):
        tm = json.load(open(DD / f"tmin_{case}.json"))
        qq = summ.get(case, {}).get("q", {})
        for mot in ("A", "C"):
            for nm, col in (("saber", c_s), ("halb", c_h)):
                T = tm[f"{mot}_{nm}"]["T"]
                key = {"A": {"saber": "T_s", "halb": "T_h"}, "C": {"saber": "Tc_s", "halb": "Tc_h"}}[mot][nm]
                qv = qq.get(key)
                labels.append(f"{case}\n{mot} {'S' if nm == 'saber' else 'H'}")
                vals.append(T if T else 1.25)
                if qv:
                    lo, hi = min(qv[0], 1.25), min(qv[2], 1.25)
                    errs.append([max((T or 1.25) - lo, 0), max(hi - (T or 1.25), 0)])
                else:
                    errs.append([0, 0])
                cols.append(col)
    xx = np.arange(len(vals))
    a.bar(xx, vals, color=cols, alpha=0.8, yerr=np.array(errs).T, capsize=3)
    for i, v in enumerate(vals):
        a.text(i, v + 0.02, "≥1.2" if v >= 1.25 else f"{v:.2f}", ha="center", fontsize=8)
    a.set_xticks(xx)
    a.set_xticklabels(labels, fontsize=7.5)
    a.set_ylabel("最速の時間 T_min [s]（片腕）")
    a.set_title("(b) 片手で振れる最速（A 薙ぎ払い 120°・C 振り下ろし）\n誤差棒は統計の 16〜84 %")
    # (c) 手首の橈屈・尺屈のトルク（A、共通の T）
    a = ax[0, 2]
    T = pr["A"]["T"]
    e = evaluate(p, "A", T, ("R", "L"))
    t = e["_t"]
    for side, col, nm in (("R", c_s, "右手首（セイバー）"), ("L", c_h, "左手首（ハルバード）")):
        a.plot(t, e["_r"]["tau"][side + "wd"], color=col, label=nm)
    lim = limits(p, "R")["wd"]
    a.axhline(lim[0], color="k", ls=":", lw=0.8)
    a.axhline(-lim[1], color="k", ls=":", lw=0.8)
    a.text(t[0], lim[0] + 0.3, f"尺屈の上限 {lim[0]:.1f}", fontsize=7.5)
    a.text(t[0], -lim[1] - 1.0, f"橈屈の上限 {lim[1]:.1f}", fontsize=7.5)
    a.set_xlabel("時間 [s]")
    a.set_ylabel("手首の橈屈・尺屈のトルク [N·m]")
    a.set_title(f"(c) A を両手で T = {T:.2f} s：手首（止める側）が限界")
    a.legend(fontsize=8)
    # (d) 床の縦のモーメント
    a = ax[1, 0]
    for mot, sides, col, nm in (("A", ("R", "L"), "#7b3294", "A 同じ向き（両手）"), ("B", ("R", "L"), "#008837", "B 逆向き（両手）"),
                                ("A", ("L",), c_h, "ハルバードだけ"), ("A", ("R",), c_s, "セイバーだけ")):
        e = evaluate(p, mot, T, sides)
        a.plot(e["_t"], e["_r"]["M"][:, 2], color=col, label=nm, lw=1.6 if len(sides) == 2 else 1.0)
    a.axhline(pr["A"]["Mcap"], color="k", ls=":", lw=0.8)
    a.axhline(-pr["A"]["Mcap"], color="k", ls=":", lw=0.8)
    a.text(0, pr["A"]["Mcap"] - 8, f"足の摩擦の上限 ±{pr['A']['Mcap']:.0f} N·m（μ 0.6）", fontsize=7.5)
    a.set_xlabel("時間 [s]")
    a.set_ylabel("床から要る縦の軸まわりのモーメント [N·m]")
    a.set_title(f"(d) 体全体の反動（T = {T:.2f} s、胴体を固定）")
    a.legend(fontsize=8)
    # (e) 胴体の回り
    a = ax[1, 1]
    best = tr["ambac"]["best"]
    for mot, kw, col, nm in (("A", {}, "#7b3294", "A 同じ向き"), ("B", {}, "#008837", "B 逆向き（同じ大きさ）"),
                             ("B", dict(k=best["k"], delay=best["delta"] * T), "#e66101",
                              f"B + AMBAC（ハルバードの振り ×{best['k']:.2f}）")):
        r = trunk_sim(p, mot, T, **kw)
        a.plot(r["t"], np.degrees(r["theta"]), color=col, label=f"{nm}：セイバーの切っ先のブレ {r['dev_R'] * 100:.1f} cm")
    a.set_xlabel("時間 [s]")
    a.set_ylabel("胴体の縦の軸まわりの回り [deg]")
    a.set_title(f"(e) 踏ん張った胴体（K = {p['K']:.0f} N·m/rad）の揺れ")
    a.legend(fontsize=8)
    # (f) AMBAC の格子
    a = ax[1, 2]
    gr = np.degrees(np.array(tr["ambac"]["grid"]))
    ks, ds = np.array(tr["ambac"]["ks"]), np.array(tr["ambac"]["ds"])
    im = a.pcolormesh(ds, ks, gr, shading="nearest", cmap="viridis")
    a.plot(best["delta"], best["k"], "r*", ms=12)
    a.set_xlabel("ハルバードの振りの開始のずれ δ / T")
    a.set_ylabel("ハルバードの振りの大きさ k")
    a.set_title("(f) B の胴体の回りの最大 [deg]（★ 最小）")
    plt.colorbar(im, ax=a)
    fig.suptitle("番外編 10：トリニティフォーム（右手フレイムセイバー 0.91 m・左手ストームハルバード 1.65 m）を振る負荷（prop の質量）", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "bangai10_trinity.png", dpi=110)
    print("saved", OUT / "bangai10_trinity.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["photo", "check", "tmin", "pair", "trunk", "main", "errors", "sys", "summary", "posthoc", "figure", "all"])
    ap.add_argument("--case", default="prop")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    if a.cmd == "photo":
        run_photo()
    elif a.cmd == "check":
        run_check()
    elif a.cmd == "tmin":
        run_tmin(a.case)
    elif a.cmd == "pair":
        run_pair(a.case)
    elif a.cmd == "trunk":
        run_trunk(a.case)
    elif a.cmd == "main":
        run_main()
    elif a.cmd == "errors":
        run_errors(a.case, a.n)
    elif a.cmd == "sys":
        run_sys(a.case)
    elif a.cmd == "posthoc":
        run_posthoc()
    elif a.cmd == "summary":
        run_summary()
    elif a.cmd == "figure":
        run_figure()
    elif a.cmd == "all":
        run_photo()
        run_check()
        run_main()
        run_errors("prop", a.n)
        run_errors("real", a.n)
        run_sys("prop")
        run_sys("real")
