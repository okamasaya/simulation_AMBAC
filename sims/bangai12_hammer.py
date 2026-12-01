"""番外編12: ロボットがハンマー投げで 85 m を超えるには？（docs/32）.

ユーザーの言葉（2026-11-30）: 「室伏広治並みの出力に必要な計算、最近 YouTube で漫画やアニメのトンデモ解説が
流行っているのから、ちょっとそこは気になる点ですね。ロボットがハンマー投げで 85m を超えるには？？で良いかと」。
段階 36（docs/31）で「これまでのロボットは鍛えた大人くらいの力で、つり合いと遅れで先に限界に来た」となったので、
同じロボット（段階 35 の H、97 kg、脚のサーボ 250 N·m、遅れ 20〜100 ms）で、男子のハンマー（7.26 kg）を 85 m 先へ。

3 部に分ける。
  A. flight : 85 m に要る放つ速さ v85（空気の抵抗・放つ高さ・角度・サークルの中の放つ位置・風）
  B. need   : その速さで回すのに要るもの（引く力・仕事率・ねじる力・重心の逆回り・足の摩擦・遅れの位相のずれ）を
              式で。97 kg のロボットと人（室伏さんの体格の目安）で比べる
  C. MuJoCo : 「回転台のロボット」（腰のヨーが無限に回る。両足は床に着けたまま回る）が、その場でハンマーを
              回して v85 まで上げられるか。上体を逆回りに振って（重心の逆回り）つり合いを取る。
              遅れ t_d と、逆回りの計画の作り方（時刻の計画 ff / 遅れた測りから fb / 遅れを見込んだ予測 pred）で比べる
実行: python bangai12_hammer.py [flight|need|check|main|errors|sys|summary|figure]
"""
import os
os.environ.setdefault("MUJOCO_GL", "disable")
import json
import sys
import time

import numpy as np

from common import DATA, FIG

T0 = time.time()
OUTD = DATA / "bangai12"
OUTD.mkdir(parents=True, exist_ok=True)
G = 9.80665
Rd, D = np.radians, np.degrees

# ---- 競技の値（世界陸連の規則の値） ------------------------------------------------------------
M_HAMMER = 7.26        # kg（男子）
L_HAMMER = 1.215       # m（握りの内側から頭の先まで、上限 1.215。下限 1.175）
D_HEAD = 0.120         # m（頭の直径、110〜130 mm）
R_CIRCLE = 2.135 / 2   # m（サークルの半径。記録はサークルの内側の縁から測る）
TARGET = 85.0          # m（室伏広治の自己ベスト 84.86 m を超える）

# 頭の中心から握りまで: 全長 − 頭の半径
L_WIRE = L_HAMMER - D_HEAD / 2   # 1.155 m


def save(name, obj):
    with open(OUTD / f"{name}.json", "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load(name):
    p = OUTD / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


# =========================================================================================
# A. 飛ぶ距離
# =========================================================================================
FLIGHT_NOM = dict(h0=1.6, CdA=0.0065, rho=1.20, x0=0.6, y0=1.75, wind=0.0)
# CdA: 頭（球 d 0.12 m、Re ≈ 2.3e5 で抵抗の急減の手前、Cd 0.47 → 0.0053）＋ワイヤーと握り（約 0.0012）
# x0: 放つときの頭の位置の、投げる向きの成分（サークルの中心から）。人は回りながら前へ進むので +0.6 m 前後
# y0: 横の成分（投げる人の左、半径の分）。測るのはサークルの中心からの距離 − 半径


def fly(v, ang, h0=1.6, CdA=0.0065, rho=1.20, x0=0.6, y0=1.75, wind=0.0, m=M_HAMMER, dt=1e-3):
    """放つ速さ v [m/s]・角 ang [rad] から、記録 [m]（サークルの内側の縁から）を返す。RK4。

    wind: 追い風を + [m/s]（水平、一様）。
    """
    k = 0.5 * rho * CdA / m

    def f(s):
        x, z, vx, vz = s
        ux, uz = vx - wind, vz
        u = np.hypot(ux, uz)
        return np.array([vx, vz, -k * u * ux, -G - k * u * uz])

    s = np.array([0.0, h0, v * np.cos(ang), v * np.sin(ang)])
    t = 0.0
    while True:
        k1 = f(s); k2 = f(s + 0.5 * dt * k1); k3 = f(s + 0.5 * dt * k2); k4 = f(s + dt * k3)
        sn = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if sn[1] < 0:
            a = s[1] / (s[1] - sn[1])
            xl = s[0] + a * (sn[0] - s[0]); tl = t + a * dt
            break
        s = sn; t += dt
    dist = np.hypot(x0 + xl, y0) - R_CIRCLE
    return float(dist), float(tl)


def best_angle(v, **kw):
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda a: -fly(v, a, **kw)[0], bounds=(Rd(25), Rd(50)), method="bounded",
                        options=dict(xatol=1e-4))
    return float(r.x), -float(r.fun)


def v_for(target, ang=None, **kw):
    """記録 target に要る速さ。ang=None なら一番遠くへ飛ぶ角で。"""
    from scipy.optimize import brentq

    def g(v):
        d = best_angle(v, **kw)[1] if ang is None else fly(v, ang, **kw)[0]
        return d - target
    return float(brentq(g, 15.0, 45.0, xtol=1e-4))


def flight_main():
    out = {}
    nom = dict(FLIGHT_NOM)
    vn = v_for(TARGET, **nom); an, _ = best_angle(vn, **nom)
    out["nominal"] = dict(v85=vn, ang_best=D(an), v85_40=v_for(TARGET, ang=Rd(40), **nom),
                          v85_noair=v_for(TARGET, **{**nom, "CdA": 0.0}),
                          t_flight=fly(vn, an, **nom)[1])
    print(f"[A] v85 nominal {vn:.2f} m/s (best angle {D(an):.1f}°), at 40°: {out['nominal']['v85_40']:.2f}, "
          f"no air {out['nominal']['v85_noair']:.2f}, flight {out['nominal']['t_flight']:.2f} s")
    # 系統の振り（1 つずつ）
    swing = {
        "CdA": [0.0035, 0.0090],          # 抵抗の急減の後（Cd 0.2）〜 回転・ワイヤーの暴れで大きい
        "h0": [1.4, 1.8],                 # 放つ高さ
        "x0": [0.0, 1.0],                 # 0 = サークルの中心で放つ（その場で回るロボット）
        "wind": [-2.0, 2.0],              # 向かい風 / 追い風 2 m/s（公認の上限はハンマーにはない）
        "rho": [1.13, 1.25],              # 気温・標高
    }
    sys_ = {}
    for k, (lo, hi) in swing.items():
        vl = v_for(TARGET, **{**nom, k: lo}); vh = v_for(TARGET, **{**nom, k: hi})
        sys_[k] = dict(lo=lo, hi=hi, v_lo=vl, v_hi=vh, dv_lo=vl - vn, dv_hi=vh - vn)
        print(f"   {k:5s} {lo:>7} → {vl:.2f}   {hi:>7} → {vh:.2f}")
    out["sys"] = sys_
    tot = np.sqrt(sum(max(abs(s["dv_lo"]), abs(s["dv_hi"])) ** 2 for s in sys_.values()))
    out["sys_total"] = float(tot)
    # 角度を外したとき（最適 ±5°）
    out["angle_pm5"] = [fly(vn, an + Rd(d), **nom)[0] for d in (-5, -2, 0, 2, 5)]
    # 速さと記録の対応（図）
    vs = np.arange(24.0, 33.01, 0.5)
    out["curve"] = dict(v=vs.tolist(), d_best=[best_angle(v, **nom)[1] for v in vs],
                        d_noair=[best_angle(v, **{**nom, "CdA": 0.0})[1] for v in vs],
                        d_robot=[best_angle(v, **{**nom, "x0": 0.0})[1] for v in vs])
    # ロボットはサークルの中心でその場で回る（x0 = 0）
    out["robot"] = dict(v85=v_for(TARGET, **{**nom, "x0": 0.0}))
    # 1 m/s あたりの記録の伸び
    out["dd_dv"] = (best_angle(vn + 0.5, **nom)[1] - best_angle(vn - 0.5, **nom)[1])
    print(f"   total sys ±{tot:.2f} m/s; robot (x0=0) v85 {out['robot']['v85']:.2f}; dd/dv {out['dd_dv']:.2f} m per m/s")
    # 数値の確かめ（刻み）
    out["dt_check"] = [fly(vn, an, dt=d, **nom)[0] for d in (2e-3, 1e-3, 5e-4)]
    save("flight", out)
    return out


# =========================================================================================
# B. 回すのに要るもの（式）
# =========================================================================================
BODIES = {
    # M: 体の質量、Mu: 動かせる上の側（上体＋腕）、a: 回る軸から握りまで、stance: 両足の間（中心）、foot: 足の長さ
    "robot": dict(M=97.0, Mu=67.0, a=0.62, stance=0.45, foot=0.26, mu=0.6, label="ロボット（段階 35 の H）"),
    "human": dict(M=99.0, Mu=60.0, a=0.70, stance=0.40, foot=0.28, mu=0.6, label="人（室伏さんの体格の目安 1.87 m・99 kg）"),
}


def need(v, b, beta=Rd(42), tds=(0.0, 0.02, 0.05, 0.10)):
    m = M_HAMMER; R = b["a"] + L_WIRE; w = v / R
    T = m * v ** 2 / R
    W = (b["M"] + m) * G
    o = dict(v=v, R=R, omega=w, rps=w / (2 * np.pi), T=T, T_kgf=T / G, T_over_W=T / W, KE=0.5 * m * v ** 2,
             L_h=m * v * R)
    # 床の摩擦だけで引きに耐えるなら、体の重さはいくら要るか
    o["mu_need"] = T / W
    o["M_anchor"] = T / (b["mu"] * G) - m
    # 重心の逆回り（両足を動かさず、上の側 Mu を振って系の重心を止める）
    o["r_c"] = m * R / (b["M"] + m)            # 体全体の重心の円の半径
    o["r_u"] = m * R / (b["Mu"] + m)           # 上の側の円の半径（脚は止めたまま）
    # 逆回りをすると、ハンマーの回る半径は共通の重心から: R_eff = R Mu/(Mu+m)。同じ速さに要る回る速さと引く力は上がる
    o["R_eff"] = R * b["Mu"] / (b["Mu"] + m); o["omega_eff"] = v / o["R_eff"]; o["T_eff"] = m * v ** 2 / o["R_eff"]
    o["droop_M"] = m * G * L_WIRE; o["droop_cop"] = o["droop_M"] / W
    o["a_u"] = o["r_u"] * w ** 2               # その加速度
    # 摩擦で受けてよい分だけ系の重心が回ってよい → 逆回りの半径はどれだけ減らせるか
    o["r_sys_allow"] = b["mu"] * W / ((b["M"] + m) * w ** 2)
    # 支える面（両足の外形）の内接の半径の目安: 足の長さの半分（前後が狭い）
    o["support_r"] = b["foot"] / 2
    # 遅れによる逆回りの位置のずれ 2 r sin(ω t_d / 2)
    o["delay"] = {f"{t:.2f}": dict(phase_deg=D(w * t), err=2 * o["r_u"] * np.sin(w * t / 2)) for t in tds}
    # 回る面の傾き β（放つ角 ≈ β）。頭の上下の加速度 → 体の上下の逆の動き
    o["beta_deg"] = D(beta)
    o["Tz_amp"] = T * np.sin(beta)
    o["z_u_amp"] = m * R * np.sin(beta) / (b["Mu"] + m)
    # ねじる力: 足の摩擦のモーメントの上限（番外編 10 と同じ見積もり μ W (stance/2 + 0.08)）
    o["Mz_cap"] = b["mu"] * W * (b["stance"] / 2 + 0.08)
    o["t_spin_min"] = o["L_h"] / o["Mz_cap"]
    o["P_at_cap"] = o["Mz_cap"] * w
    return o


def need_main():
    fl = load("flight") or flight_main()
    out = {}
    for k, b in BODIES.items():
        v = fl["robot"]["v85"] if k == "robot" else fl["nominal"]["v85"]
        o = need(v, b); out[k] = o
        print(f"[B] {k}: v {v:.2f}, R {o['R']:.2f} m, ω {o['omega']:.1f} rad/s ({o['rps']:.2f} rev/s), "
              f"T {o['T']:.0f} N ({o['T_kgf']:.0f} kgf, {o['T_over_W']:.2f} W), KE {o['KE']:.0f} J")
        print(f"     μ need {o['mu_need']:.2f}; anchor mass {o['M_anchor']:.0f} kg; r_c {o['r_c']*100:.1f} cm, r_u {o['r_u']*100:.1f} cm "
              f"(a_u {o['a_u']:.0f} m/s²), sys allow {o['r_sys_allow']*100:.1f} cm, support r {o['support_r']*100:.0f} cm")
        print("     delay:", {t: f"{d['phase_deg']:.0f}° / {d['err']*100:.1f} cm" for t, d in o["delay"].items()})
        print(f"     counter-orbit: R_eff {o['R_eff']:.2f} m, ω {o['omega_eff']:.1f} rad/s, T {o['T_eff']:.0f} N; droop moment {o['droop_M']:.0f} N·m → CoP {o['droop_cop']*100:.1f} cm")
        print(f"     Tz amp {o['Tz_amp']:.0f} N, z_u amp {o['z_u_amp']*100:.1f} cm; Mz cap {o['Mz_cap']:.0f} N·m → spin ≥ {o['t_spin_min']:.2f} s, P {o['P_at_cap']:.0f} W")
    save("need", out)
    return out


# =========================================================================================
# C. MuJoCo: 回転台のロボット
# =========================================================================================
# 体: 足と脚（base、30 kg、床に置くだけ・自由に滑る・傾く・浮く）＋上の側（上体＋腕、67 kg）。
# 上の側は「腰の点」（回る中心、上の側の重心）で、脚に対して x・y・z に動ける（脚・股関節の働きをまとめた 3 つの直動）。
# その上に回る面の傾き（横の軸のまわり、β）と、腰のヨー（傾いた軸のまわりに無限に回る）。
# 腕は回る面の中で、軸から握りまで a。ハンマーは握りの球の関節＋ワイヤー（硬い棒）＋頭（点に近い球）。
# 握りの球の関節は、引き 3.5 kN のワイヤーが張っている間は棒と同じ。

NOM = dict(
    mu=0.65, Mb=30.0, Mu=67.0, a=0.62, Lw=L_WIRE, mh=M_HAMMER, Hp=1.30, stance=0.45, foot=0.26,
    fw=0.10, Iu=2.4, dCoM=(0.0, 0.0), dt=5e-4, solref="0.004 1",
)


def build(p):
    """MuJoCo の XML。p は NOM に個体差を入れたもの。"""
    import mujoco
    Mc = 0.5                                     # 直動・傾きの台車の質量（それぞれ）
    Mup = p["Mu"] - 4 * Mc                       # 回る上の側（上体＋腕）
    Marm = 8.0
    Mtor = Mup - Marm
    # 腕の重心を打ち消して、上の側の重心を回る軸に置く（ずれ dCoM は個体差：制御は知らない）
    xt = -Marm * (p["a"] / 2) / Mtor + p["dCoM"][0]
    yt = p["dCoM"][1]
    # 上体の箱の慣性を、ヨーの慣性 Iu（腕を含む）に合わせる
    Iarm = Marm * p["a"] ** 2 / 3
    Itz = max(p["Iu"] - Iarm - Mtor * (xt ** 2 + yt ** 2), 0.3)
    sx = np.sqrt(6 * Itz / Mtor)                 # 正方形の箱: Iz = M (sx² + sy²)/12 → sx = sy
    hl = p["stance"] / 2
    mh_w = 0.10
    xml = f"""
<mujoco model="hammer_robot">
  <option gravity="0 0 {-G}" timestep="{p['dt']}" integrator="RK4" cone="elliptic" impratio="10"/>
  <default><geom solref="{p['solref']}" solimp="0.95 0.99 0.001" contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1" friction="{p['mu']} 0.005 0.0001" contype="1" conaffinity="1"/>
    <body name="base" pos="0 0 0">
      <geom name="footL" type="box" pos="0 {hl} 0.02" size="{p['foot']/2} {p['fw']/2} 0.02" mass="1.5"/>
      <geom name="footR" type="box" pos="0 {-hl} 0.02" size="{p['foot']/2} {p['fw']/2} 0.02" mass="1.5"/>
      <geom name="legs" type="capsule" fromto="0 0 0.08 0 0 {p['Hp'] - 0.35}" size="0.08" mass="{p['Mb'] - 3.0}"/>
      <body name="cx" pos="0 0 {p['Hp']}">
        <joint name="sx" type="slide" axis="1 0 0" range="-0.35 0.35" limited="true"/>
        <geom type="sphere" size="0.02" mass="{Mc}"/>
        <body name="cy">
          <joint name="sy" type="slide" axis="0 1 0" range="-0.35 0.35" limited="true"/>
          <geom type="sphere" size="0.02" mass="{Mc}"/>
          <body name="cz">
            <joint name="sz" type="slide" axis="0 0 1" range="-0.25 0.25" limited="true"/>
            <geom type="sphere" size="0.02" mass="{Mc}"/>
            <body name="tilt">
              <joint name="tilt" type="hinge" axis="0 1 0" range="-60 60" limited="true"/>
              <geom type="sphere" size="0.02" mass="{Mc}"/>
              <body name="upper">
                <joint name="yaw" type="hinge" axis="0 0 1"/>
                <geom name="torso" type="box" pos="{xt} {yt} 0" size="{sx/2} {sx/2} 0.25" mass="{Mtor}"/>
                <geom name="arm" type="capsule" fromto="0 0 0 {p['a']} 0 {p.get('hz', 0.0)}" size="0.04" mass="{Marm}"/>
                <site name="hand" pos="{p['a']} 0 {p.get('hz', 0.0)}" size="0.03"/>
                <body name="hammer" pos="{p['a']} 0 {p.get('hz', 0.0)}">
                  <joint name="grip" type="ball" damping="{p.get('c_grip', 20.0)}"/>
                  <geom name="wire" type="capsule" fromto="0 0 0 {p['Lw'] - 0.06} 0 0" size="0.004" mass="{mh_w}"/>
                  <geom name="head" type="sphere" pos="{p['Lw']} 0 0" size="0.06" mass="{p['mh'] - mh_w}"/>
                  <site name="head" pos="{p['Lw']} 0 0" size="0.01"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="sx" joint="sx" ctrllimited="false"/>
    <motor name="sy" joint="sy" ctrllimited="false"/>
    <motor name="sz" joint="sz" ctrllimited="false"/>
    <motor name="tilt" joint="tilt" ctrllimited="false"/>
    <motor name="yaw" joint="yaw" ctrllimited="false"/>
  </actuator>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    return m


def quat_from_R(Rm):
    import mujoco
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Rm.reshape(-1)); return q


def Ry(b):
    c, s = np.cos(b), np.sin(b); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# 計画（制御が知っている名目の値で作る）
PLAN = dict(v0=14.0, t_settle=1.0, tau_plan=80.0, beta0=Rd(20), beta1=Rd(40), t_hold=0.3, T_max=14.0, dv=1.0)
# t_settle: 初めの v0 で回したまま待つ時間（ハンマーの揺れが収まるまで。判定しない。人の「予備の振り」に当たる）
# 制御（直動の 3 軸）: stiff = 硬い位置のサーボ（10 Hz）で、逆回りの位置を計画（ff）・遅れた測り（fb）・遅れを見込んだ予測（pred）から
#                       soft  = やわらかい（0.5 Hz の弱い中心へのばね）。逆回りは決めない（上の側とハンマーが勝手に共通の重心を回る）
CTRL = dict(f_stiff=10.0, f_soft=0.15, f_lp=0.6, zeta=1.0, F_max=2500.0, tau_yaw=250.0, f_yaw=4.0, f_tilt=8.0, tau_tilt=600.0)


def counter_orbit(p, psi, beta):
    """上の側の、脚に対する逆回りの目標の位置（名目のモデル）: 上の側とハンマーが共通の重心のまわりを回るとき。"""
    mh, Mu = p["mh"], p["Mu"] - 1.0              # 台車の 2 つは脚の側に近い（x の台車は x だけ動く。近似）
    R = p["a"] + p["Lw"]
    e = Ry(beta) @ np.array([np.cos(psi), np.sin(psi), 0.0])   # ハンマーの向き（回る面の中）
    return -mh * R / (Mu + mh) * e


def grf(m, d, bid_base):
    """床から脚（base、世界に固定）への力: F（3）、原点まわりのモーメント M（3）、CoP（床の上）、CoP まわりのヨーのモーメント。

    脚を世界に固定して、固定を保つのに要る力を測る（足がまだ滑らない・浮かない・倒れないと仮定したときの、床に要る力）。
    """
    import mujoco
    mujoco.mj_rnePostConstraint(m, d)
    # 世界に固定した体は RNE の積み上げに入らないので、子（腰の点の x の台車）から脚が受ける力に、脚の重さを足す
    cx = m.body("cx").id
    f6 = d.cfrc_int[cx]                        # [torque, force]、点 subtree_com[root]（全体の重心）のまわり
    c = d.subtree_com[m.body_rootid[cx]]
    Mc, F = f6[:3].copy(), f6[3:].copy()
    M0 = Mc + np.cross(c, F)                   # 原点のまわり
    Wb = np.array([0.0, 0.0, m.body_mass[bid_base] * G])
    F = F + Wb; M0 = M0 + np.cross(d.xipos[bid_base], Wb)
    if F[2] <= 1e-6:
        return F, M0, np.array([np.nan, np.nan]), np.nan
    px, py = -M0[1] / F[2], M0[0] / F[2]
    Mz = M0[2] - (px * F[1] - py * F[0])
    return F, M0, np.array([px, py]), Mz


def init_natural(m, d, qa, va, w0, Hp):
    """初めの状態を「本当の体の」自然な逆回りに合わせる: 動く側（腰の点から先の全部）の重心が脚の軸の上・高さ Hp に止まり、
    その運動量が 0。ヨーは w0。直動の各軸で動く質量が違う（x の台車は x だけ）ので、部分木の質量の比で解く。"""
    import mujoco
    ids = {n: m.body(n).id for n in ("cx", "cy", "cz")}
    d.qvel[:] = 0.0; d.qvel[va["yaw"]] = w0
    d.qpos[qa["sx"]] = d.qpos[qa["sy"]] = d.qpos[qa["sz"]] = 0.0
    for _ in range(3):
        mujoco.mj_forward(m, d); mujoco.mj_subtreeVel(m, d)
        Mx = m.body_subtreemass[ids["cx"]]; My = m.body_subtreemass[ids["cy"]]; Mz = m.body_subtreemass[ids["cz"]]
        c = d.subtree_com[ids["cx"]]
        d.qpos[qa["sx"]] -= c[0]                                   # x は部分木の全部が動く
        d.qpos[qa["sy"]] -= c[1] * Mx / My
        d.qpos[qa["sz"]] -= (c[2] - Hp) * Mx / Mz
        P = Mx * d.subtree_linvel[ids["cx"]]
        d.qvel[va["sx"]] -= P[0] / Mx
        d.qvel[va["sy"]] -= P[1] / My
        d.qvel[va["sz"]] -= P[2] / Mz
    mujoco.mj_forward(m, d)


def run(p, mode="soft", td=0.05, plan=None, ctrl=None, v_target=None, record=False, nom=None, stop_on_fail=False):
    """1 回投げる。p: 本当の体（個体差入り）。nom: 制御が知っている名目の体（既定 NOM）。

    脚は世界に固定し、床に要る力（摩擦・CoP・浮き・ヨーのモーメント）を毎刻み測る。限界との比が 1 を超えたら
    「そこで足が滑る・倒れる・浮く」と判定する（越えた後の動きは追わない。越えた時の速さ v_lim を記録）。
    mode: lock（逆回りなし。腰の点を脚の真上に固定）/ stiff_ff / stiff_fb / stiff_pred / soft
    td  : 測り（センサー＋判断）の遅れ [s]。直動・ヨー・傾きの全部の帰還に入る
    """
    import mujoco
    plan = {**PLAN, **(plan or {})}; ctrl = {**CTRL, **(ctrl or {})}
    # 制御が知っている体: 名目（NOM）。ただし動く側の全体の質量は、投げる前に量れる（止まって直動の力を測る）ので本当の値
    nom = dict(nom or NOM); nom["Mu"] = p["Mu"]
    fl = load("flight")
    vt = v_target or ((fl["robot"]["v85"] if fl else 29.31) + plan["dv"])   # 計画の放つ速さ（85 m に要る速さ＋余裕 dv）
    m = build(p); d = mujoco.MjData(m)
    dt = m.opt.timestep
    jid = {n: m.joint(n).id for n in ("sx", "sy", "sz", "tilt", "yaw", "grip")}
    qa = {n: m.jnt_qposadr[jid[n]] for n in jid}; va = {n: m.jnt_dofadr[jid[n]] for n in jid}
    bb = m.body("base").id
    sh = m.site("head").id; shand = m.site("hand").id
    cz_id = m.body("cz").id
    Rn = nom["a"] + nom["Lw"]
    Mu_n = nom["Mu"] - 1.0
    _v6 = np.zeros(6)

    def vel_site(i):
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, i, _v6, 0); return _v6[3:].copy()

    def vel_cz():
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, cz_id, _v6, 0); return _v6[3:].copy()
    w0 = plan["v0"] / Rn
    psi0 = 0.0
    beta = plan["beta0"]
    d.qpos[qa["tilt"]] = beta
    d.qpos[qa["yaw"]] = psi0
    c0 = counter_orbit(p, psi0, beta) if mode != "lock" else np.zeros(3)
    d.qpos[qa["sx"]], d.qpos[qa["sy"]], d.qpos[qa["sz"]] = c0
    d.qpos[qa["grip"]:qa["grip"] + 4] = [1, 0, 0, 0]
    d.qvel[va["yaw"]] = w0
    n_ax = Ry(beta) @ np.array([0, 0, 1.0])
    cv = np.cross(w0 * n_ax, c0)
    d.qvel[va["sx"]], d.qvel[va["sy"]], d.qvel[va["sz"]] = cv
    mujoco.mj_forward(m, d)
    ndl = int(round(td / dt))
    buf = []
    I_eff = nom["mh"] * Rn ** 2 + nom["Iu"] + Mu_n * (nom["mh"] * Rn / (Mu_n + nom["mh"])) ** 2
    alpha = plan["tau_plan"] / I_eff
    # 逆回りをすると、ハンマーは腰の軸ではなく「上の側とハンマーの共通の重心」のまわりを回る → 半径は R Mu/(Mu+m)
    R_eff = Rn if mode == "lock" else Rn * Mu_n / (Mu_n + nom["mh"])
    w0 = plan["v0"] / R_eff
    if mode == "lock":
        d.qvel[va["yaw"]] = w0
        d.qvel[va["sx"]] = d.qvel[va["sy"]] = d.qvel[va["sz"]] = 0.0
        mujoco.mj_forward(m, d)
    else:
        init_natural(m, d, qa, va, w0, p["Hp"])
    wt = vt / R_eff
    Ts = plan["t_settle"]
    T_spin = (wt - w0) / alpha + 0.15
    T_end = Ts + 1.6 * T_spin + 1.5
    n = int(round(min(T_end, plan["T_max"]) / dt))
    kx = lambda f, M: (M * (2 * np.pi * f) ** 2, 2 * ctrl["zeta"] * M * 2 * np.pi * f)
    kpS, kdS = kx(ctrl["f_stiff"], Mu_n + nom["mh"])
    kpW, kdW = kx(ctrl["f_soft"], Mu_n + nom["mh"])
    It = nom["Iu"] + nom["mh"] * Rn ** 2
    kpT, kdT = kx(ctrl["f_tilt"], It)
    # やわらかい側: 位置を低域に通してから中心へ（回る成分を押さえないため）。2 次のバターワース、f_lp
    f_lp = ctrl["f_lp"]; wl = 2 * np.pi * f_lp
    lp = np.zeros((2, 3))                      # [位置, 速さ] の低域の状態（各軸）
    lp2 = np.zeros((2, 3))
    lim = dict(xh=p["foot"] / 2, yh=p["stance"] / 2 + p["fw"] / 2)
    out = dict(mode=mode, td=td, ok=False, fail=None, t_fail=None, v_lim=None, T_spin=T_spin, R_eff=R_eff, w_target=wt)
    pk = dict(Fs=0.0, Fz_s=0.0, tau_yaw=0.0, tau_tilt=0.0, slide=0.0, zslide=0.0, cop=0.0, fric=0.0, yawr=0.0,
              Nmin=1e9, Nmax=0.0, zmin=9.0)
    rec = [] if record else None
    released = None
    best_el = -1.0; arm_rel = False; cand = None
    w_ref, psi_ref, reached = w0, psi0, False
    for k in range(n):
        t = k * dt
        ts = t - Ts                                       # 速さを上げ始めてからの時間
        # 計画: 角加速度 α（トルクは 0.3 s で立ち上げる）で、測ったハンマーの速さ（遅れつき）が目標に届くまで上げる
        if ts < 0 or reached:
            a_ref = 0.0
        else:
            a_ref = alpha * min(ts / 0.3, 1.0)
        w_ref += a_ref * dt; psi_ref += w_ref * dt
        frac = float(np.clip((w_ref - w0) / max(wt - w0, 1e-6), 0.0, 1.0))
        fb_ = plan.get("f_beta", 1.0)                     # 傾きを上げるのは、上げる時間の最後の f_beta の間
        b_ref = plan["beta0"] + (plan["beta1"] - plan["beta0"]) * float(np.clip((frac - (1 - fb_)) / fb_, 0.0, 1.0))
        spinning = a_ref > 0
        st = np.array([d.qpos[qa["sx"]], d.qpos[qa["sy"]], d.qpos[qa["sz"]], d.qvel[va["sx"]], d.qvel[va["sy"]], d.qvel[va["sz"]],
                       d.qpos[qa["yaw"]], d.qvel[va["yaw"]], d.qpos[qa["tilt"]], d.qvel[va["tilt"]],
                       *(d.site_xpos[sh] - d.site_xpos[shand]), *(d.site_xpos[shand] - d.xpos[cz_id]),
                       *(vel_site(sh) - vel_cz())])
        buf.append(st)
        sd = buf[max(0, len(buf) - 1 - ndl)]
        if len(buf) > ndl + 5:
            buf.pop(0)
        # 関節の測り（直動・傾き・ヨーの角と速さ）はその関節のエンコーダーで、遅れなし（局所のサーボ）。
        # 遅れ td が入るのは、ハンマーの向き（握りの力のセンサー・カメラ）と、それを使う体全体の判断
        cpos_d, cvel_d = sd[0:3], sd[3:6]                 # 遅れた同じ時刻の組（共通の重心の推定に使う）
        cpos, cvel = st[0:3], st[3:6]
        yaw_m, yawd_m, tilt_m, tiltd_m = st[6], st[7], st[8], st[9]
        yawd_d = sd[7]; tilt_d = sd[8]
        hd = sd[10:13]
        hd_hand = sd[13:16] + hd                          # 腰の点から頭まで
        hdv = sd[16:19]                                   # 腰の点に対する頭の速さ
        # ヨー
        Kw = I_eff * 2 * np.pi * ctrl["f_yaw"]
        w_now = yawd_m
        tau_y = I_eff * a_ref + Kw * (w_ref - w_now)
        tau_y = float(np.clip(tau_y, -ctrl["tau_yaw"], ctrl["tau_yaw"]))
        tau_t = float(np.clip(kpT * (b_ref - tilt_m) - kdT * tiltd_m, -ctrl["tau_tilt"], ctrl["tau_tilt"]))
        Fg = np.array([0.0, 0.0, (Mu_n + nom["mh"]) * G])
        if mode == "soft2":
            # 事後（32.9）: 低域を 4 次（2 次のバターワースを 2 段）にして、回る成分の残り（とくに速さの項）を落とす
            acc = wl * wl * (cpos_d - lp[0]) - np.sqrt(2) * wl * lp[1]
            lp[1] += acc * dt; lp[0] += lp[1] * dt
            acc2 = wl * wl * (lp[0] - lp2[0]) - np.sqrt(2) * wl * lp2[1]
            lp2[1] += acc2 * dt; lp2[0] += lp2[1] * dt
            F = Fg + (-kpW * lp2[0] - kdW * lp2[1])
        elif mode == "soft":
            # 上の側の位置を低域に通し（回る成分を落とす）、その平均だけを弱いばねで脚の上に戻す。
            # 質量の模型を使わない（上の側とハンマーが勝手に共通の重心のまわりを回り合う）。
            # 低域の切れ目 f_lp は回る速さ（1 Hz 以上）より下、戻すばね f_soft はさらにその下（遅れの位相で不安定にしない）
            acc = wl * wl * (cpos_d - lp[0]) - np.sqrt(2) * wl * lp[1]
            lp[1] += acc * dt; lp[0] += lp[1] * dt
            F = Fg + (-kpW * lp[0] - kdW * lp[1])
        elif mode == "soft_com":
            # （初めに試した形）名目の質量で共通の重心を推定して、それを戻す
            xh_rel = cpos_d + hd_hand
            vh_rel = cvel_d + hdv
            csys = (Mu_n * cpos_d + nom["mh"] * xh_rel) / (Mu_n + nom["mh"])
            vsys = (Mu_n * cvel_d + nom["mh"] * vh_rel) / (Mu_n + nom["mh"])
            kpC, kdC = kx(1.0, Mu_n + nom["mh"])
            F = Fg + (-kpC * csys - kdC * vsys)
        elif mode == "lock":
            F = Fg + kpS * (0 - cpos) + kdS * (0 - cvel)
        else:
            if mode == "stiff_ff":
                c_ref = counter_orbit(nom, psi_ref, b_ref)
                n_ax = Ry(b_ref) @ np.array([0, 0, 1.0])
                cv_ref = np.cross(w_ref * n_ax, c_ref)
            else:
                e = hd / max(np.linalg.norm(hd), 1e-9)
                n_ax = Ry(tilt_d) @ np.array([0, 0, 1.0])
                if mode == "stiff_pred":
                    ang = yawd_d * td
                    e = e * np.cos(ang) + np.cross(n_ax, e) * np.sin(ang) + n_ax * np.dot(n_ax, e) * (1 - np.cos(ang))
                c_ref = -nom["mh"] * Rn / (Mu_n + nom["mh"]) * e
                cv_ref = np.cross(yawd_m * n_ax, c_ref)
            F = Fg + kpS * (c_ref - cpos) + kdS * (cv_ref - cvel)
        F = np.clip(F, -ctrl["F_max"], ctrl["F_max"] + Fg[2])
        d.ctrl[:] = [F[0], F[1], F[2], tau_t, tau_y]
        # ---- 床に要る力（この刻みの状態と力で。前もって forward してから測り、それから進める）
        mujoco.mj_forward(m, d)
        Fg_, M0, cop, Mz = grf(m, d, bb)
        mujoco.mj_step(m, d)
        hpos = d.site_xpos[sh]; hvel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sh, hvel, 0)
        v_h = hvel[3:]; sp = float(np.linalg.norm(v_h))
        N = float(Fg_[2])
        fric = float(np.hypot(Fg_[0], Fg_[1]) / max(p["mu"] * N, 1e-6)) if N > 0 else 9.9
        copr = float(max(abs(cop[0]) / lim["xh"], abs(cop[1]) / lim["yh"])) if N > 0 else 9.9
        Mcap = p["mu"] * max(N, 0) * (p["stance"] / 2 + 0.08)
        yawr = float(abs(Mz) / max(Mcap, 1e-6)) if N > 0 else 9.9
        if t >= Ts:
            pk["Fs"] = max(pk["Fs"], float(np.hypot(F[0], F[1]))); pk["Fz_s"] = max(pk["Fz_s"], float(F[2]))
            pk["tau_yaw"] = max(pk["tau_yaw"], abs(tau_y)); pk["tau_tilt"] = max(pk["tau_tilt"], abs(tau_t))
            pk["slide"] = max(pk["slide"], float(np.hypot(d.qpos[qa["sx"]], d.qpos[qa["sy"]])))
            pk["zslide"] = max(pk["zslide"], float(abs(d.qpos[qa["sz"]])))
            pk["cop"] = max(pk["cop"], copr); pk["fric"] = max(pk["fric"], fric); pk["yawr"] = max(pk["yawr"], yawr)
            pk["Nmin"] = min(pk["Nmin"], N); pk["Nmax"] = max(pk["Nmax"], N); pk["zmin"] = min(pk["zmin"], float(hpos[2]))
        if record and k % 4 == 0:
            rec.append([t, float(d.qvel[va["yaw"]]), sp, float(d.qpos[qa["sx"]]), float(d.qpos[qa["sy"]]), float(d.qpos[qa["sz"]]),
                        float(cop[0]), float(cop[1]), N, fric, float(Mz), yawr, float(hpos[2]), tau_y, float(F[0]), float(F[1]), float(F[2])])
        bad = None
        if N <= 0:
            bad = "hop"
        elif copr > 1.0:
            bad = "tip"
        elif fric > 1.0:
            bad = "slip"
        elif yawr > 1.0:
            bad = "spin"
        elif hpos[2] < 0.03:
            bad = "ground"
        elif max(abs(d.qpos[qa["sx"]]), abs(d.qpos[qa["sy"]])) > 0.34 or abs(d.qpos[qa["sz"]]) > 0.24:
            bad = "slide_end"
        elif not np.isfinite(d.qpos).all():
            bad = "nan"
        if t < Ts:
            bad = None                                     # 揺れが収まるまでは判定しない
        if bad and out["fail"] is None:
            out.update(fail=bad, t_fail=float(t), v_lim=sp)
            if stop_on_fail:
                break
        v_meas = float(np.linalg.norm(cvel_d + hdv))       # 測ったハンマーの速さ（遅れつき）
        if ts >= 0 and not reached and (v_meas >= vt or w_ref >= 1.3 * wt):
            reached = True; out["t_reach"] = float(t)
        if reached:
            arm_rel = True
        if arm_rel:
            el = float(np.arcsin(np.clip(v_h[2] / max(sp, 1e-9), -1, 1)))
            if el < b_ref - Rd(8):                         # 上向きの角が回る面の傾きの近くに来るまで待つ
                best_el = -1.0
            elif el >= best_el:
                best_el = el; cand = (t, sp, el, hpos.copy(), v_h.copy())
            elif el < best_el - Rd(0.5):
                released = cand; break
    out["peak"] = pk
    if released is not None:
        t_r, sp, el, hp, vh = released
        hdir = vh[:2] / np.linalg.norm(vh[:2])
        rng, _ = fly(sp, el, h0=float(hp[2]), x0=0.0, y0=0.0)
        land = hp[:2] + hdir * (rng + R_CIRCLE)
        dist = float(np.linalg.norm(land) - R_CIRCLE)
        out.update(released=True, t_rel=float(t_r), v=float(sp), ang=float(D(el)), h=float(hp[2]), dist=dist)
    else:
        out["released"] = False
    out["ok"] = bool(out["released"] and out["fail"] is None and out.get("dist", 0) >= TARGET)
    if record:
        out["rec"] = rec
    return out


def indiv(seed, n=16):
    """個体差（制御は名目の NOM しか知らない）。"""
    rng = np.random.default_rng(seed)
    ps = []
    for i in range(n):
        p = dict(NOM)
        p["mu"] = float(rng.uniform(0.5, 0.8))                 # 靴とサークル（コンクリート）
        p["Mu"] = float(NOM["Mu"] * (1 + rng.uniform(-0.1, 0.1)))  # 上の側の質量 ±10 %
        p["dCoM"] = tuple(float(x) for x in rng.uniform(-0.02, 0.02, 2))  # 上の側の重心のずれ ±2 cm
        p["Lw"] = float(rng.uniform(1.175, 1.215) - D_HEAD / 2)  # ハンマーの長さ（規則の幅）
        p["a"] = float(NOM["a"] + rng.uniform(-0.03, 0.03))     # 腕の長さ ±3 cm
        p["Iu"] = float(NOM["Iu"] * (1 + rng.uniform(-0.2, 0.2)))
        ps.append(p)
    return ps


def check_main():
    fl = load("flight") or flight_main()
    out = {}
    for mode in ("lock", "soft", "stiff_ff", "stiff_fb", "stiff_pred"):
        for td in (0.0, 0.05):
            r = run(dict(NOM), mode=mode, td=td)
            out[f"{mode}@{td}"] = {k: v for k, v in r.items() if k != "rec"}
            pk = r["peak"]
            print(f"[check] {mode:10s} td {td:.2f}: ok {r['ok']} fail {r['fail']}@{r['t_fail']} vlim {r['v_lim']} | v {r.get('v', 0):.2f} ang {r.get('ang', 0):.1f} "
                  f"h {r.get('h', 0):.2f} dist {r.get('dist', 0):.1f} | Fs {pk['Fs']:.0f} slide {pk['slide']*100:.1f} cm z {pk['zslide']*100:.1f} "
                  f"cop {pk['cop']:.2f} fric {pk['fric']:.2f} yaw {pk['yawr']:.2f} N {pk['Nmin']:.0f}..{pk['Nmax']:.0f} zmin {pk['zmin']:.2f} T_spin {r['T_spin']:.2f}")
    save("check", out)


MODES = ("lock", "stiff_ff", "stiff_fb", "stiff_pred", "soft")
TDS = (0.0, 0.02, 0.05, 0.10)
SEED = 12


def _job(args):
    p, kw = args
    r = run(p, **kw)
    r.pop("rec", None)
    return r


def pool_map(jobs):
    from multiprocessing import Pool
    with Pool(4) as pl:
        return pl.map(_job, jobs, chunksize=1)


def summarize(rs):
    ok = [r["ok"] for r in rs]
    k = int(sum(ok)); n = len(ok)
    vl = [r["v_lim"] if r["v_lim"] is not None else (r.get("v") or 0) for r in rs]
    fails = {}
    for r in rs:
        if r["fail"]:
            fails[r["fail"]] = fails.get(r["fail"], 0) + 1
    pk = {q: [r["peak"][q] for r in rs] for q in ("cop", "fric", "yawr", "Nmin", "Fs", "zmin", "slide", "zslide", "tau_yaw")}
    dist = [r["dist"] for r in rs if r.get("released")]
    return dict(k=k, n=n, p=k / n, fails=fails, v_lim=vl,
                cop_med=float(np.median(pk["cop"])), cop_max=float(np.max(pk["cop"])),
                fric_med=float(np.median(pk["fric"])), yawr_med=float(np.median(pk["yawr"])),
                Nmin=float(np.min(pk["Nmin"])), Fs_med=float(np.median(pk["Fs"])),
                dist=dist, dist_med=float(np.median(dist)) if dist else None,
                v=[r.get("v") for r in rs], peaks=pk, t_fail=[r["t_fail"] for r in rs])


def main_main():
    ps = indiv(SEED)
    jobs, keys = [], []
    for mode in MODES:
        for td in TDS:
            for i, p in enumerate(ps):
                jobs.append((p, dict(mode=mode, td=td))); keys.append((mode, td, i))
    rs = pool_map(jobs)
    out = {"indiv": ps, "runs": {}}
    for mode in MODES:
        for td in TDS:
            sel = [r for (m_, t_, i), r in zip(keys, rs) if m_ == mode and t_ == td]
            sm = summarize(sel); out["runs"][f"{mode}@{td}"] = dict(summary=sm, runs=sel)
            print(f"[main] {mode:10s} td {td:.2f}: {sm['k']:2d}/16  fails {sm['fails']}  cop med {sm['cop_med']:.2f} max {sm['cop_max']:.2f} "
                  f"fric {sm['fric_med']:.2f} yaw {sm['yawr_med']:.2f} Nmin {sm['Nmin']:.0f} Fs {sm['Fs_med']:.0f} dist {sm['dist_med']}")
    save("main", out)


def speed_main():
    """放つ速さを上げる（soft、t_d 50 ms、16 体）。つり合いは速さで決まるか。"""
    ps = indiv(SEED)
    vts = (29.91, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0)
    jobs, keys = [], []
    for vt in vts:
        for i, p in enumerate(ps):
            jobs.append((p, dict(mode="soft", td=0.05, v_target=vt, plan=dict(dv=0.0)))); keys.append((vt, i))
    rs = pool_map(jobs)
    out = {}
    for vt in vts:
        sel = [r for (v_, i), r in zip(keys, rs) if v_ == vt]
        sm = summarize(sel)
        # 引く力の目安: 腰の軸からの距離ではなく、共通の重心のまわりの半径で
        sm["T_est"] = M_HAMMER * vt ** 2 / (sel[0]["R_eff"])
        sm["P_yaw"] = PLAN["tau_plan"] * sel[0]["w_target"]
        sm["d_best"] = best_angle(vt, **{**FLIGHT_NOM, "x0": 0.0})[1]
        out[f"{vt}"] = sm
        print(f"[speed] v {vt:.1f} (best {sm['d_best']:.0f} m): {sm['k']:2d}/16 fails {sm['fails']} cop med {sm['cop_med']:.2f} max {sm['cop_max']:.2f} "
              f"yaw {sm['yawr_med']:.2f} T≈{sm['T_est']:.0f} N, P≈{sm['P_yaw']:.0f} W, dist {sm['dist_med']}")
    save("speed", out)


UPGRADES = {
    "base": {},
    "foot30": dict(foot=0.30),                    # 足を 26 → 30 cm
    "ballast30": dict(Mb=60.0),                   # 脚の側に 30 kg の重り（制御は上の側しか見ないので名目は同じ）
    "hand3": dict(hz=0.03),                       # 握りを回る中心より 3 cm 上に（ワイヤーの垂れの打ち消し）
    "tau60": "plan",                              # 計画のトルク 80 → 60 N·m（ゆっくり回す）
}


def upgrade_main():
    ps = indiv(SEED)
    jobs, keys = [], []
    for name, mod in UPGRADES.items():
        for i, p in enumerate(ps):
            if mod == "plan":
                jobs.append((p, dict(mode="soft", td=0.05, plan=dict(tau_plan=60.0))))
            else:
                q = {**p, **mod}
                jobs.append((q, dict(mode="soft", td=0.05)))
            keys.append((name, i))
    rs = pool_map(jobs)
    out = {}
    for name in UPGRADES:
        sel = [r for (n_, i), r in zip(keys, rs) if n_ == name]
        sm = summarize(sel); out[name] = sm
        print(f"[upgrade] {name:10s}: {sm['k']:2d}/16 fails {sm['fails']} cop med {sm['cop_med']:.2f} max {sm['cop_max']:.2f} yaw {sm['yawr_med']:.2f} dist {sm['dist_med']}")
    save("upgrade", out)


def errors_main():
    """計算: soft・t_d 50 ms の 16 体を刻み 0.25 ms でも。統計: Wilson・ブートストラップ（summary で）。"""
    ps = indiv(SEED)
    jobs = [({**p, "dt": 2.5e-4}, dict(mode="soft", td=0.05)) for p in ps]
    rs = pool_map(jobs)
    base = load("main")["runs"]["soft@0.05"]["runs"]
    flips = sum(int(a["ok"] != b["ok"]) for a, b in zip(base, rs))
    dd = [b["dist"] - a["dist"] for a, b in zip(base, rs) if a.get("released") and b.get("released")]
    dc = [b["peak"]["cop"] - a["peak"]["cop"] for a, b in zip(base, rs)]
    out = dict(summary=summarize(rs), flips=flips, d_dist=dd, d_cop=dc,
               d_dist_med=float(np.median(np.abs(dd))), d_cop_max=float(np.max(np.abs(dc))))
    print(f"[errors] dt 0.25 ms: {out['summary']['k']}/16, flips {flips}, |Δdist| med {out['d_dist_med']:.2f} m, |Δcop| max {out['d_cop_max']:.3f}")
    save("errors", out)


SYS = {
    "c_grip5": ("p", dict(c_grip=5.0)), "c_grip60": ("p", dict(c_grip=60.0)),
    "f_soft0.08": ("ctrl", dict(f_soft=0.08)), "f_soft0.3": ("ctrl", dict(f_soft=0.3)),
    "f_lp0.4": ("ctrl", dict(f_lp=0.4)), "f_lp1.0": ("ctrl", dict(f_lp=1.0)),
    "tau110": ("plan", dict(tau_plan=110.0)),
    "beta35": ("plan", dict(beta1=Rd(35))), "beta45": ("plan", dict(beta1=Rd(45))),
    "v0_12": ("plan", dict(v0=12.0)), "v0_16": ("plan", dict(v0=16.0)),
}


def sys_main():
    ps = indiv(SEED)
    jobs, keys = [], []
    for name, (kind, mod) in SYS.items():
        for i, p in enumerate(ps):
            if kind == "p":
                jobs.append(({**p, **mod}, dict(mode="soft", td=0.05)))
            else:
                jobs.append((p, {"mode": "soft", "td": 0.05, kind: mod}))
            keys.append((name, i))
    for td in (0.0, 0.05):
        for i, p in enumerate(ps):
            jobs.append((p, dict(mode="stiff_fb", td=td, ctrl=dict(f_stiff=3.0)))); keys.append((f"stiff3Hz@{td}", i))
    rs = pool_map(jobs)
    out = {}
    names = list(SYS) + ["stiff3Hz@0.0", "stiff3Hz@0.05"]
    for name in names:
        sel = [r for (n_, i), r in zip(keys, rs) if n_ == name]
        sm = summarize(sel); out[name] = sm
        print(f"[sys] {name:13s}: {sm['k']:2d}/16 fails {sm['fails']} cop med {sm['cop_med']:.2f} max {sm['cop_max']:.2f} yaw {sm['yawr_med']:.2f} dist {sm['dist_med']}")
    # ヨーの摩擦の上限の見積もり × 0.7（後から: 比の最大を 1/0.7 倍して判定し直す）
    base = load("main")["runs"]["soft@0.05"]["runs"]
    out["Mcap0.7"] = dict(k_spin=int(sum(r["peak"]["yawr"] / 0.7 > 1.0 for r in base)), yawr_max=float(max(r["peak"]["yawr"] for r in base)))
    print(f"[sys] Mcap×0.7: {out['Mcap0.7']['k_spin']}/16 would spin (yaw ratio max {out['Mcap0.7']['yawr_max']:.2f})")
    save("sys", out)


def posthoc_main():
    """事後（32.9）: soft の遅れへの依存は、低域の残りの回る力の位相のせいか。soft2（4 次の低域）で確かめる。"""
    ps = indiv(SEED)
    jobs, keys = [], []
    for td in TDS:
        for i, p in enumerate(ps):
            jobs.append((p, dict(mode="soft2", td=td))); keys.append((f"soft2@{td}", i))
    for name, kw in (("soft2_tau110", dict(plan=dict(tau_plan=110.0))), ("soft2_v0_12", dict(plan=dict(v0=12.0))),
                     ("soft2_flp1.0", dict(ctrl=dict(f_lp=1.0)))):
        for i, p in enumerate(ps):
            jobs.append((p, dict(mode="soft2", td=0.05, **kw))); keys.append((name, i))
    for i, p in enumerate(ps):
        jobs.append(({**p, "foot": 0.30, "Mb": 60.0}, dict(mode="soft2", td=0.10, plan=dict(tau_plan=110.0)))); keys.append(("soft2_foot30_ballast30_tau110@0.1", i))
    rs = pool_map(jobs)
    out = {}
    for name in dict.fromkeys(k for k, _ in keys):
        sel = [r for (n_, i), r in zip(keys, rs) if n_ == name]
        sm = summarize(sel); out[name] = sm
        print(f"[posthoc] {name:34s}: {sm['k']:2d}/16 fails {sm['fails']} cop med {sm['cop_med']:.2f} max {sm['cop_max']:.2f} Fs {sm['Fs_med']:.0f} yaw {sm['yawr_med']:.2f} dist {sm['dist_med']}")
    save("posthoc", out)


def wilson(k, n, z=1.96):
    ph = k / n; den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


def boot_med(x, B=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, (B, len(x))), axis=1)
    return [float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def summary_main():
    mn = load("main"); ph = load("posthoc")
    out = {"main": {}, "posthoc": {}}
    for key, r in mn["runs"].items():
        sm = r["summary"]
        out["main"][key] = dict(k=sm["k"], ci=wilson(sm["k"], 16), fails=sm["fails"], cop=boot_med(sm["peaks"]["cop"]),
                                v_lim=boot_med(sm["v_lim"]), dist=boot_med(sm["dist"]), fric=boot_med(sm["peaks"]["fric"]),
                                Fs=boot_med(sm["peaks"]["Fs"]), tau_yaw=boot_med(sm["peaks"]["tau_yaw"]), Nmin=float(sm["Nmin"]))
        o = out["main"][key]
        print(f"{key:16s} {o['k']:2d}/16 CI [{o['ci'][0]:.2f},{o['ci'][1]:.2f}] cop {o['cop'][0]:.3g} [{o['cop'][1]:.3g},{o['cop'][2]:.3g}] "
              f"v_lim {o['v_lim'][0]:.1f} dist {o['dist'][0] if o['dist'] else None} Fs {o['Fs'][0]:.0f} tau {o['tau_yaw'][0]:.0f}")
    for key, sm in ph.items():
        out["posthoc"][key] = dict(k=sm["k"], ci=wilson(sm["k"], 16), cop=boot_med(sm["peaks"]["cop"]))
    save("summary", out)


def figure_main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "IPAGothic", "DejaVu Sans"]
    SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
    fl, mn, sp, up, sy, ph = (load(k) for k in ("flight", "main", "speed", "upgrade", "sys", "posthoc"))
    r = run(dict(NOM), mode="soft", td=0.05, record=True)
    R = np.array(r["rec"])
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.8))
    # (a) 記録と放つ速さ
    a = ax[0, 0]; c = fl["curve"]
    a.plot(c["v"], c["d_best"], color=SER[0], lw=2, marker="o", ms=4, label="空気の抵抗あり（人：サークルの前で放つ）")
    a.plot(c["v"], c["d_robot"], color=SER[1], lw=2, ls="--", label="空気の抵抗あり（その場で回るロボット）")
    a.plot(c["v"], c["d_noair"], color=SER[2], lw=2, ls=":", label="空気の抵抗なし")
    a.axhline(TARGET, color="#666666", lw=1); a.text(24.2, TARGET + 1.5, "85 m", fontsize=8, color="#444444")
    a.axvline(fl["robot"]["v85"], color="#666666", lw=1, ls="--")
    a.text(fl["robot"]["v85"] + 0.15, 55, f"v85 = {fl['robot']['v85']:.2f} m/s", fontsize=8, color="#444444")
    a.set_xlabel("放つ速さ [m/s]"); a.set_ylabel("記録 [m]（一番遠くへ飛ぶ角）"); a.legend(fontsize=7.5)
    a.set_title("(a) 85 m に要る速さ", fontsize=10)
    # (b) 名目の 1 体（soft、t_d 50 ms）の速さ
    a = ax[0, 1]
    a.plot(R[:, 0], R[:, 2], color=SER[0], lw=1.5, label="ハンマーの頭の速さ [m/s]")
    a.axhline(fl["robot"]["v85"], color="#666666", lw=1, ls="--"); a.text(0.1, fl["robot"]["v85"] + 0.6, "v85", fontsize=8, color="#444444")
    a.axvspan(0, PLAN["t_settle"], color="#dddddd", alpha=0.5); a.text(0.05, 16.5, "揺れが\n収まるのを\n待つ（判定\nしない）", fontsize=7)
    a.set_xlabel("時間 [s]"); a.set_ylabel("速さ [m/s]"); a.legend(fontsize=7.5, loc="lower right")
    a.set_title(f"(b) 回転台のロボット（soft、遅れ 50 ms）：{r['v']:.1f} m/s・{r['dist']:.1f} m", fontsize=10)
    # (c) CoP の軌跡と足の外形
    a = ax[0, 2]
    hx, hy = NOM["foot"] / 2, NOM["stance"] / 2 + NOM["fw"] / 2
    for sgn in (1, -1):
        y0 = sgn * NOM["stance"] / 2
        a.add_patch(plt.Rectangle((-hx, y0 - NOM["fw"] / 2), NOM["foot"], NOM["fw"], fc="#eeeeee", ec="#888888"))
    a.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy], color="#888888", lw=1, ls="--")
    sel = R[:, 0] >= PLAN["t_settle"]
    a.plot(R[sel, 6] * 100 / 100, R[sel, 7], color=SER[5], lw=0.6, label="CoP（判定の間）")
    a.set_aspect("equal"); a.set_xlim(-0.35, 0.35); a.set_ylim(-0.35, 0.35)
    a.set_xlabel("前後 x [m]"); a.set_ylabel("横 y [m]"); a.legend(fontsize=7.5, loc="upper right")
    a.set_title(f"(c) 足裏の圧力の中心（CoP の比の最大 {r['peak']['cop']:.2f}）", fontsize=10)
    # (d) 方式 × 遅れ
    a = ax[1, 0]; tds = [0, 20, 50, 100]
    labs = {"lock": "lock（逆回りなし）", "stiff_ff": "stiff_ff（計画で位置）", "stiff_fb": "stiff_fb（測りで位置）",
            "stiff_pred": "stiff_pred（予測で位置）", "soft": "soft（やわらかく任せる）"}
    for i, (mode, lab) in enumerate(labs.items()):
        ks = [mn["runs"][f"{mode}@{td}"]["summary"]["k"] for td in TDS]
        a.plot(tds, ks, marker="os^vD"[i], ms=7, lw=2, color=SER[i], label=lab)
    ks = [ph[f"soft2@{td}"]["k"] for td in TDS]
    a.plot(tds, ks, marker="P", ms=7, lw=1.5, ls="--", color=SER[5], label="soft2（事後：4 次の低域）")
    a.set_xlabel("遅れ t_d [ms]"); a.set_ylabel("成功の数 / 16"); a.set_ylim(-0.8, 16.8); a.legend(fontsize=7)
    a.set_title("(d) 逆回りの作り方と遅れ（硬い方式はすべて 0/16）", fontsize=10)
    # (e) 速さを上げる
    a = ax[1, 1]
    vs = sorted(sp, key=float)
    a.plot([float(v) for v in vs], [sp[v]["cop_med"] for v in vs], marker="o", ms=7, lw=2, color=SER[0], label="CoP の比の最大（中央値、16 体）")
    a.axhline(1.0, color="#666666", lw=1); a.text(30.0, 1.01, "倒れる", fontsize=8, color="#444444")
    for v in vs:
        a.text(float(v), sp[v]["cop_med"] - 0.06, f"{sp[v]['k']}/16\n{sp[v]['T_est']/1000:.1f} kN", fontsize=7, ha="center", va="top")
    a.set_ylim(0.5, 1.1); a.set_xlabel("放つ速さ [m/s]（36 m/s ≈ 126 m）"); a.set_ylabel("CoP の比"); a.legend(fontsize=7.5, loc="lower right")
    a.set_title("(e) 速くしても、つり合いは変わらない（引く力が増える）", fontsize=10)
    # (f) 改良と系統
    a = ax[1, 2]
    items = [("名目", up["base"]), ("足 30 cm", up["foot30"]), ("脚に +30 kg", up["ballast30"]), ("握り +3 cm", up["hand3"]),
             ("トルク 60", up["tau60"]), ("トルク 110", sy["tau110"]), ("v0 12 m/s", sy["v0_12"]), ("低域 1.0 Hz", sy["f_lp1.0"]),
             ("握りの粘り 5", sy["c_grip5"])]
    ys = np.arange(len(items))[::-1]
    for y, (nm, smr) in zip(ys, items):
        v = min(smr["cop_med"], 1.6)
        a.barh(y, v, height=0.6, color=SER[0] if smr["k"] >= 12 else SER[1])
        a.text(v + 0.02, y, f"{smr['k']}/16", va="center", fontsize=8)
    a.axvline(1.0, color="#666666", lw=1)
    a.set_yticks(ys); a.set_yticklabels([n for n, _ in items], fontsize=8); a.set_xlim(0, 1.8)
    a.set_xlabel("CoP の比の最大（中央値）。青：12/16 以上の成功、橙：それ未満")
    a.set_title("(f) soft・遅れ 50 ms：直し方と系統の振り", fontsize=10)
    fig.suptitle("番外編 12：ロボットがハンマー投げで 85 m を超えるには（回転台のロボット、97 kg）", fontsize=12)
    fig.tight_layout()
    out = FIG / "bangai"; out.mkdir(exist_ok=True)
    fig.savefig(out / "bangai12_hammer.png", dpi=130)
    print("saved", out / "bangai12_hammer.png")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "flight"
    {"flight": flight_main, "need": need_main, "check": check_main, "main": main_main, "speed": speed_main, "upgrade": upgrade_main, "errors": errors_main, "sys": sys_main, "posthoc": posthoc_main, "summary": summary_main, "figure": figure_main}[cmd]()
    print(f"done {time.time() - T0:.1f} s")
