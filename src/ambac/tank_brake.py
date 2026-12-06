"""段階 38：戦車型の止まり方（矢状面、バッチ計算）.

車体（前後 x・上下 z・縦の傾き θ）＋上に載る上半身（腰の関節 φ、ばね＋ダンパー）、
履帯の駆動輪（回転 ω、時計回りが前進）、履帯と地面の滑り（緩和長 σ の 1 次遅れ）、
モーター（トルク上限・動力上限）と摩擦ブレーキ（遅れつき、止まったら保持：Karnopp）。

座標: x 前方, z 上方。角は反時計回り（x から z へ）が正 → θ < 0 が前のめり、φ < 0 が上半身の前倒れ。
N 個の条件を同時に積分する（配列の形は (N,)）。

参考: 滑りと摩擦の曲線 Burckhardt (1993)、軟らかい地面の剪断 Janosi & Hanamoto (1961) / Wong,
緩和長（タイヤの過渡応答）Pacejka、止まり際の固着 Karnopp (1985)。
"""
from __future__ import annotations

import numpy as np

G = 9.80665

# 地面（滑り s ∈ [0,1] → 摩擦係数）。Burckhardt: μ = c1 (1 − e^{−c2 s}) − c3 s
GROUND = {
    "dry": ("burckhardt", 1.2801, 23.99, 0.52),
    "wet": ("burckhardt", 0.857, 33.822, 0.347),
    "soil": ("janosi", 0.55, 0.025, 0.0),        # μmax, K [m]（剪断変形係数）
}


def mu_curve(s, ground, L=0.8, scale=1.0):
    kind, a, b, c = GROUND[ground]
    s = np.clip(s, 0.0, 1.0)
    if kind == "burckhardt":
        return scale * (a * (1 - np.exp(-b * s)) - c * s)
    sl = np.maximum(s * L, 1e-9)
    return scale * a * (1 - (b / sl) * (1 - np.exp(-sl / b)))


def mu_peak(ground, scale=1.0):
    """（最大の μ を与える滑り, 最大の μ）."""
    s = np.linspace(1e-4, 1, 20001)
    m = mu_curve(s, ground, scale=1.0)
    i = int(np.argmax(m))
    return s[i], scale * m[i]


MU_PK = {g: float(mu_peak(g)[1]) for g in GROUND}
MU_SLOPE = {g: float((mu_curve(1e-4, g) - 0) / 1e-4) for g in GROUND}

NOMINAL = dict(
    m_h=70.0, I_h=70.0 * (0.9**2 + 0.35**2) / 12, h_b=0.30,      # 車体：質量、慣性、重心から接地面まで
    a=0.40, n_w=5, K_s=140000.0, zeta_s=0.30,                     # 履帯の接地長の半分、転輪数、ばね（合計）、減衰比
    m_u=30.0, l_u=0.35, I_u=30.0 * 0.6**2 / 12, w_z=0.25,          # 上半身：質量、腰から重心、慣性、腰の高さ（車体重心から）
    k_w=500.0, zeta_w=0.10,                                       # 腰のばね [Nm/rad]、減衰比
    r=0.10, J=0.10,                                               # 駆動輪の半径、回転部の慣性（両側合計、モーターの換算込み）
    tau_m=100.0, P_m=1500.0, t_m=0.005,                           # モーター：トルク上限（駆動輪で）、動力上限、遅れ
    tau_b=200.0, t_b=0.040,                                       # 摩擦ブレーキ：トルク上限、遅れ
    sigma=0.05, mu_s=1.0, v0=3.0,                                 # 緩和長（状態 9 は履帯のたわみ ξ）、摩擦の倍率、初速
    crr=0.0,                                                      # 転がり抵抗の係数（系統で使う）
)


def make_params(n=1, ground="dry", **over):
    p = {k: np.full(n, float(v)) for k, v in NOMINAL.items() if k != "n_w"}
    for k, v in over.items():
        p[k] = np.broadcast_to(np.asarray(v, float), (n,)).copy()
    p["n"] = n
    p["ground"] = ground
    return p


def sample_bodies(n, seed, ground="dry"):
    """個体差（事前登録の幅）."""
    rng = np.random.default_rng(seed)
    U = lambda lo, hi: rng.uniform(lo, hi, n)
    return make_params(
        n, ground,
        m_h=70 * U(0.9, 1.1), m_u=30 * U(0.9, 1.1), l_u=0.35 * U(0.85, 1.15),
        k_w=500 * U(0.8, 1.2), zeta_w=U(0.05, 0.20), K_s=140000 * U(0.8, 1.2), zeta_s=U(0.2, 0.4),
        P_m=1500 * U(0.9, 1.1), tau_m=100 * U(0.9, 1.1), t_b=U(0.030, 0.060),
        sigma=U(0.03, 0.10), mu_s=U(0.85, 1.15), v0=U(2.5, 3.5),
    )


def derived(p):
    d = {}
    d["wx"] = np.linspace(-1, 1, 5)[None, :] * p["a"][:, None]       # 転輪の前後位置（車体座標）
    d["k_i"] = p["K_s"] / 5
    m_tot = p["m_h"] + p["m_u"]
    d["c_i"] = 2 * p["zeta_s"] * np.sqrt(p["K_s"] * m_tot) / 5
    Iw = p["I_u"] + p["m_u"] * p["l_u"] ** 2
    keff = p["k_w"] - p["m_u"] * G * p["l_u"]
    d["c_w"] = 2 * p["zeta_w"] * np.sqrt(np.maximum(keff, 1.0) * Iw)
    d["m_tot"] = m_tot
    d["m_eq"] = m_tot + p["J"] / p["r"] ** 2
    d["f_u"] = np.sqrt(np.maximum(keff, 1.0) / Iw) / (2 * np.pi)  # 上半身だけの固有振動数（車体固定）
    d["z0"] = p["h_b"] - m_tot * G / p["K_s"]                      # 静止のつり合いの重心の高さ
    return d


# ---------------------------------------------------------------- 止め方（コントローラ）
def profile(t, v0, a_p, T_on, T_off):
    """減速度の計画（滑らかな立ち上がり T_on・保持・滑らかな抜き T_off）。v_ref と a_ref (>0 が減速) を返す。
    v0 = a_p (T_on/2 + T_hold + T_off/2) を満たすよう保持時間を決める（足りなければ a_p を下げる）。"""
    T_hold = v0 / a_p - 0.5 * (T_on + T_off)
    a_eff = np.where(T_hold < 0, v0 / (0.5 * (T_on + T_off) + 1e-9), a_p)
    T_hold = np.maximum(T_hold, 0)
    t1, t2 = T_on, T_on + T_hold
    t3 = t2 + T_off

    def ramp_up(tt, T):  # 0→1 の滑らかな（余弦）立ち上がり と その積分
        x = np.clip(tt / np.maximum(T, 1e-9), 0, 1)
        f = np.where(T > 1e-9, 0.5 * (1 - np.cos(np.pi * x)), 1.0)
        F = np.where(T > 1e-9, T * (0.5 * x - np.sin(np.pi * x) / (2 * np.pi)), 0.0)
        return f, F

    f1, F1 = ramp_up(np.minimum(t, t1), T_on)
    f3, F3 = ramp_up(np.clip(t - t2, 0, T_off), T_off)
    a = a_eff * np.where(t < t1, f1, np.where(t < t2, 1.0, np.where(t < t3, 1 - f3, 0.0)))
    dv = a_eff * (F1 + np.clip(np.minimum(t, t2) - t1, 0, None) + np.where(t > t2, np.minimum(t - t2, T_off) - F3, 0))
    v = np.maximum(v0 - dv, 0.0)
    return v, a, t3


class Strategy:
    """mode:
      'brake'  : 摩擦ブレーキに一定のトルクの指令（段差状、止まったら保持）。level = 指令の減速度 [m/s²]（inf で最大）
      'motor'  : モーターだけで最大の回生（トルク・動力の上限まで）
      'profile': 計画 v_ref を追う（前向き補償＋速さの帰還）。モーター優先、足りない分を摩擦ブレーキ（blend=True）。
                 use_motor=False で摩擦ブレーキだけ（逆向きには押せない）
    """

    def __init__(self, mode, level=np.inf, a_p=None, T_on=0.0, T_off=0.0, blend=True, K_v=20.0, use_motor=True,
                 waist=None):
        self.mode, self.level, self.a_p, self.T_on, self.T_off = mode, level, a_p, T_on, T_off
        self.blend, self.K_v, self.use_motor = blend, K_v, use_motor
        self.waist = waist        # None（受け身）または Waist

    def a_ref(self, t, p):
        """計画の減速度（profile のときだけ、ほかは 0）."""
        n = p["n"]
        if self.mode != "profile":
            return np.zeros(n)
        b = lambda v: np.broadcast_to(np.asarray(v, float), (n,))
        return profile(t, p["v0"], b(self.a_p), b(self.T_on), b(self.T_off))[1]

    def command(self, t, v_t, omega, p, d, nominal_m_eq):
        """モーターのトルクの指令（時計回り＝前進が正）と摩擦ブレーキの大きさの指令（≥0）."""
        n = p["n"]
        if self.mode == "brake":
            lvl = np.broadcast_to(np.asarray(self.level, float), (n,))
            tb = np.where(np.isinf(lvl), p["tau_b"], np.minimum(nominal_m_eq * lvl * p["r"], p["tau_b"]))
            return np.zeros(n), tb
        if self.mode == "motor":
            return -1e9 * np.clip(omega / 2.0, -1, 1), np.zeros(n)   # 上限で切られる。止まり際（履帯 0.2 m/s 以下）は比例で 0 へ
        v_ref, a_ref, _ = profile(t, p["v0"], np.broadcast_to(np.asarray(self.a_p, float), (n,)),
                                  np.broadcast_to(np.asarray(self.T_on, float), (n,)),
                                  np.broadcast_to(np.asarray(self.T_off, float), (n,)))
        F = nominal_m_eq * (-a_ref + self.K_v * (v_ref - v_t))
        tau = F * p["r"]
        tm = motor_limit(tau, omega, p) if self.use_motor else np.zeros(n)
        tb = np.zeros(n)
        if self.blend:
            rest = tau - tm
            tb = np.where((rest < 0) & (omega > 0), np.minimum(-rest, p["tau_b"]), 0.0)
        return tm, tb


class Waist:
    """段階 39：腰のサーボのトルク τ_a（受け身のばね・ダンパーの代わり。上限 tau_max で切る）.
      τ_a = −K_a (φ − φ_r) − C_a (φ̇ − φ̇_r)
      φ_r = κ · atan(a_ref(t + lead) / g)（後ろへ傾ける、上限 phi_max）。κ = 0 なら固めるだけ。
    a_ref は減速の計画（制御が知っている値）。体の実際の減速度は測らない。"""

    def __init__(self, K_a=1500.0, C_a=120.0, kappa=1.0, lead=0.0, tau_max=120.0, phi_max=np.radians(25.0)):
        self.K_a, self.C_a, self.kappa, self.lead, self.tau_max, self.phi_max = K_a, C_a, kappa, lead, tau_max, phi_max

    def ref(self, t, strat, p):
        h = 1e-3
        f = lambda tt: np.clip(self.kappa * np.arctan(strat.a_ref(tt + self.lead, p) / G), -self.phi_max, self.phi_max)
        r0, r1 = f(t), f(t + h)
        return r0, (r1 - r0) / h

    def torque(self, t, ph, wph, strat, p):
        pr, wr = self.ref(t, strat, p)
        tau = -self.K_a * (ph - pr) - self.C_a * (wph - wr)
        return np.clip(tau, -self.tau_max, self.tau_max)


def motor_limit(tau, omega, p):
    tau = np.clip(tau, -p["tau_m"], p["tau_m"])
    lim = p["P_m"] / np.maximum(np.abs(omega), 1e-6)
    return np.clip(tau, -lim, lim)


# ---------------------------------------------------------------- 運動方程式
IDX = dict(x=0, z=1, th=2, ph=3, vx=4, vz=5, wth=6, wph=7, om=8, Ft=9, tb=10, tm=11,
           Eregen=12, Ebrake=13, Eslip=14, Esusp=15, Ewaist=16, Emotor=17, Wpos=18, Wneg=19, Tsat=20)
NS = 21


def init_state(p, d):
    n = p["n"]
    y = np.zeros((n, NS))
    y[:, 1] = d["z0"]
    y[:, 4] = p["v0"]
    y[:, 8] = p["v0"] / p["r"]
    return y


def rhs(t, y, p, d, strat, nominal_m_eq, out=None):
    n = p["n"]
    x, z, th, ph, vx, vz, wth, wph, om, Ft, tb_a, tm_a = (y[:, i] for i in range(12))
    c, s = np.cos(th), np.sin(th)
    # 転輪（車体座標 (wx, −h_b)）の位置と速度
    lx, lz = d["wx"], -p["h_b"][:, None]
    px = x[:, None] + c[:, None] * lx - s[:, None] * lz
    pz = z[:, None] + s[:, None] * lx + c[:, None] * lz
    pvx = vx[:, None] - wth[:, None] * (pz - z[:, None])
    pvz = vz[:, None] + wth[:, None] * (px - x[:, None])
    delta = -pz
    fn = np.where(delta > 0, d["k_i"][:, None] * delta - d["c_i"][:, None] * pvz, 0.0)
    fn = np.maximum(fn, 0.0)
    N = fn.sum(1)
    # 滑り（地面での車体の速さ v_g と履帯の速さ v_t）
    v_g = (fn * pvx).sum(1) / np.maximum(N, 1e-6)
    v_t = p["r"] * om
    # 履帯と地面：たわみ ξ による過渡の滑り κ = ξ/σ（Pacejka の緩和長）＋低速の減衰（止まった後の固着を表す）
    xi = Ft
    kap = np.clip(xi / p["sigma"], -1.0, 1.0)
    mu = mu_curve(np.abs(kap), p["ground"], scale=p["mu_s"]) * np.sign(kap)
    dv = v_t - v_g
    mu_pk = p["mu_s"] * MU_PK[p["ground"]]
    k_lin = MU_SLOPE[p["ground"]] * p["mu_s"] * N / p["sigma"]
    c_x = 2 * 0.5 * np.sqrt(k_lin * p["J"] / p["r"] ** 2) * np.clip(1 - np.abs(v_g) / 0.5, 0, 1)
    Ftr = np.clip(mu * N + c_x * dv, -mu_pk * N, mu_pk * N) - p["crr"] * N * np.tanh(v_g / 0.05)
    dFt = dv - np.abs(v_g) * xi / p["sigma"]
    dFt = np.where((np.abs(xi) >= p["sigma"]) & (np.sign(dFt) == np.sign(xi)), 0.0, dFt)
    s_sig = kap
    Ft = Ftr
    # コントローラ
    tm_c, tb_c = strat.command(t, v_t, om, p, d, nominal_m_eq)
    tm_c = motor_limit(tm_c, om, p)
    dtm = (tm_c - tm_a) / p["t_m"]
    dtb = (tb_c - tb_a) / p["t_b"]
    tm_eff = motor_limit(tm_a, om, p)
    # 駆動輪： J ω̇ = τ_m + τ_brake − r F_t（摩擦ブレーキは Karnopp の固着）
    other = tm_eff - p["r"] * Ft
    tbm = np.maximum(tb_a, 0.0)
    stick = (np.abs(om) < 0.05) & (np.abs(other) <= tbm)
    tbr = np.where(stick, np.clip(-other - p["J"] * om / 0.005, -tbm, tbm), -np.sign(om) * tbm)
    dom = (other + tbr) / p["J"]
    # 地面の力を転輪に配る（摩擦は垂直力に比例）
    fx = Ft[:, None] * fn / np.maximum(N, 1e-6)[:, None]
    Fx_h = fx.sum(1)
    Fz_h = N - p["m_h"] * G
    Mh = ((px - x[:, None]) * fn - (pz - z[:, None]) * fx).sum(1) + p["J"] * dom  # 駆動輪の回転の反動（反時計回り）
    # 腰
    tw = -p["k_w"] * ph - d["c_w"] * wph                     # 車体が上半身に与えるトルク（受け身）
    if strat.waist is not None:
        ta = strat.waist.torque(t, ph, wph, strat, p)        # 腰のサーボ（段階 39）。受け身のばねの代わり
        tw = ta
    else:
        ta = np.zeros(n)
    # 上半身：腰の位置 W = (x,z) + R(θ)(0, w_z)
    wz = p["w_z"]
    Wx, Wz = x - s * wz, z + c * wz
    al, wal = th + ph, wth + wph
    ex, ez = -np.sin(al), np.cos(al)                         # 腰→上半身の重心
    epx, epz = -np.cos(al), -np.sin(al)                      # d e / dα
    # 未知数 u = [ax, az, αθ, αφ, Fwx, Fwz]（Fw：車体が上半身に与える力）
    A = np.zeros((n, 6, 6)); b = np.zeros((n, 6))
    mh, Ih, mu_, Iu, lu = p["m_h"], p["I_h"], p["m_u"], p["I_u"], p["l_u"]
    # 車体の並進
    A[:, 0, 0] = mh; A[:, 0, 4] = 1; b[:, 0] = Fx_h
    A[:, 1, 1] = mh; A[:, 1, 5] = 1; b[:, 1] = Fz_h
    # 車体の回転：Ih θ̈ = Mh − (rW × Fw) − tw,  rW = (−s wz, c wz)
    rWx, rWz = -s * wz, c * wz
    A[:, 2, 2] = Ih; A[:, 2, 4] = -rWz; A[:, 2, 5] = rWx; b[:, 2] = Mh - tw
    # 上半身の並進：mu aU = Fw − mu g
    # aU = (ax, az) + θ̈ R S w − θ̇² R w + lu (α̈ e⊥ − α̇² e)
    RSw_x, RSw_z = -c * wz, -s * wz
    Rw_x, Rw_z = rWx, rWz
    for k, (RS, Rw, ep, e) in enumerate([(RSw_x, Rw_x, epx, ex), (RSw_z, Rw_z, epz, ez)]):
        row = 3 + k
        A[:, row, k] = mu_
        A[:, row, 2] = mu_ * (RS + lu * ep)
        A[:, row, 3] = mu_ * lu * ep
        A[:, row, 4 + k] = -1
        b[:, row] = mu_ * (wth**2 * Rw + lu * wal**2 * e) - (mu_ * G if k == 1 else 0)
    # 上半身の回転：Iu α̈ = (W − U) × Fw + tw,  W − U = −lu e
    A[:, 5, 2] = Iu; A[:, 5, 3] = Iu
    A[:, 5, 4] = -lu * ez; A[:, 5, 5] = lu * ex
    b[:, 5] = tw
    # (W−U)×Fw = (−lu ex) Fwz + lu ez Fwx を左辺へ移す
    u = np.linalg.solve(A, b[..., None])[..., 0]
    dy = np.zeros_like(y)
    dy[:, 0:4] = y[:, 4:8]
    dy[:, 4], dy[:, 5], dy[:, 6], dy[:, 7] = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    dy[:, 8] = dom; dy[:, 9] = dFt; dy[:, 10] = dtb; dy[:, 11] = dtm
    # エネルギーの流れ（散逸・回収を正）
    P_motor = tm_eff * om
    dy[:, 12] = np.maximum(-P_motor, 0)                    # 回生（回収）
    dy[:, 17] = np.maximum(P_motor, 0)                     # モーターが入れた分
    Pa = ta * wph                                          # 腰の能動の仕事率
    dy[:, 18] = np.maximum(Pa, 0); dy[:, 19] = np.maximum(-Pa, 0)
    if strat.waist is not None:
        dy[:, 20] = (np.abs(ta) >= strat.waist.tau_max * 0.999).astype(float)
    dy[:, 13] = -tbr * om                                  # 摩擦ブレーキの熱
    dy[:, 14] = (fx * (v_t[:, None] - pvx)).sum(1)         # 履帯の滑りの熱
    dy[:, 15] = (-pvz * (fn - d["k_i"][:, None] * np.maximum(delta, 0))).sum(1)  # 足回りのダンパー（＋離れる瞬間）
    dy[:, 16] = d["c_w"] * wph**2                          # 腰のダンパー
    if out is not None:
        out.update(N=N, fn=fn, s=s_sig, v_g=v_g, v_t=v_t, tw=tw, ta=ta, Ft=Ft, delta=delta,
                   cop=(fn * (px - x[:, None])).sum(1) / np.maximum(N, 1e-6))
    return dy


def energy(y, p, d):
    """運動＋位置＋ばねのエネルギー（散逸・回収の積算を足すと保存するはず）."""
    x, z, th, ph, vx, vz, wth, wph, om = (y[:, i] for i in range(9))
    c, s = np.cos(th), np.sin(th)
    wz = p["w_z"]; al = th + ph; wal = wth + wph
    vWx = vx - wth * c * wz; vWz = vz - wth * s * wz
    vUx = vWx - p["l_u"] * wal * np.cos(al); vUz = vWz - p["l_u"] * wal * np.sin(al)
    zU = z + c * wz + p["l_u"] * np.cos(al)
    KE = 0.5 * p["m_h"] * (vx**2 + vz**2) + 0.5 * p["I_h"] * wth**2 \
        + 0.5 * p["m_u"] * (vUx**2 + vUz**2) + 0.5 * p["I_u"] * wal**2 + 0.5 * p["J"] * om**2
    PE = G * (p["m_h"] * z + p["m_u"] * zU) + 0.5 * p["k_w"] * ph**2
    lx, lz = d["wx"], -p["h_b"][:, None]
    pz = z[:, None] + s[:, None] * lx + c[:, None] * lz
    dl = np.maximum(-pz, 0)
    PE += 0.5 * (d["k_i"][:, None] * dl**2).sum(1)
    return KE, PE


def simulate(p, strat, T=5.0, dt=5e-4, record_every=10, nominal=None, light=False):
    """RK4 固定刻み。指標を返す。light=True は時系列を持たず、揺れを逐次に求める（多数の条件用）。"""
    if getattr(strat, "waist", None) is not None:        # 腰はサーボだけ（受け身のばねを外す）
        p = dict(p); p["k_w"] = np.zeros(p["n"]); p["zeta_w"] = np.zeros(p["n"])
    d = derived(p)
    nominal_m_eq = (NOMINAL["m_h"] + NOMINAL["m_u"] + NOMINAL["J"] / NOMINAL["r"] ** 2) if nominal is None else nominal
    y = init_state(p, d)
    KE0, PE0 = energy(y, p, d)
    E0 = KE0 + PE0
    n = p["n"]; steps = int(round(T / dt))
    rec = []
    stop_t = np.full(n, np.nan); stop_x = np.full(n, np.nan)
    m = dict(tw_max=np.zeros(n), s_max_dur=np.zeros(n), s_run=np.zeros(n), cop_max=np.zeros(n),
             fn_min=np.full(n, np.inf), th_min=np.zeros(n), th_max=np.zeros(n), x_min_after=np.full(n, np.inf), slip_max=np.zeros(n))
    post_ph = [[] for _ in range(1)]
    still_count = np.zeros(n)
    t = 0.0
    L = 1 if light else steps + 1
    phs = np.zeros((L, n), np.float32)
    ths = np.zeros((L, n), np.float32)
    xs = np.zeros((L, n), np.float32)
    phs[0] = y[:, 3]; xs[0] = y[:, 0]
    sway_on = np.zeros(n)
    ph_abs = np.zeros(n)
    for k in range(steps):
        o = {}
        k1 = rhs(t, y, p, d, strat, nominal_m_eq, out=o)
        k2 = rhs(t + dt / 2, y + dt / 2 * k1, p, d, strat, nominal_m_eq)
        k3 = rhs(t + dt / 2, y + dt / 2 * k2, p, d, strat, nominal_m_eq)
        k4 = rhs(t + dt, y + dt * k3, p, d, strat, nominal_m_eq)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        # 指標
        m["tw_max"] = np.maximum(m["tw_max"], np.abs(o["tw"]))
        moving = np.isnan(stop_t)
        sl = np.abs(o["s"]) * (np.abs(o["v_g"]) > 0.05)
        m["slip_max"] = np.maximum(m["slip_max"], sl)
        m["s_run"] = np.where(sl > 0.3, m["s_run"] + dt, 0.0)
        m["s_max_dur"] = np.maximum(m["s_max_dur"], m["s_run"])
        m["cop_max"] = np.maximum(m["cop_max"], np.abs(o["cop"]) / p["a"])
        m["fn_min"] = np.minimum(m["fn_min"], o["fn"].min(1))
        m["th_min"] = np.minimum(m["th_min"], y[:, 2])
        m["th_max"] = np.maximum(m["th_max"], y[:, 2])
        newly = moving & (y[:, 4] <= 0.005)                 # 前向きの速さが初めて 0 になった時＝止まった時
        stop_t = np.where(newly, t, stop_t)
        stop_x = np.where(newly, y[:, 0], stop_x)
        ph_abs = np.maximum(ph_abs, np.abs(y[:, 3]))
        if light:
            win = np.isfinite(stop_t) & (t <= stop_t + 2.0 + 1e-9)
            sway_on = np.where(win, np.maximum(sway_on, np.abs(y[:, 3])), sway_on)
        else:
            phs[k + 1] = y[:, 3]; ths[k + 1] = y[:, 2]; xs[k + 1] = y[:, 0]
    KE, PE = energy(y, p, d)
    Ed = y[:, 12] + y[:, 13] + y[:, 14] + y[:, 15] + y[:, 16] - y[:, 17] - (y[:, 18] - y[:, 19])
    resid = (KE + PE + Ed - E0) / KE0
    # 止まったあとの上半身の揺れ（止まってから 2 s、または計算の終わりまで）
    tt = np.arange(steps + 1) * dt
    sway = np.full(n, np.nan); pitch_after = np.full(n, np.nan); x_back = np.full(n, np.nan)
    if light:
        sway = np.where(np.isfinite(stop_t) & (stop_t + 2.0 <= T), np.degrees(sway_on), np.nan)
    for i in ([] if light else range(n)):
        if np.isnan(stop_t[i]):
            continue
        w = (tt >= stop_t[i]) & (tt <= stop_t[i] + 2.0)
        w2 = (tt >= stop_t[i] + 1.0) & (tt <= stop_t[i] + 2.0)
        sway[i] = np.degrees(np.abs(phs[w, i]).max())
        pitch_after[i] = np.degrees(np.abs(ths[w, i] - ths[w2, i].mean()).max()) if w2.any() else np.nan
        x_back[i] = xs[w, i].max() - xs[-1, i]
    out = dict(stop_t=stop_t, stop_x=stop_x, sway=sway, pitch_after=pitch_after, x_back=x_back,
               resid=resid, KE0=KE0,
               E_regen=y[:, 12] / KE0, E_brake=y[:, 13] / KE0, E_slip=y[:, 14] / KE0,
               E_susp=y[:, 15] / KE0, E_waist=y[:, 16] / KE0, E_motor_in=y[:, 17] / KE0,
               W_waist_pos=y[:, 18] / KE0, W_waist_neg=y[:, 19] / KE0, T_sat=y[:, 20],
               ph_max=np.degrees(ph_abs), th_min=np.degrees(m["th_min"]),
               tipped=np.degrees(np.maximum(-m["th_min"], m["th_max"])) > 20.0,
               **{k: v for k, v in m.items() if k not in ("s_run", "th_min", "th_max")})
    out["t"] = tt; out["ph"] = phs; out["th"] = ths; out["x"] = xs
    return out
