"""番外編 11 の 2: D-LIVE!!（10 巻 episode31）の、並走する 2 本のモノレールの間に旅客機を受け止めて止める場面（docs/30 の 30.12〜）.

場面（ユーザーの記憶と読者のブログから）: 脚を出すと爆発、翼が何かに当たっても爆発する旅客機（ボンバルディア CRJ200LR）を、
回転させずに胴体着陸させるため、同じ向きに並んで走る 2 本の東京モノレール（同じ系統の車両）の**列車の間**に降ろした。
1 km の直線で、モノレールは全部の車両の回生ブレーキ、飛行機はエンジンの逆噴射で止めた。

モデル（1 次元の 2 体 + 向きの回転）
  capture : 機体（M_p, v_p）が 2 本の列車（M_t, v_t）の間に降り、摩擦 μ_c N で滑りながら速さが揃う。
            N = 機体の重さ − 揚力（スポイラーを立てた地上の揚力係数）。逆噴射と空気抵抗は機体に。
            列車は「揃うまで速さを保つ（S1）」か「着いた瞬間からブレーキ（S2）」。
  stop    : 揃ったあとは一体でブレーキ。列車のブレーキ力は min(減速度の上限 × 質量, 回生の動力 / v)。
  yaw     : 左右の列車との摩擦の差（±20 %）・片側の逆噴射の故障で、機体を回す向きのモーメント。
            列車の間（ガイド）がなければ何度回るか、ガイドで止めるのに要る横の力。

実行: python bangai11_dlive.py [specs|check|run|errors|sys|figure|all]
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
G = 9.81
RHO = 1.225

# ---------------------------------------------------------------- 30.12 公表値と仮定（事前登録）
CRJ = dict(  # Wikipedia "Bombardier CRJ100/200" の諸元表（CRJ200 は CRJ100 とエンジン以外同じ）
    L=26.77, span=21.18, H=6.30, d_fus=2.69, S=48.35, OEW=13835.0, MTOW_LR=24041.0, MZFW=19958.0,
    thrust_each=38.84e3, landing_field_MLW=1480.0,
)
TMR = dict(  # Wikipedia "Tokyo Monorail 10000 series"（VVVF・回生。場面の頃の 2000 形の代わり）
    cars=6, L_train=16.4 * 2 + 15.2 * 4, car_mass=[23.3, 23.7, 24.1, 23.8, 24.0, 23.0], v_max_kmh=80.0,
    dec_service_kmhs=4.0, dec_emerg_kmhs=4.5, P_motor=1.6e6, width=3.038, height=4.364,
)
NOM = dict(
    m_p=(19000.0, 16000.0, 21300.0),     # 着陸の重さ [kg]（OEW 13.8 t + 少ない乗客 + 燃料。MZFW 20.0 t の近く）
    CLmax=(2.3, 2.0, 2.6),               # 着陸のフラップの最大揚力係数（仮定）→ 失速の速さ
    k_touch=(1.15, 1.05, 1.25),          # 列車の間に降りる速さ ÷ 失速の速さ（普通の着陸は 1.2〜1.3）
    CL_g=(0.3, 0.1, 0.5),                # 地上（スポイラー）での揚力係数
    CD_g=(0.12, 0.08, 0.16),             # 地上での抗力係数（フラップ・スポイラー）
    rev_frac=(0.35, 0.25, 0.45),         # 逆噴射の推力 ÷ 離陸の推力（1 基あたり）
    mu_c=(0.3, 0.2, 0.5),                # 機体（アルミ）と列車の車体の滑りの摩擦
    v_t_kmh=(80.0, 70.0, 80.0),          # 列車の速さ（営業の最高 80 km/h）
    pax_t=(10.0, 0.0, 20.0),             # 列車 1 本の乗客の重さ [t]
    dec=(1.25, 1.11, 1.25),              # 列車の減速度の上限 [m/s^2]（非常 4.5 / 常用 4.0 km/h/s）
    P_regen_ratio=(1.5, 1.0, 2.0),       # 回生の動力 ÷ 力行の動力 1.6 MW（仮定）
    kI=(0.6, 0.4, 0.8),                  # 機体の向きの慣性 = kI × m (L^2 + span^2) / 12
    imb=(0.2, 0.1, 0.3),                 # 左右の列車との摩擦の差（割合）
)
SLIDE_OK = TMR["L_train"] - CRJ["L"]       # 機体が列車の間に全部入ったまま滑れる長さ（66.8 m）
SLIDE_MAX = TMR["L_train"]                 # 重心が列車の後ろの端から前の端まで（93.6 m）
STRAIGHT = 1000.0


def params(draw=None, **over):
    p = {k: v[0] for k, v in NOM.items()}
    if draw:
        p.update(draw)
    p.update(over)
    m_train = sum(TMR["car_mass"]) * 1e3 + p["pax_t"] * 1e3
    p["M_t"] = 2 * m_train
    p["v_s"] = np.sqrt(2 * p["m_p"] * G / (RHO * CRJ["S"] * p["CLmax"]))
    p["v_p"] = p.get("v_p_override") or p["k_touch"] * p["v_s"]
    p["v_t"] = p["v_t_kmh"] / 3.6
    p["R"] = 2 * p["rev_frac"] * CRJ["thrust_each"]
    p["P_regen"] = 2 * p["P_regen_ratio"] * TMR["P_motor"]     # 2 本の列車
    return p


def train_brake(p, v, M):
    if p.get("brake_adhesion"):               # 30 の 4：回生 + 機械のブレーキ、架線の上限なし
        return p.get("k_b", 1.0) * p["dec"] * M   # k_b：止める力の見積もり違い（30 の 5）
    return min(p["dec"] * M, p["P_regen"] / max(v, 0.5))


def simulate(p, strategy="S1", dt=1e-3, reverser=True, rev_after_match=True):
    """着いた瞬間を t=0、地上の位置 0。止まるまで. 戻り値は量と時間の履歴."""
    vp, vt = p["v_p"], p["v_t"]
    xp, xt = 0.0, 0.0
    Mp, Mt = p["m_p"], p["M_t"]
    t = 0.0
    matched = False
    slide = 0.0
    t_match = None
    imp_rev = 0.0
    imp_train = 0.0
    imp_cap = 0.0
    a_p_max = 0.0
    v_match = None
    hist = []
    while True:
        va = vp + p.get("wind", 0.0)          # 向かい風（30 の 4）。30 の 2・3 は 0
        lift = 0.5 * RHO * CRJ["S"] * p["CL_g"] * va * va
        drag = 0.5 * RHO * CRJ["S"] * p["CD_g"] * va * va
        N = max(Mp * G - lift, 0.0)
        use_rev = (matched and rev_after_match) or (not matched and p.get("rev_before", True))
        Rv = p["R"] if (reverser and vp > 3.0 and use_rev) else 0.0
        if not matched:
            Fc = p["mu_c"] * N
            Bt = train_brake(p, vt, Mt) if strategy == "S2" else 0.0
            ap = (-Fc - Rv - drag) / Mp
            at = (Fc - Bt) / Mt
            if strategy == "S1":
                at = 0.0                      # 列車は力行で速さを保つ（摩擦で押される分を打ち消す）
                Bt = 0.0
            vp_new, vt_new = vp + ap * dt, vt + at * dt
            slide += (vp - vt) * dt
            imp_cap += Fc * dt
            if vp_new <= vt_new:
                matched = True
                t_match = t
                v = (Mp * vp_new + Mt * vt_new) / (Mp + Mt)
                v_match = v
                vp_new = vt_new = v
            a_p_max = max(a_p_max, -ap)
        else:
            Bt = train_brake(p, vt, Mt + Mp)
            a = (-Bt - Rv - drag) / (Mt + Mp)
            vp_new = vt_new = max(vp + a * dt, 0.0)
            a_p_max = max(a_p_max, -a)
        imp_rev += Rv * dt
        imp_train += Bt * dt
        xp += vp * dt
        xt += vt * dt
        vp, vt = vp_new, vt_new
        t += dt
        if int(round(t / dt)) % 100 == 0:
            hist.append((t, xp, vp, vt, slide))
        if matched and vp <= 1e-6:
            break
        if t > 200:
            break
    P0 = Mp * p["v_p"] + Mt * p["v_t"]
    return dict(t_match=t_match, slide=slide, dist=xp, t_stop=t, a_p_max_g=a_p_max / G,
                rev_share=imp_rev / P0, v_match=v_match if t_match is not None else None,
                dv=p["v_p"] - p["v_t"], v_p=p["v_p"], v_t=p["v_t"], v_s=p["v_s"],
                power_limited_at_match=bool(p["P_regen"] / max(p["v_t"], 0.5) < p["dec"] * (Mt + Mp)),
                hist=np.array(hist))


def mu_needed(p, target=SLIDE_OK, **kw):
    lo, hi = 0.05, 5.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        r = simulate(dict(p, mu_c=mid), **kw)
        if r["slide"] > target:
            lo = mid
        else:
            hi = mid
    return hi


def vt_needed(p, target=SLIDE_OK):
    lo, hi = p["v_t"], p["v_p"]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        r = simulate(dict(p, v_t=mid))
        if r["slide"] > target:
            lo = mid
        else:
            hi = mid
    return hi


def yaw(p, t_cap, dt=1e-3):
    """受け止めの間（t_cap 秒）に、左右の摩擦の差・片側の逆噴射の故障が機体を回す角（ガイドなし）と、
    ガイド（列車の側面）で止めるのに要る横の力（機首・機尾の 2 点で受けるとして、腕 = 胴体の長さの 0.4 倍）."""
    I = p["kI"] * p["m_p"] * (CRJ["L"] ** 2 + CRJ["span"] ** 2) / 12
    N = p["m_p"] * G
    Fc = p["mu_c"] * N
    arm_fric = CRJ["d_fus"] / 2              # 左右の接触点は胴体の幅の半分だけ横
    M_imb = p["imb"] * Fc * arm_fric
    M_rev = 0.5 * p["R"] * 1.6               # 尾部のエンジンは中心から約 1.6 m 横（仮定）
    out = {}
    for name, M in (("imbalance", M_imb), ("one_reverser", M_rev), ("both", M_imb + M_rev)):
        psi = 0.5 * M / I * t_cap**2
        out[name] = dict(M=M, yaw_deg=float(np.degrees(psi)), guide_N=M / (0.4 * CRJ["L"]),
                         guide_over_W=M / (0.4 * CRJ["L"]) / N)
    out["I"] = I
    return out


def run(p):
    r1 = simulate(p, "S1")
    r2 = simulate(p, "S2")
    y = yaw(p, r1["t_match"] or 10.0)
    out = dict(S1={k: v for k, v in r1.items() if k != "hist"}, S2={k: v for k, v in r2.items() if k != "hist"},
               yaw=y, mu_need=mu_needed(p), vt_need_kmh=vt_needed(p) * 3.6,
               noRev=simulate(p, "S1", reverser=False)["slide"])
    return out


def cmd_specs():
    p = params()
    print(json.dumps(dict(CRJ=CRJ, TMR=TMR, SLIDE_OK=SLIDE_OK, M_t=p["M_t"], v_s=p["v_s"], v_p=p["v_p"],
                          R=p["R"], P_regen=p["P_regen"]), ensure_ascii=False, indent=1, default=float))


def cmd_check():
    res = {}
    # 1) 摩擦だけ・逆噴射なし・抗力と揚力なしで、滑りの長さが式 Δv^2 / (2 μ g (1 + Mp/Mt)) と合う（S1 は列車が速さを保つので Mp/Mt なし）
    # 結果の量を見ないように、名目と違う場合（Δv = 10 m/s）だけで確かめる（F129 の教訓）
    p = params(CL_g=0.0, CD_g=0.0)
    p["v_p"] = p["v_t"] + 10.0
    r = simulate(p, "S1", reverser=False)
    res["slide_S1_formula"] = (r["slide"], (p["v_p"] - p["v_t"]) ** 2 / (2 * p["mu_c"] * G))
    # 2) 一体のブレーキ: 動力の上限がなければ v^2 / (2 a)
    p2 = params(CL_g=0.0, CD_g=0.0, P_regen_ratio=1e6)
    p2["v_p"] = p2["v_t"]
    r = simulate(p2, "S1", reverser=False)
    res["stop_formula"] = (r["dist"], p2["v_t"] ** 2 / (2 * p2["dec"]))
    # 3) 刻みの半分（距離）
    p3 = params()
    p3["v_p"] = p3["v_t"] + 10.0
    res["dt_half_dist_dv10"] = (simulate(p3, "S1", dt=1e-3)["dist"], simulate(p3, "S1", dt=5e-4)["dist"])
    p4 = params()
    res["v_s_kmh"] = p4["v_s"] * 3.6
    res["v_p_kmh"] = p4["v_p"] * 3.6
    res["M_t_t"] = p4["M_t"] / 1e3
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    (DD / "dlive_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))


def cmd_run():
    p = params()
    out = run(p)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "dlive_run.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return out


def q(a):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)])
    return [float(np.percentile(a, 50)), float(np.percentile(a, 16)), float(np.percentile(a, 84))]


def cmd_errors(n=200):
    rng = np.random.default_rng(7)
    rows = []
    t0 = time.time()
    for _ in range(n):
        d = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in NOM.items()}
        p = params(d)
        o = run(p)
        rows.append(dict(slide=o["S1"]["slide"], dist=o["S1"]["dist"], t_stop=o["S1"]["t_stop"],
                         a_p_max_g=o["S1"]["a_p_max_g"], rev_share=o["S1"]["rev_share"],
                         slide_S2=o["S2"]["slide"], dist_S2=o["S2"]["dist"], mu_need=o["mu_need"],
                         vt_need_kmh=o["vt_need_kmh"], yaw_imb=o["yaw"]["imbalance"]["yaw_deg"],
                         guide_W=o["yaw"]["both"]["guide_over_W"], yaw_both=o["yaw"]["both"]["yaw_deg"],
                         v_p_kmh=p["v_p"] * 3.6, power_lim=float(o["S1"]["power_limited_at_match"])))
    out = {k: q([r[k] for r in rows]) for k in rows[0]}
    out["frac_slide_gt_train"] = float(np.mean([r["slide"] > SLIDE_MAX for r in rows]))
    out["frac_dist_le_1km"] = float(np.mean([r["dist"] <= STRAIGHT for r in rows]))
    out["frac_power_lim"] = float(np.mean([r["power_lim"] for r in rows]))
    out["n"] = n
    out["elapsed_s"] = time.time() - t0
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "dlive_errors.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


def cmd_sys():
    cases = dict(nominal={}, mlw=dict(m_p=21300.0), light=dict(m_p=16000.0), slow_touch=dict(k_touch=1.05),
                 no_pax=dict(pax_t=0.0), service_dec=dict(dec=1.11), regen_low=dict(P_regen_ratio=1.0),
                 mu_hi=dict(mu_c=0.6), CLmax_hi=dict(CLmax=2.8), train70=dict(v_t_kmh=70.0))
    out = {}
    for k, ov in cases.items():
        o = run(params(**ov))
        out[k] = dict(slide=o["S1"]["slide"], dist=o["S1"]["dist"], rev_share=o["S1"]["rev_share"],
                      mu_need=o["mu_need"], vt_need_kmh=o["vt_need_kmh"], yaw_imb=o["yaw"]["imbalance"]["yaw_deg"],
                      guide_W=o["yaw"]["both"]["guide_over_W"])
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "dlive_sys.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


def cmd_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["IPAGothic", "DejaVu Sans"]
    p = params()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    a = ax[0]
    for strat, ls in (("S1", "-"), ("S2", "--")):
        r = simulate(p, strat)
        h = r["hist"]
        a.plot(h[:, 1], h[:, 2] * 3.6, "C3" + ls, label=f"機体（{strat}）")
        a.plot(h[:, 1], h[:, 3] * 3.6, "C0" + ls, label=f"列車（{strat}）")
    a.axvline(STRAIGHT, color="k", lw=0.8)
    a.text(STRAIGHT, 5, " 1 km の直線の終わり", fontsize=8)
    a.set_xlabel("着いてから進んだ距離 [m]")
    a.set_ylabel("速さ [km/h]")
    a.set_title("(a) 速さ（S1: 揃うまで列車は速さを保つ、S2: すぐブレーキ）")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    a = ax[1]
    r = simulate(p, "S1")
    h = r["hist"]
    a.plot(h[:, 0], h[:, 4], "C3", label="機体の列車に対する滑り")
    a.axhline(SLIDE_OK, color="C2", ls="--", label=f"機体が全部列車の間にある限り {SLIDE_OK:.1f} m")
    a.axhline(SLIDE_MAX, color="k", ls=":", label=f"列車の長さ {SLIDE_MAX:.1f} m（重心が前に出たら落ちる）")
    a.set_xlabel("着いてからの時間 [s]")
    a.set_ylabel("滑り [m]")
    a.set_title(f"(b) 受け止めの滑り（μ = {p['mu_c']}、Δv = {(p['v_p']-p['v_t'])*3.6:.0f} km/h）")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    a = ax[2]
    vts = np.linspace(60, 200, 40)
    for mu, col in ((0.2, "C1"), (0.3, "C3"), (0.5, "C4"), (1.0, "C2")):
        a.plot(vts, [simulate(dict(p, v_t=v / 3.6, mu_c=mu))["slide"] for v in vts], col, label=f"μ = {mu}")
    a.axhline(SLIDE_OK, color="C2", ls="--")
    a.axvline(80, color="k", lw=0.8)
    a.text(81, 5, "営業の最高 80 km/h", fontsize=8)
    a.axvline(p["v_p"] * 3.6, color="C3", lw=0.8)
    a.text(p["v_p"] * 3.6 + 1, 150, "機体の速さ", fontsize=8)
    a.set_ylim(0, 400)
    a.set_xlabel("列車の速さ [km/h]")
    a.set_ylabel("滑り [m]")
    a.set_title("(c) 列車の速さと滑り（どこまで速さを合わせればよいか）")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "bangai11_dlive.png", dpi=130)
    print("saved")


# ---------------------------------------------------------------- 30.21 作中の条件を全部入れる（事前登録）
# 脚なし（胴体）・翼が何かに触れたら起爆・回転させない・1 km の直線・回生ブレーキ・逆噴射
FLAPS = {0: 1.45, 8: 1.70, 20: 1.95, 30: 2.15, 45: 2.30}   # フラップの角 [°] → 最大揚力係数（仮定。45° は 30.12 の 2.3）
STORY = dict(
    s_track=(4.0, 3.6, 4.6),      # 複線の軌道中心間隔 [m]（東京モノレールの値は見つからない。仮定）
    h_w=(0.35, 0.15, 0.60),       # 翼の付け根の下面の、胴体の一番下からの高さ [m]（低翼）
    dihedral=(3.0, 2.0, 4.0),     # 上反角 [°]
    h_eq=(0.25, 0.0, 0.40),       # 屋根の上の機器（冷房など）の高さ [m]
    c_flap=(0.7, 0.5, 0.9),       # 屋根の上を通るフラップの弦 [m]
    phi_td=(1.0, 0.0, 2.0),       # 着いたときの横の傾き [°]
    cl_scale=(1.0, 0.87, 1.13),   # 最大揚力係数の倍率（30.12 の 2.0〜2.6 の幅と同じ割合）
)


def story_geometry(sp, flap):
    """列車の屋根の面を z=0。胴体（半径 R）は 2 本の列車の内側の屋根の角に載る（隙間 g < 2R）.
    返り値: 隙間、胴体の沈み δ、屋根の上の翼（フラップ込み）の一番低い所の高さ（すき間）、横に傾いてよい角."""
    R = CRJ["d_fus"] / 2
    g = sp["s_track"] - TMR["width"]
    if g >= 2 * R:
        return dict(g=g, fall=True, clear=-np.inf, phi_allow=0.0, delta=np.inf)
    delta = R - np.sqrt(R**2 - (g / 2) ** 2)
    y_root = np.sqrt(max(R**2 - (R - sp["h_w"]) ** 2, 0.0))
    y_out = g / 2 + TMR["width"]
    ys = np.linspace(max(g / 2, y_root), y_out, 200)
    tg = np.tan(np.radians(sp["dihedral"]))
    z = -delta + sp["h_w"] + (ys - y_root) * tg - sp["c_flap"] * np.sin(np.radians(flap)) - sp["h_eq"]
    clear0 = float(np.min(z))                                # 傾きなし
    clear = float(np.min(z - ys * np.sin(np.radians(sp["phi_td"]))))
    phi_allow = float(np.degrees(np.arcsin(np.clip(clear0 / y_out, -1, 1)))) if clear0 > 0 else 0.0
    return dict(g=g, fall=False, delta=delta, clear0=clear0, clear=clear, phi_allow=phi_allow, y_out=y_out)


def story_case(p, sp):
    out = {}
    for flap, clmax in FLAPS.items():
        pp = params({k: p[k] for k in NOM if k in p}, CLmax=clmax * sp["cl_scale"])
        r = simulate(pp, "S1")
        geo = story_geometry(sp, flap)
        out[flap] = dict(v_p_kmh=pp["v_p"] * 3.6, slide=r["slide"], dist=r["dist"], **geo,
                         ok_clear=bool(geo["clear"] >= 0), ok_slide=bool(r["slide"] <= SLIDE_MAX),
                         vt_need_kmh=np.nan, _pp=pp)
    feas = [f for f in FLAPS if out[f]["ok_clear"]]
    best = min(feas, key=lambda f: out[f]["slide"]) if feas else None
    # 計算を軽くするため（実行時間）、要る列車の速さは一番よいフラップ（なければ 0°）だけ求める
    fb = best if best is not None else 0
    out[fb]["vt_need_kmh"] = vt_needed(out[fb]["_pp"]) * 3.6
    for f in out:
        out[f].pop("_pp")
    return dict(flaps=out, best_flap=best, any_clear=bool(feas),
                all_ok=bool(best is not None and out[best]["ok_slide"]))


def story_params(draw=None):
    d = {k: v[0] for k, v in STORY.items()}
    if draw:
        d.update(draw)
    return d


def cmd_story():
    p = params()
    sp = story_params()
    out = story_case(p, sp)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "dlive_story.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


def cmd_story_errors(n=200):
    rng = np.random.default_rng(11)
    rows = []
    for _ in range(n):
        d = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in NOM.items() if k != "CLmax"}
        ds = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in STORY.items()}
        o = story_case(params(d), story_params(ds))
        b = o["best_flap"]
        rows.append(dict(clear45=o["flaps"][45]["clear"], clear0=o["flaps"][0]["clear"],
                         any_clear=o["any_clear"], all_ok=o["all_ok"], best=b,
                         slide_best=o["flaps"][b]["slide"] if b is not None else np.nan,
                         dist_best=o["flaps"][b]["dist"] if b is not None else np.nan,
                         phi_allow=o["flaps"][b]["phi_allow"] if b is not None else np.nan,
                         vt_need_best=o["flaps"][b]["vt_need_kmh"] if b is not None else np.nan,
                         v_best=o["flaps"][b]["v_p_kmh"] if b is not None else np.nan,
                         slide45=o["flaps"][45]["slide"]))
    out = {k: q([r[k] for r in rows]) for k in ("clear45", "clear0", "slide_best", "dist_best", "phi_allow",
                                                   "vt_need_best", "v_best", "slide45")}
    out["frac_any_clear"] = float(np.mean([r["any_clear"] for r in rows]))
    out["frac_all_ok"] = float(np.mean([r["all_ok"] for r in rows]))
    out["frac_clear45"] = float(np.mean([r["clear45"] >= 0 for r in rows]))
    out["best_counts"] = {str(f): int(sum(r["best"] == f for r in rows)) for f in FLAPS}
    out["n"] = n
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "dlive_story_errors.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


def cmd_story_check():
    """名目と違う形（屋根の機器なし、付け根が高い 1.0 m）で、幾何の式を手で確かめる."""
    sp = story_params(dict(h_eq=0.0, h_w=1.0, phi_td=0.0, dihedral=0.0, s_track=4.0))
    geo = story_geometry(sp, 0)
    R = CRJ["d_fus"] / 2
    g = 4.0 - TMR["width"]
    delta = R - np.sqrt(R**2 - (g / 2) ** 2)
    res = dict(clear=geo["clear0"], hand=1.0 - delta, g=g, delta=delta,
               fall_at_s5=story_geometry(story_params(dict(s_track=5.9)), 0)["fall"])
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    (DD / "dlive_story_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))


# ---------------------------------------------------------------- 30.24 事後: 連結の両数を増やす（ユーザーの記憶、2026-11-30）
def train_len(n):
    return 16.4 * 2 + 15.2 * (n - 2)


def params_cars(n, draw=None, **over):
    p = params(draw, **over)
    m_car = np.mean(TMR["car_mass"]) * 1e3 + p["pax_t"] * 1e3 / TMR["cars"]
    p["M_t"] = 2 * n * m_car
    p["P_regen"] = 2 * p["P_regen_ratio"] * TMR["P_motor"] * n / TMR["cars"]
    return p


def cmd_cars(n_mc=200):
    """S1 の滑りは列車の重さに依らない（揃うまで速さを保つ）ので、モンテカルロの滑りは 1 回だけ計算し、
    両数ごとに「機体が全部列車の間にある長さ」と比べる。止まる距離は名目の値で両数ごとに計算する。"""
    NS = (6, 8, 10, 12, 15, 18, 24)
    rng = np.random.default_rng(11)          # story_errors と同じ乱数の並び
    rows = []
    for _ in range(n_mc):
        d = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in NOM.items() if k != "CLmax"}
        ds = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in STORY.items()}
        sp = story_params(ds)
        best = None
        for flap, clmax in FLAPS.items():
            if story_geometry(sp, flap)["clear"] < 0:
                continue
            r = simulate(params(d, CLmax=clmax * sp["cl_scale"]), "S1")
            if best is None or r["slide"] < best:
                best = r["slide"]
        rows.append(best)
    out = dict(frac_clear=float(np.mean([b is not None for b in rows])))
    for n in NS:
        L = train_len(n)
        ok_in = [b is not None and b <= L - CRJ["L"] for b in rows]
        ok_max = [b is not None and b <= L for b in rows]
        nom = {}
        for flap, clmax in FLAPS.items():
            r = simulate(params_cars(n, CLmax=clmax), "S1")
            nom[flap] = dict(slide=r["slide"], dist=r["dist"], t_stop=r["t_stop"])
        out[str(n)] = dict(L=L, frac_ok_inside=float(np.mean(ok_in)), frac_ok_max=float(np.mean(ok_max)), nominal=nom)
    slides = [b for b in rows if b is not None]
    out["slide_best_clear"] = q(slides) if slides else None
    out["n_needed_inside"] = q([int(np.ceil((b + CRJ["L"] - 32.8) / 15.2 + 2)) for b in slides]) if slides else None
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (DD / "dlive_cars.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


def cmd_story_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["IPAGothic", "DejaVu Sans"]
    S = json.loads((DD / "dlive_story.json").read_text())
    C = json.loads((DD / "dlive_cars.json").read_text())
    fl = [int(f) for f in S["flaps"]]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    a = ax[0]
    a.bar([str(f) for f in fl], [S["flaps"][str(f)]["clear"] * 100 for f in fl], color=["C2" if S["flaps"][str(f)]["clear"] >= 0 else "C3" for f in fl])
    a.axhline(0, color="k", lw=0.8)
    a.set_xlabel("フラップの角 [°]")
    a.set_ylabel("翼と屋根の機器のすき間 [cm]（負 = 触れて起爆）")
    a.set_title("(a) 翼のすき間（名目、傾き 1°）")
    a.grid(alpha=0.3, axis="y")
    a = ax[1]
    a.plot(fl, [S["flaps"][str(f)]["slide"] for f in fl], "o-C3", label="受け止めの滑り")
    a.plot(fl, [S["flaps"][str(f)]["v_p_kmh"] for f in fl], "s--C0", label="降りる速さ [km/h]")
    for n, ls in ((6, ":"), (12, "-."), (18, "--")):
        a.axhline(train_len(n) - CRJ["L"], color="k", ls=ls, lw=0.8, label=f"{n} 両で機体が全部列車の間にある長さ")
    a.set_xlabel("フラップの角 [°]")
    a.set_ylabel("滑り [m] / 速さ [km/h]")
    a.set_title("(b) フラップを上げると翼は通るが、速く降りて滑りが伸びる")
    a.legend(fontsize=7.5)
    a.grid(alpha=0.3)
    a = ax[2]
    ns = [6, 8, 10, 12, 15, 18, 24]
    a.plot(ns, [C[str(n)]["frac_ok_inside"] * 100 for n in ns], "o-C3", label="翼が通る かつ 機体が列車の間に収まる")
    a.axhline(C["frac_clear"] * 100, color="C2", ls="--", label=f"翼が通るだけ（{C['frac_clear']*100:.0f} %）")
    a.set_xlabel("1 本あたりの連結の両数")
    a.set_ylabel("条件を全部満たす割合 [%]（200 回）")
    a.set_title("(c) 一発勝負の成功の見込み（パラメータが分からない中で）")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "bangai11_dlive_story.png", dpi=130)
    print("saved")


# ---------------------------------------------------------------- 30 の 4 原作の条件（10 巻、ユーザーの確認 2026-11-30）
CANON = dict(v_t_kmh=100.0, v_g_kmh=150.0, wind=8.0, gamma_deg=10.0, dist0=1700.0)
CANON_R = dict(
    CD0=(0.08, 0.06, 0.10),       # フラップ下げ・脚なしの有害抗力係数（仮定）
    e=(0.75, 0.70, 0.80),         # 翼の効率
    w_lim=(1.5, 1.0, 3.0),        # 屋根の角に胴体で載ってよい沈む速さ [m/s]
    h_m=(1.0, 0.5, 1.5),          # 列車の後ろの端を越えるときの高さの余裕 [m]
)
H_FLARE = 50.0
ALPHA = np.radians(12.0)
AR = CRJ["span"] ** 2 / CRJ["S"]


def canon_params(draw=None, sdraw=None, cdraw=None, read="A", **over):
    d = dict(draw or {})
    d.update(v_t_kmh=CANON["v_t_kmh"])
    p = params(d)
    vg = CANON["v_g_kmh"] / 3.6
    if read == "B":                                   # 着陸速度 150 km/h を空気に対する速さと読む
        vg = vg - CANON["wind"]
    p.update(v_p_override=vg, v_p=vg, wind=CANON["wind"], rev_before=False, brake_adhesion=True)
    p.update(over)
    p["v_p"] = p["v_p_override"]
    sp = story_params(sdraw)
    cp = {k: v[0] for k, v in CANON_R.items()}
    cp.update(cdraw or {})
    cp.update({k: over[k] for k in CANON_R if k in over})
    return p, sp, cp


def approach(p, sp, cp, flap, gamma_deg=None, wind=None):
    gam = np.radians(CANON["gamma_deg"] if gamma_deg is None else gamma_deg)
    wind = CANON["wind"] if wind is None else wind
    vg = p["v_p"]
    va = vg + wind
    w0 = vg * np.tan(gam)
    gam_a = np.arctan(w0 / va)
    W = p["m_p"] * G
    cl = FLAPS[flap] * sp["cl_scale"] * p.get("k_ge", 1.0)
    qS = 0.5 * RHO * va * va * CRJ["S"]
    v_s = np.sqrt(2 * W / (RHO * CRJ["S"] * cl))
    CLmax_drag = cl
    D = qS * (cp["CD0"] + CLmax_drag**2 / (np.pi * AR * cp["e"]))
    n = (va / v_s) ** 2 + D * np.tan(ALPHA) / W
    need_flare = (w0**2 - cp["w_lim"] ** 2) / (2 * G * H_FLARE)
    h_f = (w0**2 - cp["w_lim"] ** 2) / (2 * G * (n - 1)) if n > 1 else np.inf
    # 10° の進入（1 g）での L/D
    CL1 = W * np.cos(gam_a) / qS
    LD = CL1 / (cp["CD0"] + CL1**2 / (np.pi * AR * cp["e"]))
    return dict(va=va, w0=w0, gam_a_deg=float(np.degrees(gam_a)), v_s=v_s, n=n, h_flare=h_f,
                fly=bool(n >= np.cos(gam_a)), flare=bool(n - 1 >= need_flare), CL_1g=CL1,
                LD=LD, LD_need=1 / np.tan(gam_a), alt0=CANON["dist0"] * np.tan(gam),
                t_app=CANON["dist0"] / vg)


def canon_case(p, sp, cp, slide_only=False):
    r = simulate(p, "S1")
    x_td = (p["v_p"] - p["v_t"]) * cp["h_m"] / cp["w_lim"]
    out = dict(slide=r["slide"], x_td=x_td, rel=r["slide"] + x_td, dist=r["dist"], t_match=r["t_match"],
               t_stop=r["t_stop"], a_p_max_g=r["a_p_max_g"], rev_share=r["rev_share"], v_match=r["v_match"])
    out["ok_capture"] = bool(out["rel"] <= SLIDE_OK)
    out["ok_capture_loose"] = bool(out["rel"] <= SLIDE_MAX)
    out["ok_stop"] = bool(r["dist"] <= STRAIGHT)
    fl = {}
    for f in FLAPS:
        a = approach(p, sp, cp, f)
        g = story_geometry(sp, f)
        fl[f] = dict(**a, clear=g["clear"], ok_clear=bool(g["clear"] >= 0))
    out["flaps"] = fl
    out["fly45"] = fl[45]["fly"]
    out["flare45"] = fl[45]["flare"]
    ff = [f for f in FLAPS if fl[f]["fly"] and fl[f]["flare"]]
    out["flyable_flaps"] = ff
    out["fly_and_clear"] = bool(any(fl[f]["ok_clear"] for f in ff))
    out["all_ok"] = bool(out["fly_and_clear"] and out["ok_capture"] and out["ok_stop"])
    out["all_ok_loose"] = bool(out["fly_and_clear"] and out["ok_capture_loose"] and out["ok_stop"])
    out["yaw"] = yaw(p, r["t_match"] or 5.0)
    return out


def _j(o):
    return json.dumps(o, ensure_ascii=False, indent=1, default=float)


def cmd_canon():
    p, sp, cp = canon_params()
    out = canon_case(p, sp, cp)
    pw = canon_case(*canon_params(brake_adhesion=False))          # 回生の動力で決まる変種
    out["variant_power_limited"] = dict(dist=pw["dist"], t_stop=pw["t_stop"])
    pr = canon_case(*canon_params(rev_before=True))               # 受け止めの間も逆噴射
    out["variant_rev_during"] = dict(slide=pr["slide"], dist=pr["dist"])
    b = canon_params(read="B")
    rb = canon_case(*b)
    out["read_B"] = dict(v_p_kmh=b[0]["v_p"] * 3.6, slide=rb["slide"], n45=rb["flaps"][45]["n"],
                         va=rb["flaps"][45]["va"], v_s45=rb["flaps"][45]["v_s"])
    # 30 の 3 の形で翼が通るための軌道の中心の間隔（フラップ 45°、機器あり）
    for hq in (0.25, 0.0):
        ss = np.linspace(3.1, 5.5, 2401)
        ok = [s for s in ss if story_geometry(story_params(dict(s_track=s, h_eq=hq)), 45)["clear"] >= 0]
        out[f"s_track_for_flap45_heq{hq}"] = (min(ok), max(ok)) if ok else None
    # 名目で 45° が飛べる重さ
    W45 = 0.5 * RHO * CRJ["S"] * FLAPS[45] * (p["v_p"] + CANON["wind"]) ** 2 * np.cos(np.radians(out["flaps"][45]["gam_a_deg"]))
    out["m_max_fly45_t"] = W45 / G / 1e3
    print(_j(out))
    (DD / "dlive_canon.json").write_text(_j(out))


def cmd_canon_check():
    """原作と違う形（向かい風なし、角 3°、フラップ 45°）で、進入の式を手で確かめる."""
    p, sp, cp = canon_params()
    a = approach(p, sp, cp, 45, gamma_deg=3.0, wind=0.0)
    va = p["v_p"]
    W = p["m_p"] * G
    v_s = np.sqrt(2 * W / (RHO * CRJ["S"] * 2.3))
    qS = 0.5 * RHO * va**2 * CRJ["S"]
    D = qS * (0.08 + 2.3**2 / (np.pi * AR * 0.75))
    hand_n = (va / v_s) ** 2 + D * np.tan(ALPHA) / W
    # 受け止め: 逆噴射なし・揚力抗力なしなら滑り = dv^2 / (2 mu g)
    pp, _, _ = canon_params(CL_g=0.0, CD_g=0.0, wind=0.0)
    r = simulate(pp, "S1")
    dv = pp["v_p"] - pp["v_t"]
    res = dict(n=a["n"], hand_n=hand_n, w0=a["w0"], hand_w0=va * np.tan(np.radians(3.0)),
               slide=r["slide"], hand_slide=dv**2 / (2 * pp["mu_c"] * G))
    print(_j(res))
    (DD / "dlive_canon_check.json").write_text(_j(res))


def cmd_canon_errors(n=200):
    rng = np.random.default_rng(11)
    rows = []
    for _ in range(n):
        d = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in NOM.items() if k not in ("CLmax", "v_t_kmh", "k_touch")}
        ds = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in STORY.items()}
        dc = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in CANON_R.items()}
        o = canon_case(*canon_params(d, ds, dc))
        f45 = o["flaps"][45]
        rows.append(dict(slide=o["slide"], rel=o["rel"], dist=o["dist"], t_stop=o["t_stop"],
                         n45=f45["n"], h45=min(f45["h_flare"], 1e4), LD45=f45["LD"], clear45=f45["clear"],
                         a_g=o["a_p_max_g"], guide=o["yaw"]["both"]["guide_over_W"],
                         cap=o["ok_capture"], cap_l=o["ok_capture_loose"], stop=o["ok_stop"],
                         fly45=o["fly45"], flare45=o["fly45"] and o["flare45"], fc=o["fly_and_clear"],
                         ok=o["all_ok"], ok_l=o["all_ok_loose"], nfly=len(o["flyable_flaps"]),
                         ld_short=f45["LD"] > f45["LD_need"]))
    out = {k: q([r[k] for r in rows]) for k in ("slide", "rel", "dist", "t_stop", "n45", "h45", "LD45",
                                                   "clear45", "a_g", "guide")}
    for k in ("cap", "cap_l", "stop", "fly45", "flare45", "fc", "ok", "ok_l", "ld_short"):
        out["frac_" + k] = float(np.mean([r[k] for r in rows]))
    out["n_flyable_flaps_counts"] = {str(i): int(sum(r["nfly"] == i for r in rows)) for i in range(6)}
    out["n"] = n
    print(_j(out))
    (DD / "dlive_canon_errors.json").write_text(_j(out))


def cmd_canon_sys():
    """原作の値（向かい風・角・速さ）を少しずらす、地面効果、読み B."""
    base = canon_params()
    rows = {}
    for name, kw in (("nominal", {}), ("k_ge1.05", dict(k_ge=1.05)), ("m16t", dict(m_p=16000.0)),
                     ("m21.3t", dict(m_p=21300.0)), ("mu0.2", dict(mu_c=0.2)), ("mu0.5", dict(mu_c=0.5)),
                     ("power_limited", dict(brake_adhesion=False))):
        p, sp, cp = canon_params(**kw)
        o = canon_case(p, sp, cp)
        rows[name] = dict(slide=o["slide"], dist=o["dist"], n45=o["flaps"][45]["n"], fly45=o["fly45"],
                          flare45=o["flare45"])
    for wind in (6.0, 8.0, 10.0):
        for gam in (8.0, 10.0, 12.0):
            p, sp, cp = base
            a = approach(p, sp, cp, 45, gamma_deg=gam, wind=wind)
            pp = dict(p, wind=wind)
            r = simulate(pp, "S1")
            rows[f"wind{wind}_gam{gam}"] = dict(n45=a["n"], w0=a["w0"], fly=a["fly"], flare=a["flare"],
                                                 h_flare=min(a["h_flare"], 1e4), slide=r["slide"])
    for dvk in (40.0, 50.0, 60.0):
        p, sp, cp = canon_params(v_p_override=(100.0 + dvk) / 3.6)
        o = canon_case(p, sp, cp)
        rows[f"dv{dvk}"] = dict(slide=o["slide"], dist=o["dist"], n45=o["flaps"][45]["n"])
    print(_j(rows))
    (DD / "dlive_canon_sys.json").write_text(_j(rows))


def cmd_canon_dv(n=200):
    """事後: 相対速度を 20〜100 km/h に振る（列車 100 km/h のまま）。翼のすき間を入れる場合と、
    入れない場合（屋根の形は原作では分からないので、翼が通ったと仮定）の成功の割合."""
    rng = np.random.default_rng(11)
    draws = []
    for _ in range(n):
        d = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in NOM.items() if k not in ("CLmax", "v_t_kmh", "k_touch")}
        ds = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in STORY.items()}
        dc = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in CANON_R.items()}
        draws.append((d, ds, dc))
    rows = {}
    for dvk in (20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0):
        ok_c = ok_nc = fly = cap = 0
        rels = []
        for d, ds, dc in draws:
            p, sp, cp = canon_params(d, ds, dc, v_p_override=(100.0 + dvk) / 3.6)
            o = canon_case(p, sp, cp)
            ff = bool(o["flyable_flaps"])
            fly += ff
            cap += o["ok_capture"]
            rels.append(o["rel"])
            ok_nc += ff and o["ok_capture"] and o["ok_stop"]
            ok_c += o["all_ok"]
        rows[str(dvk)] = dict(frac_fly_flare=fly / n, frac_capture=cap / n, frac_ok_no_clear=ok_nc / n,
                              frac_ok_with_clear=ok_c / n, rel=q(rels))
    print(_j(rows))
    (DD / "dlive_canon_dv.json").write_text(_j(rows))


# ---------------------------------------------------------------- 30 の 5 事後：フラップの角度・止める力の見積もり違い
def _canon_draws(n=200):
    rng = np.random.default_rng(11)
    out = []
    for _ in range(n):
        d = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in NOM.items() if k not in ("CLmax", "v_t_kmh", "k_touch")}
        ds = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in STORY.items()}
        dc = {k: float(rng.uniform(lo, hi)) for k, (nom, lo, hi) in CANON_R.items()}
        out.append((d, ds, dc))
    return out


def cmd_post5_flap(n=200):
    draws = _canon_draws(n)
    dvs = np.arange(40.0, 90.1, 5.0)
    res = {}
    for f in (20, 30, 45):
        res[str(f)] = {}
    for dvk in dvs:
        cap = []
        for d, ds, dc in draws:
            p, sp, cp = canon_params(d, ds, dc, v_p_override=(100.0 + dvk) / 3.6)
            r = simulate(p, "S1")
            x_td = (p["v_p"] - p["v_t"]) * cp["h_m"] / cp["w_lim"]
            ok_cs = (r["slide"] + x_td <= SLIDE_OK) and (r["dist"] <= STRAIGHT)
            fl = {f: approach(p, sp, cp, f) for f in (20, 30, 45)}
            cap.append((ok_cs, fl))
        for f in (20, 30, 45):
            ff = [c[1][f]["fly"] and c[1][f]["flare"] for c in cap]
            res[str(f)][str(dvk)] = dict(fly_flare=float(np.mean(ff)), capture_stop=float(np.mean([c[0] for c in cap])),
                                         ok=float(np.mean([a and c[0] for a, c in zip(ff, cap)])))
    best = {f: max(res[f].items(), key=lambda kv: kv[1]["ok"]) for f in res}
    out = dict(table=res, best={f: dict(dv=float(k), **v) for f, (k, v) in best.items()},
               overhang_m=CRJ["span"] / 2 - (story_params()["s_track"] - TMR["width"]) / 2 - TMR["width"])
    print(_j(out))
    (DD / "dlive_post5_flap.json").write_text(_j(out))


def cmd_post5_brake(n=200):
    def stop(kb, rev, **kw):
        p, sp, cp = canon_params(k_b=kb, **kw)
        return simulate(p, "S1", reverser=rev)["dist"]

    def kb_min(rev, **kw):
        lo, hi = 0.05, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if stop(mid, rev, **kw) > STRAIGHT:
                lo = mid
            else:
                hi = mid
        return hi
    out = dict(kb_min_rev=kb_min(True), kb_min_norev=kb_min(False))
    out["curve"] = {f"{kb:.1f}": dict(rev=stop(kb, True), norev=stop(kb, False)) for kb in np.arange(0.2, 1.01, 0.1)}
    out["mass"] = {f"{m/1e3:.0f}t": dict(dist=stop(1.0, True, m_p=m), dist_kb05=stop(0.5, True, m_p=m),
                                         n45=approach(canon_params(m_p=m)[0], *canon_params()[1:], 45)["n"])
                   for m in (16000.0, 19000.0, 21300.0, 24000.0)}
    rng = np.random.default_rng(7)
    draws = _canon_draws(n)
    rows = []
    for d, ds, dc in draws:
        kb = float(rng.uniform(0.3, 1.0))
        p, sp, cp = canon_params(d, ds, dc, k_b=kb)
        rows.append(dict(rev=simulate(p, "S1", reverser=True)["dist"] <= STRAIGHT,
                         norev=simulate(p, "S1", reverser=False)["dist"] <= STRAIGHT))
    out["mc_kb_0.3_1.0"] = dict(frac_rev=float(np.mean([r["rev"] for r in rows])),
                                frac_norev=float(np.mean([r["norev"] for r in rows])),
                                frac_saved_by_rev=float(np.mean([r["rev"] and not r["norev"] for r in rows])))
    print(_j(out))
    (DD / "dlive_post5_brake.json").write_text(_j(out))


def cmd_post5_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["IPAGothic", "DejaVu Sans"]
    F = json.loads((DD / "dlive_post5_flap.json").read_text())
    B = json.loads((DD / "dlive_post5_brake.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a = ax[0]
    for f, c in (("45", "C3"), ("30", "C1"), ("20", "C2")):
        t = F["table"][f]
        a.plot([float(k) for k in t], [v["ok"] * 100 for v in t.values()], "o-", color=c, label=f"フラップ {f}°")
    a.axvline(50, color="0.5", ls="--", lw=0.8)
    a.text(51, 36, "原作 50 km/h", fontsize=8)
    a.set_xlabel("着いた瞬間の相対速度 [km/h]")
    a.set_ylabel("成功の割合 [%]（200 回、翼は通る・街灯は翼端の外）")
    a.set_title("(a) フラップの角度と相対速度")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    a = ax[1]
    kb = [float(k) for k in B["curve"]]
    a.plot(kb, [v["rev"] for v in B["curve"].values()], "o-C3", label="逆噴射あり（揃ってから）")
    a.plot(kb, [v["norev"] for v in B["curve"].values()], "s--C0", label="逆噴射なし")
    a.axhline(STRAIGHT, color="k", lw=0.8)
    a.text(0.75, 1020, "1 km の直線", fontsize=8)
    a.set_xlabel("列車の止める力 ÷ 見込み k_b")
    a.set_ylabel("着いてから止まるまで [m]（名目）")
    a.set_title(f"(b) 止める力が見込みの {B['kb_min_norev']:.2f} 倍を切ると、逆噴射なしでは止まれない")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "bangai11_dlive_post5.png", dpi=130)
    print("saved")


def cmd_canon_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["IPAGothic", "DejaVu Sans"]
    D = json.loads((DD / "dlive_canon_dv.json").read_text())
    p, sp, cp = canon_params()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    a = ax[0]
    r = simulate(p, "S1")
    h = r["hist"]
    a.plot(h[:, 0], h[:, 2] * 3.6, "C3", label="飛行機")
    a.plot(h[:, 0], h[:, 3] * 3.6, "C0--", label="列車（2 本）")
    a.axvline(r["t_match"], color="k", lw=0.8, ls=":")
    a.text(r["t_match"] + 0.5, 140, f"{r['t_match']:.1f} s で揃う\n滑り {r['slide']:.0f} m", fontsize=8)
    a.text(12, 60, f"止まるまで {r['dist']:.0f} m（1 km の直線）", fontsize=8)
    a.set_xlabel("着いてからの時間 [s]")
    a.set_ylabel("地面に対する速さ [km/h]")
    a.set_title("(a) 受け止めと止める（相対 50 km/h、名目）")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    a = ax[1]
    ms = np.linspace(14000, 22000, 81)
    for f, c in ((45, "C3"), (30, "C1"), (20, "C2")):
        a.plot(ms / 1e3, [approach(dict(p, m_p=m), sp, cp, f)["n"] for m in ms], color=c, label=f"フラップ {f}°")
    w0 = p["v_p"] * np.tan(np.radians(10))
    a.axhline(1.0, color="k", lw=0.8)
    a.axhline(1 + (w0**2 - cp["w_lim"] ** 2) / (2 * G * H_FLARE), color="k", ls="--", lw=0.8,
              label="50 m の中で 7.35 → 1.5 m/s に引き起こせる線")
    a.axvspan(16.0, 21.3, color="0.85", zorder=0)
    a.axvline(CRJ["OEW"] / 1e3, color="0.4", ls=":", lw=0.8)
    a.text(CRJ["OEW"] / 1e3 + 0.1, 0.72, "空の重さ", fontsize=8)
    a.set_xlabel("機体の重さ [t]（灰色 = モンテカルロの幅）")
    a.set_ylabel("出せる荷重倍数 n（空気に対して 179 km/h）")
    a.set_title("(b) 原作の速さは失速の境目（名目 19 t では n < 1）")
    a.legend(fontsize=7.5)
    a.grid(alpha=0.3)
    a = ax[2]
    dv = [float(k) for k in D]
    a.plot(dv, [D[k]["frac_fly_flare"] * 100 for k in D], "o-C0", label="飛べて引き起こせる")
    a.plot(dv, [D[k]["frac_capture"] * 100 for k in D], "s-C1", label="機体が列車の間で受け止められる")
    a.plot(dv, [D[k]["frac_ok_no_clear"] * 100 for k in D], "^-C3", lw=2, label="両方（翼が通ったと仮定）")
    a.plot(dv, [D[k]["frac_ok_with_clear"] * 100 for k in D], "v:k", label="両方 + 翼のすき間（30 の 3 の形）")
    a.axvline(50, color="0.5", lw=0.8, ls="--")
    a.text(51, 92, "原作 50 km/h", fontsize=8)
    a.set_xlabel("着いた瞬間の相対速度 [km/h]（列車 100 km/h）")
    a.set_ylabel("割合 [%]（200 回）")
    a.set_title("(c) 遅すぎると失速、速すぎると滑りすぎ")
    a.legend(fontsize=7.5)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "bangai11_dlive_canon.png", dpi=130)
    print("saved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="all")
    a = ap.parse_args()
    cmds = dict(specs=cmd_specs, check=cmd_check, run=cmd_run, errors=cmd_errors, sys=cmd_sys, figure=cmd_figure,
                story=cmd_story, story_errors=cmd_story_errors, story_check=cmd_story_check, cars=cmd_cars, story_figure=cmd_story_figure,
                canon=cmd_canon, canon_check=cmd_canon_check, canon_errors=cmd_canon_errors, canon_sys=cmd_canon_sys, canon_dv=cmd_canon_dv, canon_figure=cmd_canon_figure,
                post5_flap=cmd_post5_flap, post5_brake=cmd_post5_brake, post5_figure=cmd_post5_figure)
    if a.cmd == "all":
        for k in ("specs", "check", "run", "errors", "sys", "figure"):
            cmds[k]()
    else:
        cmds[a.cmd]()


if __name__ == "__main__":
    main()
