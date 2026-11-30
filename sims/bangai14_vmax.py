"""番外編 14: レイズナーの V-MAX（純粋な速度強化）を、宇宙の人型の関節の限界で見る（docs/34）.

ユーザーの依頼（2026-11-30）: 「V-MAX をやってみてもらっても良いですか？ これも純粋な速度強化の一つの事例かと思います」。
番外編 13（トランザム、地上）では重力と床が先に限界になった。SPT は主に宇宙で戦うので、ここでは**無重力**で見る。

諸元（日本語版 Wikipedia）: SPT-LZ-00X レイズナー 全高 9,520 mm・重量 13,750 kg。V-MAX の速さの倍率・時間・パイロットの G の数字は見つからない。
  → 倍率 k は {1, 2, 3, 5} の幅で振る。パイロットはエイジ（182 cm・70 kg）。

体: 段階 36 の体（脚 H＋靭帯、足 A、腕 4 kg × 2）を無重力に浮かべる（床から離す）。
動き: AMBAC の縦の回転（ピッチ）の基本の型「抱え込み」: 股関節 0 → 90°、膝 0 → 110°、肩 0 → 60°（どれも範囲の端の 30° 手前）を
      最小ジャークで T0/k（T0 0.6 s）、0.4 s 保つ、T0/k で戻す。体の向き（ピッチ）の変わりは、AMBAC の効き目。
制御（python）: τ = clip(τ_ff + Kp (q_ref − q_d) + Kd (q̇_ref − q̇_d), ±τ_max)、q_d・q̇_d は遅れ t_d の前の値。
      τ_ff は浮いた体の計算トルク（胴体の反動を入れた逆動力学、計画の加速度から）。Kp・Kd は臨界の制動で、帯域は 10 Hz と 0.25/t_d [rad/s] の小さい方（遅れがあると高い帯域は発振する。F165）。腕・脚のほかの関節は元の位置サーボで止めておく。
  strong : τ_max を k² 倍（純粋な速度強化。同じ動きを k 倍速くするのに要る力）
  fixed  : τ_max は通常のまま（速さの指令だけ k 倍）
  estop  : 抱え込みの途中（股関節の速さが最大の時刻）に「止まれ」（q_ref をその場に固定、q̈_ref 0）。予定外の停止
記録: 計画の角を超えた行き過ぎ・範囲の端の力・膝の靭帯の力、上体のピッチの変わり、コックピット（骨盤の 0.45 m 上）の G
実行: python bangai14_vmax.py [check|main|summary|figure]
"""
import json
import sys
import time

import mujoco
import numpy as np

import field35_poses as P
import field33_squat as S
from common import DATA, FIG

T0 = time.time()
OUTD = DATA / "bangai14"
OUTD.mkdir(parents=True, exist_ok=True)
Rd, D = np.radians, np.degrees
G = 9.80665
T_MOVE, T_HOLD = 0.6, 0.4
TARGET = dict(hp=90.0, kn=110.0, sh=60.0)
KS = (1.0, 2.0, 3.0, 5.0)
MODES = ("strong", "fixed", "estop", "ebrake", "ebrakeF")
TDS = (0.0, 0.02, 0.05)
COCK = 0.45          # コックピットの位置（骨盤から上へ）[m]
TRACE = None
TAG = ""
FB = "diag"       # 事前登録の本計算は diag。full は事後の直し（F168）
SATJ = None
BR = 0.5           # 計画した制動で使う τ_max の割合
LIG = dict(on=120.0, k=8000.0, c=20.0)    # 段階 35 の H の膝の靭帯


def minjerk(t, T):
    u = np.clip(t / T, 0, 1)
    s = 10 * u**3 - 15 * u**4 + 6 * u**5
    sd = (30 * u**2 - 60 * u**3 + 30 * u**4) / T
    sdd = (60 * u - 180 * u**2 + 120 * u**3) / T**2
    inside = (t >= 0) & (t <= T)
    return s, sd * inside, sdd * inside


def run(k, td, mode="strong", dt=2e-4, pert=None, jsolref=None):
    c = P.cfg("H", dt); rb = S.SRobot(c); m, d = rb.m, rb.d
    m.opt.gravity[:] = 0.0
    if jsolref:
        m.jnt_solref[:, 0] = jsolref
    pert = pert or {}
    tr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    if "mt" in pert:
        m.body_mass[tr] *= pert["mt"]; m.body_inertia[tr] *= pert["mt"]
    jn = [f"{j}{sd}" for j in ("hp", "kn", "sh") for sd in "LR"]
    jid = {j: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in jn}
    qa = {j: m.jnt_qposadr[jid[j]] for j in jn}; va = {j: m.jnt_dofadr[jid[j]] for j in jn}
    # 制御する関節の位置サーボを切る（力 0）
    for j in jn:
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j)
        m.actuator_gainprm[a, :] = 0; m.actuator_biasprm[a, :] = 0
    mujoco.mj_resetData(m, d); d.qpos[2] = 3.0
    for sd in "LR":                      # 立った姿勢（脚をまっすぐ）。ほかの関節は 0 のまま、元のサーボが保つ
        for j in ("hp", "kn", "ap"):
            d.qpos[rb.qa[f"{j}{sd}"]] = 0.0
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M)
    VJ = [va[j] for j in jn]
    # 浮いた体の実効の慣性（胴体が反動で動く分を除いた Schur の補行列の対角）
    Mr = M[np.ix_(VJ, VJ)] - M[np.ix_(VJ, range(6))] @ np.linalg.solve(M[:6, :6], M[np.ix_(range(6), VJ)])
    Ij = {j: float(Mr[i, i]) for i, j in enumerate(jn)}
    # 遅れがあると高い帯域のフィードバックは発振する（check で 10 Hz・50 ms が発散、F165）。帯域を遅れに合わせて下げる: ω_n t_d ≤ 0.25
    wn = min(2 * np.pi * 10.0, 0.25 / td) if td > 0 else 2 * np.pi * 10.0
    tau_base = {j: (250.0 if j[:2] in ("hp", "kn") else 250.0) for j in jn}
    fr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "shL")
    tau_base.update({f"sh{sd}": float(m.actuator_forcerange[fr, 1]) for sd in "LR"})
    tmax = {j: tau_base[j] * (k * k if mode in ("strong", "estop", "ebrake") else 1.0) for j in jn}   # fixed・ebrakeF は通常のトルク
    T = T_MOVE / k; t_end = 2 * T + T_HOLD + 0.4
    n = int(t_end / dt); nd = int(round(td / dt))
    hist = [(np.array([d.qpos[qa[j]] for j in jn]), np.zeros(len(jn)))] * (nd + 2)
    q1 = np.array([Rd(TARGET[j[:2]]) for j in jn])
    lig_a = [(qa[f"kn{sd}"], va[f"kn{sd}"]) for sd in "LR"]
    # 止まれ（estop）: 股関節の速さが最大になる時刻 T/2
    t_stop = T / 2 if mode in ("estop", "ebrake", "ebrakeF") else np.inf
    rng_hi = np.array([m.jnt_range[jid[j], 1] for j in jn])
    exceed = np.full(len(jn), -1e9)
    q_hold = None
    rhist = []
    brk = None
    over = np.zeros(len(jn)); lim_pk = 0.0; lig_pk = 0.0; g_pk = 0.0; sat = 0.0; wpk = np.zeros(len(jn))
    LIMT = mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    site_v = []; n10 = max(1, int(round(0.01 / dt)))
    pitch0 = None; pitch_hold = np.nan; pitch_end = np.nan
    vel6 = np.zeros(6)
    for i in range(n):
        t = d.time
        if t < T:
            s, sd_, sdd = minjerk(np.array(t), T); qr = q1 * s; vr = q1 * sd_; ar = q1 * sdd
        elif t < T + T_HOLD:
            qr, vr, ar = q1, 0 * q1, 0 * q1
        else:
            s, sd_, sdd = minjerk(np.array(t - T - T_HOLD), T); qr = q1 * (1 - s); vr = -q1 * sd_; ar = -q1 * sdd
        if t >= t_stop and q_hold is None:
            q_hold = np.array([d.qpos[qa[j]] for j in jn])   # 止まれが出た時刻の角
        if t >= t_stop + td and mode == "estop":              # 止まれが関節に届くのは t_d 後。それまでは計画のまま動き続ける
            qr, vr, ar = q_hold, 0 * q1, 0 * q1
        if t >= t_stop + td and mode in ("ebrake", "ebrakeF"):
            # 計画した制動: 届いた時刻の計画の状態（q_a, v_a）から、一定の減速 a_b（τ_max の BR 割を実効の慣性で割る）で止める道筋を作り、計算トルクで追う
            # （最大トルクで止める bang-bang は、遅れた速さで切り替えると逆向きに暴れた。check、F167）
            if brk is None:
                ta = t_stop + td; s_, sd_, _ = minjerk(np.array(ta), T)
                qa_, va_ = q1 * s_, q1 * sd_
                ab = np.array([BR * tmax[j] / Ij[j] for j in jn])
                brk = (ta, qa_, va_, ab, va_ / ab)
            ta, qa_, va_, ab, tb = brk; tau_ = np.minimum(t - ta, tb)
            qr = qa_ + va_ * tau_ - 0.5 * ab * tau_ ** 2; vr = va_ - ab * tau_; ar = -ab * (t - ta < tb)
        rhist.append((np.array(qr, float), np.array(vr, float)))
        if len(rhist) > nd + 6:
            rhist = rhist[-(nd + 3):]
        qd_, vd_ = hist[-1 - nd]
        # 遅れた測りの値は、同じ時刻の指令と比べる（今の指令と比べると、追えていても v t_d の差が出て押し過ぎる。check で膝 25° 行き過ぎ、F166）
        qrd, vrd = rhist[-1 - nd] if len(rhist) > nd else rhist[0]
        # 前向きの力（計算トルク）: 浮いた体なので、胴体が反動で動くことを入れる。胴体（自由関節）の一般化力 0 から胴体の加速度を解く
        mujoco.mj_fullM(m, d, M); bias = d.qfrc_bias
        aJ = ar
        aB = -np.linalg.solve(M[:6, :6], M[:6, VJ] @ aJ + bias[:6])
        ffv = M[np.ix_(VJ, range(6))] @ aB + M[np.ix_(VJ, VJ)] @ aJ + bias[VJ]
        if FB == "full":
            # 事後の直し（F168）: 対角の I_j だけで利きを決めると、股関節と膝のつながった揺れの帯域が上がり、遅れ 5〜30 ms で暴れた。
            # 浮いた体の実効の慣性の行列（Schur の補行列）をそのまま掛けて、すべての揺れを同じ帯域にする
            Mrn = M[np.ix_(VJ, VJ)] - M[np.ix_(VJ, range(6))] @ np.linalg.solve(M[:6, :6], M[np.ix_(range(6), VJ)])
            fbv = Mrn @ (wn * wn * (qrd - qd_) + 2 * wn * (vrd - vd_))
        else:
            fbv = np.array([Ij[j] * (wn * wn * (qrd[ii] - qd_[ii]) + 2 * wn * (vrd[ii] - vd_[ii])) for ii, j in enumerate(jn)])
        for ii, j in enumerate(jn):
            ff = ffv[ii]
            tau = ff + fbv[ii]
            tc = float(np.clip(tau, -tmax[j], tmax[j]))
            sat += dt * (abs(tau) > tmax[j]) / len(jn)
            if SATJ is not None and abs(tau) > tmax[j]:
                SATJ[j] = SATJ.get(j, 0) + dt
            d.qfrc_applied[va[j]] = tc
        for a_, v_ in lig_a:
            ex = d.qpos[a_] - Rd(LIG["on"])
            tl = -(LIG["k"] * ex * ex + LIG["c"] * max(d.qvel[v_], 0.0)) if ex > 0 else 0.0
            d.qfrc_applied[v_] += tl; lig_pk = max(lig_pk, -tl)
        mujoco.mj_step(m, d)
        qn = np.array([d.qpos[qa[j]] for j in jn]); vn = np.array([d.qvel[va[j]] for j in jn])
        hist.append((qn, vn))
        if TRACE is not None and i % 50 == 0:
            TRACE.append((t, D(qn[0]), D(vn[0]), float(d.qfrc_applied[va['hpL']])))
        if len(hist) > nd + 6:
            hist = hist[-(nd + 3):]
        wpk = np.maximum(wpk, np.abs(vn))
        ref = q_hold if q_hold is not None else q1
        over = np.maximum(over, D(qn - ref) * np.sign(ref + 1e-9))
        exceed = np.maximum(exceed, D(qn - rng_hi))
        ne = d.nefc
        if ne:
            sel = d.efc_type[:ne] == LIMT
            if sel.any():
                lim_pk = max(lim_pk, float(np.abs(d.efc_force[:ne][sel]).max()))
        # 上体のピッチ（体の縦の回転）と、コックピットの加速度
        Rm = d.xmat[tr].reshape(3, 3); pitch = D(np.arctan2(-Rm[2, 0], Rm[2, 2]))
        if pitch0 is None:
            pitch0 = pitch
        if abs(t - (T + T_HOLD * 0.9)) < dt / 2:
            pitch_hold = pitch - pitch0
        p_ = d.xpos[tr] + Rm @ np.array([0, 0, COCK - 0.25])
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, tr, vel6, 0)
        site_v.append(p_.copy())
        if len(site_v) > 2 * n10 + 1:
            a_ = (site_v[-1] - 2 * site_v[-1 - n10] + site_v[-1 - 2 * n10]) / (n10 * dt) ** 2
            g_pk = max(g_pk, float(np.linalg.norm(a_)) / G)
            site_v = site_v[-(2 * n10 + 1):]
    pitch_end = pitch - pitch0
    return dict(k=k, td=td, mode=mode, over={j: float(o) for j, o in zip(jn, over)}, over_max=float(over.max()),
                exceed={j: float(e) for j, e in zip(jn, exceed)}, exceed_max=float(exceed.max()),
                q_stop={j: float(D(v)) for j, v in zip(jn, q_hold)} if q_hold is not None else None,
                lim_pk=lim_pk, lig_pk=lig_pk, g_pk=g_pk, sat=float(sat), pitch_hold=float(pitch_hold), pitch_end=float(pitch_end),
                w_pk={j: float(w) for j, w in zip(jn, wpk)}, Ij=Ij, tmax=tmax)


def check():
    for mode in ("strong", "fixed", "estop"):
        for k in (1.0, 3.0):
            r = run(k, 0.05, mode)
            print(f"  {mode:6s} k {k}: 行き過ぎ {r['over_max']:.1f}°  端 {r['lim_pk']:.0f}  靭帯 {r['lig_pk']:.0f}  G {r['g_pk']:.2f}  "
                  f"ピッチ 保持 {r['pitch_hold']:.1f}° 戻り {r['pitch_end']:.1f}°  飽和 {r['sat']:.3f}  I {r['Ij']}", flush=True)


def _one(a):
    k, td, mode, dt, i, pert, js = a[:7]
    global FB
    if len(a) > 7:
        FB = a[7]
    r = run(k, td, mode, dt, pert, js)
    r["i"] = i; r["dt"] = dt; r["js"] = js
    return r


def main():
    rng = np.random.default_rng(14)
    perts = [dict(mt=float(rng.uniform(0.9, 1.1))) for _ in range(8)]
    jobs = [(k, td, mode, dt, i, perts[i], None, FB) for mode in MODES for k in KS for td in TDS
            for dt in (2e-4, 1e-4) for i in range(8)]
    from multiprocessing import Pool
    with Pool(4) as p:
        res = p.map(_one, jobs, chunksize=4)
    for r in res:
        r.pop("Ij"); r.pop("tmax")
    json.dump(res, open(OUTD / f"main{TAG}.json", "w"))
    summ(res)


def summ(res=None):
    res = res or json.load(open(OUTD / f"main{TAG}.json"))
    out = {}
    for mode in MODES:
        for k in KS:
            for td in TDS:
                rr = [r for r in res if r["mode"] == mode and r["k"] == k and r["td"] == td and r["js"] is None]
                a = lambda key: np.array([r[key] for r in rr])
                d1 = [r for r in rr if r["dt"] == 2e-4]; d2 = [r for r in rr if r["dt"] == 1e-4]
                comp = float(np.max(np.abs(np.array([r["over_max"] for r in d1]) - np.array([r["over_max"] for r in d2])))) if d1 and d2 else np.nan
                out[f"{mode}|{k:g}|{td:g}"] = dict(over=float(a("over_max").mean()), over_sd=float(a("over_max").std()),
                                                  over_kn=float(np.mean([max(r["over"]["knL"], r["over"]["knR"]) for r in rr])),
                                                  lim=float(a("lim_pk").mean()), lig=float(a("lig_pk").mean()), g=float(a("g_pk").mean()),
                                                  exc=float(a("exceed_max").mean()), exc_max=float(a("exceed_max").max()),
                                                  over_hp=float(np.mean([r["over"]["hpL"] for r in rr])),
                                                  g_sd=float(a("g_pk").std()), pitch_hold=float(a("pitch_hold").mean()),
                                                  pitch_sd=float(a("pitch_hold").std()), sat=float(a("sat").mean()), comp_over=comp,
                                                  w_hp=float(np.mean([r["w_pk"]["hpL"] for r in rr])))
            rs = [r for r in res if r["mode"] == mode and r["k"] == k and r["js"] == 0.005]
            if rs:
                out[f"{mode}|{k:g}|0.05|js0.005"] = dict(over=float(np.mean([r["over_max"] for r in rs])), lim=float(np.mean([r["lim_pk"] for r in rs])),
                                                        lig=float(np.mean([r["lig_pk"] for r in rs])), g=float(np.mean([r["g_pk"] for r in rs])))
    json.dump(out, open(OUTD / f"summary{TAG}.json", "w"), indent=1)
    for kk, v in out.items():
        print(f"  {kk:22s} 行き過ぎ {v['over']:6.1f}°  端 {v['lim']:7.0f}  靭帯 {v['lig']:6.0f}  G {v['g']:6.2f}  "
              + (f"ピッチ {v['pitch_hold']:6.1f}±{v['pitch_sd']:.1f}°  飽和 {v['sat']:.3f}  刻み差 {v['comp_over']:.2f}°" if "pitch_hold" in v else ""), flush=True)


def judge():
    sm = json.load(open(OUTD / f"summary{TAG}.json")); J = {}
    p0 = sm["strong|1|0"]["pitch_hold"]
    J["H1"] = max(abs(sm[f"strong|{k:g}|{td:g}"]["pitch_hold"] - p0) for k in KS for td in TDS)
    J["H2"] = max(sm[f"strong|{k:g}|{td:g}"]["over"] for k in KS for td in TDS)
    J["H3"] = {k: sm[f"strong|{k:g}|0"]["g"] / sm["strong|1|0"]["g"] / k**2 for k in KS}
    J["H4"] = {k: (sm[f"fixed|{k:g}|0"]["sat"], sm[f"fixed|{k:g}|0"]["over"]) for k in KS}
    th = {}
    for k in KS:
        for td in TDS:
            T = T_MOVE / k; s0 = minjerk(np.array(T / 2), T)[0]; sa, va, _ = minjerk(np.array(T / 2 + td), T)
            ab = BR * 250.0 * k * k / 1.783
            pred = D(Rd(90) * (sa - s0)) + D((Rd(90) * va) ** 2 / (2 * ab))
            th[f"{k:g}|{td:g}"] = (pred, sm[f"ebrake|{k:g}|{td:g}"]["over_hp"], sm[f"ebrake|{k:g}|{td:g}"]["over_hp"] / pred - 1)
    J["H5"] = th
    J["H6"] = {f"{k:g}|{td:g}": (sm[f"estop|{k:g}|{td:g}"]["over"], sm[f"ebrake|{k:g}|{td:g}"]["over"]) for k in KS for td in TDS if td > 0}
    J["H7"] = {k: sm[f"ebrake|{k:g}|0"]["g"] for k in KS}
    J["H8"] = {mode: max(sm[f"{mode}|{k:g}|{td:g}"]["exc_max"] for k in KS for td in TDS) for mode in ("strong", "fixed", "estop", "ebrake")}
    J["H9"] = {f"{k:g}|{td:g}": sm[f"ebrakeF|{k:g}|{td:g}"]["exc_max"] for k in KS for td in TDS}
    J["sys"] = max(sm[kk]["comp_over"] for kk in sm if "comp_over" in sm[kk])
    json.dump(J, open(OUTD / f"judge{TAG}.json", "w"), indent=1)
    for kk, v in J.items():
        print(kk, v)


def figure():
    import matplotlib.pyplot as plt
    sm = json.load(open(OUTD / "summary_full.json")); jd = json.load(open(OUTD / "judge_full.json"))
    SER = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for i, td in enumerate((0.0, 0.05)):
        ls = "-" if td == 0 else "--"
        ax[0].plot(KS, [sm[f"ebrake|{k:g}|{td:g}"]["over_hp"] for k in KS], ls + "o", color=SER[0], lw=2, ms=4, label=f"planned brake, torque x k^2, {td * 1e3:.0f} ms")
        ax[0].plot(KS, [jd["H5"][f"{k:g}|{td:g}"][0] for k in KS], ":", color="#333333", lw=1)
        ax[0].plot(KS, [sm[f"estop|{k:g}|{td:g}"]["over"] for k in KS], ls + "s", color=SER[1], lw=1.5, ms=4, label=f"feedback-only stop, {td * 1e3:.0f} ms")
        ax[0].plot(KS, [sm[f"ebrakeF|{k:g}|{td:g}"]["over"] for k in KS], ls + "^", color=SER[2], lw=1.5, ms=4, label=f"planned brake, torque fixed, {td * 1e3:.0f} ms")
    ax[0].axhline(75, color="#666666", ls="--", lw=1); ax[0].text(3.15, 71.5, "hip range end (~75 deg past stop)", fontsize=7, color="#666666")
    ax[0].set_xlabel("V-MAX speed factor k"); ax[0].set_ylabel("travel past the stop angle [deg]")
    ax[0].set_title("(a) unplanned stop at peak speed (dotted: theta_m formula)", fontsize=9); ax[0].legend(fontsize=6, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    for i, mode in enumerate(("strong", "fixed")):
        ax[1].plot(KS, [sm[f"{mode}|{k:g}|0.05"]["pitch_hold"] for k in KS], "-o", color=SER[i], lw=2, ms=4,
                   label="torque x k^2" if mode == "strong" else "torque fixed")
    ax[1].plot(KS, [sm[f"ebrake|{k:g}|0.05"]["pitch_hold"] for k in KS], "--s", color=SER[2], lw=1.5, ms=4, label="stopped halfway (planned brake)")
    ax[1].set_ylim(0, 40)
    ax[1].set_xlabel("V-MAX speed factor k"); ax[1].set_ylabel("trunk pitch change after the tuck [deg]")
    ax[1].set_title("(b) AMBAC attitude change per tuck (delay 50 ms)", fontsize=9); ax[1].legend(fontsize=7)
    for i, mode in enumerate(("strong", "ebrake", "estop")):
        ax[2].plot(KS, [sm[f"{mode}|{k:g}|0"]["g"] for k in KS], "-o", color=SER[i], lw=2, ms=4,
                   label={"strong": "planned tuck", "ebrake": "planned brake", "estop": "feedback-only stop"}[mode])
    ax[2].plot(KS, [sm["strong|1|0"]["g"] * k * k for k in KS], ":", color="#333333", lw=1, label="k^2")
    ax[2].axhline(9, color="#666666", ls="--", lw=1); ax[2].text(1, 9.5, "~9 g sustained limit", fontsize=7, color="#666666")
    ax[2].set_xlabel("V-MAX speed factor k"); ax[2].set_ylabel("peak cockpit acceleration, 10 ms [g]"); ax[2].set_yscale("log")
    ax[2].set_title("(c) G on the cockpit from limb motion alone (no delay)", fontsize=9); ax[2].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout(); out = FIG / "field" / "bangai14_vmax.png"; fig.savefig(out, dpi=130); print("図:", out)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    if len(sys.argv) > 2 and sys.argv[2] == "full":      # 事後の直し（F168）で回し直す: python bangai14_vmax.py main full
        FB = "full"; TAG = "_full"
    {"check": check, "main": main, "summary": summ, "judge": judge, "figure": figure}[what]()
    print(f"[{time.time() - T0:.0f} s]")
