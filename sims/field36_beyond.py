"""Field36: 限界を超えた動き —— 関節ごとの余力と、超えたときに見えてくる構造（段階 36、docs/31）.

ユーザーの依頼（2026-11-30）: 「限界値の見極めと超えた時にはどんな構造が見えてくるのか」
「各動作に対して少しだけの余力を残すべき場合の余剰分など、それらを見極めるためには、
限界を超えた動きをさせた場合の負荷や耐Gなどを考えるべき」。簡易なシミュレーションなので、方向が分かればよい。

2 部に分ける。
  A. 関節 1 つの台（bench）: 体の各部の関節（脚はこれまでのロボット、腕は番外編 10 の人の腕）の
     実効の慣性 I・トルクの上限 τ・範囲の端までの余裕 s を、1 自由度の MuJoCo で再現する。
     A1 stop   : 速さ ω で動いているときに「止まれ」と言われてから止まるまでの角（遅れ t_d つき）
                 → 余力（残すべき角）の式 θ_m = ω t_d + I ω² / (2 τ) の確認
     A2 impact : 余力が足りず、範囲の端（ストッパーの始まり）に ω_i で当たったときの、構造の負荷・
                 行き過ぎの角・先端の G・跳ね返り。ストッパーの形を比べる
                 hard（硬い端、MuJoCo の関節の制限。時定数 tc）、lin（線形のばね）、quad（2 乗のばね＝靭帯の形）、
                 fuse（一定の力で滑る＝逃がし。段階 35 の足指のサーボの飽和と同じ考え）、lig35（段階 35 の靭帯の形を正規化して移したもの）
  B. 体全体（段階 33・35 の二足）: 決めた動きを、限界を超えるところまで強くする
     B1 drop2 : 両足で落ちる（しゃがみの浅い姿勢、底 0.80 m）。h を 1.5 m まで
     B2 drop1 : クウガの片足の着地（段階 35 の落下）。h を 0.8 m まで
     B3 fast  : 速いしゃがみ（hu、底 0.55 m、かかと θ 35°）。下ろす時間 T_d を 1.0 → 0.15 s
     どこが先に端に当たるか、端（構造）の負荷、サーボの飽和、上体の G（10 ms の平均）、成功
実行: python field36_beyond.py [table|stop|impact|drop2|drop1|fast|sys|summary|figure]
"""
import os
os.environ.setdefault("MUJOCO_GL", "disable")
import json
import sys
import time

import mujoco
import numpy as np

from common import DATA, FIG

T0 = time.time()
OUTD = DATA / "field36"
OUTD.mkdir(parents=True, exist_ok=True)
Rd, D = np.radians, np.degrees
G = 9.80665
S_REF = Rd(20.0)       # 余裕の基準: 範囲の端の 20° 手前（段階 35 の靭帯の始まりと同じ）
TDS = (0.0, 0.02, 0.05, 0.10)   # 遅れ（センサー＋判断＋サーボ）。番外編 09・段階 31 の 20〜100 ms の幅

# ---- A. 関節の表（実効の慣性は MuJoCo の質量行列の対角。table で出し直す） ---------------------------------
# 脚: 段階 35 の H のロボット（97 kg、サーボ 250 N·m、足指 60 N·m。慣性はサーボの armature 0.05 を含む）。振り出す脚（足は床から離れている）
# 腕: 番外編 10 の人の腕（65 kg、筋力は Delp ら・人の値）。肩は腕を水平に上げた姿勢、セイバー（prop 0.6 kg）を持つ場合も
# r: 先端の G を出す距離 [m]（脚は足裏・足指の先、腕は手の先・切っ先）
JOINTS = {
    "hip":    dict(part="脚", name="股関節 pitch", tau=250.0, r=0.95),
    "knee":   dict(part="脚", name="膝", tau=250.0, r=0.51),
    "ankle":  dict(part="脚", name="足首 pitch", tau=250.0, r=0.16),
    "toe":    dict(part="脚", name="足指（MTP）", tau=60.0, r=0.07),
    "sh":     dict(part="腕", name="肩（挙上 se）", tau=74.1, r=0.72),
    "el":     dict(part="腕", name="肘", tau=43.7, r=0.44),
    "pr":     dict(part="腕", name="前腕の回内・回外", tau=9.0, r=0.05),
    "wf":     dict(part="腕", name="手首の屈曲・伸展", tau=7.1, r=0.18),
    "wd":     dict(part="腕", name="手首の橈屈・尺屈", tau=9.5, r=0.18),
    "sh_S":   dict(part="腕＋セイバー", name="肩（挙上 se）", tau=74.1, r=1.40),
    "el_S":   dict(part="腕＋セイバー", name="肘", tau=43.7, r=1.12),
    "pr_S":   dict(part="腕＋セイバー", name="前腕の回内・回外", tau=9.0, r=0.70),
    "wf_S":   dict(part="腕＋セイバー", name="手首の屈曲・伸展", tau=7.1, r=0.85),
    "wd_S":   dict(part="腕＋セイバー", name="手首の橈屈・尺屈", tau=9.5, r=0.85),
}


def inertias():
    """各関節の実効の慣性 [kg·m²]（ほかの関節を止めたときの、関節より先の部分の軸まわりの慣性＝質量行列の対角）"""
    import field35_poses as P
    import field33_squat as S
    import bangai10_trinity as B
    out = {}
    c = P.cfg("H"); rb = S.SRobot(c); m, d = rb.m, rb.d
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M)
    for k, j in (("hip", "hpL"), ("knee", "knL"), ("ankle", "apL"), ("toe", "tpL")):
        out[k] = float(M[rb.va[j], rb.va[j]])
    p = B.nominal_params("prop")
    for w, suf in (((), ""), (("R",), "_S")):
        xml, _ = B.build_xml(p, weapons=w); mm = mujoco.MjModel.from_xml_string(xml); dd = mujoco.MjData(mm)
        dd.qpos[3] = 1.0
        dd.qpos[mm.jnt_qposadr[mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, "seR")]] = Rd(90)
        mujoco.mj_forward(mm, dd); MM = np.zeros((mm.nv, mm.nv)); mujoco.mj_fullM(mm, dd, MM)
        for k, j in (("sh", "seR"), ("el", "elR"), ("pr", "prR"), ("wf", "wfR"), ("wd", "wdR")):
            i = mm.jnt_dofadr[mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, j)]
            out[k + suf] = float(MM[i, i])
    lim = B.limits(p, "R")
    tq = dict(sh=min(lim["se"]), el=min(lim["el"]), pr=min(lim["pr"]), wf=min(lim["wf"]), wd=min(lim["wd"]))
    return out, tq


def jprops():
    f = OUTD / "table.json"
    if f.exists():
        return json.load(open(f))["joints"]
    raise SystemExit("先に table を回す")


def omega_c(I, tau, s=S_REF, kb=1.0):
    """サーボだけで、余裕 s のうちに止められる一番速い速さ（遅れなし）"""
    return float(np.sqrt(2 * kb * tau * s / I))


def theta_m(w, I, tau, td, kb=1.0):
    """残すべき角（余力）: 遅れのあいだ進む角 ＋ 全力で止める角"""
    return w * td + I * w * w / (2 * kb * tau)


# ---- A. 1 自由度の台 ---------------------------------------------------------------------------------
def bench_xml(I, dt, hard=None, q_end=None):
    """縦の軸まわりの蝶番 1 つ（重力なし）。hard=(tc,) なら q_end に MuJoCo の関節の制限（硬い端）"""
    lim = ""
    if hard is not None:
        lim = f'limited="true" range="-1000 {q_end}" solreflimit="{hard} 1"'
    return f"""<mujoco><compiler angle="radian"/><option timestep="{dt}" gravity="0 0 0" integrator="RK4"/>
<worldbody><body name="b"><joint name="j" type="hinge" axis="0 0 1" {lim}/>
<inertial pos="0 0 0" mass="1e-3" diaginertia="{I} {I} {I}"/></body></worldbody></mujoco>"""


class Bench:
    """台。サーボは python で: τ = clip(kp (q_ref − q_d) − kv q̇_d, ±τ_b)。q_d・q̇_d は t_d だけ遅れた値"""

    def __init__(self, I, tau, dt=1e-4, kb=1.0, fn=10.0, hard=None, q_end=None):
        self.I, self.tau, self.dt, self.kb = I, tau, dt, kb
        self.m = mujoco.MjModel.from_xml_string(bench_xml(I, dt, hard, q_end)); self.d = mujoco.MjData(self.m)
        wn = 2 * np.pi * fn
        self.kp = I * wn * wn; self.kv = 2 * I * wn      # 10 Hz・臨界の制動（I に合わせる。大きい関節も小さい関節も同じ応答）
        self.hard = hard

    def lim_force(self):
        d = self.d; ne = d.nefc
        if not ne:
            return 0.0
        sel = d.efc_type[:ne] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
        return float(np.abs(d.efc_force[:ne][sel]).sum()) if sel.any() else 0.0


def run_stop(I, tau, w, td, dt=1e-4, kb=1.0, T=None):
    """ω で動いていて、t = 0 に「その場で止まれ」（q_ref = 0）。最初に速さが 0 になるまでの角"""
    b = Bench(I, tau, dt, kb); m, d = b.m, b.d
    d.qvel[0] = w; nd = int(round(td / dt))
    hist = [(0.0, w)] * (nd + 1)
    T = T or (td + 3 * I * w / (kb * tau) + 0.5)
    qmax = 0.0; n = int(T / dt); tstop = np.nan
    for k in range(n):
        qd_, vd_ = hist[-1 - nd]
        # 遅れのあいだは「止まれ」がまだ届いていない（それまでの指令＝力なしで進む）。F142: 始めは遅れた状態で止め始めていた
        d.qfrc_applied[0] = 0.0 if d.time < td - 1e-12 else np.clip(-b.kp * qd_ - b.kv * vd_, -kb * tau, kb * tau)
        mujoco.mj_step(m, d)
        hist.append((float(d.qpos[0]), float(d.qvel[0])))
        if len(hist) > nd + 5:
            hist = hist[-(nd + 2):]
        qmax = max(qmax, float(d.qpos[0]))
        if d.qvel[0] <= 0:
            tstop = float(d.time); break
    return dict(theta=qmax, t_stop=tstop)


def stopper_params(kind, I, tau, s=S_REF):
    """ストッパーの設計: 当たる速さ 2 ω_c（サーボも全力で止める）を、ちょうど s の行き過ぎで止める（ばね・逃がし）。
    s の中で受けるエネルギー E = ½ I (2ω_c)² − τ s = 3 τ s（½ I ω_c² = τ s）"""
    E = 3 * tau * s
    if kind == "fuse":
        return dict(tf=E / s)                   # 一定の力 3 τ
    if kind == "lin":
        return dict(k=2 * E / s**2)             # 先で 6 τ
    if kind == "quad":
        return dict(k=3 * E / s**3)             # 先で 9 τ
    if kind == "lig35":
        # 段階 35 の膝の靭帯（k 8000 N·m/rad²、c 20 N·m·s/rad、s 20°、τ 250、I 0.499 → ω_c 18.7 rad/s）を正規化して移す
        kn = 8000.0 * S_REF**2 / 250.0; cn = 20.0 * 18.70 / 250.0
        wc = omega_c(I, tau, s)
        return dict(k=kn * tau / s**2, c=cn * tau / wc)
    return {}


def run_impact(I, tau, wi, kind, r, dt=1e-4, tc=0.005, s=S_REF, kb=1.0, over=2.0, T=None):
    """ストッパーの始まり（q = 0）に ω_i で当たる。サーボは −τ（全力で止める）。
    ストッパー: hard は q = 0 が硬い端（時定数 tc）。ほかは q > 0 でばね・逃がしの力、q = over·s が硬い端（tc 0.005、使い切り）"""
    hard_end = 0.0 if kind == "hard" else over * s
    b = Bench(I, tau, dt, kb, hard=(tc if kind == "hard" else 0.005), q_end=hard_end); m, d = b.m, b.d
    p = stopper_params(kind, I, tau, s)
    d.qpos[0] = -1e-6; d.qvel[0] = wi
    T = T or (3 * I * wi / (kb * tau) + 0.3)
    n = int(T / dt)
    peak = 0.0; qmax = 0.0; amax = 0.0; vprev = wi; runout = False; tpk = np.nan; reb = 0.0; stopped = False
    for k in range(n):
        q, v = float(d.qpos[0]), float(d.qvel[0])
        ts = 0.0
        if kind != "hard" and q > 0:
            if kind == "fuse":
                ts = -p["tf"] if v > 0 else 0.0
            elif kind in ("lin",):
                ts = -p["k"] * q
            elif kind == "quad":
                ts = -p["k"] * q * q
            elif kind == "lig35":
                ts = -(p["k"] * q * q + p["c"] * max(v, 0.0))
        servo = -kb * tau if not stopped else float(np.clip(-b.kp * 0 - b.kv * v, -kb * tau, kb * tau))
        d.qfrc_applied[0] = ts + servo
        mujoco.mj_step(m, d)
        fl = b.lim_force()
        if kind != "hard" and fl > 1.0:
            runout = True
        st = abs(ts) + fl
        if st > peak:
            peak, tpk = st, float(d.time)
        a = (float(d.qvel[0]) - vprev) / dt; vprev = float(d.qvel[0])
        amax = max(amax, abs(a))
        qmax = max(qmax, float(d.qpos[0]))
        if not stopped and d.qvel[0] <= 0:
            stopped = True
        if stopped:
            reb = max(reb, -float(d.qvel[0]))
    return dict(peak=peak, stroke=qmax, tip_g=amax * r / G, runout=runout, rebound=reb / wi, t_peak=tpk)


def table():
    I, tq = inertias()
    js = {}
    for k, v in JOINTS.items():
        base = k.split("_")[0]
        tau = v["tau"] if base in ("hip", "knee", "ankle", "toe") else tq[base]
        js[k] = dict(v, I=I[k], tau=float(tau), wc=omega_c(I[k], tau), t_star=float(S_REF / omega_c(I[k], tau)),
                     wx={str(td): float(2 * tau * td / I[k]) for td in TDS if td > 0})
    json.dump(dict(joints=js, s_ref_deg=20.0), open(OUTD / "table.json", "w"), indent=1, ensure_ascii=False)
    for k, v in js.items():
        print(f"  {k:6s} {v['part']:8s} {v['name']:14s} I {v['I']:.4f}  τ {v['tau']:6.1f}  ω_c(20°) {v['wc']:6.1f} rad/s  "
              f"t* {1e3 * v['t_star']:5.1f} ms  ω×(50ms) {v['wx']['0.05']:6.1f}", flush=True)


def stop():
    js = jprops(); out = {}
    for k, v in js.items():
        rows = []
        for td in TDS:
            for f in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                w = f * v["wc"]
                r = run_stop(v["I"], v["tau"], w, td)
                r2 = run_stop(v["I"], v["tau"], w, td, dt=5e-5)      # 計算の誤差（刻みを半分）
                pr = theta_m(w, v["I"], v["tau"], td)
                rows.append(dict(td=td, f=f, w=w, theta=r["theta"], theta_dt2=r2["theta"], pred=pr, ratio=r["theta"] / pr))
        out[k] = rows
        rr = np.array([x["ratio"] for x in rows if x["f"] >= 1.0])
        print(f"  {k:6s} 止まる角 / 式（ω ≥ ω_c）: {rr.min():.3f}〜{rr.max():.3f}", flush=True)
    json.dump(out, open(OUTD / "stop.json", "w"), indent=1)


KINDS = ("hard", "lin", "quad", "fuse", "lig35")
FS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def impact():
    js = jprops(); out = {}
    for k, v in js.items():
        out[k] = {}
        for kind in KINDS:
            tcs = (0.002, 0.005, 0.02) if kind == "hard" else (None,)
            for tc in tcs:
                lab = kind if tc is None else f"hard{tc}"
                rows = []
                for f in FS:
                    w = f * v["wc"]
                    r = run_impact(v["I"], v["tau"], w, kind, v["r"], tc=tc or 0.005)
                    r2 = run_impact(v["I"], v["tau"], w, kind, v["r"], tc=tc or 0.005, dt=5e-5)
                    rows.append(dict(f=f, w=w, **r, peak_n=r["peak"] / v["tau"], stroke_n=r["stroke"] / S_REF,
                                     peak_dt2=r2["peak"], stroke_dt2=r2["stroke"]))
                out[k][lab] = rows
        print(f"  {k:6s} " + "  ".join(f"{lab}: 2ω_c で {rw[3]['peak_n']:.1f}τ・{rw[3]['stroke_n']:.2f}s"
                                       for lab, rw in out[k].items()), flush=True)
    json.dump(out, open(OUTD / "impact.json", "w"), indent=1)


# ---- B. 体全体 ---------------------------------------------------------------------------------------
B_LABS = (("H", None), ("H", 1.0), ("D10", None), ("D10", 1.0))
DROP2_H = (0.05, 0.10, 0.20, 0.35, 0.50, 0.80, 1.00, 1.20, 1.50)
DROP1_H = (0.05, 0.10, 0.20, 0.30, 0.50, 0.80)
FAST_TD = (1.0, 0.6, 0.4, 0.3, 0.25, 0.2, 0.15)
DROP2_SQ = dict(strat="hu", th=0.0, z_b=0.80)
FAST_SQ = dict(strat="hu", th=35.0, z_b=0.55, heel_start=0.0)
N_IND = 16
_PLAN = {}


def lab_of(knee, lig_s):
    return knee + ("" if lig_s is None else "+lig" + ("" if lig_s == 1.0 else f"x{lig_s:g}"))


def b_run(a):
    """a = (タグ, 種類, 膝, 靭帯の倍率, 値(h or T_d), 個体, dt, 上書き)"""
    import field35_poses as P
    import field33_squat as S
    tag, kind, knee, lig_s, val, ind, dt, ov = a
    ov = ov or {}
    fo_ = ov.get("foot")
    if "tk" in ov:                 # 番外編 13（トランザム）: サーボのトルクの上限と硬さを tk 倍（足指も）
        fo_ = {**(fo_ or {}), "tau_toe": 60.0 * ov["tk"], "kp_toe": 3e3 * ov["tk"]}
    c = P.cfg(knee, dt, fo_)
    if "tk" in ov:
        c.tau *= ov["tk"]; c.kp *= ov["tk"]
    if "kp" in ov:
        c.kp *= ov["kp"]
    if "solref" in ov:
        c.solref = ov["solref"]
    lig = None if lig_s is None else {**P.LIG[knee], "k": P.LIG[knee]["k"] * lig_s}
    pert = {k: ind[k] for k in ("dcx", "dcy", "mt", "mu")}
    if "jsolref" in ov:
        pert["jsolref"] = ov["jsolref"]
    key = (kind, knee, json.dumps(ov, sort_keys=True), val if kind == "fast" else 0)
    t0 = time.time()
    try:
        if kind == "drop2":
            if key not in _PLAN:
                _PLAN[key] = P.drop_plan(S.plan_squat(c, S.sq_def(**DROP2_SQ)))
            o = S.execute_squat(c, S.sq_def(), _PLAN[key], K=P.K_SEL, pert=pert, z_off=val, lig=lig, probe=True)
        elif kind == "drop1":
            if key not in _PLAN:
                _PLAN[key] = P.drop_plan(P.plan_kuuga(c, P.kuuga_def(P.DROP_Z)))
            o = S.execute_squat(c, S.sq_def(), _PLAN[key], K=P.K_SEL, pert=pert, z_off=val, lig=lig, slip_sides="R", probe=True)
        else:
            sq = S.sq_def(**FAST_SQ, T_d=val)
            if key not in _PLAN:
                _PLAN[key] = S.plan_squat(c, sq)
            o = S.execute_squat(c, sq, _PLAN[key], K=P.K_SEL, pert=pert, lig=lig, probe=True)
    except Exception as e:  # noqa: BLE001
        o = dict(ok=False, fell=True, err=str(e))
    o.pop("rec", None)
    r = dict(tag=tag, sec=time.time() - t0, **{k: v for k, v in o.items() if not isinstance(v, np.ndarray)})
    # 成功: 落下は底の深さを問わない（落ちた勢いで計画より深く沈むのは当然）。転ばない・傾き 15° 未満・重心のずれ 5 cm 未満・足の滑り 2 cm 未満
    if kind in ("drop2", "drop1"):
        r["ok"] = bool(not r.get("fell", True) and r.get("tilt_max", 99) < 15 and r.get("com_err", 9) < 0.05 and r.get("slip", 9) < 0.02)
    else:     # 速いしゃがみ: 段階 33 の判定（底の深さ ±2 cm を含む）＋ 行き過ぎ（計画の底より 2 cm 以上沈む）も失敗
        r["over"] = float(r.get("plan_zmin", np.nan) - r.get("zmin", np.nan)) if "zmin" in r else np.nan
        r["ok"] = bool(r.get("ok", False) and not (r["over"] > 0.02))
    return r


def b_pool(jobs):
    from multiprocessing import Pool
    with Pool(4) as p:
        return p.map(b_run, jobs, chunksize=2)


def b_items():
    import field33_squat as S
    ind, _ = S.test_items(36, N_IND, 1)
    return ind


def b_jobs(kind, vals, labs=B_LABS, dts=(5e-4, 2.5e-4), ov=None, sfx=""):
    ind = b_items(); out = []
    for knee, lig_s in labs:
        for v in vals:
            for i, iv in enumerate(ind):
                for dt in dts:
                    out.append(((lab_of(knee, lig_s) + sfx, f"{v:g}", i, dt), kind, knee, lig_s, v, iv, dt, ov))
    return out


def b_summ(rr):
    """値（h・T_d）ごと: 成功（dt 2 つの平均）、最初に端に当たった関節、端の力・サーボ・速さの最大、上体の G"""
    out = {}
    vals = sorted({r["tag"][1] for r in rr}, key=float)
    for v in vals:
        rv = [r for r in rr if r["tag"][1] == v]
        by = {}
        for r in rv:
            by.setdefault(r["tag"][2], []).append(r)
        ok_i = np.array([np.mean([x["ok"] for x in xs]) for _, xs in sorted(by.items())])
        flip = float(np.mean([len({x["ok"] for x in xs}) > 1 for xs in by.values()]))
        pr = [r["probe"] for r in rv if "probe" in r]
        first = {}
        for p_ in pr:
            if p_["hit"]:
                j = min(p_["hit"], key=p_["hit"].get); first[j[:2]] = first.get(j[:2], 0) + 1
            else:
                first["none"] = first.get("none", 0) + 1
        lim = {}
        for p_ in pr:
            for j, f in p_["lim"].items():
                lim.setdefault(j[:2], []).append(f)
        lim_m = {j: float(np.mean(f)) for j, f in lim.items() if np.max(f) > 1.0}
        lim_p = {j: float(np.percentile(f, 90)) for j, f in lim.items() if np.max(f) > 1.0}
        wmax = {}
        for p_ in pr:
            for j, w in p_["w"].items():
                wmax.setdefault(j[:2], []).append(w)
        g = np.array([p_["g_max"] for p_ in pr])
        rng = np.random.default_rng(5)
        bs = [rng.choice(ok_i, len(ok_i)).mean() for _ in range(2000)]
        fin = lambda key: [r[key] for r in rv if isinstance(r.get(key), (int, float)) and np.isfinite(r.get(key))]
        out[v] = dict(ok=float(ok_i.mean()), ok_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], flip=flip,
                      ok_dt={str(dt): float(np.mean([r["ok"] for r in rv if r["tag"][3] == dt])) for dt in sorted({r["tag"][3] for r in rv})},
                      first=first, lim_mean=lim_m, lim_p90=lim_p, w_mean={j: float(np.mean(w)) for j, w in wmax.items()},
                      g_mean=float(g.mean()) if len(g) else np.nan, g_sd=float(g.std()) if len(g) else np.nan,
                      fell=float(np.mean([r.get("fell", True) for r in rv])),
                      knee_run_max=float(np.mean(fin("knee_run_max"))) if fin("knee_run_max") else np.nan,
                      lig_peak=float(np.mean(fin("lig_peak"))) if fin("lig_peak") else 0.0,
                      flesh_f=float(np.mean(fin("flesh_f"))) if fin("flesh_f") else 0.0,
                      sat_s=float(np.mean(fin("sat_s"))) if fin("sat_s") else np.nan,
                      toe_sat=float(np.mean(fin("toe_sat"))) if fin("toe_sat") else np.nan,
                      over=float(np.mean(fin("over"))) if fin("over") else np.nan,
                      n_err=sum(1 for r in rv if r.get("err")))
    return out


def b_main(kind, vals):
    res = b_pool(b_jobs(kind, vals)); out = {}
    for knee, lig_s in B_LABS:
        lab = lab_of(knee, lig_s)
        out[lab] = b_summ([r for r in res if r["tag"][0] == lab])
        print(f"  {kind} {lab:8s} " + "  ".join(f"{v}: {o['ok']:.2f} G {o['g_mean']:.1f} 先 {max(o['first'], key=o['first'].get)}"
                                                for v, o in out[lab].items()), flush=True)
    json.dump(out, open(OUTD / f"{kind}.json", "w"), indent=1, ensure_ascii=False)


SYS = {
    "jsolref0.005": dict(jsolref=0.005),     # 範囲の端を硬く（これまでの段階は MuJoCo の既定 0.02）
    "kp0.5": dict(kp=0.5),                   # サーボをやわらかく（直列の弾性の代わり）
    "solref0.01": dict(solref="0.01 1"),     # 床・足の接触をやわらかく
    "toe250": dict(foot={"tau_toe": 250.0}),  # 足指のサーボを強く（逃げない足指）
}


def sys_runs():
    out = {}
    for nm, ov in SYS.items():
        jd = b_jobs("drop2", (0.20, 0.80, 1.20), labs=(("D10", 1.0),), dts=(5e-4,), ov=ov, sfx=f"|{nm}|drop2")
        jf = b_jobs("fast", (0.4, 0.3, 0.2), labs=(("D10", 1.0),), dts=(5e-4,), ov=ov, sfx=f"|{nm}|fast")
        res = b_pool(jd + jf)
        out[nm] = {k: b_summ([r for r in res if r["tag"][0].endswith("|" + k)]) for k in ("drop2", "fast")}
        print(f"  sys {nm}: " + "  ".join(f"drop {v}: {o['ok']:.2f} G {o['g_mean']:.1f}" for v, o in out[nm]["drop2"].items())
              + " | " + "  ".join(f"fast {v}: {o['ok']:.2f}" for v, o in out[nm]["fast"].items()), flush=True)
    json.dump(out, open(OUTD / "sys.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "table"
    if what == "table":
        table()
    elif what == "stop":
        stop()
    elif what == "impact":
        impact()
    elif what == "drop2":
        b_main("drop2", DROP2_H)
    elif what == "drop1":
        b_main("drop1", DROP1_H)
    elif what == "fast":
        b_main("fast", FAST_TD)
    elif what == "sys":
        sys_runs()
    elif what == "summary":
        import field36_summary as SM
        SM.summary()
    elif what == "figure":
        import field36_summary as SM
        SM.figure()
    print(f"[{time.time() - T0:.0f} s]")
