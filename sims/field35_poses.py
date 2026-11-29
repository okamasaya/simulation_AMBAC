"""Field35: クウガの着地と龍騎の踏み込み、二重関節と靭帯（下半身の段 17）.

ユーザーの依頼（2026-11-29）: 「クウガと龍騎のポーズの検証をやってみましょうか？ その上で二重関節なども含めて入れてみて下さい。
姿勢や安定性、稼働するがその場合の限界値まで見てみて欲しいです」「靭帯とは曲がり過ぎるのを防止するためのストッパーなのかもしれない」。

ポーズ（足は段階 32 の A、膝は段階 34 の H（人）か D10（二重関節）。閉ループの K 0.5）
  龍騎  : 足を開き（左右 ±0.20 m）、つま先を外へ 20°、かかとを下ろし始めから上げる（θ 35°）深いしゃがみ（段階 33・34 の hu）
  クウガ: 右足 1 本で、かかとを上げてつま先で立ち、膝を曲げる（左足は 12 cm 上げ、腰を落とすあいだにつま先を 35° 下へ向ける）。着地の姿勢
  落下  : クウガの姿勢のまま、高さ h から落として、右足のつま先で受ける（着地の衝撃）
靭帯（lig）: 膝の蝶番が「始まりの角」を超えると、超えた角の 2 乗に比例するトルク（＋曲がる向きの粘り）で戻す、やわらかいストッパー
手順（docs/28。28.1〜28.4 は回す前に書いた事前登録）
  depth  : 龍騎（0.50→0.20 m）とクウガ（0.80→0.56 m）の底を 1 cm ずつ（H・H+靭帯・D10・D10+靭帯）
  pose   : 龍騎とクウガ（それぞれの一番深い + 2 cm）で、48 体＋押し 60
  drop   : クウガの着地の姿勢（底 0.76 m）で、落下 h {2, 5, 10, 20, 30} cm × 16 体。H・H+靭帯・D10・D10+靭帯
  sys    : 足指のトルクの上限 250 N·m（逃げない足指）で落下、靭帯の硬さ × 1/2・× 2
実行: python field35_poses.py [check|depth|pose|drop|sys|summary|figure]
"""
import os
os.environ.setdefault("MUJOCO_GL", "disable")
import json
import sys
import time

import numpy as np

import field21_walk as W
import field33_squat as S
import field34_double_knee as F34
from common import DATA, FIG

T0 = time.time()
OUTD = DATA / "field35"
OUTD.mkdir(parents=True, exist_ok=True)
K_SEL = 0.5
Rd, D = np.radians, np.degrees
KNEES = {"H": F34.KNEES["H"], "D10": F34.KNEES["D10"]}
# 靭帯: 始まりの角は範囲の端の 20° 手前（膝の全体で）。二重関節は 2 つの蝶番に半分ずつ
LIG = {"H": dict(on={"kn": 120.0, "kj": 0.0}, k=8000.0, c=20.0), "D10": dict(on={"kn": 65.0, "kj": 65.0}, k=8000.0, c=20.0)}
RYUKI = dict(strat="hu", th=35.0, y_f=0.20, psi=20.0, heel_start=0.0)
KUUGA_ZB = 0.68      # check のみ（本番の底は depth で決める）
KUUGA = dict(z_b=KUUGA_ZB, th=35.0, lift=0.12, free_pitch=35.0, x_toe=S.X_TOE, T_shift=1.0, T_lift=0.6, T_toe=0.8, T_d=1.0, T_h=1.5, side="R")
PUSH_R = (50, 100, 150, 200)
PUSH_K = (25, 50, 75, 100)
DROP_H = (0.02, 0.05, 0.10, 0.20, 0.30)
DROP_Z = 0.76         # 落下の着地の姿勢の底（両方の膝で同じ。トルクに余裕のある浅め。28.3）


def cfg(knee, dt=5e-4, foot_over=None):
    return S.make_cfg(S.FOOTS["A"], dt, foot_over, KNEES[knee])


# ---- クウガ: 片足のつま先で立つ計画 -------------------------------------------------------------
def plan_kuuga(c, kq=KUUGA, dt_plan=0.01):
    """立つ 0.5 s → 重心を右足の中央へ T_shift → 左足を lift 上げる T_lift → 足圧中心を右足の足指の上へ T_toe
    → 腰を落としながら右のかかとを θ まで上げる T_d → 止める T_h"""
    rb = S.SRobot(c); ah = W.ANK_H; sd_s = kq["side"]; sd_f = "L" if sd_s == "R" else "R"
    sq = S.sq_def(y_f=W.HIP_Y)
    t1 = 0.5; t2 = t1 + kq["T_shift"]; t3 = t2 + kq["T_lift"]; t4 = t3 + kq["T_toe"]; t5 = t4 + kq["T_d"]; T_end = t5 + kq["T_h"]
    t = np.arange(0, T_end, dt_plan)
    feet0, Rts0 = S.foot_targets(sq, 0.0, ah)
    ys = feet0[sd_s][1]
    c_mid = np.array([S.X_MID, 0.0]); c_st = np.array([S.X_MID, ys]); c_toe = np.array([kq["x_toe"], ys])
    zref = np.array([c_mid + (c_st - c_mid) * S.minjerk((tt - t1) / kq["T_shift"]) + (c_toe - c_st) * S.minjerk((tt - t3) / kq["T_toe"]) for tt in t])
    q = rb.d.qpos.copy()
    q0, _ = rb.com_sq(ah + S.Z_TOP, 0.0, feet0, Rts0, 0.0, c_mid, q, np.zeros(2))
    zc = rb.com(q0)[2]
    com_xy, _ = W.preview_com(zref, dt_plan, zc, 1.6)
    jn = S.servo_names(rb); adr = [rb.qa[j] for j in jn]; ix = [rb.joints.index(j) for j in jn]
    Q, tauff, Sens, comr, ths = [], [], [], [], []; ok_all = True; xy = q0[0:2].copy(); q = q0; fmin = np.inf
    for k, tt in enumerate(t):
        u = S.minjerk((tt - t4) / kq["T_d"]); lf = S.minjerk((tt - t2) / kq["T_lift"])
        zr = ah + S.Z_TOP + (kq["z_b"] - S.Z_TOP) * u
        th = Rd(kq["th"]) * u
        feet, Rts = S.foot_targets(sq, 0.0, ah)
        # 立つ足: かかとを付け根まわりに θ 上げる
        fs_, Rs_ = S.foot_targets(sq, th, ah); feet[sd_s] = fs_[sd_s]; Rts[sd_s] = Rs_[sd_s]
        # 上げる足: 真上へ lift。腰を落とすあいだは、骨盤と一緒に下がりすぎないように、床から lift の高さを保つ
        feet[sd_f] = feet0[sd_f] + np.array([0, 0, kq["lift"] * lf])
        # 上げる足のつま先を下へ向ける（足首を回し切らないように。F115 を参照）
        Rts[sd_f] = S.Ry(Rd(kq["free_pitch"]) * u)
        # 足指の角: 立つ足は θ（床に平ら）、上げる足は 0。SRobot.ik_sq は両足に同じ toe_th を入れるので、あとで上げる足を 0 に戻す
        q, ok = com_sq_side(rb, zr, feet, Rts, th, sd_s, com_xy[k], q, xy)
        xy = q[0:2].copy(); ok_all &= ok
        if rb.flesh:
            fd = rb.flesh_dist(q); fmin = min(fmin, fd); ok_all &= fd > 0
        Q.append(q.copy()); comr.append(rb.com(q)); ths.append(th)
        dl = 0.005; Sk = np.zeros((len(jn), 2))
        for ax_ in range(2):
            rx = q[0:3].copy(); rx[ax_] += dl
            q2, _ = ik_side(rb, rx, feet, Rts, th, sd_s, q.copy())
            Sk[:, ax_] = (q2[adr] - q[adr]) / dl
        Sens.append(Sk)
        sup = (sd_s,) if tt >= t2 + 0.1 * kq["T_lift"] else ("L", "R")
        tauff.append(rb.static_torques(q, sup)[ix])
    Q = np.array(Q)
    return dict(rb=rb, t=t, Q=Q, ok=bool(ok_all), com=np.array(comr), zref=zref, tauff=np.array(tauff), S=np.array(Sens),
                th=np.array(ths), T_end=T_end, t_bot=(t5, T_end), zmin=float(Q[:, 2].min()), flesh_min=float(fmin),
                knee_max=float(D(max(rb.knee_total(qq, sd_s) for qq in Q))))


def ik_side(rb, root, feet, Rts, th, sd_s, q0):
    q, ok = rb.ik_sq(root, 0.0, feet, Rts, th, q0)
    for sd in rb.toe:
        if sd != sd_s:
            q[rb.toe[sd]] = 0.0
    return q, ok


def com_sq_side(rb, zr, feet, Rts, th, sd_s, com_xy, q0, xy0):
    xy = np.array(xy0, float); q = q0; ok = False
    for _ in range(12):
        q, ok = ik_side(rb, (xy[0], xy[1], zr), feet, Rts, th, sd_s, q)
        e = com_xy - rb.com(q)[:2]; xy = xy + e
        if np.abs(e).max() < 1e-6:
            break
    return ik_side(rb, (xy[0], xy[1], zr), feet, Rts, th, sd_s, q)


def drop_plan(P, T=1.5, dt_plan=0.01):
    """クウガの最後の姿勢を、そのまま T 秒保つ計画（落下の試験用）"""
    n = int(round(T / dt_plan))
    rep = lambda a: np.repeat(a[-1:], n, 0)
    return dict(rb=P["rb"], t=np.arange(n) * dt_plan, Q=rep(P["Q"]), ok=P["ok"], com=rep(P["com"]), zref=rep(P["zref"]), tauff=rep(P["tauff"]),
                S=rep(P["S"]), th=rep(P["th"]), T_end=T, t_bot=(0.4, T), zmin=P["zmin"], flesh_min=P["flesh_min"], knee_max=P["knee_max"])


# ---- 1 本を回す ---------------------------------------------------------------------------------
_PLAN = {}


def cached(key, fn):
    """計画は名目のロボットで作るので、個体差・押し・dt によらない（同じ鍵の計画を使い回す。プロセスごと）"""
    if key not in _PLAN:
        _PLAN[key] = fn()
    return _PLAN[key]


def kuuga_def(z_b):
    return dict(KUUGA, z_b=z_b)


def run_item(a):
    """a = (タグ, 種類, 膝, 靭帯の倍率 or None, z_b or h, 個体, 押し, dt, 足の上書き)"""
    tag, kind, knee, lig_s, val, ind, push, dt, fover = a
    c = cfg(knee, dt, fover)
    lig = None if lig_s is None else {**LIG[knee], "k": LIG[knee]["k"] * lig_s}
    pert = {k: ind[k] for k in ("dcx", "dcy", "mt", "mu")} if ind else None
    t0 = time.time()
    try:
        if kind == "ryuki":
            sq = S.sq_def(**{**RYUKI, "z_b": val})
            if ind and push is None:
                sq["T_d"] = ind["T_d"]
            P = cached(("r", knee, json.dumps(fover), json.dumps(sq, sort_keys=True, default=float)), lambda: S.plan_squat(c, sq))
            pu = None
            if push:
                tb = 0.5 * (P["t_bot"][0] + P["t_bot"][1]); pu = dict(t=tb, F=[push["dx"] * push["F"], push["dy"] * push["F"]], dur=0.1)
            o = S.execute_squat(c, sq, P, K=K_SEL, pert=pert, push=pu, lig=lig)
        else:
            kq = kuuga_def(val if kind == "kuuga" else DROP_Z)
            if ind and push is None and kind == "kuuga":
                kq["T_d"] = ind["T_d"]
            P = cached(("k", knee, json.dumps(fover), json.dumps(kq, sort_keys=True, default=float)), lambda: plan_kuuga(c, kq))
            if kind == "drop":
                P = drop_plan(P)
                o = S.execute_squat(c, S.sq_def(), P, K=K_SEL, pert=pert, z_off=val, lig=lig, slip_sides=KUUGA["side"])
            else:
                pu = None
                if push:
                    tb = P["t_bot"][0] + 0.75; pu = dict(t=tb, F=[push["dx"] * push["F"], push["dy"] * push["F"]], dur=0.1)
                o = S.execute_squat(c, S.sq_def(), P, K=K_SEL, pert=pert, push=pu, lig=lig, slip_sides=KUUGA["side"])
    except Exception as e:  # noqa: BLE001
        o = dict(ok=False, fell=True, err=str(e))
    o.pop("rec", None)
    r = dict(tag=tag, sec=time.time() - t0, **{k: v for k, v in o.items() if not isinstance(v, np.ndarray)})
    r["ok_s33"] = r.get("ok", False)
    # 落下: 衝撃でトルクの上限に当たるのは避けられないので、段階 33 の判定（時間は記録する）。ポーズ: 段階 34 の判定
    r["ok"] = r["ok_s33"] if kind == "drop" else (F34.ok34(r) if r.get("ok") else False)
    return r


def pool_map(jobs):
    from multiprocessing import Pool
    with Pool(4) as p:
        return p.map(run_item, jobs, chunksize=1)


def items(pf):
    ind, _ = S.test_items(33, 48, 5)
    rng = np.random.default_rng(1033)
    pushes = [dict(dir=dn, F=f, dx=dx, dy=dy, ind=int(rng.integers(0, 48)))
              for dn, (dx, dy) in {"fwd": (1, 0), "back": (-1, 0), "lat": (0, 1)}.items() for f in pf for _ in range(5)]
    return ind, pushes


def pose_jobs(label, kind, knee, lig_s, val, pf, fover=None):
    ind, pushes = items(pf); out = []
    for dt in S.EPS_DT:
        for i, iv in enumerate(ind):
            out.append(((label, "ind", i, dt), kind, knee, lig_s, val, iv, None, dt, fover))
        for j, pu in enumerate(pushes):
            out.append(((label, f"push_{pu['dir']}", j, dt), kind, knee, lig_s, val, {**ind[pu["ind"]], "T_d": 1.0}, pu, dt, fover))
    return out


def drop_jobs(label, knee, lig_s, fover=None):
    ind, _ = S.test_items(33, 48, 5); out = []
    for dt in S.EPS_DT:
        for h in DROP_H:
            for i in range(16):
                out.append(((label, f"h{h:.2f}", i, dt), "drop", knee, lig_s, h, ind[i], None, dt, fover))
    return out


def summarize(rr, pf=None):
    items_ = {}
    for r in rr:
        items_.setdefault(json.dumps(r["tag"][1:3]), {})[str(r["tag"][3])] = r
    mean = {k: float(np.mean([v["ok"] for v in vv.values()])) for k, vv in items_.items()}
    allr = [v for vv in items_.values() for v in vv.values()]
    fin = lambda key: [v[key] for v in allr if isinstance(v.get(key), (int, float)) and np.isfinite(v.get(key))]
    jm = {}
    for v in allr:
        if not v.get("fell", True) and v.get("jmargin"):
            for j, m in v["jmargin"].items():
                jm.setdefault(j, []).append(m)
    out = dict(items=mean, ok=float(np.mean(list(mean.values()))),
               members={str(e): {k: bool(vv[str(e)]["ok"]) for k, vv in items_.items() if str(e) in vv} for e in S.EPS_DT},
               flip=float(np.mean([len({v["ok"] for v in vv.values()}) > 1 for vv in items_.values()])),
               knee_peak=float(np.mean(fin("knee_peak"))) if fin("knee_peak") else np.nan,
               knee_run_max=float(np.max(fin("knee_run_max"))) if fin("knee_run_max") else np.nan,
               knee_run_mean=float(np.mean(fin("knee_run_max"))) if fin("knee_run_max") else np.nan,
               lig_peak=float(np.mean(fin("lig_peak"))) if fin("lig_peak") else 0.0,
               toe_peak=float(np.mean(fin("toe_peak"))) if fin("toe_peak") else np.nan,
               toe_sat=float(np.mean(fin("toe_sat"))) if fin("toe_sat") else np.nan,
               sat_s=float(np.mean(fin("sat_s"))) if fin("sat_s") else np.nan,
               flesh_f=float(np.mean(fin("flesh_f"))) if fin("flesh_f") else 0.0,
               jmargin_min={j: float(np.min(v)) for j, v in jm.items()}, jmargin_med={j: float(np.median(v)) for j, v in jm.items()},
               n_err=sum(1 for v in allr if v.get("err")))
    ki = [k for k in mean if json.loads(k)[0] == "ind"]; kp = [k for k in mean if json.loads(k)[0].startswith("push")]
    if ki:
        out["ind"] = float(np.mean([mean[k] for k in ki])); out["push"] = float(np.mean([mean[k] for k in kp])); out["score"] = 0.5 * (out["ind"] + out["push"])
        pl = items(pf)[1]
        for dn in ("fwd", "back", "lat"):
            out[dn] = {str(f): float(np.mean([mean[k] for k in kp if json.loads(k)[0] == f"push_{dn}" and pl[json.loads(k)[1]]["F"] == f])) for f in pf}
    hs = sorted({json.loads(k)[0] for k in mean if json.loads(k)[0].startswith("h")})
    for h in hs:
        rh = [v for v in allr if v["tag"][1] == h]
        out[h] = dict(ok=float(np.mean([mean[k] for k in mean if json.loads(k)[0] == h])),
                      knee_run_max=float(np.mean([v["knee_run_max"] for v in rh if np.isfinite(v.get("knee_run_max", np.nan))] or [np.nan])),
                      lig_peak=float(np.mean([v.get("lig_peak", 0.0) for v in rh])), toe_peak=float(np.mean([v.get("toe_peak", 0.0) for v in rh])),
                      toe_sat=float(np.mean([v.get("toe_sat", 0.0) for v in rh])), knee_peak=float(np.mean([v.get("knee_peak", 0.0) for v in rh])),
                      fell=float(np.mean([v.get("fell", True) for v in rh])))
    return out


# ---- 各段 ----------------------------------------------------------------------------------------
def check():
    for knee in KNEES:
        c = cfg(knee)
        t0 = time.time(); P = plan_kuuga(c, kuuga_def(0.68))
        rb = P["rb"]; q = P["Q"][-1]
        jd = {j: round(float(D(q[rb.qa[j]])), 1) for j in rb.joints if j.endswith("R")}
        print(f"  クウガ {knee:4s} 計画 ok={P['ok']} ({time.time() - t0:.1f} s) 膝の最大 {P['knee_max']:.0f}° 底の骨盤 {P['zmin']:.3f}  右脚 {jd}", flush=True)
        for lig_s in (None, 1.0):
            o = S.execute_squat(c, S.sq_def(), P, K=K_SEL, lig=None if lig_s is None else LIG[knee], slip_sides="R")
            print(f"     立つ 靭帯 {lig_s}: ok={o['ok']} ok34={F34.ok34(o)} 倒れた {o['fell']} 膝の実際の最大 {o['knee_run_max']:.0f}° 靭帯 {o['lig_peak']:.0f} N·m "
                  f"足指 {o['toe_peak']:.0f} N·m 振れ {o['cop_std_hold']*100:.1f} cm 滑り {o['slip']*100:.1f} cm", flush=True)
            for h in (0.02, 0.05, 0.10):
                o = S.execute_squat(c, S.sq_def(), drop_plan(P), K=K_SEL, z_off=h, lig=None if lig_s is None else LIG[knee], slip_sides="R")
                print(f"     落下 {h:.2f} m: ok={o['ok']} 倒れた {o['fell']} 膝の実際の最大 {o['knee_run_max']:.0f}° 靭帯 {o['lig_peak']:.0f} N·m 足指 {o['toe_peak']:.0f} N·m（上限 {o['toe_sat']:.3f} s） 膝のトルク {o['knee_peak']:.0f}", flush=True)
    for knee in KNEES:
        sq = S.sq_def(**{**RYUKI, "z_b": 0.40}); c = cfg(knee); P = S.plan_squat(c, sq)
        o = S.execute_squat(c, sq, P, K=K_SEL)
        print(f"  龍騎 {knee} 底 0.40: 計画 ok={P['ok']} ok34={F34.ok34(o)} 膝 {P['knee_max']:.0f}° 余裕 { {j: round(v) for j, v in o['jmargin'].items() if j.endswith('R')} }", flush=True)


LABS = (("H", None), ("H", 1.0), ("D10", None), ("D10", 1.0))
ZS = {"ryuki": np.round(np.arange(0.50, 0.199, -0.01), 2), "kuuga": np.round(np.arange(0.80, 0.559, -0.01), 2)}


def kind_lab(knee, lig_s):
    return knee + ("+lig" if lig_s else "")


def depth():
    """龍騎とクウガの底を 1 cm ずつ。名目の個体・押しなし・2 つの dt"""
    jobs = []
    for kind in ("ryuki", "kuuga"):
        for knee, lig_s in LABS:
            for zb in ZS[kind]:
                for dt in S.EPS_DT:
                    jobs.append(((f"{kind}|{kind_lab(knee, lig_s)}", float(zb), dt), kind, knee, lig_s, float(zb), None, None, dt, None))
    res = pool_map(jobs); out = {}
    for lab in sorted({r["tag"][0] for r in res}):
        rr = sorted([r for r in res if r["tag"][0] == lab], key=lambda r: -r["tag"][1]); allz = sorted({r["tag"][1] for r in rr}, reverse=True)

        def deepest(lst):
            b = None
            for z in allz:
                if z in lst:
                    b = z
                else:
                    break
            return b
        kin = deepest([r["tag"][1] for r in rr if r.get("plan_ok")])
        dyn = {str(dt): deepest([r["tag"][1] for r in rr if r["ok"] and r["tag"][2] == dt]) for dt in S.EPS_DT}
        out[lab] = dict(kin=kin, dyn=dyn, rows=[{k: r.get(k) for k in ("tag", "ok", "ok_s33", "plan_ok", "fell", "knee_max", "knee_run_max", "lig_peak", "knee_peak",
                                                                       "toe_peak", "sat_s", "slip", "cop_std_hold", "jmargin", "flesh_min")} for r in rr])
        print(f"  {lab:14s} 運動学で届く底 {kin}  動力学 {dyn}", flush=True)
    json.dump(out, open(OUTD / "depth.json", "w"), indent=1, default=float)


def deep_z(lab, kind="ryuki"):
    """ポーズの試験の底 = 2 つの dt で浅い方の「一番深い成功」＋ 2 cm（事前登録 28.3）"""
    d = json.load(open(OUTD / "depth.json"))[f"{kind}|{lab}"]["dyn"]; zs = [v for v in d.values() if v is not None]
    return round(max(zs) + 0.02, 2) if zs else (0.45 if kind == "ryuki" else 0.78)


def pose():
    jobs = []
    for knee, lig_s in LABS:
        lab = kind_lab(knee, lig_s)
        jobs += pose_jobs(f"ryuki|{lab}", "ryuki", knee, lig_s, deep_z(lab), PUSH_R)
        jobs += pose_jobs(f"kuuga|{lab}", "kuuga", knee, lig_s, deep_z(lab, "kuuga"), PUSH_K)
    res = pool_map(jobs); out = {}
    for lab in sorted({r["tag"][0] for r in res}):
        kind, kl = lab.split("|")
        out[lab] = summarize([r for r in res if r["tag"][0] == lab], PUSH_R if kind == "ryuki" else PUSH_K)
        out[lab]["z_b"] = deep_z(kl, kind)
        o = out[lab]
        print(f"  {lab:14s} 底 {o['z_b']:.2f} 個体 {o['ind']:.3f} 押し {o['push']:.3f} 点 {o['score']:.3f} 入れ替わり {o['flip']:.3f} 膝の実際の最大 {o['knee_run_max']:.0f}° "
              f"靭帯 {o['lig_peak']:.0f} N·m 足指 {o['toe_peak']:.0f} N·m 余裕の最小 { {j: round(v) for j, v in o['jmargin_min'].items() if j.endswith('R')} }", flush=True)
    json.dump(out, open(OUTD / "pose.json", "w"), indent=1)


def drop():
    jobs = []
    for knee, lig_s in LABS:
        jobs += drop_jobs(kind_lab(knee, lig_s), knee, lig_s)
    res = pool_map(jobs); out = {}
    for lab in ("H", "H+lig", "D10", "D10+lig"):
        out[lab] = summarize([r for r in res if r["tag"][0] == lab])
        print(f"  落下 {lab:8s} " + "  ".join(f"{h}: 成功 {out[lab][h]['ok']:.2f} 膝 {out[lab][h]['knee_run_max']:.0f}° 靭帯 {out[lab][h]['lig_peak']:.0f} 足指 {out[lab][h]['toe_peak']:.0f}（上限 {out[lab][h]['toe_sat']:.3f} s）"
                                         for h in sorted(k for k in out[lab] if k.startswith("h"))), flush=True)
    json.dump(out, open(OUTD / "drop.json", "w"), indent=1)


def sys_runs():
    jobs = drop_jobs("D10+lig|tau_toe250", "D10", 1.0, {"tau_toe": 250.0})
    jobs += drop_jobs("D10+lig|k×0.5", "D10", 0.5) + drop_jobs("D10+lig|k×2", "D10", 2.0)
    jobs += drop_jobs("H|tau_toe250", "H", None, {"tau_toe": 250.0})
    res = pool_map(jobs); out = {}
    for lab in sorted({r["tag"][0] for r in res}):
        out[lab] = summarize([r for r in res if r["tag"][0] == lab])
        print(f"  落下 {lab:20s} " + "  ".join(f"{h}: 成功 {out[lab][h]['ok']:.2f} 膝 {out[lab][h]['knee_run_max']:.0f}° 足指 {out[lab][h]['toe_peak']:.0f}"
                                               for h in sorted(k for k in out[lab] if k.startswith("h"))), flush=True)
    json.dump(out, open(OUTD / "sys.json", "w"), indent=1)


def diff(a, b, keys):
    """対の差 b − a と SE（項目のブートストラップ）。keys: 項目の種類の頭（"h0.05" など）"""
    rng = np.random.default_rng(1)
    ks = sorted(k for k in a["items"] if json.loads(k)[0] in keys)
    d = np.array([b["items"][k] - a["items"][k] for k in ks])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    md = []
    for e in map(str, S.EPS_DT):
        dd = np.array([float(b["members"][e][k]) - float(a["members"][e][k]) for k in ks])
        md.append((dd.mean(), np.std([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)])))
    dg = abs(md[0][0] - md[1][0]) > 2 * np.hypot(md[0][1], md[1][1])
    return float(d.mean()), float(np.std(bs)), [float(x[0]) for x in md], bool(dg)


def summary():
    if (OUTD / "depth.json").exists():
        print("=== 龍騎の深さ ===")
        for k, v in json.load(open(OUTD / "depth.json")).items():
            print(f"  {k:8s} 運動学 {v['kin']} 動力学 {v['dyn']}")
    if (OUTD / "pose.json").exists():
        p = json.load(open(OUTD / "pose.json"))
        print("=== ポーズ（48 体＋押し 60） ===")
        for k, o in p.items():
            print(f"  {k:14s} 底 {o['z_b']:.2f} 個体 {o['ind']:.3f} 押し {o['push']:.3f} 点 {o['score']:.3f} 入れ替わり {o['flip']:.3f} 前 {o['fwd']} 後ろ {o['back']} 横 {o['lat']}")
            print(f"      膝の実際の最大 {o['knee_run_max']:.0f}°（平均 {o['knee_run_mean']:.0f}°） 靭帯 {o['lig_peak']:.0f} N·m 膝のトルク {o['knee_peak']:.0f} 足指 {o['toe_peak']:.0f} N·m（上限 {o['toe_sat']:.3f} s）")
            print(f"      余裕の最小 [°] { {j: round(v, 1) for j, v in o['jmargin_min'].items()} }")
        for a, b in [(f"{k}|H", f"{k}|D10") for k in ("ryuki", "kuuga")] + [(f"{k}|{n}", f"{k}|{n}+lig") for k in ("ryuki", "kuuga") for n in ("H", "D10")]:
            for nm, keys in (("個体", ("ind",)), ("押し", ("push_fwd", "push_back", "push_lat"))):
                m, se, md, dg = diff(p[a], p[b], keys)
                print(f"  {b} − {a} {nm}: {m:+.3f}±{se:.3f} [{md[0]:+.3f} / {md[1]:+.3f}{' 格下げ' if dg else ''}]")
    for fn in ("drop", "sys"):
        if (OUTD / f"{fn}.json").exists():
            dd = json.load(open(OUTD / f"{fn}.json"))
            print(f"=== 落下（{fn}） ===")
            for k, o in dd.items():
                for h in sorted(x for x in o if x.startswith("h")):
                    v = o[h]
                    print(f"  {k:20s} {h}: 成功 {v['ok']:.2f} 倒れた {v['fell']:.2f} 膝の最大 {v['knee_run_max']:.0f}° 靭帯 {v['lig_peak']:.0f} N·m 膝のトルク {v['knee_peak']:.0f} 足指 {v['toe_peak']:.0f}（上限 {v['toe_sat']:.3f} s）")
            if fn == "drop":
                for a, b in (("H", "H+lig"), ("D10", "D10+lig"), ("H", "D10"), ("H+lig", "D10+lig")):
                    for h in ("h0.05", "h0.10"):
                        m, se, md, dg = diff(dd[a], dd[b], (h,))
                        print(f"  {b} − {a} {h}: {m:+.3f}±{se:.3f} [{md[0]:+.3f} / {md[1]:+.3f}{' 格下げ' if dg else ''}]")


def figure():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    cols = {"H": "C0", "H+lig": "C9", "D10": "C3", "D10+lig": "C1"}
    if (OUTD / "depth.json").exists():
        dd = json.load(open(OUTD / "depth.json"))
        for full, v in dd.items():
            kind, lab = full.split("|")
            rows = [r for r in v["rows"] if r["tag"][2] == S.EPS_DT[1] and r["plan_ok"]]
            ax[0, 0].plot([r["tag"][1] for r in rows], [r["knee_max"] for r in rows], color=cols[lab], ls="-" if kind == "ryuki" else "--",
                          label=f"{kind} {lab} (deepest ok {min([z for z in v['dyn'].values() if z is not None] or [np.nan], key=lambda z: -z)})")
            okr = [r for r in rows if r["ok"]]
            ax[0, 0].plot([r["tag"][1] for r in okr], [r["knee_run_max"] for r in okr], "o", color=cols[lab], ms=3)
        ax[0, 0].invert_xaxis(); ax[0, 0].set_xlabel("bottom pelvis height [m]"); ax[0, 0].set_ylabel("knee (total) [deg]")
        ax[0, 0].set_title("(a) depth scan: Ryuki (solid) / Kuuga one-leg (dashed)\nplanned knee (line), actual max in successes (dots)", fontsize=9); ax[0, 0].legend(fontsize=6)
    if (OUTD / "pose.json").exists():
        p = json.load(open(OUTD / "pose.json")); labs = list(p); x = np.arange(len(labs))
        ax[0, 1].bar(x - 0.2, [p[k]["ind"] for k in labs], 0.4, label="48 individuals"); ax[0, 1].bar(x + 0.2, [p[k]["push"] for k in labs], 0.4, label="60 pushes")
        ax[0, 1].set_xticks(x); ax[0, 1].set_xticklabels([f"{k.replace('|', chr(10))}\n{p[k]['z_b']:.2f} m" for k in labs], fontsize=7); ax[0, 1].set_ylim(0, 1.05)
        ax[0, 1].set_title("(b) pose hold (Ryuki 50-200 N, Kuuga 25-100 N)", fontsize=9); ax[0, 1].legend(fontsize=7)
        js = ["hpR", "knR", "apR", "arR", "ayR", "tpR"]
        for i, k in enumerate(labs):
            ax[0, 2].plot(range(len(js)), [p[k]["jmargin_min"].get(j, np.nan) for j in js], marker="o", label=k)
        ax[0, 2].set_xticks(range(len(js))); ax[0, 2].set_xticklabels(js); ax[0, 2].axhline(0, color="k", lw=0.5)
        ax[0, 2].set_ylabel("deg"); ax[0, 2].set_title("(c) min margin to joint range (right leg; knee = per hinge)", fontsize=9); ax[0, 2].legend(fontsize=6)
    if (OUTD / "drop.json").exists():
        dd = json.load(open(OUTD / "drop.json"))
        for lab, o in dd.items():
            hs = sorted(k for k in o if k.startswith("h")); hv = [float(h[1:]) * 100 for h in hs]
            ax[1, 0].plot(hv, [o[h]["ok"] for h in hs], marker="o", color=cols[lab], label=lab)
            ax[1, 1].plot(hv, [o[h]["knee_run_max"] for h in hs], marker="o", color=cols[lab], label=lab)
            ax[1, 2].plot(hv, [o[h]["toe_peak"] for h in hs], marker="o", color=cols[lab], label=f"{lab} toe")
            ax[1, 2].plot(hv, [o[h]["lig_peak"] for h in hs], marker="s", ls="--", color=cols[lab], label=f"{lab} ligament")
        ax[1, 0].set_title("(d) Kuuga drop landing at 0.76 m: success (16 individuals x 2 dt)", fontsize=9); ax[1, 0].set_ylim(-0.05, 1.05)
        ax[1, 1].set_title("(e) actual max knee flexion after landing [deg]", fontsize=9)
        ax[1, 2].axhline(60, color="k", lw=0.5); ax[1, 2].set_title("(f) toe torque (solid, limit 60) / ligament torque (dashed) [N m]", fontsize=9)
        for a_ in ax[1]:
            a_.set_xlabel("drop height [cm]"); a_.legend(fontsize=6)
    fig.tight_layout()
    out = FIG / "field" / "field35_poses.png"; fig.savefig(out, dpi=130); print(f"  図: {out}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": check, "depth": depth, "pose": pose, "drop": drop, "sys": sys_runs, "summary": summary, "figure": figure}[cmd]()
    print(f"[{time.time() - T0:.0f} s]")
