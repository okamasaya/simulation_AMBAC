"""Field32: 関節の多い足首と、足指の駆動（下半身の段 14）.

ユーザーの依頼（2026-11-29）: 足首は可動フィギュア（S.H.Figuarts 真骨彫）の足首をイメージして関節を増やす。足指の駆動も今から入れておく。
段階 31（field31_mpc_delay.py、docs/24）の MPC（LEAD、不感帯 6 cm、κ 0.5、足首の戦略 K 1）をそのまま使い、足だけを替える。

足のモデル（field21_walk.build_xml の extra["foot"]。無ければこれまでの 1 枚の足）
  R  1 枚の足（段階 31 と同じ）
  T  足指つき: 足裏を足指の付け根（MTP、足首の 8 cm 前、足裏の高さの蝶番）で分ける。足指は位置サーボ（kp 3e3、上限 60 N·m）
  A  真骨彫風の足首＋足指: 足首を 3 軸にする。pitch（距腿関節）はこれまでの場所、roll（距骨下関節）はその 3 cm 下、ひねり（ヨー）を足す
足指の使い方
  つま先離れ（toe-off）: 後ろの足のかかとを、両脚支持のあいだに足指の付け根まわりに θ だけ上げ（足指は床に平ら）、振り出しの最初の 30 % で戻す
手順（docs/25。25.1〜25.4 は回す前に書いた事前登録）
  tune  : T・A のそれぞれで、つま先離れの θ {10, 20, 30}° × 上げ始め α {0, 0.5}（両脚支持の割合）を、較正の組（段階 31 と同じ）で選ぶ
  test  : R・T・A・T+選んだつま先離れ・A+選んだつま先離れ を、試験の組（段階 31 と同じ 48 通りの歩き方、100 通りの押し）で比べる。
          段階 31 の F97 を受けて、どれも osqp の許容誤差 1e-6・1e-8 の 2 本（数値のアンサンブル）で回し、項目ごとに平均する
  sense : 感覚の遅れ 20 ms（補償なし）を、R と、試験で点が一番よいつま先離れのモデルで
  sys   : 一番よいつま先離れのモデルで、足指のサーボの硬さ ×1/3・×3、θ ±10°
  summary / figure
実行: python field32_foot.py [tune|test|sense|sys|summary|figure|check]
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import field21_walk as W
import field23_stabilizer as F23
import field29_mpc as M
import field31_mpc_delay as F31
from common import DATA

T0 = time.time()
OUTD = DATA / "field32"
OUTD.mkdir(parents=True, exist_ok=True)

FOOTS = {"R": None, "T": {"mtp": 0.08}, "A": {"mtp": 0.08, "sub": 0.03, "yaw": True}}
THS = [10, 20, 30]
ALPHAS = [0.0, 0.5]
EPS = [1e-6, 1e-8]                 # 数値のアンサンブル（F97）
BASE = F31.method_kw("LEAD", 0.06, 0.5)       # 段階 31 の試験で選んだ設定（τ̂ = data/field31/ident.json）


def run_one(a):
    """a = (タグ, Cfg の上書き, 足, つま先離れ, MPC の引数の上書き, 押し or None)"""
    tag, over, foot, to, kw, push = a
    ex = {"arms": {"A": F23.A_STAR}}
    if foot:
        ex["foot"] = foot
    if push:
        ex["push"] = push
    t0 = time.time()
    try:
        o = M.execute_mpc(W.Cfg(extra=ex, **over), w=M.WW, toe_off=to, **{**BASE, **kw})
    except Exception as e:  # noqa: BLE001
        o = dict(ok=False, fell=True, err=str(e))
    return dict(tag=tag, ok=bool(o["ok"]), fell=bool(o["fell"]), sec=time.time() - t0, err=o.get("err"))


def pool_map(jobs):
    with Pool(4) as p:
        return p.map(run_one, jobs, chunksize=1)


def jobs_for(label, foot, to, kw, gaits, fs, dts, over=None):
    tp = F23.push_time(0.8); out = []
    for L, T in gaits:
        out.append(((label, "gait", L, T), {"L": L, "T_step": T, **(over or {})}, foot, to, kw, None))
    for dn, (dx, dy) in F31.DIRS.items():
        for f in fs:
            for dt in dts:
                out.append(((label, dn, f, dt), {"T_step": 0.8, **(over or {})}, foot, to, kw, {"t": tp + dt, "F": [dx * f, dy * f], "dur": 0.1}))
    return out


def test_jobs(label, foot, to, kw=None, over=None):
    """試験の組 × 数値のアンサンブル（osqp の許容誤差 2 通り）。タグの最後に eps を付ける"""
    out = []
    for eps in EPS:
        for j in jobs_for(label, foot, to, {**(kw or {}), "osqp_eps": eps}, F31.TEST_GAITS, F31.TEST_FS, F31.TEST_DT, over):
            out.append(((*j[0], eps), *j[1:]))
    return out


def summarize(rr):
    """数値のアンサンブルを項目ごとに平均（0・0.5・1）。eps ごとの値と、結果が入れ替わった割合も返す"""
    items = {}
    for r in rr:
        items.setdefault(json.dumps(r["tag"][1:-1]), {})[str(r["tag"][-1])] = r["ok"]
    mean = {k: float(np.mean(list(v.values()))) for k, v in items.items()}
    g = [k for k in mean if json.loads(k)[0] == "gait"]; p = [k for k in mean if json.loads(k)[0] != "gait"]
    out = dict(walk=float(np.mean([mean[k] for k in g])), push=float(np.mean([mean[k] for k in p])), items=mean,
               members={str(e): {k: v[str(e)] for k, v in items.items() if str(e) in v} for e in EPS},
               flip=float(np.mean([len(set(v.values())) > 1 for v in items.values()])),
               sec=float(np.mean([r["sec"] for r in rr])), n_err=sum(1 for r in rr if r.get("err")))
    for dn in F31.DIRS:
        out[dn] = {str(f): float(np.mean([mean[k] for k in p if json.loads(k)[0] == dn and json.loads(k)[1] == f])) for f in F31.TEST_FS}
    return out


def tune():
    jobs = []
    for fk in ("T", "A"):
        for th in THS:
            for al in ALPHAS:
                to = {"th": th, "alpha": al, "fs": 0.3}
                jobs += jobs_for(f"{fk}|{th}|{al}", FOOTS[fk], to, {}, F31.CAL_GAITS, F31.CAL_FS, [0.0])
    res = pool_map(jobs)
    out = {}; best = {}
    for fk in ("T", "A"):
        cand = []
        for th in THS:
            for al in ALPHAS:
                tag = f"{fk}|{th}|{al}"; rr = [r for r in res if r["tag"][0] == tag]
                wg = np.mean([r["ok"] for r in rr if r["tag"][1] == "gait"]); pu = np.mean([r["ok"] for r in rr if r["tag"][1] != "gait"])
                out[tag] = dict(walk=float(wg), push=float(pu), score=float(0.5 * (wg + pu)))
                print(f"  {tag:10s} 歩けた {wg:.2f}  押し {pu:.2f}  点 {0.5 * (wg + pu):.3f}", flush=True)
                cand.append((0.5 * (wg + pu), -th, al, tag))      # 同じ点なら θ が小さい方、次に α が大きい方（事前登録）
        cand.sort(reverse=True); best[fk] = cand[0][3]
        print(f"  選んだ設定 {fk}: {best[fk]}（点 {cand[0][0]:.3f}）")
    json.dump(dict(grid=out, best=best), open(OUTD / "tune.json", "w"), indent=1)


def best_to(fk):
    b = json.load(open(OUTD / "tune.json"))["best"][fk]
    _, th, al = b.split("|")
    return {"th": float(th), "alpha": float(al), "fs": 0.3}


def test():
    jobs = []
    for fk in ("R", "T", "A"):
        jobs += test_jobs(fk, FOOTS[fk], None)
    for fk in ("T", "A"):
        jobs += test_jobs(f"{fk}+TO", FOOTS[fk], best_to(fk))
    res = pool_map(jobs)
    out = {}
    for lab in ("R", "T", "A", "T+TO", "A+TO"):
        out[lab] = summarize([r for r in res if r["tag"][0] == lab])
        print(f"  {lab:6s} 歩けた {out[lab]['walk']:.3f}  押し {out[lab]['push']:.3f}  入れ替わり {out[lab]['flip']:.3f}  1 本 {out[lab]['sec']:.1f} s  エラー {out[lab]['n_err']}", flush=True)
    json.dump(out, open(OUTD / "test.json", "w"), indent=1)


def best_label():
    t = json.load(open(OUTD / "test.json"))
    return max(("T+TO", "A+TO"), key=lambda k: 0.5 * (t[k]["walk"] + t[k]["push"]))


def sense():
    bl = best_label(); fk = bl[0]
    print(f"  感覚の遅れを見るモデル: {bl}")
    jobs = test_jobs("R_ds20", None, None, {"d_s": 0.02}) + test_jobs(f"{bl}_ds20", FOOTS[fk], best_to(fk), {"d_s": 0.02})
    res = pool_map(jobs)
    out = dict(best=bl)
    for lab in ("R_ds20", f"{bl}_ds20"):
        out[lab] = summarize([r for r in res if r["tag"][0] == lab])
        print(f"  {lab:10s} 歩けた {out[lab]['walk']:.3f}  押し {out[lab]['push']:.3f}", flush=True)
    json.dump(out, open(OUTD / "sense.json", "w"), indent=1)


def sys_runs():
    bl = best_label(); fk = bl[0]; to = best_to(fk)
    print(f"  系統を見るモデル: {bl} {to}")
    jobs = []
    for sc in (1 / 3, 3.0):
        jobs += test_jobs(f"kp_toe×{sc:.2g}", {**FOOTS[fk], "kp_toe": 3e3 * sc}, to)
    for dth in (-10, 10):
        jobs += test_jobs(f"th{dth:+d}", FOOTS[fk], {**to, "th": to["th"] + dth})
    res = pool_map(jobs)
    out = dict(best=bl, to=to)
    for lab in sorted({r["tag"][0] for r in res}):
        out[lab] = summarize([r for r in res if r["tag"][0] == lab])
        print(f"  {lab:12s} 歩けた {out[lab]['walk']:.3f}  押し {out[lab]['push']:.3f}", flush=True)
    json.dump(out, open(OUTD / "sys.json", "w"), indent=1)


def posthoc():
    """事後の解析（事前登録の外。25.7）。
    (i) 足指を足しただけ（T）で歩ける範囲が広がったのは、やわらかい足指が受け身で曲がる（受け身のつま先）からか → 足指のサーボを 3・10 倍に硬くする
    (ii) つま先離れで押しが下がったのは、押されても予定どおりに蹴り出すからか → DCM のずれが不感帯（6 cm）を超えたらつま先離れを止める"""
    to = best_to("A")
    jobs = test_jobs("T_kp×3", {**FOOTS["T"], "kp_toe": 9e3}, None) + test_jobs("T_kp×10", {**FOOTS["T"], "kp_toe": 3e4}, None)
    jobs += test_jobs("A+TO_gate", FOOTS["A"], {**to, "gate": 0.06})
    # (iii) 足指を硬くしても得が残った（25.7）ので、足裏を 2 枚の箱に分けただけ（蝶番なし）の 1 枚の足 R2 を見る（接触の点の数の効き目）
    jobs += test_jobs("R2", {**FOOTS["T"], "weld": True}, None)
    # (iv) 硬くしても残ったのは、トルクの上限 60 N·m（全体重を足指の先に掛けると約 66 N·m）で足指が「逃げる」からか → 上限を脚と同じ 250 N·m に
    jobs += test_jobs("T_kp×10_tau250", {**FOOTS["T"], "kp_toe": 3e4, "tau_toe": 250.0}, None)
    labs = ("T_kp×3", "T_kp×10", "A+TO_gate", "R2", "T_kp×10_tau250")
    if (OUTD / "posthoc.json").exists():      # 回したものは回し直さない（決まった計算なので同じ値になる）
        old = json.load(open(OUTD / "posthoc.json"))
        jobs = [j for j in jobs if j[0][0] not in old]
    res = pool_map(jobs)
    out = json.load(open(OUTD / "posthoc.json")) if (OUTD / "posthoc.json").exists() else {}
    for lab in labs:
        if lab in out:
            continue
        out[lab] = summarize([r for r in res if r["tag"][0] == lab])
        print(f"  {lab:10s} 歩けた {out[lab]['walk']:.3f}  押し {out[lab]['push']:.3f}  入れ替わり {out[lab]['flip']:.3f}", flush=True)
    json.dump(out, open(OUTD / "posthoc.json", "w"), indent=1)


# ---------------------------------------------------------------- 統計
def paired(a, b, nboot=4000, seed=1, sel=None, member=None):
    """b − a（同じ項目どうし）。member: eps を 1 つに決めた値（アンサンブルの各メンバー）。sel: 項目を選ぶ関数"""
    ka = a["members"][member] if member else a["items"]; kb = b["members"][member] if member else b["items"]
    keys = sorted(set(ka) & set(kb))
    if sel:
        keys = [k for k in keys if sel(json.loads(k))]
    g = [k for k in keys if json.loads(k)[0] == "gait"]; p = [k for k in keys if json.loads(k)[0] != "gait"]
    dg = np.array([kb[k] - ka[k] for k in g], float); dp = np.array([kb[k] - ka[k] for k in p], float)
    rng = np.random.default_rng(seed); bg = []; bp = []
    for _ in range(nboot):
        bg.append(dg[rng.integers(0, len(dg), len(dg))].mean() if len(dg) else 0.0)
        bp.append(dp[rng.integers(0, len(dp), len(dp))].mean() if len(dp) else 0.0)
    bg = np.array(bg); bp = np.array(bp); bs = 0.5 * (bg + bp)
    mg = float(dg.mean()) if len(dg) else 0.0; mp = float(dp.mean()) if len(dp) else 0.0
    return dict(dwalk=mg, dwalk_se=float(bg.std()), dpush=mp, dpush_se=float(bp.std()),
                dscore=0.5 * (mg + mp), dscore_se=float(bs.std()), n_g=len(dg), n_p=len(dp))


def fmt(d, keys=("dwalk", "dpush", "dscore")):
    return "  ".join(f"{k[1:]} {d[k]:+.3f} ± {d[k + '_se']:.3f}" for k in keys)


def summary():
    tb = json.load(open(OUTD / "tune.json")); t = json.load(open(OUTD / "test.json"))
    print("=== 較正（tune）で選んだつま先離れ ===")
    for k, v in tb["best"].items():
        print(f"  {k}: {v}  {tb['grid'][v]}")
    print("=== 試験（数値のアンサンブル 2 本の平均） ===")
    for lab, v in t.items():
        print(f"  {lab:6s} 歩けた {v['walk']:.3f}  押し {v['push']:.3f}  入れ替わり {v['flip']:.3f}  "
              + "  ".join(f"{dn} " + "".join(f"{v[dn][str(f)]:.1f} " for f in F31.TEST_FS) for dn in F31.DIRS))
    pairs = [("R", "T"), ("R", "A"), ("T", "T+TO"), ("A", "A+TO"), ("R", "T+TO"), ("R", "A+TO"), ("T+TO", "A+TO")]
    print("=== 対の差（b − a、項目のブートストラップの SE）。[ ] はアンサンブルの各メンバー（eps 1e-6 / 1e-8）の点の差 ===")
    for a_, b_ in pairs:
        d = paired(t[a_], t[b_]); dm = [paired(t[a_], t[b_], member=str(e))["dscore"] for e in EPS]
        print(f"  {b_:5s} − {a_:5s}: {fmt(d)}  [{dm[0]:+.3f} / {dm[1]:+.3f}]")
    long_ = lambda k: k[0] != "gait" or k[1] >= 0.395
    short = lambda k: k[0] == "gait" and k[1] < 0.395
    for fk in ("T", "A"):
        dl = paired(t[fk], t[f"{fk}+TO"], sel=lambda k: k[0] == "gait" and k[1] >= 0.395)
        ds_ = paired(t[fk], t[f"{fk}+TO"], sel=short)
        # 長い − 短い の差の SE（歩き方を別々にブートストラップ）
        ka, kb = t[fk]["items"], t[f"{fk}+TO"]["items"]
        gl = np.array([kb[k] - ka[k] for k in ka if json.loads(k)[0] == "gait" and json.loads(k)[1] >= 0.395])
        gs = np.array([kb[k] - ka[k] for k in ka if json.loads(k)[0] == "gait" and json.loads(k)[1] < 0.395])
        rng = np.random.default_rng(3)
        bt = [gl[rng.integers(0, len(gl), len(gl))].mean() - gs[rng.integers(0, len(gs), len(gs))].mean() for _ in range(4000)]
        print(f"  {fk}+TO − {fk}（歩き方の歩幅別）: 長い L 0.4・0.5 {dl['dwalk']:+.3f} ± {dl['dwalk_se']:.3f}、"
              f"短い L 0.2・0.3 {ds_['dwalk']:+.3f} ± {ds_['dwalk_se']:.3f}、長い − 短い {gl.mean() - gs.mean():+.3f} ± {np.std(bt):.3f}")
    lat = lambda k: k[0] in ("lat_swing", "lat_stance")
    d = paired(t["T+TO"], t["A+TO"], sel=lat)
    print(f"  A+TO − T+TO（横の押し 50 通り）: 押し {d['dpush']:+.3f} ± {d['dpush_se']:.3f}")
    d = paired(t["T"], t["A"], sel=lat)
    print(f"  A − T（横の押し 50 通り）: 押し {d['dpush']:+.3f} ± {d['dpush_se']:.3f}")
    p = OUTD / "sense.json"
    if p.exists():
        se = json.load(open(p)); bl = se["best"]
        dR = paired(t["R"], se["R_ds20"]); dB = paired(t[bl], se[f"{bl}_ds20"])
        print(f"=== 感覚の遅れ 20 ms（補償なし） ===\n  R: {fmt(dR)}\n  {bl}: {fmt(dB)}\n  損の比 {dB['dscore'] / dR['dscore']:.2f}")
        dd = paired(se["R_ds20"], se[f"{bl}_ds20"])
        print(f"  遅れ 20 ms どうしの差 {bl} − R: {fmt(dd)}")
    p = OUTD / "posthoc.json"
    if p.exists():
        ph = json.load(open(p))
        print("=== 事後の解析（事前登録の外） ===")
        for lab, ref in (("T_kp×3", "T"), ("T_kp×10", "T"), ("T_kp×10", "R"), ("A+TO_gate", "A+TO"), ("A+TO_gate", "A"), ("A+TO_gate", "R"),
                         ("R2", "R"), ("R2", "T"), ("T_kp×10_tau250", "T"), ("T_kp×10_tau250", "R")):
            if lab not in ph:
                continue
            v = ph[lab]; dm = [paired(t[ref], v, member=str(e))["dscore"] for e in EPS]
            print(f"  {lab:10s} − {ref:5s} 歩けた {v['walk']:.3f}  押し {v['push']:.3f}  入れ替わり {v['flip']:.3f}  差 {fmt(paired(t[ref], v))}  [{dm[0]:+.3f} / {dm[1]:+.3f}]")
        v = ph["A+TO_gate"]
        print("  A+TO_gate 方向ごと " + "  ".join(f"{dn} " + "".join(f"{v[dn][str(f)]:.1f} " for f in F31.TEST_FS) for dn in F31.DIRS))
    p = OUTD / "sys.json"
    if p.exists():
        sv = json.load(open(p)); bl = sv["best"]
        print(f"=== 系統（基準 = 試験の {bl}） ===")
        for lab, v in sv.items():
            if isinstance(v, dict) and "items" in v:
                print(f"  {lab:12s} 歩けた {v['walk']:.3f}  押し {v['push']:.3f}  入れ替わり {v['flip']:.3f}  差 {fmt(paired(t[bl], v))}")


def check():
    """回す前の確かめ（25.1 の「事前に見たこと」）: 1 枚の足の XML が変わらないこと、足指の角と足の向きが逆運動学で合うこと"""
    import mujoco
    c = W.Cfg(extra={"arms": {"A": F23.A_STAR}, "foot": FOOTS["A"]}); rb = W.Robot(c)
    steps, _, ah = W.footsteps(c); feet, _ = W.feet_at(0.0, c, steps, ah)
    th = np.radians(20); h = np.array([0.08, 0, -ah]); Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    feet = {k: v.copy() for k, v in feet.items()}; feet["R"] = feet["R"] + h - Ry @ h
    q, ok = rb.ik((0.0, 0.0, ah + 0.80), feet, rb.d.qpos.copy(), iters=60, pitch={"R": th})
    rb.d.qpos[:] = q; mujoco.mj_kinematics(rb.m, rb.d)
    toe = mujoco.mj_name2id(rb.m, mujoco.mjtObj.mjOBJ_BODY, "toeR")
    print(f"  逆運動学 ok={ok}、足指の向き（単位行列からのずれ）{np.abs(rb.d.xmat[toe].reshape(3, 3) - np.eye(3)).max():.2e}、"
          f"足指の付け根の高さ {rb.d.xpos[toe][2] * 1e3:.2f} mm")


def figure():
    import matplotlib.pyplot as plt
    import mujoco
    t = json.load(open(OUTD / "test.json"))
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6), gridspec_kw={"width_ratios": [0.8, 1.2, 1, 1.1]})
    # (a) 足の横から見た形（A の足、つま先離れ 0・15・30°）
    c = W.Cfg(extra={"foot": FOOTS["A"]}); rb = W.Robot(c); m, d = rb.m, rb.d
    steps, _, ah = W.footsteps(c); feet0, _ = W.feet_at(0.0, c, steps, ah); h = np.array([0.08, 0, -ah])
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    for th_d, col in ((0, "k"), (15, "tab:blue"), (30, "tab:red")):
        th = np.radians(th_d); Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
        feet = {k: v.copy() for k, v in feet0.items()}; feet["R"] = feet["R"] + h - Ry @ h
        q, _ = rb.ik((0.0, 0.0, ah + 0.80), feet, d.qpos.copy(), iters=60, pitch={"R": th})
        d.qpos[:] = q; mujoco.mj_kinematics(m, d)
        Rf = d.xmat[bid("footR")].reshape(3, 3); pf = d.xpos[bid("footR")]; Rt_ = d.xmat[bid("toeR")].reshape(3, 3); pt = d.xpos[bid("toeR")]
        ank = d.site_xpos[rb.site["R"]]; sh = d.xpos[bid("shankR")]
        sub = FOOTS["A"]["sub"]
        heel = pf + Rf @ np.array([-W.HEEL, 0, sub - ah]); heel_t = pf + Rf @ np.array([-W.HEEL, 0, sub - ah + W.FOOT_H])
        mtp_t = pf + Rf @ np.array([0.08, 0, sub - ah + W.FOOT_H]); tip = pt + Rt_ @ np.array([W.TOE - 0.08, 0, 0]); tip_t = pt + Rt_ @ np.array([W.TOE - 0.08, 0, W.FOOT_H])
        P = np.array([heel, pt, tip, tip_t, pt + Rt_ @ np.array([0, 0, W.FOOT_H]), mtp_t, heel_t, heel])
        ax[0].plot(P[:, 0] * 100, P[:, 2] * 100, "-", color=col, lw=1.5, label=f"toe-off {th_d} deg")
        u_ = (sh - ank) / np.linalg.norm(sh - ank) * 0.12      # すね（足首から 12 cm だけ）
        ax[0].plot([ank[0] * 100, (ank[0] + u_[0]) * 100], [ank[2] * 100, (ank[2] + u_[2]) * 100], color=col, lw=3, alpha=0.4)
        ax[0].plot(ank[0] * 100, ank[2] * 100, "o", color=col, ms=5)
        ax[0].plot(pf[0] * 100, pf[2] * 100, "s", color=col, ms=4)
    ax[0].axhline(0, color="gray", lw=0.8); ax[0].set_aspect("equal"); ax[0].set_xlabel("x [cm]"); ax[0].set_ylabel("z [cm]")
    ax[0].set_title("(a) foot A: ankle pitch (o), subtalar roll 3 cm lower (s),\n toe hinge at sole (MTP, 8 cm)", fontsize=8); ax[0].legend(fontsize=7)
    # (b) 歩けた歩き方の地図（試験の 48 通り）
    labs = ["R", "T", "A", "T+TO", "A+TO"]
    Ls = sorted({g[0] for g in F31.TEST_GAITS}); Ts = sorted({g[1] for g in F31.TEST_GAITS}, reverse=True)
    M_ = np.full((len(labs) * (len(Ls) + 1) - 1, len(Ts)), np.nan); yt = []; yl = []
    for a_, lab in enumerate(labs):
        for b_, L in enumerate(Ls):
            r_ = a_ * (len(Ls) + 1) + b_
            for k_, T in enumerate(Ts):
                M_[r_, k_] = t[lab]["items"].get(json.dumps(["gait", L, T]), np.nan)
            yt.append(r_); yl.append(f"{lab}  L {L:.2f}")
    ax[1].imshow(M_, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax[1].set_yticks(yt); ax[1].set_yticklabels(yl, fontsize=5); ax[1].set_xticks(range(len(Ts))); ax[1].set_xticklabels([f"{T:.2f}" for T in Ts], fontsize=6)
    ax[1].set_xlabel("step time T [s] (green: walked in both solver tolerances, yellow: one of two)")
    ax[1].set_title("(b) held-out 48 gaits, walked or not", fontsize=9)
    # (c) 押し: 方向ごと
    col = {"R": "k", "T": "tab:gray", "A": "tab:brown", "T+TO": "tab:blue", "A+TO": "tab:red"}
    for lab in labs:
        for k_, dn in enumerate(F31.DIRS):
            ax[2].plot(np.array(F31.TEST_FS) / 10 + (k_ - 1.5) * 0.6, [t[lab][dn][str(f)] for f in F31.TEST_FS], ["-o", "--s", ":^", "-.v"][k_], color=col[lab], ms=3, lw=1,
                       label=f"{lab} {dn}")
    ax[2].set_xlabel("impulse [N s] (0.1 s push)"); ax[2].set_ylabel("success over 5 push times x 2 tolerances"); ax[2].legend(fontsize=4.5, ncol=3)
    ax[2].set_title("(c) push recovery by direction", fontsize=9)
    # (d) 対の差（点）
    rows = [("T - R (toe, no toe-off)", t["R"], t["T"]), ("A - R (Shinkocchou ankle + toe)", t["R"], t["A"]), ("T+TO - T (toe-off)", t["T"], t["T+TO"]),
            ("A+TO - A (toe-off)", t["A"], t["A+TO"]), ("T+TO - R", t["R"], t["T+TO"]), ("A+TO - T+TO", t["T+TO"], t["A+TO"])]
    p = OUTD / "sense.json"
    if p.exists():
        se = json.load(open(p)); bl = se["best"]
        rows += [("R: sensor delay 20 ms", t["R"], se["R_ds20"]), (f"{bl}: sensor delay 20 ms", t[bl], se[f"{bl}_ds20"])]
    p = OUTD / "sys.json"
    if p.exists():
        sv = json.load(open(p)); bl = sv["best"]
        rows += [(f"{bl}: {lab}", t[bl], v) for lab, v in sv.items() if isinstance(v, dict) and "items" in v]
    p = OUTD / "posthoc.json"
    if p.exists():
        ph = json.load(open(p))
        rows += [("[post hoc] T toe kp x10 - T", t["T"], ph["T_kp×10"]), ("[post hoc] T toe kp x10, limit 250 N m - T", t["T"], ph["T_kp×10_tau250"]),
                 ("[post hoc] two welded boxes (no hinge) - R", t["R"], ph["R2"]), ("[post hoc] A+TO gated by DCM error - A+TO", t["A+TO"], ph["A+TO_gate"])]
    yy = np.arange(len(rows))
    for j, key in enumerate(("dwalk", "dpush")):
        ds = [paired(a_, b_) for _, a_, b_ in rows]
        ax[3].barh(yy + (j - 0.5) * 0.38, [d_[key] for d_ in ds], 0.38, xerr=[2 * d_[key + "_se"] for d_ in ds],
                   color=["tab:green", "tab:purple"][j], label=["walk fraction (48 gaits)", "push fraction (100 pushes)"][j])
    ax[3].set_yticks(yy); ax[3].set_yticklabels([r_[0] for r_ in rows], fontsize=7); ax[3].invert_yaxis(); ax[3].axvline(0, color="k", lw=0.8)
    ax[3].set_xlabel("paired difference, error bar 2 SE"); ax[3].legend(fontsize=7); ax[3].set_title("(d) differences", fontsize=9)
    fig.tight_layout(); fig.savefig(W.OUT / "field32_foot.png", dpi=130)
    print("図 → figures/field/field32_foot.png")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "summary"
    {"tune": tune, "test": test, "sense": sense, "sys": sys_runs, "summary": summary, "check": check, "figure": figure, "posthoc": posthoc}[arg]()
    print(f"[{time.time() - T0:.0f} s]")
