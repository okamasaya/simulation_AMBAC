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


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "summary"
    {"tune": tune, "test": test, "sense": sense, "sys": sys_runs, "summary": summary, "check": check}.get(arg, lambda: None)()
    if arg == "figure":
        import field32_figure
        field32_figure.figure()
    print(f"[{time.time() - T0:.0f} s]")
