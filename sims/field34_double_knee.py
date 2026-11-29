"""Field34: 二重関節の膝で、人の可動域を超えた深いしゃがみ（下半身の段 16）.

ユーザーの依頼（2026-11-29）: 「二重関節にしましょう」。ロボットの高額トイやガンプラ RG の膝は二重関節。
段階 33（field33_squat.py、docs/26）で、深いしゃがみの深さは毎回どこかの関節の範囲（膝 140°）で決まった。
人の膝は、腿の裏とふくらはぎの肉が当たって止まる（スーツアクターさんの動きが人の可動域の目安、というユーザーの見方）。
二重関節は、2 つの蝶番のあいだのリンクで肉の当たりを遠ざけ、人の限界を超えて畳める。それで、深いしゃがみ・底での停止（ポーズ）が保てるか。

膝のモデル（field21_walk.build_xml の extra["knee"]。足は段階 32 の A）
  H     1 つの膝、範囲 140°（段階 33 と同じ。肉の当たりは 145° で、範囲の方が先に効く）
  S170  1 つの膝、範囲を 170° に開く（肉の当たりで止まるはず）
  D06   二重関節、リンク 0.06 m、範囲 170°（85° × 2。2 つの蝶番は同じ角に結ぶ）
  D10   二重関節、リンク 0.10 m、範囲 170°
手順（docs/27。27.1〜27.4 は回す前に書いた事前登録）
  depth  : 名目のロボットで底を 0.50 → 0.20 m まで 1 cm ずつ（運動学・動力学、時間の刻み 2 通り）
  test   : 同じ底 0.40 m（4 つとも届く）と、それぞれの一番深い底 + 2 cm で、48 体＋押し 60（50〜200 N）
  sys    : 膝のトルクの上限 250 → 350 N·m で深さ、肉の当たりの位置 ± 2 cm で運動学の深さ
  errata : 段階 33 の A の足の 3 つの設定を、重力の補償の並びを直して回し直す（F111）
実行: python field34_double_knee.py [check|depth|test|sys|errata|summary|figure]
"""
import os
os.environ.setdefault("MUJOCO_GL", "disable")
import json
import sys
import time

import numpy as np

import field21_walk as W
import field33_squat as S
from common import DATA, FIG

T0 = time.time()
OUTD = DATA / "field34"
OUTD.mkdir(parents=True, exist_ok=True)
K_SEL = 0.5                         # 段階 33 の較正で選んだ足首の戦略の K（変えない）
KNEES = {
    "H": {"range": 140, "flesh": True},
    "S170": {"range": 170, "flesh": True},
    "D06": {"double": True, "link": 0.06, "range": 170, "flesh": True},
    "D10": {"double": True, "link": 0.10, "range": 170, "flesh": True},
}
HU = dict(strat="hu", th=35.0)
PUSH_F = (50, 100, 150, 200)        # 段階 33 の F109 を受けて、かかとを上げた深いしゃがみに合わせた押し
ZS = np.round(np.arange(0.50, 0.199, -0.01), 2)


def reg(name, knee, z_b, knee_over=None, hs=None):
    """field33 の設定の表（CONF）に足す。(足, sq, 膝)。hs: かかとを上げ始める時刻の割合（事後の解析 27.7。None なら段階 33 の 0.3）"""
    sq = dict(HU, z_b=float(z_b))
    if hs is not None:
        sq["heel_start"] = hs
    S.CONF[name] = ("A", sq, {**KNEES[knee], **(knee_over or {})})
    return name


def test_items34(seed=33, n_ind=48, n_rep=5):
    ind, _ = S.test_items(seed, n_ind, n_rep)
    rng = np.random.default_rng(seed + 1000)
    pushes = [dict(dir=dn, F=f, dx=dx, dy=dy, ind=int(rng.integers(0, n_ind)))
              for dn, (dx, dy) in {"fwd": (1, 0), "back": (-1, 0), "lat": (0, 1)}.items() for f in PUSH_F for _ in range(n_rep)]
    return ind, pushes


def ok34(r):
    """段階 34 の成功の判定 = 段階 33 の判定 ＋ 底での足圧中心の振れ < 3 cm ＋ トルクの上限に当たった時間 < 0.1 s（F108）"""
    if not r["ok"]:
        return False
    cs = r.get("cop_std_hold", np.nan)
    return bool((np.isnan(cs) or cs < 0.03) and r.get("sat_s", 1.0) < 0.10)


def jobs34(label, cname, ekw=None):
    ind, pushes = test_items34()
    ekw = {"K": K_SEL, **(ekw or {})}
    out = []
    for dt in S.EPS_DT:
        for i, iv in enumerate(ind):
            out.append(((label, "ind", i, dt), cname, None, None, iv, None, dt, ekw))
        for j, pu in enumerate(pushes):
            out.append(((label, f"push_{pu['dir']}", j, dt), cname, None, None, {**ind[pu["ind"]], "T_d": 1.0}, pu, dt, ekw))
    return out


def run_item34(a):
    """CONF の足し分は子のプロセスにも要るので、名前から作り直してから field33 の run_item を呼ぶ"""
    cname = a[1]
    if cname not in S.CONF:
        knee, z = cname.split("@"); kover = None; hs = None
        if z.endswith("hs0"):
            z = z[:-3]; hs = 0.0
        reg(cname, knee, float(z), kover, hs)
    r = S.run_item(a)
    r["ok_s33"] = r["ok"]; r["ok"] = ok34(r)
    return r


def pool_map(jobs):
    from multiprocessing import Pool
    with Pool(4) as p:
        return p.map(run_item34, jobs, chunksize=1)


def summarize34(rr):
    items = {}
    for r in rr:
        items.setdefault(json.dumps(r["tag"][1:3]), {})[str(r["tag"][3])] = r
    mean = {k: float(np.mean([v["ok"] for v in vv.values()])) for k, vv in items.items()}
    ki = [k for k in mean if json.loads(k)[0] == "ind"]; kp = [k for k in mean if json.loads(k)[0] != "ind"]
    agg = lambda key: float(np.nanmean([v.get(key, np.nan) for vv in items.values() for v in vv.values() if np.isfinite(v.get(key, np.nan))])) if rr else np.nan
    out = dict(ind=float(np.mean([mean[k] for k in ki])), push=float(np.mean([mean[k] for k in kp])), items=mean,
               members={str(e): {k: bool(vv[str(e)]["ok"]) for k, vv in items.items() if str(e) in vv} for e in S.EPS_DT},
               flip=float(np.mean([len({v["ok"] for v in vv.values()}) > 1 for vv in items.values()])),
               sec=float(np.mean([r["sec"] for r in rr])), n_err=sum(1 for r in rr if r.get("err")),
               ok_s33=float(np.mean([r.get("ok_s33", False) for r in rr])),
               knee_peak=agg("knee_peak"), sat_s=agg("sat_s"), cop_std=agg("cop_std_hold"), flesh_f=agg("flesh_f"), toe_peak=agg("toe_peak"),
               why={k: int(sum(1 for r in rr if r.get("ok_s33") and not r["ok"] and cond(r)))
                    for k, cond in (("cop", lambda r: r.get("cop_std_hold", 0) >= 0.03), ("sat", lambda r: r.get("sat_s", 0) >= 0.10))})
    out["score"] = 0.5 * (out["ind"] + out["push"])
    pl = test_items34()[1]
    for dn in ("fwd", "back", "lat"):
        out[dn] = {str(f): float(np.mean([mean[k] for k in kp if json.loads(k)[0] == f"push_{dn}" and pl[json.loads(k)[1]]["F"] == f])) for f in PUSH_F}
    return out


# ---- 各段 ------------------------------------------------------------------------------------
def check():
    """実装の確かめ: 肉が当たる膝の角（姿勢を変えて走査）、二重関節の逆運動学、名目の 1 本"""
    import mujoco
    for kn, kd in KNEES.items():
        c = S.make_cfg(S.FOOTS["A"], knee=kd); rb = S.SRobot(c); q = rb.d.qpos.copy(); q[3:7] = [1, 0, 0, 0]
        hit = None
        for phi in np.arange(90, 181, 1.0):
            q2 = q.copy()
            if rb.kj:
                q2[rb.kj["L"]] = q2[rb.kj["R"]] = q2[rb.qa["knL"]] = q2[rb.qa["knR"]] = np.radians(phi / 2)
            else:
                q2[rb.qa["knL"]] = q2[rb.qa["knR"]] = np.radians(phi)
            if rb.flesh_dist(q2) <= 0:
                hit = phi; break
        print(f"  {kn:5s} 肉が当たる膝の角 {hit}°  サーボ {len(rb.joints)} 個  上の蝶番 {list(rb.kj)}", flush=True)
    for kn in KNEES:
        cn = reg(f"{kn}@0.40", kn, 0.40); fk, sqd, kx = S.CONF[cn]
        sq = S.sq_def(**sqd); c = S.make_cfg(S.FOOTS[fk], knee=kx)
        t0 = time.time(); P = S.plan_squat(c, sq); o = S.execute_squat(c, sq, P, K=K_SEL)
        print(f"  {cn:10s} 計画 ok={P['ok']} 膝の最大 {P['knee_max']:.1f}° 肉の最小距離 {P['flesh_min']*100:.1f} cm  実行 ok={o['ok']} ok34={ok34(o)} "
              f"膝のトルク {o['knee_peak']:.0f} 上限の時間 {o['sat_s']:.3f} s 足圧中心の振れ {o['cop_std_hold']*100:.1f} cm ({time.time() - t0:.1f} s)", flush=True)


def depth_scan(tau=None, label="depth", hs=None):
    jobs = []
    for kn in KNEES:
        for zb in ZS:
            cn = reg(f"{kn}@{zb:.2f}" + ("hs0" if hs == 0.0 else ""), kn, zb, hs=hs)
            for dt in S.EPS_DT:
                jobs.append(((kn, float(zb), dt), cn, None, None, None, None, dt, {"K": K_SEL}))
    if tau:
        # トルクの上限を変える: Cfg.tau は make_cfg で変えられないので、膝の選択肢に入れたラベルで区別する
        pass
    res = pool_map(jobs) if not tau else pool_map_tau(jobs, tau)
    out = {}
    for kn in KNEES:
        rr = sorted([r for r in res if r["tag"][0] == kn], key=lambda r: -r["tag"][1])
        allz = sorted({r["tag"][1] for r in rr}, reverse=True)
        def deepest(lst):
            best = None
            for z in allz:
                if z in lst:
                    best = z
                else:
                    break
            return best
        kin = deepest([r["tag"][1] for r in rr if r.get("plan_ok")])
        dyn = {str(dt): deepest([r["tag"][1] for r in rr if r["ok"] and r["tag"][2] == dt]) for dt in S.EPS_DT}
        dyn33 = {str(dt): deepest([r["tag"][1] for r in rr if r.get("ok_s33") and r["tag"][2] == dt]) for dt in S.EPS_DT}
        out[kn] = dict(kin=kin, dyn=dyn, dyn_s33=dyn33,
                       rows=[{k: r.get(k) for k in ("tag", "ok", "ok_s33", "plan_ok", "fell", "zmin", "knee_max", "flesh_min", "flesh_f", "knee_peak", "sat_s", "cop_std_hold", "slip", "com_err", "toe_peak")} for r in rr])
        print(f"  {kn:5s} 運動学で届く底 {kin}  動力学（段階 34 の判定） {dyn}  （段階 33 の判定） {dyn33}", flush=True)
    json.dump(out, open(OUTD / f"{label}.json", "w"), indent=1, default=float)


def pool_map_tau(jobs, tau):
    from multiprocessing import Pool
    with Pool(4) as p:
        return p.map(run_item34_tau, [(j, tau) for j in jobs], chunksize=1)


def run_item34_tau(a):
    j, tau = a
    orig = W.Cfg.__init__
    def init(self, *args, **kw):     # 子のプロセスの中だけで、脚のサーボの上限を変える
        orig(self, *args, **kw); self.tau = tau
    W.Cfg.__init__ = init
    try:
        return run_item34(j)
    finally:
        W.Cfg.__init__ = orig


def posthoc():
    """事後の解析（27.7、事前登録の外）: 二重関節の深さを止めていたのは膝ではなく、下ろす途中の足首の背屈 50°（かかとを上げ始めるのが
    下ろす時間の 30 % からと遅い）だった。かかとを下ろし始めから上げて（heel_start 0）、深さの走査と、それぞれの一番深い姿勢の試験をやり直す"""
    depth_scan(label="depth_hs0", hs=0.0)
    jobs = []
    for kn in KNEES:
        zd = deep_z(kn, "depth_hs0")
        jobs += jobs34(f"{kn}@deep_hs0", reg(f"{kn}@{zd:.2f}hs0", kn, zd, hs=0.0))
        jobs += jobs34(f"{kn}@common_hs0", reg(f"{kn}@0.40hs0", kn, 0.40, hs=0.0))
    res = pool_map(jobs)
    out = {}
    for lab in sorted({r["tag"][0] for r in res}):
        out[lab] = summarize34([r for r in res if r["tag"][0] == lab])
        kn = lab.split("@")[0]; out[lab]["z_b"] = deep_z(kn, "depth_hs0") if "deep" in lab else 0.40
        o = out[lab]
        print(f"  {lab:16s} 底 {o['z_b']:.2f}  個体 {o['ind']:.3f}  押し {o['push']:.3f}  点 {o['score']:.3f}  入れ替わり {o['flip']:.3f}  膝 {o['knee_peak']:.0f} N·m  上限の時間 {o['sat_s']:.3f} s  振れ {o['cop_std']*100:.1f} cm  肉 {o['flesh_f']:.0f} N  外れた理由 {o['why']}", flush=True)
    json.dump(out, open(OUTD / "posthoc.json", "w"), indent=1)


def deep_z(kn, label="depth"):
    """それぞれの一番深い底 + 2 cm（動力学の深さ、時間の刻み 2 通りの浅い方）"""
    d = json.load(open(OUTD / f"{label}.json"))[kn]["dyn"]
    zs = [v for v in d.values() if v is not None]
    return round(max(zs) + 0.02, 2) if zs else 0.40


def test():
    jobs = []
    for kn in KNEES:
        jobs += jobs34(f"{kn}@common", reg(f"{kn}@0.40", kn, 0.40))
        zd = deep_z(kn)
        jobs += jobs34(f"{kn}@deep", reg(f"{kn}@{zd:.2f}", kn, zd))
    res = pool_map(jobs)
    out = {}
    for lab in sorted({r["tag"][0] for r in res}):
        out[lab] = summarize34([r for r in res if r["tag"][0] == lab])
        kn, kind = lab.split("@"); out[lab]["z_b"] = 0.40 if kind == "common" else deep_z(kn)
        o = out[lab]
        print(f"  {lab:12s} 底 {o['z_b']:.2f}  個体 {o['ind']:.3f}  押し {o['push']:.3f}  点 {o['score']:.3f}  入れ替わり {o['flip']:.3f}  "
              f"段階 33 の判定での成功 {o['ok_s33']:.3f}  膝 {o['knee_peak']:.0f} N·m  上限の時間 {o['sat_s']:.3f} s  足圧中心の振れ {o['cop_std']*100:.1f} cm", flush=True)
    json.dump(out, open(OUTD / "test.json", "w"), indent=1)


def sys_runs():
    """(i) 膝のトルクの上限 350 N·m で深さ（動力学の深さが運動学の深さに近づくか）。(ii) 肉の当たりの位置 ± 2 cm で運動学の深さ"""
    depth_scan(tau=350.0, label="depth_tau350")
    out = {}
    for dg in (-0.02, 0.02):
        W.FL_T = (W.FL_T[0], W.FL_T[1], round(0.22 + dg, 3), W.FL_T[3]); W.FL_C = (W.FL_C[0], round(0.22 + dg, 3), W.FL_C[2], W.FL_C[3])
        for kn in KNEES:
            best = None
            for zb in ZS:
                sq = S.sq_def(**dict(HU, z_b=float(zb))); c = S.make_cfg(S.FOOTS["A"], knee=KNEES[kn])
                if S.plan_squat(c, sq)["ok"]:
                    best = float(zb)
                else:
                    break
            out[f"{kn}|gap{dg:+.2f}"] = best
            print(f"  肉の当たり {dg:+.2f} m  {kn:5s} 運動学で届く底 {best}", flush=True)
    W.FL_T = (0.01, 0.10, 0.22, 0.065); W.FL_C = (0.01, 0.22, 0.30, 0.05)
    json.dump(out, open(OUTD / "sys_flesh.json", "w"), indent=1)


def errata():
    """段階 33 の A の足の設定を、重力の補償の並びを直して回し直す（F111）。段階 33 の判定・押し（100〜400 N）・K 0.5 のまま"""
    names = ("A-flat@65", "A-hu@45", "A-hu-wide-out@45")
    jobs = []
    for cn in names:
        jobs += S.test_jobs(cn, cn, ekw={"K": K_SEL})
    from multiprocessing import Pool
    with Pool(4) as p:
        res = p.map(S.run_item, jobs, chunksize=1)
    out = {cn: S.summarize([r for r in res if r["tag"][0] == cn]) for cn in names}
    old = json.load(open(DATA / "field33" / "test.json"))
    for cn in names:
        print(f"  {cn:18s} 直す前 個体 {old[cn]['ind']:.3f} 押し {old[cn]['push']:.3f} 点 {old[cn]['score']:.3f}  →  直した後 個体 {out[cn]['ind']:.3f} 押し {out[cn]['push']:.3f} 点 {out[cn]['score']:.3f}", flush=True)
    for a, b in (("T-hu@45", "A-hu@45"), ("T-hu-wide@45", "A-hu-wide-out@45"), ("R-flat@65", "A-flat@65")):
        r = S.boot_diff(old[a], out[b])
        d1, d2, dg = S.downgrade(old[a], out[b])
        print(f"  {b} − {a}（直した後）: 個体 {r['ind'][0]:+.3f}±{r['ind'][1]:.3f} 押し {r['push'][0]:+.3f}±{r['push'][1]:.3f} 点 {r['score'][0]:+.3f}±{r['score'][1]:.3f} [{d1:+.3f} / {d2:+.3f}{' 格下げ' if dg else ''}]")
    for ks in (("push_fwd", "push_back"), ("push_lat",)):
        r = S.boot_diff(old["T-hu-wide@45"], out["A-hu-wide-out@45"], key=ks)
        d1, d2, dg = S.downgrade(old["T-hu-wide@45"], out["A-hu-wide-out@45"], ks)
        print(f"  {'+'.join(ks)} だけ A-hu-wide-out − T-hu-wide（直した後）: {r['push'][0]:+.3f}±{r['push'][1]:.3f} [{d1:+.3f} / {d2:+.3f}{' 格下げ' if dg else ''}]")
    json.dump(out, open(OUTD / "errata33.json", "w"), indent=1)


def summary():
    for lab in ("depth", "depth_tau350"):
        if (OUTD / f"{lab}.json").exists():
            dd = json.load(open(OUTD / f"{lab}.json"))
            print(f"=== {lab}: 届く一番深い底（骨盤、足首から m） ===")
            for k, v in dd.items():
                lim = next((r for r in v["rows"] if not r["plan_ok"]), None)
                print(f"  {k:5s} 運動学 {v['kin']}  動力学 {v['dyn']}  段階 33 の判定 {v['dyn_s33']}")
    if (OUTD / "sys_flesh.json").exists():
        print("=== 肉の当たりの位置 ± 2 cm での運動学の深さ ===", json.load(open(OUTD / "sys_flesh.json")))
    if not (OUTD / "test.json").exists():
        return
    t = json.load(open(OUTD / "test.json"))
    print("=== 試験（48 体＋押し 60、時間の刻み 2 本の平均） ===")
    for k, o in t.items():
        print(f"  {k:12s} 底 {o['z_b']:.2f} 個体 {o['ind']:.3f} 押し {o['push']:.3f} 点 {o['score']:.3f} 入れ替わり {o['flip']:.3f} "
              f"前 {o['fwd']} 後ろ {o['back']} 横 {o['lat']} 膝 {o['knee_peak']:.0f} N·m 上限 {o['sat_s']:.3f} s 振れ {o['cop_std']*100:.1f} cm 肉 {o['flesh_f']:.0f} N 外れた理由 {o['why']}")
    print("=== 対の差（b − a）: 個体 / 押し / 点 [2 本それぞれの点の差] ===")
    for a, b in (("H@common", "S170@common"), ("H@common", "D06@common"), ("H@common", "D10@common"),
                 ("H@deep", "S170@deep"), ("H@deep", "D06@deep"), ("H@deep", "D10@deep"), ("D10@common", "D10@deep"), ("H@common", "H@deep")):
        if a in t and b in t:
            r = S.boot_diff(t[a], t[b]); d1, d2, dg = S.downgrade(t[a], t[b])
            print(f"  {b} − {a}: {r['ind'][0]:+.3f}±{r['ind'][1]:.3f} / {r['push'][0]:+.3f}±{r['push'][1]:.3f} / {r['score'][0]:+.3f}±{r['score'][1]:.3f} [{d1:+.3f} / {d2:+.3f}{' 格下げ' if dg else ''}]")
    if (OUTD / "errata33.json").exists():
        e = json.load(open(OUTD / "errata33.json"))
        print("=== 段階 33 の A の設定の回し直し（F111） ===")
        for k, o in e.items():
            print(f"  {k:18s} 個体 {o['ind']:.3f} 押し {o['push']:.3f} 点 {o['score']:.3f}")


def figure():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    cols = {"H": "C0", "S170": "C1", "D06": "C2", "D10": "C3"}
    for lab, ls_ in (("depth", "-"), ("depth_hs0", "--")):
        if not (OUTD / f"{lab}.json").exists():
            continue
        dd = json.load(open(OUTD / f"{lab}.json"))
        for kn, v in dd.items():
            rows = [r for r in v["rows"] if r["tag"][2] == S.EPS_DT[1]]
            z = [r["tag"][1] for r in rows]
            lb = kn + (" heel-up from start" if lab == "depth_hs0" else "")
            pk = [r for r in rows if r["plan_ok"]]
            ax[0, 0].plot([r["tag"][1] for r in pk], [r["knee_max"] for r in pk], color=cols[kn], ls=ls_, label=lb)
            ax[0, 1].plot([r["tag"][1] for r in pk], [r["knee_peak"] for r in pk], color=cols[kn], ls=ls_, label=lb)
            ax[0, 2].plot([r["tag"][1] for r in pk], [100 * r["flesh_min"] for r in pk], color=cols[kn], ls=ls_, label=lb)
            ok_z = [r for r in pk if r["ok"]]
            ax[0, 0].plot([r["tag"][1] for r in ok_z], [r["knee_max"] for r in ok_z], "o", color=cols[kn], ms=3)
        ax[0, 0].axhline(140, color="k", lw=0.5, ls="--"); ax[0, 0].axhline(170, color="k", lw=0.5, ls=":")
        ax[0, 0].set_title("(a) planned max knee flexion, IK-feasible bottoms (dots: success, dt 2.5e-4)", fontsize=9); ax[0, 0].set_xlabel("bottom pelvis height above ankle [m]"); ax[0, 0].set_ylabel("deg")
        ax[0, 1].axhline(250, color="k", lw=0.5); ax[0, 1].set_title("(b) peak knee servo torque [N m] (limit 250)"); ax[0, 1].set_xlabel("bottom [m]")
    if True:
        ax[0, 2].axhline(0, color="k", lw=0.5); ax[0, 2].set_title("(c) min thigh-calf flesh clearance in plan [cm]"); ax[0, 2].set_xlabel("bottom [m]")
        for a_ in ax[0]:
            a_.invert_xaxis(); a_.legend(fontsize=5)
    if (OUTD / "test.json").exists():
        t = json.load(open(OUTD / "test.json")); x = np.arange(len(KNEES))
        for j, kind in enumerate(("common", "deep")):
            ax[1, j].bar(x - 0.2, [t[f"{k}@{kind}"]["ind"] for k in KNEES], 0.4, label="48 individuals")
            ax[1, j].bar(x + 0.2, [t[f"{k}@{kind}"]["push"] for k in KNEES], 0.4, label="60 pushes 50-200 N")
            ax[1, j].set_xticks(x); ax[1, j].set_xticklabels([f"{k}\n{t[f'{k}@{kind}']['z_b']:.2f} m" for k in KNEES], fontsize=8)
            ax[1, j].set_ylim(0, 1.05); ax[1, j].legend(fontsize=7)
        ax[1, 0].set_title("(d) same pose (bottom 0.40 m)"); ax[1, 1].set_title("(e) each knee at its own deepest + 2 cm")
    if (OUTD / "posthoc.json").exists():
        p = json.load(open(OUTD / "posthoc.json")); x = np.arange(len(KNEES))
        ax[1, 2].bar(x - 0.2, [p[f"{k}@deep_hs0"]["ind"] for k in KNEES], 0.4, label="48 individuals")
        ax[1, 2].bar(x + 0.2, [p[f"{k}@deep_hs0"]["push"] for k in KNEES], 0.4, label="60 pushes 50-200 N")
        ax[1, 2].set_xticks(x); ax[1, 2].set_xticklabels([f"{k}\n{p[f'{k}@deep_hs0']['z_b']:.2f} m" for k in KNEES], fontsize=8)
        ax[1, 2].set_ylim(0, 1.05); ax[1, 2].legend(fontsize=7); ax[1, 2].set_title("(f) post hoc: heel-up from start, own deepest + 2 cm", fontsize=9)
    fig.tight_layout()
    out = FIG / "field" / "field34_double_knee.png"; fig.savefig(out, dpi=130); print(f"  図: {out}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": check, "depth": depth_scan, "test": test, "sys": sys_runs, "errata": errata, "posthoc": posthoc, "summary": summary, "figure": figure}[cmd]()
    print(f"[{time.time() - T0:.0f} s]")
