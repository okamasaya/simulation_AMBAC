"""Field36 のまとめ（予想の判定）と図。field36_beyond.py summary / figure から呼ぶ."""
import json

import numpy as np

import field36_beyond as F
from common import FIG

OUTD = F.OUTD
Rd, D = np.radians, np.degrees
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def load(n):
    f = OUTD / f"{n}.json"
    return json.load(open(f)) if f.exists() else None


def nominal_speeds():
    """名目の速さ [rad/s]。腕は番外編 10 の最速の振り（最小ジャークのピーク 1.875 Δθ / T）、
    脚は B3 の T_d 1.0 s のしゃがみ（H+靭帯、16 体の平均）と B1 の 0.20 m の両足の着地"""
    tm = json.load(open(F.DATA / "bangai10" / "tmin_prop.json"))
    TA, TC = tm["A_saber"]["T"], tm["C_saber"]["T"]
    out = {"sh_S": 1.875 * Rd(140) / TC, "wd_S": 1.875 * Rd(55) / (0.7 * TA)}
    src = {"sh_S": f"番外編 10 C（振り下ろし 140°、T {TC:.2f} s）", "wd_S": f"番外編 10 A（手首のスナップ 55°、T {TA:.2f} s の 70 %）"}
    fa = load("fast"); dr = load("drop2")
    mp = dict(hp="hip", kn="knee", ap="ankle", tp="toe")
    if fa:
        w = fa["H+lig"]["1"]["w_mean"]
        for j, k in mp.items():
            out[k] = w[j]; src[k] = "B3 しゃがみ T_d 1.0 s"
    if dr:
        w = dr["H+lig"]["0.2"]["w_mean"]
        for j, k in mp.items():
            out[k + "@land"] = w[j]; src[k + "@land"] = "B1 両足の着地 0.20 m"
    return out, src


def margin_table(js, nom):
    rng = np.random.default_rng(36)
    rows = {}
    for k, w in nom.items():
        base = k.split("@")[0]; v = js[base]
        r = {}
        for fct in (1.0, 1.5):
            for td in (0.0, 0.02, 0.05):
                I = v["I"] * rng.uniform(0.8, 1.2, 4000); tau = v["tau"] * rng.uniform(0.8, 1.2, 4000)
                th = D(F.theta_m(w * fct, I, tau, td))
                r[f"{fct:g}|{td:g}"] = [float(D(F.theta_m(w * fct, v["I"], v["tau"], td))), float(np.percentile(th, 2.5)), float(np.percentile(th, 97.5))]
        rows[k] = dict(w=w, f=w / v["wc"], wx50=v["wx"]["0.05"], **r)
    return rows


def interp_x50(xs, ys, decreasing_x=False):
    """成功が 0.5 を切る値（線形の補間）"""
    pts = sorted(zip(xs, ys), reverse=decreasing_x)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= 0.5 > y1:
            return x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0)
    return None if pts[0][1] < 0.5 else float("inf")


def summary():
    js = F.jprops(); st = load("stop"); im = load("impact"); out = {}
    # H1
    rat = [r["ratio"] for k in st for r in st[k] if r["f"] >= 1.0]
    rat_lo = {k: max(r["ratio"] for r in st[k] if r["f"] < 1.0 and r["td"] == 0.0) for k in st}
    comp = max(abs(r["theta"] - r["theta_dt2"]) / r["theta"] for k in st for r in st[k])
    out["H1"] = dict(min=min(rat), max=max(rat), ok=bool(min(rat) >= 0.999 and max(rat) <= 1.15), low_speed_max=rat_lo, comp=comp)
    # H2
    nom, src = nominal_speeds()
    h2 = {}
    for k, v in js.items():
        w = nom.get(k, v["wc"])
        h2[k] = dict(w=w, src=src.get(k, "名目なし → ω_c(20°)"), wx50=v["wx"]["0.05"], braking=bool(w > v["wx"]["0.05"]))
    pred_brk = {"hip", "sh_S", "pr_S", "wd_S"}
    got_brk = {k for k, v in h2.items() if v["braking"]}
    out["H2"] = dict(rows=h2, pred=sorted(pred_brk), got=sorted(got_brk))
    # H3（正規化の重なり）
    h3 = {}
    for kind in ("lin", "quad", "fuse", "lig35", "hard0.005"):
        dev_p, dev_s = [], []
        for i, f in enumerate(F.FS):
            p = np.array([im[k][kind][i]["peak_n"] for k in im]); s_ = np.array([im[k][kind][i]["stroke_n"] for k in im])
            dev_p.append(float((p.max() - p.min()) / np.median(p))); dev_s.append(float((s_.max() - s_.min()) / np.median(s_)))
        h3[kind] = dict(peak_spread=max(dev_p), stroke_spread=max(dev_s))
    out["H3"] = h3
    # H4
    pred = {"fuse": {2: (3, 1.0), 3: (3, 2.67), 4: (3, 5.0)}, "lin": {2: (6, 1.0), 3: (9.4, 1.57), 4: (12.9, 2.15)},
            "quad": {2: (9, 1.0), 3: (16.8, 1.37), 4: (25.4, 1.68)}}
    h4 = {}
    for kind, pp in pred.items():
        for f, (pk, sk) in pp.items():
            i = F.FS.index(float(f))
            med_p = float(np.median([im[k][kind][i]["peak_n"] for k in im])); med_s = float(np.median([im[k][kind][i]["stroke_n"] for k in im]))
            ro = float(np.mean([im[k][kind][i]["runout"] for k in im]))
            h4[f"{kind}@{f}"] = dict(peak=med_p, pred_peak=pk, stroke=med_s, pred_stroke=sk, runout=ro,
                                     rebound=float(np.median([im[k][kind][i]["rebound"] for k in im])))
    for kind in ("lig35",):
        for f in (2, 3, 4):
            i = F.FS.index(float(f))
            h4[f"{kind}@{f}"] = dict(peak=float(np.median([im[k][kind][i]["peak_n"] for k in im])),
                                     stroke=float(np.median([im[k][kind][i]["stroke_n"] for k in im])),
                                     runout=float(np.mean([im[k][kind][i]["runout"] for k in im])),
                                     rebound=float(np.median([im[k][kind][i]["rebound"] for k in im])))
    out["H4"] = h4
    # H5
    h5 = {}
    for k, v in js.items():
        for tc in (0.002, 0.005, 0.02):
            rr = im[k][f"hard{tc}"]
            h5[f"{k}|{tc}"] = [float(r["peak"] / (2 * v["I"] * r["w"] / tc)) for r in rr]
    allr = [x for v in h5.values() for x in v]
    out["H5"] = dict(ratio_min=min(allr), ratio_max=max(allr), ratio_med=float(np.median(allr)),
                     tipg_2wc={k: {tc: im[k][f"hard{tc}"][3]["tip_g"] for tc in (0.002, 0.005, 0.02)} for k in im},
                     tipg_2wc_quad={k: im[k]["quad"][3]["tip_g"] for k in im},
                     knee5={tc: float(np.interp(5.0, [r["w"] for r in im["knee"][f"hard{tc}"]], [r["peak"] for r in im["knee"][f"hard{tc}"]])) for tc in (0.002, 0.005, 0.02)})
    # B
    dr2, dr1, fa, sy = load("drop2"), load("drop1"), load("fast"), load("sys")
    if dr2:
        h6 = {}
        for lab, o in dr2.items():
            hs = [float(h) for h in o]; ok = [o[h]["ok"] for h in o]
            g = np.array([o[h]["g_mean"] for h in o]); x = np.sqrt(hs)
            A = np.c_[np.ones_like(x), x]; cf, *_ = np.linalg.lstsq(A, g, rcond=None); res = g - A @ cf
            r2 = 1 - (res @ res) / ((g - g.mean()) @ (g - g.mean()))
            firsts = {h: max(o[h]["first"], key=o[h]["first"].get) for h in o}
            h6[lab] = dict(h50=interp_x50(hs, ok), g_fit=[float(cf[0]), float(cf[1])], r2=float(r2), g08=o["0.8"]["g_mean"], first=firsts)
        out["H6"] = h6
    if dr1:
        h7 = {}
        for lab, o in dr1.items():
            hs = [float(h) for h in o]
            h7[lab] = dict(h50=interp_x50(hs, [o[h]["ok"] for h in o]),
                           lim_knee_ankle={h: {j: v for j, v in o[h]["lim_mean"].items() if j in ("kn", "kj", "ap")} for h in o},
                           fell={h: o[h]["fell"] for h in o})
        out["H7"] = h7
    if fa:
        h8 = {}
        for lab, o in fa.items():
            tds = [float(t) for t in o]
            h8[lab] = dict(t50=interp_x50(tds, [o[t]["ok"] for t in o], decreasing_x=True),
                           over={t: o[t]["over"] for t in o}, lig={t: o[t]["lig_peak"] for t in o})
        out["H8"] = h8
    if sy and dr2:
        base = dr2["D10+lig"]
        out["H9"] = {nm: dict(g08=v["drop2"]["0.8"]["g_mean"], g08_base=base["0.8"]["g_mean"],
                              ok={h: v["drop2"][h]["ok"] for h in v["drop2"]}, ok_base={h: base[h]["ok"] for h in ("0.2", "0.8", "1.2")},
                              fast={t: v["fast"][t]["ok"] for t in v["fast"]}, fast_base={t: fa["D10+lig"][t]["ok"] for t in ("0.4", "0.3", "0.2")} if fa else None,
                              lim08=v["drop2"]["0.8"]["lim_mean"], lim08_base=base["0.8"]["lim_mean"])
                     for nm, v in sy.items()}
    out["margin"] = margin_table(js, nom)
    json.dump(out, open(OUTD / "summary.json", "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("margin",)}, indent=1, ensure_ascii=False, default=float)[:6000])
    return out


def figure():
    import matplotlib.pyplot as plt
    js = F.jprops(); im = load("impact"); sm = load("summary")
    dr2, dr1, fa = load("drop2"), load("drop1"), load("fast")
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
    # (a) 残すべき角 vs 速さ（t_d 50 ms）
    a = ax[0, 0]; w = np.linspace(0, 25, 200)
    for i, k in enumerate(("hip", "knee", "toe", "sh_S", "wd_S", "wd")):
        v = js[k]
        a.plot(w, D(F.theta_m(w, v["I"], v["tau"], 0.05)), color=SER[i], lw=2, label=f"{k} (I {v['I']:.3f}, τ {v['tau']:.0f})")
    a.plot(w, D(w * 0.05), color="#666666", lw=1, ls="--", label="delay term only (50 ms)")
    for k, row in sm["margin"].items():
        b = k.split("@")[0]
        if b in ("hip", "knee", "toe", "sh_S", "wd_S"):
            a.plot(row["w"], row["1|0.05"][0], "o", ms=8, color="#191919", mfc="white")
    a.set_ylim(0, 120); a.set_xlabel("joint speed ω [rad/s]"); a.set_ylabel("margin to keep θ_m [deg]")
    a.set_title("(a) margin to stop, delay 50 ms (circles: nominal motions)", fontsize=9); a.legend(fontsize=6.5)
    # (b)(c) ストッパー（膝、正規化）
    labs = [("hard0.02", "hard tc 20 ms"), ("hard0.005", "hard tc 5 ms"), ("lin", "linear spring"), ("quad", "quadratic (ligament shape)"), ("fuse", "fuse / slip clutch"), ("lig35", "stage-35 ligament")]
    for i, (kd, nm) in enumerate(labs):
        rr = im["knee"][kd]; f = [r["f"] for r in rr]
        ax[0, 1].plot(f, [r["peak_n"] for r in rr], "-o", color=SER[i], lw=2, ms=4, label=nm)
        ax[0, 2].plot(f, [r["stroke_n"] for r in rr], "-o", color=SER[i], lw=2, ms=4, label=nm)
    ax[0, 1].set_yscale("log"); ax[0, 1].set_xlabel("impact speed ω_i / ω_c"); ax[0, 1].set_ylabel("structure load / servo limit τ")
    ax[0, 1].set_title("(b) load on the stopper (knee; same curves for all joints except hard)", fontsize=9); ax[0, 1].legend(fontsize=6.5)
    ax[0, 2].axhline(2.0, color="#666666", lw=1, ls="--"); ax[0, 2].text(0.5, 2.05, "stroke used up (40°)", fontsize=7, color="#666666")
    ax[0, 2].set_xlabel("impact speed ω_i / ω_c"); ax[0, 2].set_ylabel("overrun / 20°"); ax[0, 2].set_ylim(0, 2.6)
    ax[0, 2].set_title("(c) overrun past the stopper onset", fontsize=9)
    # (d) 両足・片足の着地の成功と G
    for i, lab in enumerate(("H", "H+lig", "D10", "D10+lig")):
        if dr2:
            hs = [float(h) for h in dr2[lab]]
            ax[1, 0].plot(hs, [dr2[lab][h]["ok"] for h in dr2[lab]], "-o", color=SER[i], lw=2, ms=4, label=f"two-foot {lab}")
        if dr1 and lab in dr1:
            hs1 = [float(h) for h in dr1[lab]]
            ax[1, 0].plot(hs1, [dr1[lab][h]["ok"] for h in dr1[lab]], "--s", color=SER[i], lw=1.5, ms=4, label=f"one-leg {lab}")
    ax[1, 0].set_xlabel("drop height h [m]"); ax[1, 0].set_ylabel("success (16 individuals x 2 dt)"); ax[1, 0].set_ylim(-0.05, 1.05)
    ax[1, 0].set_title("(d) landing beyond the limit: two-foot (solid) / Kuuga one-leg (dashed)", fontsize=9); ax[1, 0].legend(fontsize=6)
    if dr2:
        for i, lab in enumerate(("H", "D10+lig")):
            o = dr2[lab]; hs = [float(h) for h in o]
            ax[1, 1].errorbar(hs, [o[h]["g_mean"] for h in o], yerr=[o[h]["g_sd"] for h in o], color=SER[[0, 3][i]], lw=2, marker="o", ms=4, capsize=2, label=f"trunk G, two-foot {lab}")
        if dr1:
            o = dr1["H"]; hs = [float(h) for h in o]
            ax[1, 1].plot(hs, [o[h]["g_mean"] for h in o], "--s", color=SER[0], lw=1.5, ms=4, label="trunk G, one-leg H (until fall)")
        ax[1, 1].set_xlabel("drop height h [m]"); ax[1, 1].set_ylabel("peak trunk acceleration, 10 ms mean [g]")
        ax[1, 1].set_title("(e) G on the trunk", fontsize=9); ax[1, 1].legend(fontsize=6.5)
    if fa:
        for i, lab in enumerate(("H", "H+lig", "D10", "D10+lig")):
            o = fa[lab]; t = [float(x) for x in o]
            ax[1, 2].plot(t, [o[x]["ok"] for x in o], "-o", color=SER[i], lw=2, ms=4, label=f"success {lab}")
        a2 = ax[1, 2]
        o = fa["H+lig"]; t = [float(x) for x in o]
        a2.bar(np.array(t) + 0.008, [max(0, o[x]["over"]) * 5 for x in o], width=0.015, color="#9c9c9c", label="sink below plan, H+lig (x5, m)")
        a2.set_xlabel("descent time T_d [s] (faster to the left)"); a2.set_ylabel("success / sink x5 [m]"); a2.set_ylim(-0.05, 1.05)
        a2.set_title("(f) fast squat: failing to brake at the bottom", fontsize=9); a2.legend(fontsize=6.5)
    for a in ax.flat:
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    out = FIG / "field" / "field36_beyond.png"
    fig.savefig(out, dpi=130); print("図:", out)
