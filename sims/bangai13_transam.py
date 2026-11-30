"""番外編 13: トランザム（ガンダム 00、ガンダムエクシア）の「3 倍」を、人型の関節の限界で見る（docs/33）.

ユーザーの依頼（2026-11-30）: 「次は実際のフィクションの世界の無理を再現してみたい」「あくまでも機体負荷ってのから、人型の限界としてはそこになるかな」。
段階 36（docs/31）の余力の式・ストッパーの曲線・体全体の試験を、そのまま使う。

諸元（公開のファンの資料。公式の資料での確認はまだ）: エクシア GN-001 全高（頭頂高）18.3 m、本体重量 57.2 t。
トランザム: 蓄えた GN 粒子を一度に放出し、短い時間だけ出力が通常の 3 倍。終わると粒子が尽きて性能が大きく落ちる（回復するまで）。

「3 倍」を 3 通りに読む
  τ3 : 関節のトルク（力）が 3 倍
  P3 : 出力（パワー＝トルク × 速さ）が 3 倍
  v3 : 動きの速さが 3 倍（画面の「残像」）。慣性で決まる動きなら、トルク 9 倍が要る
手順
  scale : 18.3 m・57.2 t に大きくしたとき（材料の強さが同じ／人と同じ動き）の、余力の比（解析）
  table : 3 通りの読みでの、速さの倍率・余力（遅れ／止める力の項）・端に当たったときの負荷（段階 36 の式と曲線）
  body  : 段階 36 の体（D10+靭帯）で、サーボのトルク・硬さを tk 倍（1・3・9、解除後 0.5）にして、速いしゃがみと両足の着地
実行: python bangai13_transam.py [scale|table|body|summary|figure]
"""
import json
import sys
import time

import numpy as np

import field36_beyond as F
from common import DATA, FIG

T0 = time.time()
OUTD = DATA / "bangai13"
OUTD.mkdir(parents=True, exist_ok=True)
Rd, D = np.radians, np.degrees

EXIA = dict(H=18.3, M=57.2e3)
OURS = dict(H=1.70, M=97.0)        # 段階 36 の体の基準の高さ（腕は番外編 10 の人 1.70 m に合わせる）、脚のロボット 97 kg
TD = 0.05                          # 遅れ 50 ms（段階 36 の余力の表と同じ）
READ = {"τ3": dict(tk=3.0, k=np.sqrt(3.0)), "P3": dict(tk=3.0 ** (1 / 3), k=3.0 ** (1 / 3)), "v3": dict(tk=9.0, k=3.0)}
# k: 慣性で決まる動き（同じ角を、全力で加速して止める）の速さの倍率。τ ∝ I ω²/θ なので k = √tk。
# P3: パワー ∝ τ ω ∝ I ω³/θ が 3 倍 → ω は 3^(1/3) 倍、そのときのトルクも 3^(2/3)... ではなく τ ∝ ω² なので tk = 3^(2/3)。
READ["P3"] = dict(tk=3.0 ** (2 / 3), k=3.0 ** (1 / 3))


def scale():
    """大きさ s 倍・密度 ρ 倍のとき。I ∝ ρ s⁵、人と同じ動き（フルードの相似：重力で決まる動き）の速さ ω ∝ 1/√s。
    (A) 材料の強さが同じ: τ ∝ s³（断面 s² × 腕の長さ s）、(B) 人と同じに動けるだけの τ ∝ ρ s⁴（重さ × 長さ）"""
    s = EXIA["H"] / OURS["H"]; rho = EXIA["M"] / (OURS["M"] * s**3)
    out = dict(s=s, rho=rho)
    # ω/ω_c ∝ ω √(I/τ): A では √(ρ s⁵ / s³) / √s = √(ρ s)、B では 1
    out["usage_A"] = float(np.sqrt(rho * s)); out["usage_B"] = 1.0
    # 遅れの項 ω t_d は、t_d が同じなら ω ∝ 1/√s で 1/√s 倍（巨大な体ほど遅れが効かない）。止める力の項（角）は usage² 倍
    out["delay_factor"] = float(1 / np.sqrt(s))
    # 段階 36 の着地の膝（ω 9.1 rad/s、ω/ω_c 0.49）・肩＋セイバー（6.9、0.82）を、エクシアの大きさで
    js = F.jprops(); rows = {}
    for k, w, lab in (("knee", 9.1, "着地の膝"), ("sh_S", 6.94, "肩＋武器"), ("wd_S", 4.67, "手首＋武器")):
        v = js[k]; wc = v["wc"]; u0 = w / wc
        dly0, brk0 = D(w * TD), D(v["I"] * w * w / (2 * v["tau"]))
        rows[k] = dict(label=lab, usage=u0, usage_A=u0 * out["usage_A"], ours=[dly0, brk0],
                       A=[dly0 * out["delay_factor"], brk0 * out["usage_A"] ** 2], B=[dly0 * out["delay_factor"], brk0])
    out["rows"] = rows
    json.dump(out, open(OUTD / "scale.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


def table():
    """3 通りの読みで、同じ動き（同じ角）を k 倍速く。遅れ t_d は同じ（パイロット・センサー）とする"""
    js = F.jprops(); out = {}
    for rd, p in READ.items():
        k, tk = p["k"], p["tk"]; rows = {}
        for key, w, lab in (("knee", 9.1, "着地の膝"), ("hip", 5.0, "着地の股関節"), ("sh_S", 6.94, "肩＋武器"), ("wd_S", 4.67, "手首＋武器")):
            v = js[key]
            d0, b0 = D(w * TD), D(v["I"] * w * w / (2 * v["tau"]))
            d1, b1 = D(k * w * TD), D(v["I"] * (k * w) ** 2 / (2 * tk * v["tau"]))
            # 遅れを 1/k にすれば（反応も k 倍速い）、遅れの項は元のまま
            rows[key] = dict(label=lab, w=w * k, base=[d0, b0, d0 + b0], ta=[d1, b1, d1 + b1], ta_fast_react=[d0, b1, d0 + b1],
                             # 余力が足りずに 20° のところから端に当たる速さ（段階 36 の ω_c 単位）。構造（ストッパー）は通常のまま
                             f_imp=float(k * w / v["wc"]))
        out[rd] = dict(k=k, tk=tk, rows=rows, power=tk * k)
    # 通常の構造（ストッパーは段階 36 の設計のまま）に、設計点 2 ω_c の k 倍で当たる（サーボは tk 倍で止める）。膝の台で計算
    v = js["knee"]
    for rd, o in out.items():
        f = 2.0 * o["k"]; o["impact_at_2wc"] = {}
        for kd, tc in (("lig35", 0.005), ("fuse", 0.005), ("quad", 0.005), ("hard", 0.005)):
            r = F.run_impact(v["I"], v["tau"], f * v["wc"], kd, v["r"], tc=tc, kb=o["tk"])
            o["impact_at_2wc"][kd] = dict(f=f, peak_n=r["peak"] / v["tau"], stroke_n=r["stroke"] / F.S_REF, runout=r["runout"], tip_g=r["tip_g"])
        r = F.run_impact(v["I"], v["tau"], 2.0 * v["wc"], "lig35", v["r"])
        o["impact_base"] = dict(peak_n=r["peak"] / v["tau"], stroke_n=r["stroke"] / F.S_REF)
    json.dump(out, open(OUTD / "table.json", "w"), indent=1, ensure_ascii=False, default=float)
    for rd, o in out.items():
        print(f"  {rd}: 速さ ×{o['k']:.2f}、トルク ×{o['tk']:.2f}、出力 ×{o['power']:.2f}  " +
              "  ".join(f"{r['label']} {r['base'][2]:.0f}°→{r['ta'][2]:.0f}°（遅れ {r['ta'][0]:.0f}・止め {r['ta'][1]:.0f}）" for r in o["rows"].values()))


# ---- 体全体 --------------------------------------------------------------------------------------
# (名前, tk, しゃがみの T_d, 両足の落下 h)。v3 は時間 1/3・落下の速さ 3 倍（h 9 倍）、τ3 は時間 1/√3・h 3 倍
SC = [("通常", 1.0, (0.6,), (0.2,)),
      ("τ3", 3.0, (0.6 / np.sqrt(3), 0.2), (0.6, 1.8)),
      ("v3", 9.0, (0.2, 0.15), (1.8,)),
      ("解除後", 0.5, (0.6, 1.0), (0.2, 0.05))]
LAB = ("D10", 1.0)


def body(kp_fixed=False):
    """kp_fixed（事後、33.6）: トルクの上限だけ tk 倍にし、脚のサーボの硬さ kp は通常のまま（F163）"""
    jobs = []
    for nm, tk, tds, hs in SC:
        ov = {"tk": tk, "kp": 1.0 / tk} if kp_fixed else {"tk": tk}
        jobs += F.b_jobs("fast", tds, labs=(LAB,), ov=ov, sfx=f"|{nm}|fast")
        jobs += F.b_jobs("drop2", hs, labs=(LAB,), ov=ov, sfx=f"|{nm}|drop2")
    res = F.b_pool(jobs); out = {}
    for nm, tk, tds, hs in SC:
        out[nm] = dict(tk=tk, **{k: F.b_summ([r for r in res if r["tag"][0].endswith(f"|{nm}|{k}")]) for k in ("fast", "drop2")})
        for k in ("fast", "drop2"):
            for v, o in out[nm][k].items():
                print(f"  {nm:4s} {k:5s} {v:>6s}: 成功 {o['ok']:.2f} [{o['ok_ci'][0]:.2f}, {o['ok_ci'][1]:.2f}]  上体 G {o['g_mean']:.1f}  "
                      f"沈み {o['over'] * 100 if np.isfinite(o['over']) else float('nan'):.1f} cm  靭帯 {o['lig_peak']:.0f}  端 {o['lim_mean']}  "
                      f"膝の速さ {o['w_mean'].get('kn', 0):.1f}  飽和 {o['sat_s']:.2f} s", flush=True)
    json.dump(out, open(OUTD / ("body_kpfix.json" if kp_fixed else "body.json"), "w"), indent=1, ensure_ascii=False)


def gravity():
    """事後（33.6）: 速いしゃがみの計画の、重心の下向きの加速度の最大（g の何倍）。1 を超えると、自由落下より速く下りる計画"""
    import field35_poses as P
    import field33_squat as S
    c = P.cfg("D10"); out = {}
    for Td in (1.0, 0.6, 0.4, 0.346, 0.3, 0.25, 0.2, 0.15):
        Pq = S.plan_squat(c, S.sq_def(**F.FAST_SQ, T_d=Td)); z = Pq["com"][:, 2]; t = Pq["t"]
        a = np.gradient(np.gradient(z, t), t)
        out[str(Td)] = dict(drop=float(z.max() - z.min()), down_g=float(-a.min() / 9.80665), up_g=float(a.max() / 9.80665))
        print(f"  T_d {Td}: 重心の下がり {out[str(Td)]['drop']:.3f} m、下向きの加速度の最大 {out[str(Td)]['down_g']:.2f} g", flush=True)
    json.dump(out, open(OUTD / "gravity.json", "w"), indent=1)


def summary():
    sc, tb, bd = (json.load(open(OUTD / f"{n}.json")) for n in ("scale", "table", "body"))
    out = {}
    fa36 = json.load(open(F.OUTD / "fast.json"))["D10+lig"]; dr36 = json.load(open(F.OUTD / "drop2.json"))["D10+lig"]
    out["T1"] = dict(usage_A=sc["usage_A"], knee_usage_A=sc["rows"]["knee"]["usage_A"])
    out["T2"] = {nm: {k: {v: o["ok"] for v, o in bd[nm][k].items()} for k in ("fast", "drop2")} for nm in bd}
    g_base_fast = fa36["0.6"]["g_mean"]
    out["T3"] = dict(fast_g={nm: {v: o["g_mean"] for v, o in bd[nm]["fast"].items()} for nm in bd},
                     drop_g={nm: {v: o["g_mean"] for v, o in bd[nm]["drop2"].items()} for nm in bd}, base_fast_g=g_base_fast,
                     base_drop02_g=dr36["0.2"]["g_mean"])
    out["T4"] = {nm: {k: {v: dict(lig=o["lig_peak"], lim=o["lim_mean"], w=o["w_mean"], sat=o["sat_s"]) for v, o in bd[nm][k].items()} for k in ("fast", "drop2")} for nm in bd}
    out["T6"] = {rd: {k: dict(base=r["base"][2], ta=r["ta"][2], fast_react=r["ta_fast_react"][2]) for k, r in o["rows"].items()} for rd, o in tb.items()}
    json.dump(out, open(OUTD / "summary.json", "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float)[:5000])


def figure():
    import matplotlib.pyplot as plt
    tb, bd0, bd, gr = (json.load(open(OUTD / f"{n}.json")) for n in ("table", "body", "body_kpfix", "gravity"))
    fa36 = json.load(open(F.OUTD / "fast.json"))["D10+lig"]
    SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    EN = {"通常": "normal", "τ3": "τ3", "v3": "v3", "解除後": "after"}
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    # (a) 余力（遅れ・止める力）を 3 通りの読みで
    a = ax[0, 0]; keys = ["knee", "hip", "sh_S", "wd_S"]; names = ["landing knee", "landing hip", "shoulder+weapon", "wrist+weapon"]
    x = np.arange(len(keys)); wdt = 0.2
    for i, (rd, lab) in enumerate([("base", "normal"), ("τ3", "torque x3"), ("P3", "power x3"), ("v3", "speed x3 (torque x9)")]):
        src = "base" if rd == "base" else "ta"; t_ = tb["τ3" if rd == "base" else rd]["rows"]
        dl = [t_[k][src][0] for k in keys]; br = [t_[k][src][1] for k in keys]
        a.bar(x + (i - 1.5) * wdt, dl, wdt * 0.9, color=SER[i], label=lab)
        a.bar(x + (i - 1.5) * wdt, br, wdt * 0.9, bottom=dl, color=SER[i], alpha=0.4, hatch="//", edgecolor="white")
    a.set_xticks(x); a.set_xticklabels(names, fontsize=8); a.set_ylabel("margin to keep [deg]  (solid: delay 50 ms, hatched: braking)")
    a.set_title("(a) margin per reading of 'x3' (only the delay part grows)", fontsize=9); a.legend(fontsize=7)
    # (b) 体全体の成功（事前登録 = kp も tk 倍、事後 = kp は通常）
    a = ax[0, 1]; labs = []; v0 = []; v1 = []
    for nm in bd:
        for k in ("fast", "drop2"):
            for v in bd[nm][k]:
                labs.append(f"{EN[nm]} tk{bd[nm]['tk']:g}\n{'squat T_d' if k == 'fast' else 'drop h'} {float(v):.2f}")
                v0.append(bd0[nm][k][v]["ok"]); v1.append(bd[nm][k][v]["ok"])
    xx = np.arange(len(labs))
    a.bar(xx - 0.2, v0, 0.4, color=SER[0], label="pre-registered: kp also x tk")
    a.bar(xx + 0.2, v1, 0.4, color=SER[1], label="post hoc: kp normal (F163)")
    a.set_xticks(xx); a.set_xticklabels(labs, fontsize=6, rotation=60); a.set_ylim(0, 1.05)
    a.set_ylabel("success (16 individuals x 2 dt)"); a.set_title("(b) whole body with servo torque limit x tk", fontsize=9); a.legend(fontsize=7)
    # (c) 上体（コックピット）の G
    a = ax[1, 0]; gv = []; gl = []
    for nm in bd:
        for k in ("fast", "drop2"):
            for v in bd[nm][k]:
                gl.append(f"{EN[nm]}\n{'squat' if k == 'fast' else 'drop'} {float(v):.2f}"); gv.append(bd[nm][k][v]["g_mean"])
    a.bar(range(len(gv)), gv, color=SER[1]); a.set_xticks(range(len(gv))); a.set_xticklabels(gl, fontsize=6, rotation=60)
    a.axhline(9, color="#666666", ls="--", lw=1); a.text(0, 10, "~9 g: sustained limit with g-suit", fontsize=7, color="#666666")
    a.set_ylabel("peak trunk (cockpit) acceleration, 10 ms mean [g]"); a.set_title("(c) G on the cockpit (post hoc runs)", fontsize=9)
    # (d) 重力の壁
    a = ax[1, 1]; td = [float(t) for t in gr]
    a.plot(td, [gr[t]["down_g"] for t in gr], "-o", color=SER[2], lw=2, ms=4, label="planned downward CoM accel [g]")
    a.axhline(1.0, color="#666666", ls="--", lw=1); a.text(0.7, 1.1, "1 g: free fall", fontsize=7, color="#666666")
    a.plot([float(t) for t in fa36], [fa36[t]["ok"] for t in fa36], "-s", color=SER[3], lw=2, ms=4, label="stage 36 success, normal torque")
    a.set_xlabel("descent time T_d [s]"); a.set_ylabel("[g] / success"); a.set_ylim(0, 3.6)
    a.set_title("(d) a squat faster than free fall cannot be done by legs alone", fontsize=9); a.legend(fontsize=7)
    for a in ax.flat:
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout(); out = FIG / "field" / "bangai13_transam.png"; fig.savefig(out, dpi=130); print("図:", out)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "table"
    {"scale": scale, "table": table, "body": body, "body_kpfix": lambda: body(True), "gravity": gravity,
     "summary": summary, "figure": figure}[what]()
    print(f"[{time.time() - T0:.0f} s]")
