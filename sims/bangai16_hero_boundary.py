"""番外編 16 の 5: オールマイトのヒーロー着地を成り立たせる境界条件（docs/39 39.12）.

番外編 15 の模型（220 cm・255 kg、骨は人の比 × s²）をそのまま使い、床の降伏の圧力・へこみの深さ・筋力・高さを振って、
成功に要る骨の強さの倍率 k（= 負荷の比の最大）を出す。k ≤ 1 なら人の骨の比のままで成り立つ。
実行: python bangai16_hero_boundary.py（記録と同じ MuJoCo 4.0.1 で）
"""
import json

import numpy as np

import bangai15_hero_landing as B
from common import DATA

OUTD = DATA / "bangai16"
PS = (0.3e6, 1e6, 3e6, 10e6, 30e6)
DEPTHS = (0.3, 1.0, 2.0, 3.0)
HS = (10.0, 30.0)
FS = (1.0, 3.0)
STYLES = ("film", "two")


def main():
    jobs = []
    for st in STYLES:
        for h in HS:
            for f in FS:
                jobs.append((st, h, dict(s=B.AM_S, mass=B.AM_M, tau_mul=f, extra=dict(bone="human", f=f, ground="rigid", bone_scale=True))))
                for p in PS:
                    for dp in DEPTHS:
                        jobs.append((st, h, dict(s=B.AM_S, mass=B.AM_M, tau_mul=f, t_end=1.5,
                                                 extra=dict(bone="human", f=f, ground=p, depth=dp, crush=B.crush_cfg(p, B.AM_S, dp)))))
    rows = B.pmap(jobs)
    out = []
    for r, j in zip(rows, jobs):
        ex = j[2]["extra"]
        k = max(r["ratio"].values())
        out.append(dict(style=r["style"], h=r["h"], f=ex["f"], p=ex["ground"], depth=ex.get("depth", 0.0), k=float(k),
                        worst=max(r["ratio"], key=r["ratio"].get), bad=r["bad"], stable=r["stable"],
                        ratio={p: float(v) for p, v in r["ratio"].items()}, sink=r.get("sink", {}), t_stop=r["t_stop"],
                        g_pelvis=r["g_pelvis"]))
    (OUTD / "hero_boundary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for st in STYLES:
        for h in HS:
            for f in FS:
                print(f"== {st} h={h} f={f}")
                rig = [o for o in out if o["style"] == st and o["h"] == h and o["f"] == f and o["p"] == "rigid"][0]
                print(f"   固い床: k={rig['k']:.1f} ({rig['worst']}) bad={rig['bad']} stable={rig['stable']}")
                print("   p\\depth " + " ".join(f"{d:>13}" for d in DEPTHS))
                for p in PS:
                    cells = []
                    for d in DEPTHS:
                        o = [o for o in out if o["style"] == st and o["h"] == h and o["f"] == f and o["p"] == p and o["depth"] == d][0]
                        flag = "" if (o["stable"] and not o["bad"]) else ("*" if o["bad"] else "~")
                        cells.append(f"{o['k']:5.2f}{flag}{o['worst'][:4]:>5}")
                    print(f"   {p / 1e6:5.1f}MPa " + " ".join(f"{c:>13}" for c in cells))


if __name__ == "__main__" and len(__import__("sys").argv) == 1:
    main()


# ---- 解析の境界条件（39.12 の 2 回目。模型の沈み方の限界 F229 のため） ----
TOLP = dict(foot=8.0e3, knee=6.0e3, hand=2.5e3)      # 当たる所ごとに効く許容（足首・膝の皿・手首）[N]、番外編 15 の値
SHARES = dict(film=dict(foot=0.55, knee=0.25, hand=0.20), two=dict(foot=1.0))   # 縦の力の割り当て（番外編 15 の SHARE3、両足は足だけ）
WHO = dict(allmight=(B.AM_M, B.AM_S), human=(B.M0, 1.0))


def k_needed(style, who, h, d):
    """平均の減速（一定）で止まるとき、骨の許容の何倍が要るか. 両足は左右に半分ずつ."""
    m, s = WHO[who]
    F = m * (B.G + 2 * B.G * h / (2 * d))
    sh = SHARES[style]
    n = 2.0 if style == "two" else 1.0
    return max(sh[p] * F / n / (TOLP[p] * s * s) for p in sh)


def d_needed(style, who, h, k=1.0):
    m, s = WHO[who]
    sh = SHARES[style]; n = 2.0 if style == "two" else 1.0
    Fmax = min(k * TOLP[p] * s * s * n / sh[p] for p in sh)
    return m * B.G * h / (Fmax - m * B.G), Fmax


def analytic():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import FIG
    plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    res = {}
    for who in WHO:
        for st in SHARES:
            for h in (3.0, 10.0, 30.0):
                d, F = d_needed(st, who, h)
                m, s = WHO[who]
                area = sum(B.AREA[p] for p in SHARES[st]) * s * s * (2 if st == "two" else 1)
                res[f"{who}|{st}|{h}"] = dict(d_k1=d, F_k1=F, p_ground=F / area, k_at_0p5m=k_needed(st, who, h, 0.5))
                print(f"{who:8s} {st:4s} h={h:4.0f} m: 骨が人の比のまま（k=1）で止まるには {d:5.2f} m（平均の力 {F / 1000:5.1f} kN、床の圧力 {F / area / 1e6:4.2f} MPa）。"
                      f"0.5 m で止めるなら k={k_needed(st, who, h, 0.5):4.1f}")
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=110)
    ds = np.logspace(-1.3, 1.2, 100)
    for who, col in (("allmight", "C3"), ("human", "C0")):
        for st, ls in (("film", "-"), ("two", "--")):
            ax.plot(ds, [k_needed(st, who, 30.0, d) for d in ds], color=col, ls=ls,
                    label=f"{'オールマイト' if who == 'allmight' else '人'}・{'3 点' if st == 'film' else '両足'}・30 m")
    ax.axhline(1.0, color="k", lw=0.8); ax.text(0.06, 1.08, "人の骨の比のまま（k=1）", fontsize=9)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("止まる距離 d [m]（体の沈み＋床のへこみ）"); ax.set_ylabel("要る骨の強さ k（許容の何倍）")
    ax.set_title("10 階（30 m）から止まる：骨の強さと止まる距離の境界（平均の減速）"); ax.legend(fontsize=9); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "field" / "bangai16_hero_boundary.png")
    (OUTD / "hero_boundary_analytic.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "analytic":
    analytic()
