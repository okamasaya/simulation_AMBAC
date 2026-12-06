"""段階 38 の図（docs/37）。 python sims/field38_figure.py [ja|en]"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DATA, FIG
from ambac.tank_brake import G, Strategy, make_params, simulate

D = DATA / "field38"
LOW = dict(w_z=0.05, l_u=0.10, k_w=3000.0)

T = {
    "ja": dict(
        a="(a) 名目の体：速さ（上）と上半身の前傾（下）", a_v="速さ [m/s]", a_p="上半身の傾き φ [°]（負が前倒れ）", a_x="時間 [s]",
        lab={"A": "A 急ブレーキ（転倒）", "B": "B 一定 0.5 g（カックン）", "C": "C ゆっくり逆加速 0.3 g",
             "D": "D 最適：0.35 g ＋ 抜き 1.05 s"},
        b="(b) 減速の形の格子 1755 通り（名目の体）", b_x="止まる距離 [m]", b_y="止まった後の揺れ [°]",
        b_ok="制約を満たす", b_ng="腰・cop・転倒で外れ", b_lim="揺れの上限 2°",
        c="(c) 初めの運動エネルギーの行き先（名目）", c_y="初めの運動エネルギーに対する割合",
        c_lab=["回生（電気へ）", "摩擦ブレーキの熱", "履帯の滑りの熱", "足回り・腰のダンパー"],
        c_x={"A_low": "A 低い車体", "B": "B", "C": "C", "D": "D 最適"},
        d="(d) 新しい体 200（種 138）：距離と揺れ", d_x="止まる距離 [m]", d_y="止まった後の揺れ [°]",
        sup="段階 38：戦車型（人型の上半身つき）の自然な止まり方"),
    "en": dict(
        a="(a) Nominal body: speed (top) and upper-body lean (bottom)", a_v="speed [m/s]", a_p="upper-body lean φ [deg] (neg = forward)",
        a_x="time [s]",
        lab={"A": "A hard brake (tips over)", "B": "B constant 0.5 g (jerky stop)", "C": "C gentle reverse thrust 0.3 g",
             "D": "D optimum: 0.35 g + 1.05 s release"},
        b="(b) 1755 deceleration shapes (nominal body)", b_x="stopping distance [m]", b_y="sway after stop [deg]",
        b_ok="meets constraints", b_ng="fails waist / CoP / tip", b_lim="sway limit 2 deg",
        c="(c) Where the initial kinetic energy goes (nominal)", c_y="fraction of initial kinetic energy",
        c_lab=["regeneration", "friction-brake heat", "track-slip heat", "suspension + waist dampers"],
        c_x={"A_low": "A low hull", "B": "B", "C": "C", "D": "D optimum"},
        d="(d) 200 new bodies (seed 138): distance vs sway", d_x="stopping distance [m]", d_y="sway after stop [deg]",
        sup="Stage 38: natural braking of a tracked robot with a humanoid upper body"),
}
COL = {"A": "#d62728", "B": "#ff7f0e", "C": "#2ca02c", "D": "#1f77b4"}


def main(lang="ja"):
    t = T[lang]
    if lang == "ja":
        plt.rcParams["font.family"] = ["Noto Sans CJK JP", "IPAGothic", "DejaVu Sans"]
    m = json.load(open(D / "main.json"))
    dopt = m["D_opt"] or json.load(open(D / "select2.json"))["D_opt"]
    cf = json.load(open(D / "confirm.json"))
    S = {"A": Strategy("brake"), "B": Strategy("brake", level=0.5 * G),
         "C": Strategy("profile", a_p=0.3 * G, T_on=0.5, T_off=0.5, blend=False),
         "D": Strategy("profile", a_p=dopt["a_p"] * G, T_on=dopt["T_on"], T_off=dopt["T_off"])}
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(4, 2, hspace=0.85, wspace=0.25)
    av = fig.add_subplot(gs[0, 0]); ap = fig.add_subplot(gs[1, 0], sharex=av)
    for k, st in S.items():
        o = simulate(make_params(1), st, T=4.0)
        tt = o["t"]; x = o["x"][:, 0]
        v = np.gradient(x, tt)
        end = len(tt)
        if o["tipped"][0]:
            end = int(np.argmax(np.abs(o["th"][:, 0]) > np.radians(20)))
        av.plot(tt[:end], v[:end], color=COL[k], label=t["lab"][k])
        ap.plot(tt[:end], np.degrees(o["ph"][:end, 0]), color=COL[k])
        if np.isfinite(o["stop_t"][0]) and not o["tipped"][0]:
            ap.axvline(o["stop_t"][0], color=COL[k], ls=":", lw=0.8)
    av.set_ylabel(t["a_v"]); av.set_title(t["a"], fontsize=10); av.legend(fontsize=7.5)
    ap.set_ylabel(t["a_p"]); ap.set_xlabel(t["a_x"]); ap.axhspan(-2, 2, color="gray", alpha=0.15)
    # (b)
    b = fig.add_subplot(gs[0:2, 1]); g = m["grid_tall"]
    x = np.array(g["stop_x"], float); sw = np.array(g["sway"], float)
    hard = (~np.array(g["tipped"], bool)) & (np.array(g["tw_max"]) <= 120) & (np.array(g["cop_max"]) <= 0.9)
    b.scatter(x[hard], sw[hard], s=6, color="#7f7f7f", alpha=0.5, label=t["b_ok"] + "（揺れ以外）" if lang == "ja" else t["b_ok"] + " (except sway)")
    b.scatter(x[~hard], sw[~hard], s=6, color="#d62728", alpha=0.4, marker="x", label=t["b_ng"])
    b.axhline(2.0, color="k", ls="--", lw=0.8, label=t["b_lim"])
    base = m["base_tall"]
    for k in ("B", "C"):
        b.scatter(base[k]["stop_x"], base[k]["sway"], s=80, color=COL[k], edgecolor="k", zorder=5, label=t["lab"][k])
    nd = cf["nominal_D"]
    b.scatter(nd["stop_x"], nd["sway"], s=120, marker="*", color=COL["D"], edgecolor="k", zorder=6, label=t["lab"]["D"])
    b.set_yscale("log"); b.set_xlim(0.8, 3.2); b.set_xlabel(t["b_x"]); b.set_ylabel(t["b_y"])
    b.set_title(t["b"], fontsize=10); b.legend(fontsize=7.5, loc="lower left")
    # (c)
    c = fig.add_subplot(gs[2:4, 0])
    rows = {"A_low": cf["low_A"], "B": base["B"], "C": base["C"], "D": cf["nominal_D"]}
    keys = list(rows)
    vals = np.array([[np.ravel(rows[k][e])[0] for e in ("E_regen", "E_brake", "E_slip")] +
                     [np.ravel(rows[k]["E_susp"])[0] + np.ravel(rows[k]["E_waist"])[0]] for k in keys])
    bottom = np.zeros(len(keys)); cc = ["#1f77b4", "#ff7f0e", "#8c564b", "#9467bd"]
    for j in range(4):
        c.bar([t["c_x"][k] for k in keys], vals[:, j], bottom=bottom, color=cc[j], label=t["c_lab"][j])
        bottom += vals[:, j]
    c.set_ylabel(t["c_y"]); c.set_title(t["c"], fontsize=10); c.legend(fontsize=7.5); c.set_ylim(0, 1.25)
    # (d)
    d = fig.add_subplot(gs[2:4, 1])
    for k in ("B", "C", "D"):
        r = cf[k]; ok = ~np.array(r["tipped"], bool)
        d.scatter(np.array(r["stop_x"])[ok], np.array(r["sway"])[ok], s=10, color=COL[k], alpha=0.6, label=t["lab"][k])
    d.axhline(2.0, color="k", ls="--", lw=0.8); d.set_yscale("log")
    d.set_xlabel(t["d_x"]); d.set_ylabel(t["d_y"]); d.set_title(t["d"], fontsize=10); d.legend(fontsize=7.5)
    fig.suptitle(t["sup"], fontsize=12)
    out = FIG / ("field38_tank_brake.png" if lang == "ja" else "field38_tank_brake_en.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ja")
