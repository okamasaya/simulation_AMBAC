"""段階 39 の図（docs/38）。 python sims/field39_figure.py [ja|en]"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DATA, FIG
from ambac.tank_brake import G, Strategy, make_params, simulate
from field39_tank_waist import wobj

D = DATA / "field39"
T = {
    "ja": dict(a="(a) 名目の体：速さ（上）と上半身の傾き（下、正が後ろ）", a_v="速さ [m/s]", a_p="φ [°]", a_x="時間 [s]",
               lab={"W0": "W0 受け身", "W1": "W1 固める", "W2": "W2 後ろへ傾ける", "W2L": "W2L 先回りして傾ける"},
               b="(b) 腰ごとの最良（訓練の体 20 の平均の距離）", b_y="止まる距離 [m]",
               c="(d) 新しい体 200（種 139）：距離と揺れ", c_x="止まる距離 [m]", c_y="止まった後の揺れ [°]",
               d="(c) 初めの運動エネルギーの行き先（確認の体の平均）", d_y="初めの運動エネルギーに対する割合",
               d_lab=["回生", "摩擦ブレーキの熱", "履帯の滑り", "ダンパー", "腰のサーボが吸った分", "腰のサーボが入れた分"],
               sup="段階 39：ブレーキ中の腰（戦車型＋人型の上半身）"),
    "en": dict(a="(a) Nominal body: speed (top) and upper-body lean (bottom, + = backward)", a_v="speed [m/s]",
               a_p="φ [deg]", a_x="time [s]",
               lab={"W0": "W0 passive", "W1": "W1 stiffen", "W2": "W2 lean back", "W2L": "W2L lean back early"},
               b="(b) Best shape per waist (mean over 20 training bodies)", b_y="stopping distance [m]",
               c="(d) 200 new bodies (seed 139): distance vs sway", c_x="stopping distance [m]", c_y="sway after stop [deg]",
               d="(c) Where the initial kinetic energy goes (confirmation mean)", d_y="fraction of initial kinetic energy",
               d_lab=["regeneration", "friction-brake heat", "track slip", "dampers", "absorbed by waist servo",
                      "put in by waist servo"],
               sup="Stage 39: the waist during braking (tracked robot + humanoid upper body)"),
}
COL = {"W0": "#7f7f7f", "W1": "#ff7f0e", "W2": "#1f77b4", "W2L": "#2ca02c"}


def main(lang="ja"):
    t = T[lang]
    if lang == "ja":
        plt.rcParams["font.family"] = ["IPAGothic", "DejaVu Sans"]
    m = json.load(open(D / "main.json")); c = json.load(open(D / "confirm.json"))
    ws = ["W0", "W1", c["W2star"]]
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(4, 2, hspace=0.85, wspace=0.25)
    av = fig.add_subplot(gs[0, 0]); ap = fig.add_subplot(gs[1, 0], sharex=av)
    for w in ws:
        b = m[w]["best"]
        st = Strategy("profile", a_p=b["a_p"] * G, T_on=b["T_on"], T_off=b["T_off"], waist=wobj(w))
        o = simulate(make_params(1), st, T=4.0)
        tt = o["t"]; v = np.gradient(o["x"][:, 0], tt)
        lab = f'{t["lab"][w]}（{b["a_p"]:.1f} g, {b["T_on"]:.2f}/{b["T_off"]:.2f} s）' if lang == "ja" else \
            f'{t["lab"][w]} ({b["a_p"]:.1f} g, {b["T_on"]:.2f}/{b["T_off"]:.2f} s)'
        av.plot(tt, v, color=COL[w], label=lab)
        ap.plot(tt, np.degrees(o["ph"][:, 0]), color=COL[w])
    av.set_ylabel(t["a_v"]); av.set_title(t["a"], fontsize=10); av.legend(fontsize=7.5)
    ap.set_ylabel(t["a_p"]); ap.set_xlabel(t["a_x"]); ap.axhspan(-2, 2, color="gray", alpha=0.15)
    # (b)
    b_ = fig.add_subplot(gs[0:2, 1])
    names = [w for w in ("W0", "W1", "W2", "W2L") if m[w]["best"]]
    vals = [m[w]["best"]["mean_x"] for w in names]
    b_.bar([t["lab"][w] for w in names], vals, color=[COL[w] for w in names])
    for i, w in enumerate(names):
        bb = m[w]["best"]
        b_.text(i, vals[i] + 0.02, f'{bb["mean_x"]:.2f} m\n{bb["a_p"]:.1f} g', ha="center", fontsize=8)
    b_.set_ylim(0, 1.5); b_.set_ylabel(t["b_y"]); b_.set_title(t["b"], fontsize=10); b_.tick_params(axis="x", labelsize=8)
    # (c)
    cc = fig.add_subplot(gs[2:4, 1])
    for w in ws:
        r = c[w]; ok = ~np.array(r["tipped"], bool)
        cc.scatter(np.array(r["stop_x"])[ok], np.array(r["sway"])[ok], s=10, alpha=0.6, color=COL[w], label=t["lab"][w])
    cc.axhline(2.0, color="k", ls="--", lw=0.8); cc.set_yscale("log")
    cc.set_xlabel(t["c_x"]); cc.set_ylabel(t["c_y"]); cc.set_title(t["c"], fontsize=10); cc.legend(fontsize=7.5)
    # (d)
    dd = fig.add_subplot(gs[2:4, 0])
    keys = ["E_regen", "E_brake", "E_slip", "DAMP", "W_waist_neg", "W_waist_pos"]
    cols = ["#1f77b4", "#ff7f0e", "#8c564b", "#9467bd", "#17becf", "#e377c2"]
    bottom = np.zeros(len(ws))
    for j, k in enumerate(keys):
        if k == "DAMP":
            v = np.array([np.nanmean(np.array(c[w]["E_susp"]) + np.array(c[w]["E_waist"])) for w in ws])
        else:
            v = np.array([np.nanmean(c[w][k]) for w in ws])
        dd.bar([t["lab"][w] for w in ws], v, bottom=bottom, color=cols[j], label=t["d_lab"][j])
        bottom += v
    dd.set_ylabel(t["d_y"]); dd.set_title(t["d"], fontsize=10); dd.legend(fontsize=7.5); dd.set_ylim(0, 1.35)
    fig.suptitle(t["sup"], fontsize=12)
    out = FIG / ("field39_tank_waist.png" if lang == "ja" else "field39_tank_waist_en.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ja")
