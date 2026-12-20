"""段階 40 の図（docs/41）。 python sims/field40_figure.py"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DATA, FIG

plt.rcParams["font.family"] = ["Yu Gothic", "Noto Sans CJK JP", "IPAexGothic", "DejaVu Sans"]
COL = {"space_arm1": "#257de0", "space_arm2": "#f47230"}; MK = {"space_arm1": "o", "space_arm2": "s"}
NAME = {"space_arm1": "腕 1 本（2 軸）", "space_arm2": "腕 2 本（4 軸）"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

d = json.loads((DATA / "field40" / "main.json").read_text(encoding="utf-8"))
runs = [r for r in d["runs"] if r["kind"] in ("main", "half_turn") and r["result"] == "OK"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
for a in ax:
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True); a.tick_params(colors=INK2, labelsize=9)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color("#c9c8c3")
for rb in COL:
    rs = [r for r in runs if r["robot"] == rb]
    for k, r in enumerate(x for x in rs if x["kind"] == "main"):
        ax[0].plot(r["error"], color=COL[rb], lw=1, alpha=0.5, label=NAME[rb] if k == 0 else None)
    ax[1].plot([r["angle"] for r in rs], [r["time"] for r in rs], MK[rb], color=COL[rb], ms=8, mec="white", mew=1, label=NAME[rb])
ax[0].set_yscale("log"); ax[0].axhline(0.5, color=INK2, lw=1, ls="--"); ax[0].text(0.3, 0.53, "目標の範囲 0.5°", fontsize=9, color=INK2, va="bottom")
ax[0].set(xlabel="腕を回した周の数", ylabel="残りの角度 [°]（対数）"); ax[0].set_title("(a) 1 周ごとに測って選び直す（目標 24 通り）", fontsize=11, color=INK, loc="left")
ax[1].set(xlabel="目標までの角度 [°]", ylabel="かかった時間 [s]", xlim=(0, 190)); ax[1].set_ylim(0); ax[1].set_title("(b) 大きく回すほど時間がかかる", fontsize=11, color=INK, loc="left")
ax[0].legend(frameon=False, fontsize=9, loc="upper right"); ax[1].legend(frameon=False, fontsize=9, loc="upper left")
axis = {(1, 0, 0): "右に傾く  +x", (-1, 0, 0): "左に傾く  −x", (0, 1, 0): "前に倒れる  +y", (0, -1, 0): "後ろに反る  −y", (0, 0, 1): "左を向く  +z", (0, 0, -1): "右を向く  −z"}
v = {tuple(r["axis"]): r["deg"] for r in d["reach"]}
y = np.arange(len(axis))[::-1]
ax[2].barh(y, [v[k] for k in axis], height=0.55, color=COL["space_arm2"])
for yi, k in zip(y, axis):
    ax[2].text(v[k] + 0.4, yi, f"{v[k]:.1f}°", va="center", fontsize=9, color=INK)
ax[2].set_yticks(y, list(axis.values())); ax[2].grid(axis="y", visible=False); ax[2].set(xlabel="腕の限界までに回せる角度 [°]", xlim=(0, 29))
ax[2].set_title("(c) 周回せずに直接回せる範囲（腕 2 本）", fontsize=11, color=INK, loc="left")
out = FIG / "field" / "field40_space_attitude.png"; fig.savefig(out, dpi=130); print(out)
