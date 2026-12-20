"""段階 41 の図（docs/42）。 python sims/field41_figure.py"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DATA, FIG

plt.rcParams["font.family"] = ["Yu Gothic", "DejaVu Sans"]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
rows = {}
for r in json.loads((DATA / "field41" / "main.json").read_text(encoding="utf-8")):
    if not r.get("w0") and r["result"] == "OK":
        rows.setdefault((r["robot"], r["cfg"]), []).append(r)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
for a in ax:
    a.set_axisbelow(True); a.tick_params(colors=INK2, labelsize=9); a.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color("#c2c2c2")

name = {"段階40": "段階 40 の計画", "時間で選ぶ": "時間で選ぶ（21/24 だけ到達）", "2 周先": "2 周先を読む", "2 周先＋両腕": "2 周先＋両腕を同時に"}
bars = [("space_arm1", c) for c in ("段階40", "時間で選ぶ", "2 周先")] + [("space_arm2", c) for c in ("段階40", "2 周先", "2 周先＋両腕")]
y = np.array([7, 6, 5, 3, 2, 1]); rng = np.random.default_rng(0)
for yi, k in zip(y, bars):
    t = np.array([r["t_ok"] for r in rows[k]]); c = BLUE if k[0] == "space_arm1" else ORANGE
    ax[0].plot(t, yi + rng.uniform(-0.16, 0.16, len(t)), "o", ms=5, color=c, alpha=0.35, mew=0)
    ax[0].plot([np.median(t)] * 2, [yi - 0.3, yi + 0.3], color=INK, lw=2); ax[0].text(np.median(t), yi + 0.33, f"{np.median(t):.0f} s", ha="center", va="bottom", fontsize=9, color=INK)
ax[0].set_yticks(y, [name[k[1]] for k in bars]); ax[0].set_ylim(0.4, 8.2); ax[0].set_xlim(0); ax[0].grid(axis="y", visible=False)
ax[0].text(0.99, 7.75 / 8.2, "腕 1 本", transform=ax[0].transAxes, ha="right", fontsize=10, color=INK); ax[0].text(0.99, 3.55 / 8.2, "腕 2 本", transform=ax[0].transAxes, ha="right", fontsize=10, color=INK)
ax[0].set_xlabel("目標に届くまでの時間 [s]"); ax[0].set_title("(a) 同じ 24 通りの目標での時間（線は中央値）", fontsize=11, loc="left", color=INK)

for c, lab, dx, dy in (("段階40", "段階 40", 8, 4), ("2 周先＋両腕", "制限なし", 8, 4), ("振れ 10°", "10° まで", 8, 4), ("振れ 5°", "5° まで", 8, 4), ("振れ 3°", "3° まで", 8, 4)):
    rs = rows[("space_arm2", c)]; x = max(max(r["swing"]) for r in rs); t = np.median([r["t_ok"] for r in rs])
    ax[1].plot(x, t, "o" if c != "段階40" else "s", ms=9, color=ORANGE if c != "段階40" else INK2); ax[1].annotate(lab, (x, t), (dx, dy), textcoords="offset points", fontsize=9, color=INK)
ax[1].set_xlim(0, 30); ax[1].set_ylim(0, 150); ax[1].set_xlabel("周の途中の振れの最大 [°]（実際に動いた記録）"); ax[1].set_ylabel("届くまでの時間の中央値 [s]")
ax[1].set_title("(b) 振れを抑えると遅くなる（腕 2 本）", fontsize=11, loc="left", color=INK)
out = FIG / "field" / "field41_attitude_plan.png"; fig.savefig(out, dpi=130); print(out)
