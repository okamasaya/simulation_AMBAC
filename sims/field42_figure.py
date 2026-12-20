"""段階 42 の図（docs/43）。 python sims/field42_figure.py"""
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
for r in json.loads((DATA / "field42" / "main.json").read_text(encoding="utf-8")):
    rows.setdefault(r["cfg"], []).append(r)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
for a in ax:
    a.set_axisbelow(True); a.tick_params(colors=INK2, labelsize=9); a.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color("#c2c2c2")

# (a) 道筋からの外れ（24 通りの最大）と時間（中央値）
pts = [("段階40", "段階 40", INK2, "s", (-12, 8)), ("2 周先＋両腕", "段階 41（制限なし）", INK2, "o", (8, 4)), ("振れ 5°", "段階 41・1 周の振れ 5° まで", INK2, "o", (-60, -16)),
       ("道筋 10°", "道筋 10° まで", ORANGE, "o", (8, 4)), ("道筋 5°", "道筋 5° まで", ORANGE, "o", (8, -12)), ("道筋 5°＋振れ 5°", "道筋 5°＋振れ 5°", ORANGE, "o", (8, 4)),
       ("道筋 3°", "道筋 3° まで（21/24）", ORANGE, "o", (8, 4))]
for c, lab, col, mk, off in pts:
    ok = [r for r in rows[c] if r["result"] == "OK"]; x = max(r["off"] for r in ok); t = np.median([r["t_ok"] for r in ok])
    ax[0].plot(x, t, mk, ms=9, color=col); ax[0].annotate(lab, (x, t), off, textcoords="offset points", fontsize=9, color=INK)
ax[0].set_xlim(0, 80); ax[0].set_ylim(0, 115); ax[0].set_xlabel("目標へまっすぐ回る道筋からの外れ（24 通りの最大）[°]"); ax[0].set_ylabel("届くまでの時間の中央値 [s]")
ax[0].set_title("(a) 道筋に上限を付けると、外れは上限の中に収まる（腕 2 本）", fontsize=11, loc="left", color=INK)

# (b) 目標の角度ごとの外れ
for c, lab, col, mk in (("振れ 5°", "段階 41・1 周の振れ 5° まで", INK2, "o"), ("道筋 5°", "段階 42・道筋 5° まで", ORANGE, "o")):
    rs = rows[c]; ax[1].plot([r["angle"] for r in rs], [r["off"] for r in rs], mk, ms=6, color=col, alpha=0.8, mew=0, label=lab)
ax[1].axhline(5, color=ORANGE, lw=1, ls="--"); ax[1].set_xlim(0, 185); ax[1].set_ylim(0, 60)
ax[1].set_xlabel("目標の角度 [°]"); ax[1].set_ylabel("道筋からの外れの最大 [°]"); ax[1].legend(frameon=False, fontsize=9, loc="upper left")
ax[1].set_title("(b) 1 周の振れの制限では、大きく回す目標ほど外れる", fontsize=11, loc="left", color=INK)
out = FIG / "field" / "field42_attitude_corridor.png"; fig.savefig(out, dpi=130); print(out)
