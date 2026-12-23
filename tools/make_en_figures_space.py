"""English figures for dev.to article 16 (attitude control in space, docs/43, 45, 46).

  python tools/make_en_figures_space.py tradeoff   from data/field42 and data/field45 (nothing is re-run)
  python tools/make_en_figures_space.py hold       re-runs target #6 of stage 44 twice (a few minutes) and compares
                                                   the result with data/field44/figure.json before saving
Saved to images/ambac/space_attitude_<name>_en.png.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "")      # nothing is rendered; the default of sims/ (osmesa) does not exist on Windows
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sims"), str(ROOT / "src")]
IMG = ROOT / "images" / "ambac"
BLUE, ORANGE, GREEN, INK, INK2, GRID = "#257de0", "#f47230", "#008f6b", "#191919", "#666666", "#e7e7e7"
plt.rcParams["font.family"] = ["DejaVu Sans"]


def style(a):
    a.set_axisbelow(True); a.grid(color=GRID, lw=0.8); a.tick_params(colors=INK2, labelsize=9); a.spines[["top", "right"]].set_visible(False)


def rows(name):
    out = {}
    for r in json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8")):
        out.setdefault(r["cfg"], []).append(r)
    return out


def tradeoff():
    a42, a45 = rows("field42/main"), rows("field45/maink"); fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.9), constrained_layout=True)
    pts = [(a42["段階40"], "one arm at a time", INK2, "s", (-8, 9), "right"), (a42["2 周先＋両腕"], "both arms, no limit", INK2, "o", (-9, -14), "center"),
           (a42["振れ 5°"], "both arms, swing ≤ 5° per loop", INK2, "o", (0, -16), "center"), (a42["道筋 10°"], "off-path ≤ 10°", ORANGE, "o", (9, -3), "left"),
           (a42["道筋 5°"], "off-path ≤ 5°", ORANGE, "o", (9, 0), "left"), (a42["道筋 3°"], "off-path ≤ 3° (21/24 arrived)", ORANGE, "o", (9, -3), "left"),
           (a45["KC"], "≤ 5°, optimised loops", GREEN, "D", (9, -2), "left"), (a45["KCe"], "≤ 5°, + elbow", GREEN, "D", (-5, -18), "left")]
    for rs, lab, col, mk, off, ha in pts:
        ok = [r for r in rs if r["result"] == "OK"]; x, t = max(r["off"] for r in ok), np.median([r["t_ok"] for r in ok])
        ax[0].plot(x, t, mk, ms=9, color=col); ax[0].annotate(lab, (x, t), off, textcoords="offset points", fontsize=9, color=INK, ha=ha)
    ax[0].set_xlim(0, 80); ax[0].set_ylim(0, 115); ax[0].set_xlabel("largest deviation from the direct path, 24 targets [deg]"); ax[0].set_ylabel("median time to arrive [s]")
    ax[0].set_title("(a) Limiting the path costs time; better loops win part of it back", fontsize=11, loc="left", color=INK)
    for rs, lab, col in ((a42["振れ 5°"], "swing ≤ 5° per loop", INK2), (a42["道筋 5°"], "off-path ≤ 5°", ORANGE)):
        ax[1].plot([r["angle"] for r in rs], [r["off"] for r in rs], "o", ms=6, color=col, alpha=0.8, mew=0, label=lab)
    ax[1].axhline(5, color=ORANGE, lw=1, ls="--"); ax[1].set_xlim(0, 185); ax[1].set_ylim(0, 60); ax[1].legend(frameon=False, fontsize=9, loc="upper left")
    ax[1].set_xlabel("target angle [deg]"); ax[1].set_ylabel("largest deviation from the direct path [deg]")
    ax[1].set_title("(b) A per-loop limit does not keep the whole turn on the path", fontsize=11, loc="left", color=INK)
    for a in ax:
        style(a)
    out = IMG / "space_attitude_tradeoff_en.png"; fig.savefig(out, dpi=130); print(out)


def run(cfg):
    import field44_figure as f; import field44_attitude_hold as f44
    return f.series(f44.CFGS[cfg])


def hold():
    import field44_attitude_hold as f44
    want = json.loads((ROOT / "data/field44/figure.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(2) as ex:
        got = list(ex.map(run, (0, 2)))
    fig, ax = plt.subplots(figsize=(9, 4.0), dpi=130)
    for cfg, lab, col, (t, d) in zip((0, 2), ("looks only at the end of each loop", "also predicts the swing inside the loop"), (BLUE, ORANGE), got):
        w = want[f44.CFGS[cfg]]; assert abs(d.max() - w["max"]) < 1e-3 and abs(np.mean(d <= 1) - w["in1"]) < 1e-3, (cfg, d.max(), w)
        ax.plot(t, d, lw=1.6, color=col, label=f"{lab} (max {d.max():.1f}°, within 1° {np.mean(d <= 1) * 100:.0f}% of the time)")
    ax.axhline(0.5, color="#888", lw=0.8, ls="--"); ax.text(60.5, 0.5, "0.5° line", va="center", fontsize=8, color="#555")
    ax.set_xlim(0, 60); ax.set_ylim(0, None); ax.set_xlabel("time since arrival [s]"); ax.set_ylabel("deviation from the target [deg]")
    ax.set_title("Holding a target while the leftover momentum keeps pushing (0.5°/s, two arms, target #6)", fontsize=10); style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout(); out = IMG / "space_attitude_hold_en.png"; fig.savefig(out); print(out)


if __name__ == "__main__":
    for n in sys.argv[1:] or ("tradeoff", "hold"):
        {"tradeoff": tradeoff, "hold": hold}[n]()
