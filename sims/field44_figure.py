"""Field44 の図: 届いた後 60 秒保つ間の、目標からのずれ（B0 と K、目標 #6・0.5°/s）.

field44_attitude_hold.run と同じ走行をもう一度回して、動いた記録（0.05 秒ごと）からずれを描く。
実行: python field44_figure.py
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from common import FIG
from ambac import frames as F
from ambac.field import attitude as A
from ambac.field.attitude_hold import keep
import field40_space_attitude as f40
import field44_attitude_hold as f44

I = 6; D = np.degrees
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]


def series(cfg):
    P = f44.plans(); T = Rotation.random(f40.N_TARGET, random_state=40)[I]
    v = np.random.default_rng(I).normal(size=3); w0 = np.radians(0.5) * v / np.linalg.norm(v)
    for k, x in f44.DEFAULT.items():
        setattr(P["keeper"], k, x)
    pl = A.Plant(f44.ROBOT, P["corridor"].home, w0=w0); pl.rec_dt = 0.05; K = cfg.startswith("K")
    s = A.slew(P["corridor"], pl, T, max_cycles=400, keep=0.0 if K else f44.KEEP)
    if K:
        keep(P["keeper"], pl, T, f44.KEEP)
    Q = F.rot(np.array([q[3:7] for q in pl.rec])); t = np.arange(len(Q)) * pl.rec_dt
    win = (t >= s["t_ok"]) & (t <= s["t_ok"] + f44.KEEP)
    return t[win] - s["t_ok"], D((T.inv() * Q[win]).magnitude())


if __name__ == "__main__":
    data = {c: series(c) for c in (f44.CFGS[0], f44.CFGS[2])}
    fig, ax = plt.subplots(figsize=(9, 4.0), dpi=130)
    col = {f44.CFGS[0]: "#2a78d6", f44.CFGS[2]: "#d4572a"}
    for c, (t, d) in data.items():
        ax.plot(t, d, lw=1.6, color=col[c], label=f"{c}（最大 {d.max():.1f}°・1° 以内 {np.mean(d <= 1) * 100:.0f}%）")
    ax.axhline(0.5, color="#888", lw=0.8, ls="--"); ax.text(60.5, 0.5, "合格の線 0.5°", va="center", fontsize=8, color="#555")
    ax.set_xlim(0, 60); ax.set_ylim(0, None); ax.set_xlabel("届いてからの時間 [s]"); ax.set_ylabel("目標からのずれ [°]")
    ax.set_title(f"始めに 0.5°/s で回っているとき、届いた後に向きを保つ（腕 2 本、目標 #{I}）", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "field" / "field44_attitude_hold.png"); print(FIG / "field" / "field44_attitude_hold.png")
    json.dump({c: dict(max=float(d.max()), in1=float(np.mean(d <= 1))) for c, (t, d) in data.items()}, open(f44.OUT / "figure.json", "w", encoding="utf-8"), ensure_ascii=False)
