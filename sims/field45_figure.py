"""Field45 の図: 1 周の形（円錐と自由な形の輪）と、24 通りの目標に届くまでの時間（A・B・E）.

左: 胴体をヨー（機体の z 軸まわり）に回す向きで、一番速い円錐と、最適化した自由な形の輪（腕 0 の旋回と俯仰の角度）
右: 目標の角度ごとの、届くまでの時間（data/field45/main.json）
実行: python field45_figure.py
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
from ambac.field.attitude import duration
from ambac.field.attitude_shapes import LimbBody, ShapePlanner, fourier_path
import field45_arm_shapes as f45

D = np.degrees; R = np.radians
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
COL = {"A": "#257de0", "B": "#f47230", "E": "#00b894"}
AXIS = (0.0, 0.0, 1.0)


def shapes():
    """ヨーへ回す一番速い円錐（候補の表から）と、自由な形の輪（肘なし・肘あり）の関節の経路と速さ"""
    out = {}; T = Rotation.from_rotvec(R(60) * np.array(AXIS))
    loops = json.loads((f45.OUT / "loops.json").read_text(encoding="utf-8"))
    for robot, key in (("space_arm2", "B"), ("space_arm2_elbow", "E")):
        b = LimbBody(robot); S = ShapePlanner(b, pairs=False, n_random=0)
        speed = lambda q: D((R(60) - (b.turn(q).inv() * T).magnitude()) / duration(q, 3.0, 0.3))
        if key == "B":
            v = [(-1 if m[0] is None else speed(S.path(m))) for m in S.moves]; m = S.moves[int(np.argmax(v))]
            out["A"] = (S.path(m), max(v))
        x = next(r["x"] for r in loops if r["robot"] == robot and np.allclose(r["d"], AXIS))
        p = fourier_path(S.home[:b.per_arm], (1, f45.NJ[robot]), x); q = np.tile(S.home, (len(p), 1)); q[:, :b.per_arm] = p
        out[key] = (q, speed(q))
    return out


if __name__ == "__main__":
    sh = shapes(); res = json.loads((f45.OUT / "main.json").read_text(encoding="utf-8"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=130, gridspec_kw=dict(width_ratios=[1, 1.25]))
    lab = {"A": "円錐", "B": "自由な形（肘なし）", "E": "自由な形（肘あり。肘の角度は省略）"}
    for k, (q, v) in sh.items():
        a1.plot(D(q[:, 0]), D(q[:, 1]), color=COL[k], lw=2, label=f"{lab[k]}　{v:.2f}°/s")
    a1.plot(D(sh["A"][0][0, 0]), D(sh["A"][0][0, 1]), "o", color="#191919", ms=6, zorder=5); a1.annotate("休みの姿勢", (D(sh["A"][0][0, 0]), D(sh["A"][0][0, 1])), xytext=(8, 8), textcoords="offset points", fontsize=8, color="#666")
    a1.set_xlabel("右腕の旋回の角度 [°]"); a1.set_ylabel("右腕の俯仰の角度 [°]"); a1.set_title("胴体をヨーに回す 1 周（腕 1 本）", fontsize=10)
    a1.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    for cfg in ("A", "B", "E"):
        rs = [r for r in res if r["cfg"] == cfg and r["result"] == "OK"]
        a2.scatter([r["angle"] for r in rs], [r["t_ok"] for r in rs], s=46, color=COL[cfg], edgecolor="white", linewidth=1.5, zorder=3,
                   label=f"{f45.NAMES[cfg]}　中央 {np.median([r['t_ok'] for r in rs]):.1f} s")
    a2.set_xlabel("目標の角度 [°]"); a2.set_ylabel("届くまでの時間 [s]"); a2.set_ylim(0, None); a2.set_title("24 通りの目標（腕 2 本、2 周先＋両腕）", fontsize=10)
    a2.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    for a in (a1, a2):
        a.grid(alpha=0.25, lw=0.6); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); f = FIG / "field" / "field45_arm_shapes.png"; fig.savefig(f); print(f)
    json.dump({k: float(v) for k, (q, v) in sh.items()}, open(f45.OUT / "figure.json", "w", encoding="utf-8"))
