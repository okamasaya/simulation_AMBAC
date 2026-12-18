"""番外編 16 の 2: 段階 35 の龍騎の踏み込み（足を開いた深いしゃがみ）を、そのまま動かして絵にする（docs/39）.

ユーザーの依頼（2026-12-12）: 「龍騎については前にやったのをそのまま使うで良いかと思います。腕は無視で良いです。
腰を落として足首などの動き方や負荷について、重心の動き方などを追いたいです。」
段階 35（sims/field35_poses.py、docs/28）の名目の個体・人の膝（H）・靭帯なし・底 0.33 m（段階 35 で動力学の一番深い成功）を、
field33_squat.execute_squat(record="geom")（絵のための形と関節のトルクだけを足す。計算の結果は変えない）で動かす。
体は段階 35 のロボットの下半身（腕なし。トルクの上限はどの関節も 250 N·m）。

出力: figures/field/bangai16_ryuki.gif・.mp4・.png、data/bangai16/ryuki.json（時系列の要約）
実行: python bangai16_ryuki_viz.py（段階 35 を記録した MuJoCo 4.0.1 で。4.1.0 でも動くが数値が少し違う。F225）
"""
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import Circle, Polygon

import field33_squat as S
import field35_poses as F
from common import DATA, FIG

OUTD = DATA / "bangai16"
OUTD.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
Z_B = 0.33
EVERY = 5            # 記録は 0.01 s ごと。絵は 0.05 s ごと


def draw(ax, geoms, h, v):
    """h, v = 横軸・縦軸に使う世界の軸（0=x 前, 1=y 左, 2=z 上）。奥の軸の深さで描く順を決める."""
    dpt = 3 - h - v
    order = sorted(range(len(geoms)), key=lambda i: geoms[i][2][dpt] * (1 if h == 1 else -1))
    for i in order:
        gt, sz, pos, mat = geoms[i]
        p = np.array(pos); R = np.array(mat).reshape(3, 3)
        col = (0.80, 0.80, 0.84) if p[1] >= 0 else (0.66, 0.66, 0.72)    # 左（+y）を明るく
        if gt == 3:
            a = R[:, 2] * sz[1]
            ax.plot([p[h] - a[h], p[h] + a[h]], [p[v] - a[v], p[v] + a[v]], color=col, lw=max(2.0, sz[0] * 240),
                    solid_capstyle="round", zorder=2)
        elif gt == 6:
            corners = []
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz_ in (-1, 1):
                        c = p + R @ (np.array([sx, sy, sz_]) * np.array(sz))
                        corners.append((c[h], c[v]))
            pts = np.array(corners)
            # 凸包（8 隅の投影）
            from scipy.spatial import ConvexHull
            hull = ConvexHull(pts)
            ax.add_patch(Polygon(pts[hull.vertices], closed=True, color=col, zorder=2, ec=(0.4, 0.4, 0.45), lw=0.5))
        elif gt == 2:
            ax.add_patch(Circle((p[h], p[v]), sz[0], color=col, zorder=2))


def main():
    c = F.cfg("H"); sq = S.sq_def(**{**F.RYUKI, "z_b": Z_B}); P = S.plan_squat(c, sq)
    o = S.execute_squat(c, sq, P, record="geom", K=F.K_SEL)
    r = o["rec"]
    t = np.array(r["t"]); com = np.array(r["com"]); cop = np.array(r["cop"])
    act = r["act"]; q = r["q"]
    tau = {j: np.array([a[j][0] for a in act]) for j in act[0]}
    lim = act[0]["knL"][1]
    print(f"ok={o['ok']} fell={o['fell']} knee_peak={o['knee_peak']:.1f} ank_peak={o['ank_peak']:.1f} toe_peak={o['toe_peak']:.1f} "
          f"slip={o['slip'] * 100:.2f} cm  t_bot={P['t_bot']}  com z {com[0, 2]:.3f} -> {com[:, 2].min():.3f}")
    summ = dict(z_b=Z_B, ok=o["ok"], knee_peak=o["knee_peak"], ank_peak=o["ank_peak"], toe_peak=o["toe_peak"], slip=o["slip"],
                knee_run_max=o["knee_run_max"], t_bot=list(P["t_bot"]), limit=lim, mujoco=mujoco.__version__,
                com_z=[float(com[0, 2]), float(com[:, 2].min())],
                peak={j: float(np.abs(v).max()) for j, v in tau.items()},
                ankle_angle_range={j: [float(min(x[j] for x in q)), float(max(x[j] for x in q))] for j in ("apL", "arL", "ayL", "tpL")},
                com_minus_cop_x_max=float(np.nanmax(np.abs(com[:, 0] - cop[:, 0]))))
    (OUTD / "ryuki.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        idx = list(range(0, len(t), EVERY))
        for n, i in enumerate(idx):
            fig = plt.figure(figsize=(14, 6.2), dpi=90)
            gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.35])
            a1 = fig.add_subplot(gs[:, 0]); a2 = fig.add_subplot(gs[:, 1]); a3 = fig.add_subplot(gs[0, 2]); a4 = fig.add_subplot(gs[1, 2])
            for ax, (h, v), ttl in ((a1, (1, 2), "正面（左右の足の開き）"), (a2, (0, 2), "横（前は右）")):
                draw(ax, r["geoms"][i], h, v)
                ax.axhspan(-0.1, 0.0, color=(0.55, 0.55, 0.6), zorder=0)
                cc = com[i]
                ax.add_patch(Circle((cc[h] if h != 1 else cc[1], cc[2]), 0.025, color="k", zorder=5))
                if np.isfinite(cop[i]).all():
                    cp = cop[i][0] if h == 0 else cop[i][1]
                    ax.plot([cp], [0.0], marker="^", ms=11, color=(0.9, 0.3, 0.2), zorder=6)
                    ax.plot([cc[h], cc[h]], [0.0, cc[2]], ls=":", color="k", lw=1, zorder=4)
                xc = 0.0 if h == 1 else float(np.nanmean(com[:, 0]))
                ax.set_xlim(xc - 0.6, xc + 0.6); ax.set_ylim(-0.05, 1.45); ax.set_aspect("equal"); ax.axis("off")
                ax.set_title(ttl, fontsize=12)
            a1.text(0.02, 0.02, "● 重心　▲ 足裏の圧の中心", transform=a1.transAxes, fontsize=10)
            qq = q[i]
            a2.text(0.02, 0.98, f"t = {t[i]:.2f} s\n膝 {qq['knL']:.0f}°　足首（前後）{qq['apL']:.0f}°\n足首（内外）{qq['arL']:.0f}°　足指 {qq['tpL']:.0f}°\n"
                                 f"重心の高さ {com[i, 2]:.2f} m", transform=a2.transAxes, va="top", fontsize=10)
            for j, nm, col in (("knL", "膝", "C3"), ("hpL", "股関節（前後）", "C0"), ("hrL", "股関節（開き）", "C2"),
                               ("apL", "足首（前後）", "C1"), ("arL", "足首（内外）", "C4")):
                a3.plot(t, np.abs(tau[j]) / lim, color=col, lw=1.4, label=nm)
            a3.axhline(1.0, color="r", lw=0.8, ls="--"); a3.axvline(t[i], color="k", lw=0.8)
            a3.set_ylim(0, 1.1); a3.set_ylabel("トルク / 上限（左脚）"); a3.legend(fontsize=8, ncol=3, loc="upper left")
            a3.axvspan(*P["t_bot"], color="0.9", zorder=0)
            a4.plot(t, com[:, 2], color="k", lw=1.4, label="重心の高さ [m]")
            a4b = a4.twinx()
            a4b.plot(t, 100 * (com[:, 0] - cop[:, 0]), color="C1", lw=1.2, label="重心 − 圧の中心（前後）[cm]")
            a4b.set_ylim(-8, 8); a4b.set_ylabel("前後のずれ [cm]", color="C1")
            a4.axvline(t[i], color="k", lw=0.8); a4.axvspan(*P["t_bot"], color="0.9", zorder=0)
            a4.set_xlabel("時間 [s]（灰色＝底で止まっている間）"); a4.set_ylabel("重心の高さ [m]")
            fig.suptitle(f"段階 35 の龍騎の踏み込み（ロボットの下半身・人の膝・底 {Z_B} m、そのまま再実行）　判定：{'成功' if o['ok'] else '失敗'}",
                         fontsize=13)
            fig.tight_layout()
            fig.savefig(Path(td) / f"f_{n:03d}.png"); plt.close(fig)
        mp4 = FIG / "field" / "bangai16_ryuki.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "12", "-i", str(Path(td) / "f_%03d.png"),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", str(mp4)], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf",
                        "fps=12,scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse",
                        str(FIG / "field" / "bangai16_ryuki.gif")], check=True)
        k = int(np.searchsorted(t[idx], 0.5 * (P["t_bot"][0] + P["t_bot"][1])))
        subprocess.run(["cp", str(Path(td) / f"f_{k:03d}.png"), str(FIG / "field" / "bangai16_ryuki.png")], check=True)


if __name__ == "__main__":
    main()
