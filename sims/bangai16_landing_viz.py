"""番外編 16 の 3: 番外編 15（ヒーロー着地）を、そのまま動かして絵にする（docs/39）.

ユーザーの依頼（2026-12-12）: 「オールマイトのヒーロー着地は以前のをそのまま使ってみて欲しいです、無事に動作していたのかを検証するためにやりたいです。」
番外編 15 の run() を変えずに呼び、trace="geom"（絵のための形だけを足す。計算の結果は変えない）で、接地からの体の形・重心・部位ごとの負荷を取り出す。
落下中は計算していない（番外編 15 は接地の瞬間の速さ √(2gh) から始める）ので、落下の部分は接地の姿勢を放物運動で上へずらした絵。

場面:
  人・両足・1 m（番外編 15 で成功） / 人・3 点（膝＋拳、film）・1 m（失敗） / オールマイト（220 cm・255 kg、人の骨の比、筋力 ×1）・3 点・30 m（10 階）
出力: figures/field/bangai16_landing.gif・.mp4、data/bangai16/landing_frames.json（要約だけ）
実行: python bangai16_landing_viz.py（番外編 15 を記録した MuJoCo 4.0.1 で。4.1.0 では solmix が読めない。F224）
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

import bangai15_hero_landing as B
from common import DATA, FIG

OUTD = DATA / "bangai16"
OUTD.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "IPAexGothic", "WenQuanYi Zen Hei", "DejaVu Sans"]

CASES = [
    dict(label="人・両足・1 m", style="two", h=1.0, kw={}),
    dict(label="人・3 点（膝＋拳）・1 m", style="film", h=1.0, kw={}),
    dict(label="オールマイト・3 点・30 m（10 階）", style="film", h=30.0,
         kw=dict(s=B.AM_S, mass=B.AM_M, tau_mul=1.0, extra=dict(bone="human", f=1.0, ground="rigid", bone_scale=True))),
]
N_FALL = 14          # 落下の絵の枚数
T_SHOW = 0.20        # 接地から見せる時間 [s]
DT_FRAME = 0.004     # 1 枚の時間（接地のあと）。trace は 10 歩ごと


def simulate(c):
    r = B.run(c["style"], c["h"], pert=B.individual(0), vx=B.VX.get(c["style"], 0.0), trace="geom", **c["kw"])
    s = c["kw"].get("s", 1.0)
    tol = {p: B.TOL[p] * s ** 2 for p in B.PARTS}
    return r, tol


def color_of(x):
    """負荷 / 許容値: 0〜0.5 緑、〜1 黄、1 超えは赤."""
    if x < 0.5:
        return (0.30, 0.75, 0.45)
    if x < 1.0:
        return (0.95, 0.75, 0.20)
    return (0.90, 0.25, 0.22)


PART_OF_GEOM = {"ankle": ("shank", "foot"), "knee": ("thigh", "shank"), "lumbar": ("trunk", "pelvis"), "wrist": ("farm", "hand")}


def draw_body(ax, geoms, dz=0.0, col=(0.85, 0.85, 0.88)):
    for gt, r, hl, sz, pos, mat in geoms:
        p = np.array(pos); R = np.array(mat).reshape(3, 3)
        x, z = p[0], p[2] + dz
        if gt == 3:      # capsule
            a = R[:, 2] * hl
            ax.plot([x - a[0], x + a[0]], [z - a[2], z + a[2]], color=col, lw=max(2.0, r * 260), solid_capstyle="round", zorder=2)
        elif gt == 2:    # sphere
            ax.add_patch(Circle((x, z), r, color=col, zorder=2))
        elif gt == 6:    # box（x-z の面に投影した 4 隅）
            ex, ez = R[:, 0] * r, R[:, 2] * sz
            pts = [(x + sx * ex[0] + sz_ * ez[0], z + sx * ex[2] + sz_ * ez[2]) for sx, sz_ in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            ax.add_patch(Polygon(pts, closed=True, color=col, zorder=2))


def frames_for(c, r, tol):
    tr = r["trace"]
    v0 = np.sqrt(2 * B.G * c["h"])
    out = []
    t_fall = v0 / B.G
    for k in range(N_FALL):           # 落下（最後の部分を、時間を縮めて）
        u = k / N_FALL
        t_left = t_fall * (1 - u)
        dz = v0 * t_left - 0.5 * B.G * t_left ** 2
        out.append(dict(kind="fall", dz=dz, geoms=tr[0]["geoms"], t=-t_left, v=B.G * (t_fall - t_left), load=None, com=tr[0]["com"]))
    step = max(1, int(round(DT_FRAME / (tr[1]["t"] - tr[0]["t"])))) if len(tr) > 1 else 1
    worst = {p: 0.0 for p in B.PARTS}
    for row in tr[::step]:
        if row["t"] > T_SHOW:
            break
        ld = {p: row["load"].get(p, 0.0) / tol[p] for p in B.PARTS}
        for p in B.PARTS:
            worst[p] = max(worst[p], ld[p])
        out.append(dict(kind="land", dz=0.0, geoms=row["geoms"], t=row["t"], v=None, load=ld, worst=dict(worst), com=row["com"]))
    return out


def render(all_frames, cases, results, outdir):
    n = max(len(f) for f in all_frames)
    paths = []
    for i in range(n):
        fig, axs = plt.subplots(1, len(cases), figsize=(5.0 * len(cases), 5.4), dpi=100)
        for ax, frs, c, (r, tol) in zip(axs, all_frames, cases, results):
            f = frs[min(i, len(frs) - 1)]
            s = c["kw"].get("s", 1.0)
            ax.set_xlim(-1.3 * s, 1.3 * s); ax.set_ylim(-0.15, 2.45 * s)
            ax.set_aspect("equal"); ax.axis("off")
            ax.axhspan(-0.2, 0.0, color=(0.55, 0.55, 0.6), zorder=0)
            draw_body(ax, f["geoms"], f["dz"] if f["kind"] == "fall" else 0.0)
            com = f["com"]
            ax.add_patch(Circle((com[0], com[1] + (f["dz"] if f["kind"] == "fall" else 0.0)), 0.035 * s, color="k", zorder=4))
            ax.set_title(c["label"], fontsize=13)
            if f["kind"] == "fall":
                hgt = f["dz"]
                ax.text(0.02, 0.97, f"落下中：接地まで {-f['t']:.2f} s\n高さ {hgt:.1f} m 上・速さ {f['v']:.1f} m/s",
                        transform=ax.transAxes, va="top", fontsize=11)
                if hgt > 2.3 * s:       # 画面より上: 矢印で示す
                    ax.annotate("", xy=(0, 2.3 * s), xytext=(0, 1.6 * s), arrowprops=dict(arrowstyle="<-", lw=2))
            else:
                ld, wst = f["load"], f["worst"]
                lines = [f"接地から {1000 * f['t']:.0f} ms（いまの負荷 / 許容、最大）"]
                for p, nm in (("ankle", "足首"), ("knee", "膝"), ("lumbar", "腰椎"), ("wrist", "手首"), ("patella", "膝の皿")):
                    lines.append(f"{nm} {ld[p]:4.2f}  最大 {wst[p]:4.2f}")
                ax.text(0.02, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=10, family=plt.rcParams["font.family"])
                # 一番きつい部位を色で
                p = max(ld, key=ld.get)
                ax.text(0.98, 0.03, f"一番きつい：{dict(ankle='足首', knee='膝', hip='股関節', lumbar='腰椎', wrist='手首', patella='膝の皿')[p]}",
                        transform=ax.transAxes, ha="right", fontsize=12, color=color_of(ld[p]), weight="bold")
            jp = dict(ankle="足首", knee="膝", hip="股関節", lumbar="腰椎", wrist="手首", patella="膝の皿")
            ok = "成功（全部の部位が許容の中）" if r["ok"] else ("失敗：" + "・".join(jp.get(p, p) for p in r["over"]) + " が許容を超える")
            ax.text(0.5, -0.02, f"番外編 15 の判定：{ok}", transform=ax.transAxes, ha="center", va="top", fontsize=10)
        fig.tight_layout()
        p = outdir / f"f_{i:03d}.png"
        fig.savefig(p); plt.close(fig)
        paths.append(p)
    return paths


def main():
    results, all_frames, summ = [], [], []
    for c in CASES:
        r, tol = simulate(c)
        results.append((r, tol))
        all_frames.append(frames_for(c, r, tol))
        summ.append(dict(label=c["label"], ok=r["ok"], over=r["over"], ratio=r["ratio"], first_over=r["first_over"]))
        print(c["label"], "ok", r["ok"], "over", r["over"], {p: round(v, 2) for p, v in r["ratio"].items()})
    (OUTD / "landing_frames.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        render(all_frames, CASES, results, Path(td))
        mp4 = FIG / "field" / "bangai16_landing.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "10", "-i", str(Path(td) / "f_%03d.png"),
                        "-vf", "tpad=stop_mode=clone:stop_duration=2,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", str(mp4)], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf",
                        "fps=10,scale=1100:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse",
                        str(FIG / "field" / "bangai16_landing.gif")], check=True)
        subprocess.run(["cp", str(Path(td) / f"f_{N_FALL + 12:03d}.png"), str(FIG / "field" / "bangai16_landing.png")], check=True)


if __name__ == "__main__":
    main()
