"""Figures for Zenn 14/15 and their English (dev.to) versions: side story 16 and the photo/video pose app.

Copies the Japanese originals into images/ambac/ (Zenn) and writes *_en.png / *_en.gif next to them (dev.to).
No simulation is re-run:

* bangai16_hero_boundary_en.png: redrawn from the same closed-form bound as
  sims/bangai16_hero_boundary.py analytic() (F = m (g + v^2 / 2d), shares and tolerances of side story 15).
* App screenshots (bangai16_kick_prep / ryuki_stance / kiva2): the Japanese status bar at the bottom is cut
  off and the Japanese title of each half is painted over with an English one.
* app_photo_fit_en.png: the Japanese titles / axis label of the Qiita 02 figure are painted over in English.
* app_video_ryuki_en.gif: every frame is cropped to the 3D view (menu, side panel and status bar cut off)
  and gets an English caption.

Usage (from the repository root):
    python tools/make_en_figures_bangai16.py <qiita02_images_dir>
<qiita02_images_dir> holds 02_photo_fit.png and 02_video_ryuki.gif (docs/Qiita/images on the Qiita 02 branch).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "ambac"
FIELD = ROOT / "figures" / "field"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# ---- closed-form bound (same numbers as sims/bangai16_hero_boundary.py; side story 15 constants) ----
G = 9.80665
H0, M0 = 1.75, 75.0
WHO = dict(allmight=(255.0, 2.20 / H0), human=(M0, 1.0))
TOLP = dict(foot=8.0e3, knee=6.0e3, hand=2.5e3)
SHARES = dict(film=dict(foot=0.55, knee=0.25, hand=0.20), two=dict(foot=1.0))


def k_needed(style, who, h, d):
    m, s = WHO[who]
    F = m * (G + 2 * G * h / (2 * d))
    sh = SHARES[style]
    n = 2.0 if style == "two" else 1.0
    return max(sh[p] * F / n / (TOLP[p] * s * s) for p in sh)


def hero_boundary_en():
    assert abs(k_needed("film", "allmight", 30.0, 0.5) - 7.7) < 0.05   # docs/39 table
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=110)
    ds = np.logspace(-1.3, 1.2, 100)
    for who, col in (("allmight", "C3"), ("human", "C0")):
        for st, ls in (("film", "-"), ("two", "--")):
            name = "All Might (220 cm, 255 kg)" if who == "allmight" else "human (75 kg)"
            ax.plot(ds, [k_needed(st, who, 30.0, d) for d in ds], color=col, ls=ls,
                    label=f"{name}, {'3-point' if st == 'film' else 'two feet'}, 30 m")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.text(0.06, 1.08, "human bone strength ratio (k = 1)", fontsize=9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("stopping distance d [m] (body sink + ground crater)")
    ax.set_ylabel("bone strength needed, k (x tolerance)")
    ax.set_title("Stopping from 30 m (10th floor): bone strength vs stopping distance (mean deceleration)",
                 fontsize=10)
    ax.legend(fontsize=9); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "bangai16_hero_boundary_en.png"); plt.close(fig)


def _font(size):
    return ImageFont.truetype(FONT, size)


def app_pair_en(name, left, right):
    """Two app recordings side by side (1440x650): cut the status bar, English titles."""
    im = Image.open(FIELD / f"{name}.png").convert("RGB")
    w, h = im.size
    im = im.crop((0, 0, w, 600))
    d = ImageDraw.Draw(im)
    for x0, text in ((0, left), (w // 2, right)):
        bg = im.getpixel((x0 + w // 2 - 10, 10))
        d.rectangle((x0, 0, x0 + w // 2 - 1, 52), fill=bg)
        d.text((x0 + 16, 12), text, font=_font(26), fill=(255, 255, 255))
    im.save(OUT / f"{name}_en.png")


def photo_fit_en(src):
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 40, 1649, 94), fill="white")         # titles of panels 2 and 3 (and top of panel 1's)
    d.rectangle((60, 75, 520, 122), fill="white")        # title of panel 1
    d.rectangle((8, 230, 38, 330), fill="white")         # y label
    f = _font(15)
    for cx, lines in ((295, ["(1) 33 landmarks (MediaPipe format)", "synthetic points, not a photo"]),
                      (800, ["(2) fitted with normal joint ranges", "hip abduction at its limit -> falls (-0.4 cm)"]),
                      (1362, ["(3) fitted with the performer's ranges", "direction error 0.17 deg -> stands (+5.1 cm)"])):
        y = 78 if cx == 295 else 48
        for i, t in enumerate(lines):
            tw = d.textlength(t, font=f)
            d.text((cx - tw / 2, y + 20 * i), t, font=f, fill="black")
    lab = Image.new("RGB", (100, 24), "white")
    ImageDraw.Draw(lab).text((10, 2), "up [m]", font=_font(15), fill="black")
    im.paste(lab.rotate(90, expand=True), (12, 230))
    im.save(OUT / "app_photo_fit_en.png")


def video_en(src):
    gif = Image.open(src)
    frames, durs = [], []
    for k in range(gif.n_frames):
        gif.seek(k)
        fr = gif.convert("RGB").crop((0, 30, 750, 470))
        canvas = Image.new("RGB", (750, 476), (32, 34, 38))
        canvas.paste(fr, (0, 0))
        ImageDraw.Draw(canvas).text(
            (12, 446), f"frame {k + 1}/{gif.n_frames}: per-frame stand check (green = stands, red = falls)",
            font=_font(15), fill=(235, 235, 235))
        frames.append(canvas.quantize(colors=128))
        durs.append(gif.info.get("duration", 100))
    frames[0].save(OUT / "app_video_ryuki_en.gif", save_all=True, append_images=frames[1:], duration=durs,
                   loop=0, optimize=True)


def main():
    q = Path(sys.argv[1])
    for n in ("bangai16_kick_prep", "bangai16_ryuki_stance", "bangai16_kiva2", "bangai16_hero_boundary"):
        shutil.copy(FIELD / f"{n}.png", OUT / f"{n}.png")
    shutil.copy(q / "02_photo_fit.png", OUT / "app_photo_fit.png")
    shutil.copy(q / "02_video_ryuki.gif", OUT / "app_video_ryuki.gif")
    hero_boundary_en()
    app_pair_en("bangai16_kick_prep", "A: as is (swing the right leg at once)", "B: shift onto the left foot first")
    app_pair_en("bangai16_ryuki_stance", "normal joint ranges",
                "performer (hip abd. 60 deg, ankle inv. 40 deg)")
    app_pair_en("bangai16_kiva2", "front (upper body kept still)", "side (hip 165 deg)")
    photo_fit_en(q / "02_photo_fit.png")
    video_en(q / "02_video_ryuki.gif")


if __name__ == "__main__":
    main()
