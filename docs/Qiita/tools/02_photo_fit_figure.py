"""Qiita 02 figure: synthetic 33 landmarks + the app's last frame for normal / actor ROM.
Usage: python docs/Qiita/tools/02_photo_fit_figure.py <out_dir> <japanese_font_path>
<out_dir> holds ryuki_lm.npy (02_photo_fit_demo.py) and rec_normal/ rec_actor/ (app --record)."""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

d, fp = sys.argv[1], sys.argv[2]
fm.fontManager.addfont(fp)
plt.rcParams["font.family"] = fm.FontProperties(fname=fp).get_name()
plt.rcParams["axes.unicode_minus"] = False
W = np.load(os.path.join(d, "ryuki_lm.npy"))
E = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26),
     (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32), (0, 11), (0, 12)]
fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[0.8, 1, 1]))
a = ax[0]
for i, j in E:
    a.plot([W[i, 0], W[j, 0]], [-W[i, 1], -W[j, 1]], "-", color="0.4", lw=1.5)
a.scatter(W[:, 0], -W[:, 1], s=14, c=["tab:cyan" if k % 2 == 1 else "tab:orange" for k in range(33)], zorder=3)
a.set_aspect("equal")
a.set_title("① 33 点（MediaPipe と同じ形式）\n※写真ではなく合成の点", fontsize=11)
a.set_xlabel("x [m]")
a.set_ylabel("上向き [m]")
panels = (("rec_normal", "② ふつうの可動域で写す\n股関節の開きが範囲の端 → 倒れる（-0.4 cm）"),
          ("rec_actor", "③ 演者の可動域で写す\n向きのずれ 0.17° → 立てる（+5.1 cm）"))
for k, (rec, title) in enumerate(panels):
    frames = sorted(f for f in os.listdir(os.path.join(d, rec)) if f.endswith(".png"))
    im = mpimg.imread(os.path.join(d, rec, frames[-1]))[250:690, 500:1130]
    ax[k + 1].imshow(im)
    ax[k + 1].axis("off")
    ax[k + 1].set_title(title, fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(d, "qiita02_photo_fit.png"), dpi=110)
