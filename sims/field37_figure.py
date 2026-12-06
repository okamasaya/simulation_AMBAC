"""Figure for stage 37 (docs/36): braking allocation, drawn from the saved results in data/field37/.

No simulation is re-run.  Usage (repository root):
    python sims/field37_figure.py          # Japanese labels -> figures/field/field37_brake_alloc.png
    python sims/field37_figure.py en       # English labels  -> images/ambac/field37_brake_alloc_en.png
The Japanese version is also copied to images/ambac/field37_brake_alloc.png (for Zenn).
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "field37"
J = ["sy", "se", "sr", "el", "pr", "wf", "wd"]
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]

T = {
    "ja": {
        "a": "(a) 関節ごとの「端を越えた」数（本番、160 条件 × 体 5）",
        "a_y": "越えた（条件, 関節）の数",
        "A": "A：関節ごとに全力", "L1": "L1 の予想", "C": "C：L2（事前登録の重み）", "Cu": "Cu：L2（一様の重み、事後）",
        "b": "(b) 速さごとの越えた数（A と C）",
        "b_x": "振りの速さ f（名目の倍）", "b_y": "越えた数",
        "c": "(c) 割り振りの重みと、一番悪い結果",
        "c_lab": ["A", "C（1/距離）", "Cf（下限）", "Cu（一様）", "A（新しい体）", "Cu（新しい体）"],
        "c_n": "越えた数", "c_h": "硬い端 × 10", "c_d": "発散 × 10",
        "d": "(d) 振られの予想の当たり（Jaccard）",
        "d_lab": ["L1", "L1w", "M 固定の先読み", "エンジンの先読み", "＋ストッパー", "＋遅れの間の追従", "＋両方", "＋両方（名目のモデル）"],
        "d_y": "Jaccard（予想 と 実際）",
        "sup": "段階 37：止める動作の割り振り（右腕＋フレイムセイバー、MuJoCo）",
    },
    "en": {
        "a": "(a) overruns per joint (main run, 160 conditions × 5 bodies)",
        "a_y": "(condition, joint) pairs past the range end",
        "A": "A: each joint brakes fully", "L1": "L1 prediction", "C": "C: L2 (pre-registered weights)", "Cu": "Cu: L2 (uniform weights, post hoc)",
        "b": "(b) overruns per swing speed (A and C)",
        "b_x": "swing speed f (× nominal)", "b_y": "overruns",
        "c": "(c) allocation weights and the worst outcomes",
        "c_lab": ["A", "C (1/dist)", "Cf (floor)", "Cu (uniform)", "A (new bodies)", "Cu (new bodies)"],
        "c_n": "overruns", "c_h": "hard-end hits × 10", "c_d": "diverged × 10",
        "d": "(d) predicting which joints overrun (Jaccard)",
        "d_lab": ["L1", "L1w", "look-ahead, frozen M", "engine look-ahead", "+ stoppers", "+ tracking during delay", "+ both", "+ both (nominal model)"],
        "d_y": "Jaccard (predicted vs actual)",
        "sup": "Stage 37: sharing out the braking (right arm + Flame Saber, MuJoCo)",
    },
}


def main(lang="ja"):
    t = T[lang]
    if lang == "ja":
        plt.rcParams["font.family"] = ["Noto Sans CJK JP", "IPAGothic", "DejaVu Sans"]
    s = json.load(open(D / "summary.json"))
    ph = json.load(open(D / "posthoc.json"))["metrics"]
    cf = json.load(open(D / "confirm.json"))["metrics"]
    ext = json.load(open(D / "ext.json"))["metrics"]
    m3 = json.load(open(D / "m3.json"))["metrics"]
    mp = json.load(open(D / "m3_posthoc.json"))["metrics"]

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    # (a)
    a = ax[0, 0]; x = np.arange(len(J)); w = 0.2
    for i, (key, vals) in enumerate([("A", s["all"]["by_joint_A"]), ("L1", s["all"]["by_joint_L1"]),
                                     ("C", s["all"]["by_joint_C"]), ("Cu", ph["Cu"]["by_joint_C"])]):
        a.bar(x + (i - 1.5) * w, vals, w, color=SER[i], label=t[key])
    a.set_xticks(x, J); a.set_ylabel(t["a_y"]); a.set_title(t["a"], fontsize=10); a.legend(fontsize=8)
    # (b)
    b = ax[0, 1]; fs = ["0.5", "1.0", "1.5", "2.0"]
    b.plot([float(f) for f in fs], [s["f" + f]["N_A"] for f in fs], "o-", color=SER[0], label=t["A"])
    b.plot([float(f) for f in fs], [s["f" + f]["N_C"] for f in fs], "s-", color=SER[2], label=t["C"])
    b.set_xlabel(t["b_x"]); b.set_ylabel(t["b_y"]); b.set_title(t["b"], fontsize=10); b.legend(fontsize=8)
    # (c)
    c = ax[1, 0]
    rows = [(s["all"]["N_A"], s["all"]["hard_A"], s["all"]["diverged_A"]),
            (ph["C"]["N_C"], ph["C"]["hard_C"], ph["C"]["diverged_C"]),
            (ph["Cf"]["N_C"], ph["Cf"]["hard_C"], ph["Cf"]["diverged_C"]),
            (ph["Cu"]["N_C"], ph["Cu"]["hard_C"], ph["Cu"]["diverged_C"]),
            (cf["N_A"], cf["hard_A"], cf["diverged_A"]),
            (cf["N_C"], cf["hard_C"], cf["diverged_C"])]
    x = np.arange(len(rows)); w = 0.27
    for i, (lab, k) in enumerate([("c_n", 0), ("c_h", 1), ("c_d", 2)]):
        v = [r[k] * (1 if k == 0 else 10) for r in rows]
        c.bar(x + (i - 1) * w, v, w, color=SER[[0, 1, 4][i]], label=t[lab])
    c.set_xticks(x, t["c_lab"], fontsize=8, rotation=15); c.set_title(t["c"], fontsize=10); c.legend(fontsize=8)
    # (d)
    d = ax[1, 1]
    va = [ext["A"]["l1"]["jaccard"], ext["A"]["l1w"]["jaccard"], m3["A"]["la"]["jaccard"], m3["A"]["lae"]["jaccard"],
          mp["A"]["e_s"], mp["A"]["e_t"], mp["A"]["e_st"], mp["A"]["n_st_sub"]]
    vc = [ext["Cu"]["l1"]["jaccard"], ext["Cu"]["l1w"]["jaccard"], m3["Cu"]["la"]["jaccard"], m3["Cu"]["lae"]["jaccard"],
          mp["Cu"]["e_s"], mp["Cu"]["e_t"], mp["Cu"]["e_st"], mp["Cu"]["n_st_sub"]]
    y = np.arange(len(va)); h = 0.38
    d.barh(y - h / 2, va, h, color=SER[0], label="A"); d.barh(y + h / 2, vc, h, color=SER[3], label="Cu")
    d.set_yticks(y, t["d_lab"], fontsize=8); d.invert_yaxis(); d.set_xlim(0, 1); d.axvline(0.8, color="gray", ls="--", lw=0.8)
    d.set_xlabel(t["d_y"]); d.set_title(t["d"], fontsize=10); d.legend(fontsize=8, loc="lower right")
    fig.suptitle(t["sup"]); fig.tight_layout()
    if lang == "ja":
        out = ROOT / "figures" / "field" / "field37_brake_alloc.png"
        fig.savefig(out, dpi=130)
        shutil.copy(out, ROOT / "images" / "ambac" / "field37_brake_alloc.png")
    else:
        out = ROOT / "images" / "ambac" / "field37_brake_alloc_en.png"
        fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ja")
