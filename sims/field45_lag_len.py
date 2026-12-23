"""Field45 の追記 8: サーボの遅れの補正で、1 周が長くなった理由（段階 45、docs/46.15）.

46.14 で、補正を入れると周は 2〜5 % 減るが、1 周の平均が 1〜2 % 延び、届く時間はほぼ変わらないと分かった。
仮説：サーボの遅れは、短い（速く関節を振る）1 周ほど回る角度を大きく減らす。補正なしの計画は短い周を実際より良く見積もり、
補正を入れると、長い周が相対的に良く見えるので選ばれる。

(1) 候補の表（K0・KC・KCe）：補正で変わる回る角度の割合 c/m − 1（m 模型、c 補正した値）を、1 周の時間 t と比べる
  e. 順位相関（スピアマン）が +0.3 以上なら「補正は短い周を相対的に悪く、長い周を良くする」と読む
  f. 速さ（回る角度 / 時間）の上位 5 % の候補の時間の中央値が、補正で長くなるか
(2) 本番（種 40 の 24 通り、6 構成を周ごとに記録し直す）：遠い周（周の前の誤差 6° 以上）の、予測した回る角度・1 周の時間・その比の中央値
  g. 補正で、回る角度と時間がともに増え、その比（速さ）の差が 2 % 以内なら「同じ速さで、大きく長い周を選ぶようになった」と読む
実行: python field45_lag_len.py [run|summary]
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import field45_arm_shapes as f45  # noqa: E402
import field45_lag as FL  # noqa: E402
import field45_lag_why as W  # noqa: E402
from ambac.field.attitude_lag import lag_table  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

OUT = f45.OUT; CFGS = ("K0", "K0L", "KC", "KCL", "KCe", "KCeL"); RATE, SETTLE = 3.0, 0.3


def library():
    out = {}
    for b in FL.BASES:
        p = FL.fresh(b); C = Rotation.from_quat(lag_table(p, cache=f45.CACHE))
        m = np.degrees(p.turns.magnitude()); c = np.degrees((p.turns * C).magnitude()); t = p.travel / RATE + SETTLE
        ok = m > 0.5; rho = spearmanr(c[ok] / m[ok] - 1, t[ok])[0]
        top = lambda v: np.median(t[ok][v[ok] / t[ok] >= np.percentile(v[ok] / t[ok], 95)])
        bins = np.percentile(t[ok], [0, 25, 50, 75, 100])
        rel = [float(np.median((c[ok] / m[ok] - 1)[(t[ok] >= lo) & (t[ok] <= hi)]) * 100) for lo, hi in zip(bins[:-1], bins[1:])]
        out[b] = dict(n=int(ok.sum()), rho=float(rho), top_model=float(top(m)), top_fixed=float(top(c)), rel_by_quartile=rel, t_quartiles=list(map(float, bins)))
    return out


def run():
    t0 = time.time(); jobs = f45.jobs(40, 24, CFGS); res = []
    with Pool(f45.N_PROC) as pool:
        for r in pool.imap_unordered(W.job, jobs):
            res.append(r); print(r["cfg"], r["i"], r["result"], r["t_ok"], f"{time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: (CFGS.index(r["cfg"]), r["i"]))
    out = dict(library=library(), runs=res)
    (OUT / "lag_len.json").write_text(json.dumps(out, indent=0), encoding="utf-8"); print(f"{time.time() - t0:.0f} s"); summary()


def summary():
    z = json.loads((OUT / "lag_len.json").read_text(encoding="utf-8")); old = {}
    for r in json.loads((OUT / "maink_lag.json").read_text(encoding="utf-8")):
        old[r["cfg"], r["i"]] = r
    print(f"46.13 と届いた時刻が一致: {sum(abs(r['t_ok'] - old[r['cfg'], r['i']]['t_ok']) < 1e-9 for r in z['runs'])}/{len(z['runs'])}")
    print("\n(1) 候補の表：補正で変わる回る角度の割合（1 周の時間の四分位ごとの中央値 %）、順位相関、速さ上位 5 % の時間の中央値")
    for b, L in z["library"].items():
        q = " / ".join(f"{v:+.2f}" for v in L["rel_by_quartile"])
        print(f"  {b:4} 候補 {L['n']} | 短い→長い {q} % | 相関 {L['rho']:+.2f} | 上位 5 % の時間 模型 {L['top_model']:.2f} → 補正 {L['top_fixed']:.2f} s"
              f" | 時間の四分位 {' '.join(f'{v:.2f}' for v in L['t_quartiles'])} s")
    print("\n(2) 本番の遠い周（中央値）：予測した回る角度・1 周の時間・速さ")
    rows = {}
    for cfg in CFGS:
        turn, dur = [], []
        for r in (r for r in z["runs"] if r["cfg"] == cfg):
            cs = r["cycles"]
            for c, nx in zip(cs, cs[1:]):
                if c["err"] >= 6:
                    turn.append(c["turn"]); dur.append((nx["start"] - c["start"]) * 0.01)
        turn, dur = np.array(turn), np.array(dur); rows[cfg] = (np.median(turn), np.median(dur), np.sum(turn) / np.sum(dur))
        print(f"  {cfg:5} 周 {len(turn)} | 角度 {rows[cfg][0]:.2f}° | 時間 {rows[cfg][1]:.3f} s | 速さ（合計の比） {rows[cfg][2]:.3f}°/s")
    for b in FL.BASES:
        a, c = rows[b], rows[b + "L"]
        print(f"  {b:4}→{b}L: 角度 {c[0] / a[0] - 1:+.1%} 時間 {c[1] / a[1] - 1:+.1%} 速さ {c[2] / a[2] - 1:+.1%}")


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
