"""Field45 の追記 6: サーボの遅れを 1 周ごとの予測に入れる（段階 45、docs/46.13）.

46.12 で、予測の誤差はほぼすべて関節の位置サーボの遅れだと分かった（F263 の原因）。
候補の 1 周ごとに一度、休みの姿勢から MuJoCo で動かした向きとの差を表にし（attitude_lag）、計画の予測に掛ける。
道筋 5° の設定（46.11 の K0・KC・KCe）で、補正なしと比べる。

構成:
  K0・KC・KCe     46.11 と同じ（補正なし。46.11 の結果をこの版の部品で再現するかも見る）
  K0L・KCL・KCeL  上の 3 つに、サーボの遅れの補正を入れたもの

合格の基準（走らせる前に決めた。比べるのは種 40 の 24 通り）:
  22 K0・KC・KCe が 46.11（data/field45/maink.json）と届いた時刻まで一致（24/24 ずつ）。補正なしでは部品の変更が何も変えない
  23 予測の誤差の中央値：KCL・KCeL がどちらも K0（補正なし、46.11 で 0.323°）以下（F263 が消える）、
     K0L が K0 の 0.8 倍以下
  24 届く時間：KCL・KCeL・K0L がそれぞれ補正なしと比べて、目標ごとの比の中央値が 1.00 以下、届いた時刻の最大が 5 % 以内の増え
  25 24 通りすべてで届き、道筋の外れの最大が 5.2° 以下、隙間 2.0 cm 以上、角運動量の誤差が 46.11 と同じ桁
  周の数・トルクは合否を決めずに載せる。
調整はしない（練習用の種 41 の 6 通りは、動くことと向きを確かめるだけに使う）。
実行: python field45_lag.py [table|train|main|summary [name]]
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import field42_attitude_corridor as f42  # noqa: E402
import field45_arm_shapes as f45  # noqa: E402
from ambac.field import attitude as A  # noqa: E402
from ambac.field.attitude_corridor import Corridor  # noqa: E402
from ambac.field.attitude_lag import apply_lag, lag_table  # noqa: E402

OUT = f45.OUT; BASES = ("K0", "KC", "KCe")
for b in BASES:
    f45.ROBOT[b + "L"] = f45.ROBOT[b]
    f45.NAMES[b + "L"] = f45.NAMES.get(b, b) + "＋サーボの遅れの補正"
f45.NAMES.setdefault("K0", "K0 段階 42 の道筋 5°")


def fresh(base):
    """補正を入れる前の計画を、ほかの構成と共有しない新しいものとして作る"""
    if base == "K0":
        c = {k: f42.R(v) for k, v in f42.CFG["道筋 5°"].items()}
        return Corridor(A.Body("space_arm2"), c.pop("corridor"), cache=f42.CACHE, **c)
    p = f45.plan_of(base); f45.plan_of.__defaults__[0].pop(base)
    return p


def lag_plan(base, log=None):
    p = fresh(base)
    return apply_lag(p, lag_table(p, cache=f45.CACHE, log=log))


def run(job):
    memo = f45.plan_of.__defaults__[0]; cfg = job["cfg"]
    if cfg.endswith("L") and cfg not in memo:
        memo[cfg] = lag_plan(cfg[:-1])
    return f45.run(job)


def table():
    t0 = time.time()
    for b in BASES:
        p = lag_plan(b, log=lambda s: print(b, s, f"{time.time() - t0:.0f} s", flush=True))
        ang = np.degrees(p.lag.magnitude()); print(b, len(ang), f"補正の大きさ 中央 {np.median(ang):.3f} 最大 {ang.max():.3f}°", flush=True)


def campaign(name, jobs):
    from multiprocessing import Pool
    t0 = time.time(); res = []
    with Pool(f45.N_PROC) as pool:
        for r in pool.imap_unordered(run, jobs):
            res.append(r); print(r["cfg"], r["i"], r["result"], r.get("t_ok"), f"{time.time() - t0:.0f} s", flush=True)
    order = {f45.ident(j): n for n, j in enumerate(jobs)}; res.sort(key=lambda r: order[f45.ident(r)])
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{time.time() - t0:.0f} s"); summary(name)


def summary(name):
    res = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")); by = {}
    for r in res:
        by.setdefault(r["cfg"], {})[r["i"]] = r
    old = {}
    for r in json.loads((OUT / ("maink.json" if name == "maink_lag" else "traink.json")).read_text(encoding="utf-8")):
        old.setdefault(r["cfg"], {})[r["i"]] = r
    med = np.median
    for c, rs in by.items():
        ok = [r for r in rs.values() if r["result"] == "OK"]; t = np.array([r["t_ok"] for r in ok]); pe = [x for r in ok for x in r["predict_error"]]
        print(f"{f45.NAMES.get(c, c)}: {len(ok)}/{len(rs)} | 時間 中央 {med(t):.1f} 最大 {t.max():.1f} s | 周 中央 {med([r['cycles'] for r in ok]):.0f}"
              f" | 予測 中央 {med(pe):.3f} 最大 {max(pe):.2f}° | 道筋の外れ 最大 {max(r['off'] for r in ok):.2f}° | 隙間 最小 {min(r['clear'] for r in ok) * 100:.2f} cm"
              f" | L {max(r['L'] for r in ok):.0e} | トルク 最大 {max(r['tau'] for r in ok):.0f} N·m")
        if c in old:
            same = sum(abs(r["t_ok"] - old[c][i]["t_ok"]) < 1e-9 for i, r in rs.items() if r["result"] == "OK" and i in old[c] and old[c][i]["result"] == "OK")
            print(f"  46.11 と届いた時刻が一致: {same}/{len(rs)}")
        if c.endswith("L"):
            ref = by.get(c[:-1]) or old.get(c[:-1], {})
            ratio = [r["t_ok"] / ref[i]["t_ok"] for i, r in rs.items() if r["result"] == "OK" and i in ref and ref[i]["result"] == "OK"]
            tmax = max(r["t_ok"] for r in ref.values() if r["result"] == "OK")
            print(f"  補正なしとの比 中央 {med(ratio):.3f} 最小 {min(ratio):.3f} 最大 {max(ratio):.3f} | 最大の時刻の比 {t.max() / tmax:.3f} | 速くなった {sum(x < 1 for x in ratio)}/{len(ratio)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    cfgs = BASES + tuple(b + "L" for b in BASES)
    if cmd == "table":
        table()
    elif cmd == "train":
        campaign("traink_lag", f45.jobs(41, 6, cfgs))
    elif cmd == "main":
        campaign("maink_lag", f45.jobs(40, 24, cfgs))
    else:
        summary(sys.argv[2] if len(sys.argv) > 2 else "maink_lag")
