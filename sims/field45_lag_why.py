"""Field45 の追記 7: F264 の残り 2 つを調べる（段階 45、docs/46.14）.

F264: サーボの遅れを予測に入れた KCeL で、(1) #22 の道筋の外れが 5.26° になり、(2) 届く時間が縮まなかった。

(1) 外れ：KCe と KCeL の 24 通りを動かし直し、1 周ごとに次の外れを並べる（道筋 5° の計画が見ている値と、実際の値）
  見た 25 点   計画が候補の表で見る値（1 周の途中の 25 点、模型）。微調整した周は、計画が見る 97 点の値
  模型 97 点   同じ周の 97 点すべて（模型）。25 点との差 = 点の間引き
  実際         MuJoCo の胴体の向き（0.01 秒ごと）。97 点との差 = サーボの遅れ
  仮説（46.13 で書いたもの）：途中の姿勢に補正がないことと、微調整を 5.25° まで許すことが重なった
  判定（走らせる前に決めた）：
    a. 5.2° を超えた周について、計画が見た値・間引き・遅れのどれが一番大きく足したかを言う
    b. 全部の周で、実際 − 模型 97 点（遅れの分）の中央値と最大を、KCe と KCeL で比べる。差が 0.05° 以内なら、
       補正は途中の外れを変えていない（外れの差は、選んだ周が違うためだけ）と読む
(2) 時間：46.13 の結果（maink_lag.json）の 1 周ごとの誤差の列で、周を「遠い」（周の前の誤差が 6° 以上）と
  「近い」（6° 未満。計画が届くかどうかを試す範囲）に分ける
  仮説（46.13 で書いたもの）：予測のずれは毎周の測り直しで直されるので、最後に合わせる周の分しか時間に効かない
  判定（走らせる前に決めた）：
    c. 補正で減った周（K0・KC・KCe を合わせて）のうち 7 割以上が「近い」周なら、仮説どおり
    d. 「近い」周が 1 周で済んだ（最初の試みで 0.5° 以内に入った）目標の数が、補正で増えたか
実行: python field45_lag_why.py [run|summary]
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import field40_space_attitude as f40  # noqa: E402
import field45_arm_shapes as f45  # noqa: E402
import field45_lag as FL  # noqa: E402
from ambac import frames as F  # noqa: E402
from ambac.field import attitude as A  # noqa: E402
from ambac.field.assembly import load  # noqa: E402
from ambac.field.attitude_corridor import off_path  # noqa: E402

OUT = f45.OUT; CFGS = ("KCe", "KCeL"); NEAR = 6.0; D = np.degrees


def job(j):
    cfg = j["cfg"]; memo = f45.plan_of.__defaults__[0]
    if cfg.endswith("L") and cfg not in memo:
        memo[cfg] = FL.lag_plan(cfg[:-1])
    plan = f45.plan_of(cfg); robot = f45.ROBOT[f45.base_of(cfg)]; ids = {id(m): k for k, m in enumerate(plan.moves)}
    T = Rotation.random(f40.N_TARGET, random_state=j["seed"])[j["i"]]
    pl = A.Plant(load("robots", robot), plan.home); pl.rec_dt = 0.01; cyc = []; follow = pl.follow; choose = plan.choose

    def mark(path, rate):
        cyc[-1]["start"] = len(pl.rec); follow(path, rate)

    def pick(e, *a, **k):
        c = choose(e, *a, **k)
        if c is not None:
            path, R, mv = c; X = (plan.now(e) * plan.turn_all(path)).as_quat(); k0 = ids.get(id(mv))
            seen = D(plan.offsets(e)[k0]) if k0 is not None else D(off_path(X, plan.n).max())
            cyc.append(dict(refined=k0 is None, seen=float(seen), turn=float(D(R.magnitude())), k=k0, model=float(D(off_path(X, plan.n).max())),
                            now=float(D(off_path(plan.now(e).as_quat(), plan.n))), err=float(D(np.linalg.norm(e)))))
        return c
    pl.follow = mark; plan.choose = pick
    try:
        s = A.slew(plan, pl, T, max_cycles=150)
    finally:
        plan.choose = choose
    Q = F.rot(np.array([q[3:7] for q in pl.rec])).as_quat(); ends = [c["start"] for c in cyc[1:]] + [len(Q)]
    for c, b in zip(cyc, ends):
        c["actual"] = float(D(off_path(Q[max(c["start"] - 1, 0):b], plan.n).max()))
    return dict(j, t_ok=s["t_ok"], result=s["result"], off=float(D(off_path(Q, plan.n).max())), cycles=cyc)


def run():
    t0 = time.time(); jobs = f45.jobs(40, 24, CFGS); res = []
    with Pool(f45.N_PROC) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.append(r); print(r["cfg"], r["i"], r["result"], r["t_ok"], f"{r['off']:.2f}", f"{time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: (CFGS.index(r["cfg"]), r["i"]))
    (OUT / "lag_why.json").write_text(json.dumps(res, indent=0), encoding="utf-8"); print(f"{time.time() - t0:.0f} s"); summary()


def summary():
    res = json.loads((OUT / "lag_why.json").read_text(encoding="utf-8")); old = {}
    for r in json.loads((OUT / "maink_lag.json").read_text(encoding="utf-8")):
        old[r["cfg"], r["i"]] = r
    same = sum(abs(r["t_ok"] - old[r["cfg"], r["i"]]["t_ok"]) < 1e-9 for r in res)
    print(f"46.13 と届いた時刻が一致: {same}/{len(res)}（記録の間隔だけを変えて動かし直した）")
    print("\n(1) 5.2° を超えた周（計画が見た値 → 模型 97 点 → 実際、今の外れ、微調整か）")
    for r in res:
        for n, c in enumerate(r["cycles"]):
            if c["actual"] > 5.2:
                print(f"  {r['cfg']} #{r['i']} 周 {n}: 見た {c['seen']:.3f} → 97 点 {c['model']:.3f}（間引き {c['model'] - c['seen']:+.3f}）"
                      f" → 実際 {c['actual']:.3f}（遅れ {c['actual'] - c['model']:+.3f}） | 周の前の外れ {c['now']:.3f} | 誤差 {c['err']:.2f}° | {'微調整' if c['refined'] else '表の候補'}")
    print("\n全部の周（中央値 / 最大）")
    for cfg in CFGS:
        cs = [c for r in res if r["cfg"] == cfg for c in r["cycles"]]
        for name, f in (("間引き", lambda c: c["model"] - c["seen"]), ("遅れ", lambda c: c["actual"] - c["model"]), ("実際", lambda c: c["actual"])):
            v = np.array([f(c) for c in cs]); print(f"  {cfg:5} {name}: {np.median(v):+.3f} / {v.max():+.3f}°", end="")
        print(f" | 周 {len(cs)}（微調整 {sum(c['refined'] for c in cs)}）")
    print("\n(2) 遠い周・近い周（maink_lag.json）")
    by = {}
    for r in old.values():
        by.setdefault(r["cfg"], []).append(r)
    drop = {"far": 0, "near": 0}
    for b in ("K0", "KC", "KCe"):
        row = {}
        for cfg in (b, b + "L"):
            far = sum(sum(e >= NEAR for e in r["error"][:-1]) for r in by[cfg]); near = sum(sum(e < NEAR for e in r["error"][:-1]) for r in by[cfg])
            one = sum(sum(e < NEAR for e in r["error"][:-1]) == 1 for r in by[cfg]); row[cfg] = (far, near, one)
            print(f"  {cfg:5}: 遠い {far} 近い {near} | 近い周が 1 周で済んだ目標 {one}/{len(by[cfg])}")
        drop["far"] += row[b][0] - row[b + "L"][0]; drop["near"] += row[b][1] - row[b + "L"][1]
    tot = drop["far"] + drop["near"]
    print(f"  補正で減った周: 遠い {drop['far']}・近い {drop['near']}（近いの割合 {drop['near'] / tot:.2f}）" if tot else "  減った周なし")


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
