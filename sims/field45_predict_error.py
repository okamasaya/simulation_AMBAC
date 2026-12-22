"""Field45 の追記 5: 新しい形で 1 周ごとの予測の誤差が増えた理由（F263）を、1 周ずつ再生して分ける（docs/46.12）.

候補の表（K0・KC・KCe）から形の種類ごとにでたらめに選んだ 1 周を、休みの姿勢・回転なしから MuJoCo で動かす。
次の 4 つの回転を比べる（どれも始めの機体座標から見た、1 周と静止 0.3 秒の後の胴体の向き）:
  予測   計画が使う値。経路の 97 点の区間ごとに、中点の M で回す（Body.turn(path)）
  細かい 同じ折れ線を 1 区間 10 に分けて回す（予測の計算の粗さを除いたもの）
  測った MuJoCo の関節の角度を 1 歩ずつ記録し、その列で回す（サーボの遅れ・肘のしなりを含む）
  実際   MuJoCo の胴体の向き
  誤差を 計算の粗さ = 予測→細かい、サーボ = 細かい→測った、残り = 測った→実際 に分ける。
関節の速さの最大 3 rad/s（本番と同じ）と 1 rad/s（遅くしたとき）の 2 通りで動かす。

仮説と判定（走らせる前に決めた）:
  F263 の増え方 = 形の種類ごとの誤差の中央値の、K0 の円錐（片腕・両腕を合わせた中央値）からの増え
  1. ある成分の中央値の増えが、全体の誤差の中央値の増えの 6 割以上なら、その成分を F263 の主な原因とする
  2. サーボが主な原因なら、1 rad/s で動かしたときのサーボの成分は、3 rad/s の半分以下になるはず
  3. 1 周で回る角度あたりの誤差（誤差 / 回った角度）が K0 と同じくらい（差が 2 割以内）なら、
     「よく回る形ほど、同じ割合で誤差も大きい」と読む
実行: python field45_predict_error.py [run|summary]
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import field45_arm_shapes as f45  # noqa: E402
from ambac.field import attitude as A  # noqa: E402
from ambac.field.assembly import load  # noqa: E402

OUT = f45.OUT; LIBS = ("K0", "KC", "KCe"); N_EACH = 60; RATES = (3.0, 1.0); SETTLE = 0.3; N_PROC = 6


def kind(mv):
    """形の種類: 円錐 c・自由な形 f と、動かす腕の数（例 c1・f2・cf）"""
    ks = sorted("c" if not isinstance(p[0], str) else p[0] for p in mv if p is not None)
    return ks[0] + "1" if len(ks) == 1 else ("".join(ks) if ks[0] != ks[1] else ks[0] + "2")


def refine(path, k=10):
    s = np.linspace(0, 1, k + 1)[:-1, None]
    return np.vstack([a + s * (b - a) for a, b in zip(path[:-1], path[1:])] + [path[-1:]])


def deg(Ra, Rb):
    return float(np.degrees((Ra.inv() * Rb).magnitude()))


def job(args):
    lib, k, i, rate = args; plan = f45.plan_of(lib); mv = plan.moves[i]; path = plan.path(mv)
    robot = f45.ROBOT[f45.base_of(lib)]
    pl = A.Plant(load("robots", robot), plan.home); pl.rec_dt = pl.m.opt.timestep; pl.rec.append(pl.d.qpos.copy())
    pl.follow(path, rate); pl.hold(SETTLE)
    Q = np.array(pl.rec)[:, 7:]; b = plan.b
    pred, fine, meas, act = b.turn(path), b.turn(refine(path)), b.turn(Q), pl.R
    dq = np.abs(np.diff(path, axis=0)).max(1)
    return dict(lib=lib, kind=k, i=i, rate=rate, turn=float(np.degrees(pred.magnitude())),
                total=deg(pred, act), disc=deg(pred, fine), servo=deg(fine, meas), rest=deg(meas, act),
                travel=float(dq.sum()), seg=float(np.degrees(dq.max())))


def run():
    rng = np.random.default_rng(0); todo = []
    for lib in LIBS:
        plan = f45.plan_of(lib); by = {}
        for i, mv in enumerate(plan.moves):
            by.setdefault(kind(mv), []).append(i)
        print(lib, {k: len(v) for k, v in by.items()}, flush=True)
        for k, idx in sorted(by.items()):
            for i in rng.choice(idx, min(N_EACH, len(idx)), replace=False):
                todo += [(lib, k, int(i), r) for r in RATES]
    t0 = time.time(); res = []
    with Pool(N_PROC) as pool:
        for n, r in enumerate(pool.imap_unordered(job, todo)):
            res.append(r)
            if n % 100 == 0:
                print(n, len(todo), f"{time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: (LIBS.index(r["lib"]), r["kind"], r["i"], -r["rate"]))
    (OUT / "predict_error.json").write_text(json.dumps(res, indent=0), encoding="utf-8")
    print(f"{time.time() - t0:.0f} s"); summary()


def summary():
    res = json.loads((OUT / "predict_error.json").read_text(encoding="utf-8")); med = np.median
    print("候補 種類 速さ 本数 | 回った角度 | 誤差 全体 粗さ サーボ 残り（中央値 °）| 誤差/回った角度 %")
    rows = {}
    for lib in LIBS:
        for k in sorted({r["kind"] for r in res if r["lib"] == lib}) + ["all"]:
            for rate in RATES:
                rs = [r for r in res if r["lib"] == lib and r["rate"] == rate and (k == "all" or r["kind"] == k)]
                if not rs:
                    continue
                row = {c: med([r[c] for r in rs]) for c in ("turn", "total", "disc", "servo", "rest")}
                row["per"] = med([r["total"] / r["turn"] for r in rs if r["turn"] > 1e-6]) * 100; rows[lib, k, rate] = row
                print(f"{lib:4} {k:4} {rate:.0f} {len(rs):4} | {row['turn']:6.2f} | {row['total']:.3f} {row['disc']:.3f} {row['servo']:.3f} {row['rest']:.4f} | {row['per']:.2f}")
    base = rows["K0", "all", 3.0]
    print("\n判定 1（K0 の円錐からの増え。3 rad/s）")
    for lib in ("KC", "KCe"):
        for k in sorted({r["kind"] for r in res if r["lib"] == lib}) + ["all"]:
            row = rows.get((lib, k, 3.0))
            if row is None:
                continue
            up = row["total"] - base["total"]
            share = {c: (row[c] - base[c]) / up if up > 1e-9 else np.nan for c in ("disc", "servo", "rest")}
            print(f"{lib:4} {k:4} 増え {up:+.3f}° | 粗さ {share['disc']:+.2f} サーボ {share['servo']:+.2f} 残り {share['rest']:+.2f}"
                  f" | 判定 2 サーボ 1/3 rad/s {rows[lib, k, 1.0]['servo'] / row['servo']:.2f} | 判定 3 誤差/角度 K0 比 {row['per'] / base['per']:.2f}")


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
