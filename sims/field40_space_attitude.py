"""Field40: 宇宙での 3 次元姿勢制御 ―― 目標の姿勢を四元数で与え、腕の動きだけで胴体を向ける（段階 40）.

機体: 胴体 60 kg ＋ 2 軸の肩の腕（4 kg・0.7 m）。1 本（space_arm1、2 軸）と 2 本（space_arm2、4 軸）
方式（src/ambac/field/attitude.py）:
  Cyclic  腕で円錐を 1 周描いて元の姿勢へ戻す。1 周ごとに姿勢を測り、次の円錐を選び直す
  Direct  胴体の角速度を直接指令する（2 本だけ）。腕が動く範囲のぶんしか回せない
目標: 一様に選んだ姿勢 24 通り、ちょうど 180°、四元数の符号の反転。頑丈さ: 荷物・質量・測定の雑音・始めの回転
実行: python field40_space_attitude.py [check|main|summary|figure]
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import copy
import json
import sys
import time
from multiprocessing import Pool

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from common import DATA, FIG
from ambac import frames as F
from ambac.field import attitude as A
from ambac.field.assembly import load
from ambac.spatial import Arm3D, FloatingBody3D

OUT = DATA / "field40"; D = np.degrees; R = np.radians
ROBOTS = ("space_arm1", "space_arm2")
N_TARGET, SEED = 24, 40
N_PROC = 6
# 動かす側だけに入れる違い（制御の側は知らない）
PERTURB = {"荷物 0.5 kg": {"payload": 0.5}, "荷物 1 kg": {"payload": 1.0}, "胴体 +20 %": {"base": 1.2}, "胴体 −20 %": {"base": 0.8},
           "姿勢の雑音 0.2°": {"noise": 0.2}, "始めの回転 0.1°/s": {"w0": 0.1}, "始めの回転 0.5°/s": {"w0": 0.5},
           "始めの回転 0.1°/s（流れを見込まない）": {"w0": 0.1, "drift": False}, "始めの回転 0.5°/s（流れを見込まない）": {"w0": 0.5, "drift": False}}
KEEP = 60.0      # 始めの回転があるとき、届いた後に目標を保ち続ける時間 [s]


def targets():
    return Rotation.random(N_TARGET, random_state=SEED)


def jobs():
    out = [dict(kind="main", robot=r, i=i) for r in ROBOTS for i in range(N_TARGET)]
    out += [dict(kind="half_turn", robot=r, axis=ax) for r in ROBOTS for ax in ("x", "y", "z")]
    out += [dict(kind="robust", robot="space_arm1", case=c, i=i) for c in PERTURB for i in range(12)]
    out += [dict(kind="numerics", robot="space_arm1", case=c, i=i) for c in ("dt 1/2", "implicitfast", "q → −q") for i in range(4)]
    return out


_PLAN = {}


def planner(robot):
    if robot not in _PLAN:
        _PLAN[robot] = A.Cyclic(A.Body(robot))
    return _PLAN[robot]


def run(job):
    plan = planner(job["robot"]); spec = copy.deepcopy(load("robots", job["robot"])); p = PERTURB.get(job.get("case"), {})
    for a in spec["arms"]:
        a["payload"] = p.get("payload", 0)
    spec["base"]["mass"] *= p.get("base", 1.0)
    T = Rotation.from_euler(job["axis"], 180, degrees=True) if job["kind"] == "half_turn" else targets()[job["i"]]
    if job.get("case") == "q → −q":
        T = Rotation.from_quat(-T.as_quat())
    rng = np.random.default_rng(job.get("i", 0)); kw = {}
    if p.get("w0"):
        v = rng.normal(size=3); kw["w0"] = R(p["w0"]) * v / np.linalg.norm(v)
    if job.get("case") == "dt 1/2":
        kw["dt"] = 2.5e-4
    if job.get("case") == "implicitfast":
        kw["integrator"] = "implicitfast"
    sense = (lambda Rb: Rb * Rotation.from_rotvec(rng.normal(0, R(p["noise"]), 3))) if p.get("noise") else None
    out = dict(job, angle=float(D(T.magnitude())))
    try:
        pl = A.Plant(spec, plan.home, **kw)
        drift = p.get("drift", True)
        s = A.slew(plan, pl, T, sense=sense, max_cycles=120 if drift else 40, drift=drift, keep=KEEP if p.get("w0") and drift else 0.0)
        s.pop("moves"); out.update(s); out["L"] = float(np.linalg.norm(pl.momentum() - pl.L0))
        if job["kind"] == "main" and job["robot"] == "space_arm2" and s["result"] == "OK":
            out["point"] = A.point(A.Direct(plan.b, plan.home), pl, T)
        pl.hold(10.0)                       # 終わってから 10 s、何もしない
        out["after10s"] = float(D(np.linalg.norm(F.error_body(pl.R, T))))
    except RuntimeError as e:
        out["result"] = str(e)
    return out


def check():
    rng = np.random.default_rng(1); Ra, Rb = Rotation.random(2000, random_state=1), Rotation.random(2000, random_state=2)
    qa, qb = F.quat(Ra), F.quat(Rb); res = {}
    m = np.zeros((2000, 3)); n = m.copy()
    for i in range(2000):
        mujoco.mju_subQuat(m[i], qb[i], qa[i]); mujoco.mju_subQuat(n[i], -qb[i], qa[i])
    e = F.error_body(Ra, Rb)
    res["姿勢の誤差: MuJoCo との差 [rad]"] = (abs(e - m).max(), 1e-12)
    res["q と −q の誤差の差 [rad]"] = (max(abs(e - F.error_body(Ra, F.rot(-qb))).max(), abs(m - n).max()), 1e-12)
    res["ROS の並びへの往復の差"] = (max(abs(F.from_ros(F.to_ros(qa)) - qa).max(), abs(Rotation.from_quat(F.to_ros(qa)).as_matrix() - Ra.as_matrix()).max()), 1e-12)
    res["誤差の大きさの最大 − π"] = (max(0.0, np.linalg.norm(e, axis=1).max() - np.pi), 1e-9)
    for a in (1e-10, np.pi - 1e-7):
        v = a * np.array([1, -2, 2]) / 3
        res[f"角度 {a:.3g} rad の往復の差"] = (abs(F.error_body(Ra[0], Ra[0] * Rotation.from_rotvec(v)) - v).max(), 1e-12)
    H = F.heading(Rotation.from_euler("ZYX", [40, 70, 25], degrees=True)).as_euler("ZYX", degrees=True)
    res["H のヨーが 40° か [deg]"] = (abs(H - [40, 0, 0]).max(), 1e-9)
    prev = Rotation.from_euler("z", 10, degrees=True)
    res["真下を向いたとき H は前回の向き"] = (F.error_body(F.heading(Rotation.from_euler("y", 90, degrees=True), prev), prev).max(), 1e-12)
    # Sim07 の点質量モデル（別の式）と、1 周の回転を比べる
    b = A.Body("space_arm1"); old = FloatingBody3D(60.0, (0.25, 0.4, 1.0), Arm3D((0.0, -0.27, 0.35), 4.0, 0.7, n_pts=400)); worst = wm = 0.0
    for _ in range(20):
        path = A.cone_path(np.array([R(-50), 0.0]), (R(rng.uniform(-150, 0)), R(rng.uniform(-40, 40)), R(rng.uniform(10, 45)), 1))
        if path is None or abs(path[:, 1]).max() > A.PITCH_MAX:
            continue
        Q = Rotation.identity()
        for p0, p1 in zip(path[:-1], path[1:]):
            Q = Q * Rotation.from_rotvec(old.omega((p0 + p1) / 2, p1 - p0))
        worst = max(worst, D((Q.inv() * b.turn(path)).magnitude())); wm = max(wm, D(Q.magnitude()))
        fine = np.vstack([np.linspace(x, y, 8, endpoint=False) for x, y in zip(path[:-1], path[1:])] + [path[-1:]])
        res["1 周の経路の分け方（8 倍細かく）の差 [deg]"] = (max(D((b.turn(fine).inv() * b.turn(path)).magnitude()), res.get("1 周の経路の分け方（8 倍細かく）の差 [deg]", (0,))[0]), 0.05)
    res[f"1 周の回転: Sim07 のモデルとの差 [deg]（最大 {wm:.0f}° の円錐）"] = (worst, 0.02)
    ok = True
    for k, (v, lim) in res.items():
        ok &= bool(v <= lim); print("OK " if v <= lim else "NG ", k, f"{v:.2e}（上限 {lim:g}）")
    return ok


def reach():
    """直接回せる範囲: 機体座標の 26 方向"""
    b = A.Body("space_arm2"); d = A.Direct(b, planner("space_arm2").home); out = []
    for v in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3):
        if v.any():
            out.append(dict(axis=v.tolist(), deg=float(D(A.direct_reach(d, v)))))
    return out


def main():
    t0 = time.time(); OUT.mkdir(exist_ok=True); J = jobs(); tmp = OUT / "main.part.jsonl"     # 途中で止めても続きから
    ident = lambda r: json.dumps({k: r[k] for k in ("kind", "robot", "i", "axis", "case") if k in r}, sort_keys=True)
    res = [json.loads(x) for x in tmp.read_text(encoding="utf-8").splitlines()] if tmp.exists() else []
    done = {ident(r) for r in res}; todo = sorted((j for j in J if ident(j) not in done), key=lambda j: "始め" not in j.get("case", ""))
    with Pool(N_PROC) as pool, tmp.open("a", encoding="utf-8") as fo:
        for k, r in enumerate(pool.imap_unordered(run, todo), len(res) + 1):
            res.append(r); fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
            if k % 10 == 0 or r["result"] != "OK":
                print(f"{k}/{len(J)} {time.time() - t0:.0f}s", r["kind"], r["robot"], r.get("case", r.get("axis", "")), r.get("i", ""), r["result"], flush=True)
    order = {ident(j): n for n, j in enumerate(J)}; res.sort(key=lambda r: order[ident(r)])
    (OUT / "main.json").write_text(json.dumps(dict(runs=res, reach=reach()), ensure_ascii=False, indent=0), encoding="utf-8"); tmp.unlink()
    print(f"{time.time() - t0:.0f} s"); summary()


def summary():
    d = json.loads((OUT / "main.json").read_text(encoding="utf-8")); rows = {}
    for r in d["runs"]:
        rows.setdefault((r["kind"], r["robot"], r.get("case", "")), []).append(r)
    for (k, rb, c), rs in rows.items():
        ok = [r for r in rs if r["result"] == "OK"]; g = lambda key: np.array([r[key] for r in ok])
        print(f"{k:9s} {rb} {c or '―'}: 到達 {len(ok)}/{len(rs)}", end="")
        if ok:
            kept = [x for r in ok for x in r["kept"]]
            if len(kept) > len(ok):
                print(f" | 保っている間のずれ 中央 {np.median(kept):.2f}° 最大 {max(kept):.2f}°", end="")
            print(f" | 目標までの角度 {g('angle').min():.0f}〜{g('angle').max():.0f}° | 周 中央 {np.median(g('cycles')):.0f} 最大 {g('cycles').max()}"
                  f" | 時間 中央 {np.median(g('t_ok')):.0f} 最大 {g('t_ok').max():.0f} s | 終わりの誤差 最大 {max(r['error'][-1] for r in ok):.2f}°"
                  f" | 10 s 後 最大 {g('after10s').max():.2f}° | 1 周の予測のずれ 最大 {max(max(r['predict_error'], default=0) for r in ok):.2f}° | トルク {g('tau').max():.0f} N·m | L の変化 {g('L').max():.0e}", end="")
        print()
        for r in rs:
            if r["result"] != "OK":
                print("    失敗:", r.get("i", r.get("axis")), r["result"], f"{r['angle']:.0f}° 残り {r.get('error', [np.nan])[-1]:.2f}° {r.get('cycles')} 周")
    pt = [r["point"] for r in d["runs"] if "point" in r]
    print(f"Direct で仕上げ: {sum(p[0] == 'OK' for p in pt)}/{len(pt)}、残りの誤差 最大 {max(p[1] for p in pt):.4f}°")
    print("Direct だけで回せる角度:", "  ".join(f"{r['axis']} {r['deg']:.1f}°" for r in sorted(d["reach"], key=lambda r: r["deg"])))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "check":
        sys.exit(not check())
    {"main": main, "summary": summary}[cmd]()
