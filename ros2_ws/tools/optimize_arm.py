"""段差を越えるときの腕の動かし方を最適化する（ROS は使わない。CMA-ES、並列）.

  pixi run python tools/optimize_arm.py baseline          単純な腕の使い方で、基準を測る
  pixi run python tools/optimize_arm.py train ROBOT [世代数]  最適化（止めても続きから再開する）
  pixi run python tools/optimize_arm.py verify ROBOT      学習に使わない条件で検証する
  pixi run python tools/optimize_arm.py record ROBOT 高さ [m] ...  RViz2 で比べるための記録（recordings/arm_*.npz）

腕の規則: 機首の上がり up [rad]（先読み up + lead × 角速度）だけから、上腕と前腕の角度（水平が 0、上が正、世界座標）を決める。
          up = 0・15・30・45° での値を直線でつなぐ（計 8 個）＋ lead の 9 個を最適化する。
制約    : 腕と荷物が、床・段・車体・履帯から常に CLEAR 以上離れること（モデルでは接触しない設定なので、すり抜けを自分で調べる）。
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_scan as ts  # noqa: E402
from ambac.field.assembly import load  # noqa: E402
from ambac.field.ground import pitch_yaw, roll  # noqa: E402
from ambac_sim.core import Simulator  # noqa: E402

R, REC, ROOT = np.radians, ts.REC, ts.ROOT
KNOTS = R([0, 15, 30, 45])
CLEAR = 0.02
SCALE = 0.5                       # 最適化の変数 1 あたりの角度 [rad]
LEVEL = np.zeros(9)               # 腕を常に水平・前へ（最適化の出発点）
WORKERS = 10
TRAIN_H0, H_STEP = 0.175, 0.005


def rule(x, up, rate):
    u = np.clip(up + 0.5 * x[8] * rate, 0.0, KNOTS[-1])
    a, b = SCALE * np.interp(u, KNOTS, x[:4]), SCALE * np.interp(u, KNOTS, x[4:8])
    return np.clip(a - up, -2.6, 2.6), np.clip(b - a, -2.6, 2.6)   # 肩・肘の可動範囲 ±150°


class Clearance:
    """腕・荷物と、地形・自分の車体との最小の距離（負ならめり込み）"""

    def __init__(self, m):
        body = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in m.geom_bodyid]
        self.arm = [i for i, n in enumerate(body) if n.startswith("arm_")]
        self.rest = np.array([i for i in range(m.ngeom) if i not in self.arm])
        self.plane = m.geom_type[self.rest] == mujoco.mjtGeom.mjGEOM_PLANE

    def __call__(self, m, d):
        best = 0.3
        for a in self.arm:
            gap = np.linalg.norm(d.geom_xpos[self.rest] - d.geom_xpos[a], axis=1) - m.geom_rbound[self.rest] - m.geom_rbound[a]
            for b in self.rest[self.plane | (gap < best)]:
                best = min(best, mujoco.mj_geomDistance(m, d, a, b, 0.3, None))
        return best


def rollout(job):
    """job: robot, h（段の高さ）, dx, arm（"forward"/"level"/"active"/"down" または 9 個の数）, 省略可 t_max, mu, payload, speed, torque, save"""
    robot = load("robots", job["robot"])
    robot["arms"][0]["payload"] = job.get("payload", robot["arms"][0]["payload"])
    if job.get("torque"):         # 肩・肘のモーターのトルクの上限 [N·m]
        robot["actuator"]["torque_limit"] = job["torque"]
    stage = ts.stage_of("step", job["h"], job["dx"])
    stage["friction"] = job.get("mu", 0.6)
    s = Simulator(robot, stage)
    arm = job["arm"]
    x = LEVEL if arm == "level" else arm

    def target(p, rate):
        return ts.arm(arm, p) if isinstance(arm, str) and arm != "level" else rule(x, max(0.0, -p), -rate)

    names = ["arm_pitch", "arm_elbow1"]
    ia = [int(s.act[s.joints.index(n)]) for n in names]
    s.set_targets(names, target(0.0, 0.0))
    s.reset(s.target)
    clear = Clearance(s.m)
    chunk = int(round(ts.FRAME / s.m.opt.timestep))
    n_stuck = int(ts.STUCK / ts.FRAME)
    x0, p_old, rate = s.d.qpos[0], 0.0, 0.0
    xs, qs, up_max, gap, tau, tag, k = [], [], 0.0, 1.0, 0.0, None, 0
    while s.d.time < ts.SETTLE + job.get("t_max", 25.0) and not tag:
        p = pitch_yaw(s.d.qpos)[0]
        rate += 0.3 * ((p - p_old) / ts.FRAME - rate)      # 角速度は差分をならして使う
        p_old = p
        s.set_targets(names, target(p, rate))
        s.set_velocity(job.get("speed", ts.SPEED) if s.d.time >= ts.SETTLE else 0.0)
        if k % 3 == 0 or job.get("dense"):
            gap = min(gap, clear(s.m, s.d))
        xs.append(s.d.qpos[0])
        if job.get("save"):
            qs.append(s.d.qpos.astype(np.float32))
        k += 1
        try:
            s.step(chunk)
        except RuntimeError:
            tag = "発散"
            break
        p = pitch_yaw(s.d.qpos)[0]
        up_max = max(up_max, -p)
        tau = max(tau, float(np.abs(s.d.actuator_force[ia]).max())) if s.d.time > ts.SETTLE else 0.0
        if abs(p) > R(80) or abs(roll(s.d.qpos)) > R(80):
            tag = "転倒"
        elif s.d.qpos[0] - x0 > 1.7:
            tag = "OK"
        elif len(xs) > n_stuck + 30 and np.ptp(xs[-n_stuck:]) < 0.005:
            tag = "停止"
    tag = tag or "時間切れ"
    if job.get("save"):
        np.savez_compressed(REC / job["save"], qpos=np.array(qs), dt=chunk * s.m.opt.timestep, robot=job["robot"],
                            stage=json.dumps(stage), strat=job.get("label", "opt"), result=tag)
    out = {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in job.items() if k != "save"}
    return dict(out, result=tag, clear_m=round(float(gap), 4), progress_m=round(float(max(xs) - x0), 3), time_s=round(s.d.time - ts.SETTLE, 2),
                nose_up_deg=round(float(np.degrees(up_max)), 1), arm_torque_Nm=round(tau, 0), feasible=bool(gap >= CLEAR))


def fitness(o):
    f = 2.0 - 0.5 * o["nose_up_deg"] / 80 if o["result"] == "OK" else min(o["progress_m"] / 1.7, 1.0)
    return f - (3.0 + 20 * (CLEAR - o["clear_m"]) if not o["feasible"] else 0.0)   # 制約を破ったら、必ず失敗より低くする


def table(out, key, heights):
    rows = {}
    for o in out:
        rows.setdefault(key(o), {}).setdefault(o["h"], []).append(o)
    for k, r in rows.items():
        cell = [f"{h * 100:g}:{sum(o['result'] == 'OK' for o in r[h])}/{len(r[h])}" for h in heights if h in r]
        every = [o for v in r.values() for o in v]
        print(f"{k:34s} " + " ".join(cell) + f" | 最小すき間 {min(o['clear_m'] for o in every) * 100:+.1f} cm, 腕のトルク最大 {max(o['arm_torque_Nm'] for o in every):.0f} N·m", flush=True)


def baseline():
    H = [0.165, 0.17, 0.175, 0.18, 0.185, 0.19, 0.195, 0.20]
    js = [dict(robot=r, h=h, dx=dx, arm=a) for r in ts.ROBOTS[:2] for a in ("forward", "level") for h in H for dx in ts.FINE_DX]
    js += [dict(robot=r, h=0.17, dx=0.0, arm=a) for r in ts.ROBOTS[:2] for a in ("down", "active")]
    with Pool(WORKERS) as pool:
        out = pool.map(rollout, js, chunksize=1)
    (REC / "opt_baseline.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    table(out, lambda o: f"{o['robot']} {o['arm']}", H)


def train(robot, gens=25, pop=15):
    """CMA-ES（大きいほど良い）。世代ごとに段の位置を 2 通り引き直し、母集団の 1/3 以上が両方越えたら段を 5 mm 高くする"""
    f = REC / f"opt_{robot}.json"
    n, mu = 9, pop // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1 / (w**2).sum()
    cs, cc = (me + 2) / (n + me + 5), (4 + me / n) / (n + 4 + 2 * me / n)
    c1 = 2 / ((n + 1.3)**2 + me); cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2)**2 + me))
    ds, chi = 1 + cs + 2 * max(0, np.sqrt((me - 1) / (n + 1)) - 1), np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    st = json.loads(f.read_text()) if f.exists() else dict(gen=0, m=LEVEL.tolist(), sigma=0.35, C=np.eye(n).tolist(), ps=[0.0] * n, pc=[0.0] * n, h=TRAIN_H0, log=[])
    base = REC / "opt_linked_track_arm.json"
    if not f.exists() and robot != "linked_track_arm" and base.exists():   # 先に求めた規則から始める
        st.update(m=json.loads(base.read_text())["m"], sigma=0.3, h=0.20)
    with Pool(WORKERS) as pool:
        while st["gen"] < gens:
            g, t0 = st["gen"], time.time()
            rng = np.random.default_rng(1000 + g)
            m, C, ps, pc, sg, h = np.array(st["m"]), np.array(st["C"]), np.array(st["ps"]), np.array(st["pc"]), st["sigma"], st["h"]
            D, B = np.linalg.eigh(C); D = np.sqrt(np.maximum(D, 1e-12))
            y = (rng.normal(size=(pop, n)) * D) @ B.T
            y[0] = 0                                     # 中心そのものも毎回測る
            X = m + sg * y
            dxs = rng.uniform(0, 0.04, 2)
            out = pool.map(rollout, [dict(robot=robot, h=h, dx=float(dx), arm=x.tolist(), t_max=20.0) for x in X for dx in dxs], chunksize=1)
            F = np.array([fitness(o) for o in out]).reshape(pop, 2).mean(1)
            both = np.array([o["result"] == "OK" and o["feasible"] for o in out]).reshape(pop, 2).all(1)
            best = np.argsort(-F)[:mu]
            yw = w @ y[best]
            m = m + sg * yw
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ yw) / D))
            hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs)**(2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chi
            pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * me) * yw
            C = (1 - c1 - cm) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C) + cm * (y[best].T * w) @ y[best]
            sg = float(np.clip(sg * np.exp(cs / ds * (np.linalg.norm(ps) / chi - 1)), 0.05, 0.6))
            st["log"].append(dict(gen=g, h=h, passed=int(both.sum()), best=float(F.max()), center=float(F[0]), x_best=X[best[0]].tolist(), m=m.tolist()))
            print(f"世代 {g:2d} 段 {h * 100:.1f} cm: 越えた {both.sum():2d}/{pop}, 最良 {F.max():+.3f}, 中心 {F[0]:+.3f}, sigma {sg:.2f} ({time.time() - t0:.0f} s)", flush=True)
            if both.sum() >= pop / 3:
                h = round(h + H_STEP, 4)
            st.update(gen=g + 1, m=m.tolist(), sigma=sg, C=C.tolist(), ps=ps.tolist(), pc=pc.tolist(), h=h)
            tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(st)); os.replace(tmp, f)


# 手作りの規則: 腕を水平に近づけるが、車体に対して 22° より下げない（車体の前の角に当たらないように）
LIMITED = np.r_[np.maximum(0, KNOTS - R(22)) / SCALE, np.maximum(0, KNOTS - R(22)) / SCALE, 0.0]
HOLD_DX = [0.004, 0.010, 0.018, 0.023, 0.033]     # 検証用の段の位置（基準の測定と別の値。学習は 0〜0.04 の乱数）
SIMPLE_H = [0.165, 0.17, 0.175, 0.18, 0.185, 0.19, 0.195, 0.20, 0.205]
OPT_H = [0.17, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27]
VERIFY_H = sorted({*SIMPLE_H, *OPT_H})


def verify(robot):
    x = json.loads((REC / f"opt_{robot}.json").read_text())["m"]
    arms = {"forward": "forward", "limited": LIMITED.tolist(), "opt": x}
    js = [dict(robot=robot, h=h, dx=dx, arm=a, label=k, cond="標準", t_max=50.0, dense=True)
          for k, a in arms.items() for h in (OPT_H if k == "opt" else SIMPLE_H) for dx in HOLD_DX]
    for cond, kw in (("mu=0.5", dict(mu=0.5)), ("mu=0.7", dict(mu=0.7)), ("荷物 5 kg", dict(payload=5.0)), ("荷物 15 kg", dict(payload=15.0)),
                     ("0.10 m/s", dict(speed=0.10)), ("0.20 m/s", dict(speed=0.20))):
        js += [dict(robot=robot, h=h, dx=dx, arm=a, label=k, cond=cond, t_max=50.0, dense=True, **kw)
               for k, a in arms.items() for h in ((0.17, 0.20, 0.23) if k == "opt" else (0.17, 0.18)) for dx in HOLD_DX[:3]]
    with Pool(WORKERS) as pool:
        out = pool.map(rollout, js, chunksize=1)
    (REC / f"opt_verify_{robot}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    for o in out:                 # すき間が足りない走行は、越えても成功に数えない
        if o["result"] == "OK" and not o["feasible"]:
            o["result"] = "接触"
    table(out, lambda o: f"{o['robot'][:6]} {o['label']:8s} {o['cond']}", VERIFY_H)
    u = KNOTS
    print("最適化した規則（世界座標の角度。上が正）: 機首", np.degrees(u).round(), "° で 上腕", np.degrees(SCALE * np.array(x[:4])).round(1),
          "前腕", np.degrees(SCALE * np.array(x[4:8])).round(1), f"先読み {0.5 * x[8]:+.2f} s")


def record(robot, heights):
    """同じ段差で、伸ばす・手作り・最適化の 3 つを再生用に記録する"""
    x = json.loads((REC / f"opt_{robot}.json").read_text())["m"]
    js = [dict(robot=robot, h=h, dx=HOLD_DX[1], arm=a, label=k, dense=True, save=f"arm_{robot}_{h * 100:g}cm_{k}.npz")
          for h in heights for k, a in (("forward", "forward"), ("limited", LIMITED.tolist()), ("opt", x))]
    with Pool(min(WORKERS, len(js))) as pool:
        for o in pool.map(rollout, js, chunksize=1):
            print(o["robot"], o["h"], o["label"], o["result"], f"すき間 {o['clear_m'] * 100:+.1f} cm", f"機首 {o['nose_up_deg']}°", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "baseline":
        baseline()
    elif mode == "train":
        train(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 25)
    elif mode == "record":
        record(sys.argv[2], [float(v) for v in sys.argv[3:]])
    elif mode == "verify":
        verify(sys.argv[2])
