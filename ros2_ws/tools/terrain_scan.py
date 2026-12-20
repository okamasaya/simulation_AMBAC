"""履帯の 3 機体で、段差の高さ・坂の角度・腕の姿勢を変えて走らせ、越えられる限界を調べる（ROS は使わない）.

  pixi run python tools/terrain_scan.py check   過去の結果（段階 10）と数回だけ比べる
  pixi run python tools/terrain_scan.py run     全部（途中で止めても、続きから再開する）
  pixi run python tools/terrain_scan.py fine    段差の境目（15.5〜19.5 cm）を 5 mm 刻み・段の位置 3 通り・制限 50 秒で
  pixi run python tools/terrain_scan.py report  表にまとめる（data/ros2_terrain.json・ros2_terrain_summary.txt）

条件は段階 10（sims/field10_linked_track.py）に合わせる：周速 0.15 m/s、μ = 0.6、段は x = 0.9 m から、坂は x = 0.7 m から。
判定: 段差は 1.7 m 進んだら成功、坂は斜面を約 1.35 m 上ったら成功（その時点で打ち切る）。機首・横の傾きが 80° を超えたら転倒。
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "ros2_ws/src/ambac_sim")]
from ambac.field.ground import pitch_yaw, roll  # noqa: E402
from ambac_sim.core import Simulator  # noqa: E402

REC = ROOT / "ros2_ws" / "recordings"      # 再生用の記録（git には入れない）
R = np.radians
SPEED, SETTLE, T_MAX, STUCK = 0.15, 0.5, 25.0, 6.0
FRAME = 1 / 30
ROBOTS = ["twin_track_arm", "linked_track_arm", "tracked_arm"]
HEIGHTS = [0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25]
ANGLES = [10, 15, 20, 25, 28, 31]
FINE_H = [0.155, 0.16, 0.165, 0.17, 0.175, 0.18, 0.185, 0.19, 0.195]
FINE_DX = [0.0, 0.013, 0.027]   # 段の位置のずれ [m]。履板（4 cm 間隔）が角に当たる位相を変える
POSES = {"down": (R(-20), R(-70)), "forward": (0.0, 0.0), "back": (R(135), R(-100))}


def stage_of(kind, v, dx=0.0):
    ob = {"type": "step", "x": 0.9 + dx, "height": v} if kind == "step" else {"type": "slope", "x": 0.7, "angle": v, "length": 4.0}
    return {"name": f"{kind}{v}", "gravity": 9.80665, "friction": 0.6, "obstacles": [ob]}


def arm(strat, pitch):
    """肩と肘の目標角。active は、機首が上がるほど腕を水平に前へ伸ばす（段階 10 と同じ）"""
    if strat != "active":
        return POSES[strat]
    up = max(0.0, -pitch)
    s = min(1.0, up / R(22.5))
    return R(-20) * (1 - s) - up, R(-70) * (1 - s)


def name_of(job):
    return "_".join(str(x) for x in job)


def trial(job):
    robot, kind, v, strat = job[:4]
    dx, t_max = job[4:] if len(job) > 4 else (0.0, T_MAX)
    w0 = time.perf_counter()
    stage = stage_of(kind, v, dx)
    s = Simulator(robot, stage)
    names = ["arm_pitch", "arm_elbow1"]
    s.set_targets(names, arm(strat, 0.0))
    s.reset(s.target)
    chunk = int(round(FRAME / s.m.opt.timestep))
    x0 = s.d.qpos[0]
    qs, xs, pitch_max, tag = [], [], 0.0, None
    n_stuck = int(STUCK / FRAME)
    while s.d.time < SETTLE + t_max:
        p = pitch_yaw(s.d.qpos)[0]
        s.set_targets(names, arm(strat, p))
        s.set_velocity(SPEED if s.d.time >= SETTLE else 0.0)
        qs.append(s.d.qpos.astype(np.float32))
        xs.append(s.d.qpos[0])
        try:
            s.step(chunk)
        except RuntimeError:
            tag = "発散"
            break
        p, yaw = pitch_yaw(s.d.qpos)
        pitch_max = max(pitch_max, -p)
        if abs(p) > R(80) or abs(roll(s.d.qpos)) > R(80):
            tag = "転倒"
        elif kind == "step" and s.d.qpos[0] - x0 > 1.7:
            tag = "OK"
        elif kind == "slope" and s.d.qpos[2] > 1.5 * np.sin(R(v)) * 0.9:
            tag = "OK"
        elif len(xs) > n_stuck + 30 and np.ptp(xs[-n_stuck:]) < 0.005:
            tag = "停止"
        if tag:
            break
    tag = tag or "時間切れ"
    if tag != "発散":
        qs.append(s.d.qpos.astype(np.float32))
    REC.mkdir(exist_ok=True)
    tmp = REC / (name_of(job) + ".tmp.npz")
    np.savez_compressed(tmp, qpos=np.array(qs), dt=chunk * s.m.opt.timestep, robot=robot, stage=json.dumps(stage), strat=strat, result=tag)
    out = dict(robot=robot, kind=kind, value=v, arm=strat, dx=dx, t_max=t_max, result=tag, time_s=round(s.d.time - SETTLE, 2),
               progress_m=round(float(s.d.qpos[0] - x0), 3), side_m=round(float(s.d.qpos[1]), 3),
               nose_up_deg=round(float(np.degrees(pitch_max)), 1), yaw_deg=round(float(np.degrees(pitch_yaw(s.d.qpos)[1])), 1),
               wall_s=round(time.perf_counter() - w0, 1))
    os.replace(tmp, REC / (name_of(job) + ".npz"))
    (REC / (name_of(job) + ".json")).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def jobs():
    return [(r, "step", h, a) for r in ROBOTS for h in HEIGHTS for a in ("down", "forward", "back", "active")] + \
           [(r, "slope", g, a) for r in ROBOTS for g in ANGLES for a in ("down", "forward", "back")]


def fine_jobs():
    return [(r, "step", h, a, dx, 50.0) for r in ROBOTS[:2] for h in FINE_H for a in ("down", "forward", "active") for dx in FINE_DX]


def check():
    old = json.loads((ROOT / "data/field10_linked_track.json").read_text(encoding="utf-8"))["results"]
    js = [("linked_track_arm", k, v, a) for k, v, a in (("step", 0.10, "down"), ("step", 0.15, "back"), ("step", 0.20, "down"),
                                                         ("slope", 25, "down"), ("slope", 34, "down"))]
    bad = 0
    with Pool(5) as pool:
        for j, o in zip(js, pool.imap(trial, js)):
            was = old[f"{j[1]}_{j[2]}_{j[3]}"]["result"]
            same = (o["result"] == "OK") == (was == "OK")
            bad += not same
            print("一致" if same else "不一致", name_of(j), "今回:", o["result"], "段階 10:", was, o, flush=True)
    return bad


def run(workers=8, todo=None):
    order = sorted(todo or jobs(), key=lambda j: ROBOTS.index(j[0]))   # 遅い機体から
    todo = [j for j in order if not (REC / (name_of(j) + ".json")).exists()]
    print(f"{len(order)} 試行のうち、残り {len(todo)}（{workers} 並列）", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for i, o in enumerate(pool.imap_unordered(trial, todo), 1):
            print(f"[{i}/{len(todo)} {time.time() - t0:.0f}s] {o['robot']} {o['kind']} {o['value']} {o['arm']}: {o['result']} ({o['wall_s']} s)", flush=True)


def report():
    import mujoco
    out = [json.loads((REC / (name_of(j) + ".json")).read_text(encoding="utf-8")) for j in jobs()]
    get = {(o["robot"], o["kind"], o["value"], o["arm"]): o for o in out}
    lines = ["注意: 腕と荷物は段・車体と接触しない設定。down と active は、荷物が段に約 9〜13 cm めり込む（不可能な動きを含む）"]
    for kind, vals, arms, unit in (("step", HEIGHTS, ("down", "forward", "back", "active"), "m"), ("slope", ANGLES, ("down", "forward", "back"), "deg")):
        lines.append(f"=== {'段差' if kind == 'step' else '坂'} ===")
        for r in ROBOTS[::-1]:
            for a in arms:
                tags = [get[r, kind, v, a]["result"] for v in vals]
                # 途中に失敗を挟まずに成功し続けた範囲の上限
                lim = 0
                for v, t in zip(vals, tags):
                    if t != "OK":
                        break
                    lim = v
                lines.append(f"{r:17s} {a:8s} 限界 {lim:<5} {unit} | " + " ".join(f"{v}:{t}" for v, t in zip(vals, tags)))
    fine = [REC / (name_of(j) + ".json") for j in fine_jobs()]
    if all(f.exists() for f in fine):
        fine = [json.loads(f.read_text(encoding="utf-8")) for f in fine]
        out += fine
        lines.append("=== 段差の境目（段の位置 3 通りのうち、越えられた回数。制限 50 秒）===")
        for r in ROBOTS[:2]:
            for a in ("down", "forward", "active"):
                n = [sum(o["result"] == "OK" for o in fine if (o["robot"], o["arm"], o["value"]) == (r, a, h)) for h in FINE_H]
                lines.append(f"{r:17s} {a:8s} " + " ".join(f"{h * 100:g}cm:{k}/3" for h, k in zip(FINE_H, n)))
    text = "\n".join(lines)
    print(text)
    (ROOT / "data/ros2_terrain_summary.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    (ROOT / "data/ros2_terrain.json").write_text(json.dumps(dict(
        conditions=dict(speed=SPEED, t_max=T_MAX, friction=0.6, timestep=5e-4, mujoco=mujoco.__version__), results=out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        sys.exit(check())
    if mode in ("run", "fine"):
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 8, fine_jobs() if mode == "fine" else None)
    else:
        report()
