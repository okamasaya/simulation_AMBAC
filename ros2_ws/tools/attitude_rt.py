"""姿勢制御の核（ambac_sim.attitude_ctrl）を、ROS なしで実時間に回して確かめる（段階 43）.

attitude_node と同じ組み合わせ：シミュレーターは sim_node の核（ambac_sim.core.Simulator）、100 Hz で測って指令する。
計画は別スレッドで計算し、その間もシミュレーションは実時間で進む（腕は止めて待つ）。

  .venv の python で: python ros2_ws/tools/attitude_rt.py [yaw90 roll90 pitch90 r0 r1 ...]   （r<i> は段階 40〜42 の種 40 の目標 i）
結果は data/field43/rt.json（--sync で、計画の間はシミュレーションを止めて比べる。rt_sync.json）。
合格の基準（回す前に決めた）：9 本すべて届き、残り 0.5° 未満。シミュレーションの実時間からの遅れが最大 0.1 秒未満。
届くまでの時間が、計画の間シミュレーションを止めた場合の 1.25 倍以下（計画を待つ間の腕の休みで遅くなる分）。
--ahead（段階 44、F255 の対策：動いている間に次の 1 周を先に計画する。rt_ahead.json）の基準（回す前に決めた）：
上と同じ 3 つを 9 本すべてで満たし、どの目標も先に計画しない場合（rt.json）より 10 % 以上は遅くならない。
--whole（F267 の対策：1 周の経路をまとめて渡す。--ahead も付ける。rt_whole.json）の基準（回す前に決めた）：
9 本すべて届き、残り 0.5° 未満、遅れ 0.1 秒未満。どの目標も rt_ahead.json の時間の 1.10 倍以下。
--tag=名前 で、結果のファイル名の後ろに付ける（目標を分けて並べて回すとき）。
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "")
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "ros2_ws" / "src" / "ambac_sim")]
from ambac_sim.attitude_ctrl import AttitudeController  # noqa: E402
from ambac_sim.core import Simulator  # noqa: E402

PERIOD = 0.01; LIMIT = 300.0       # 測って指令する周期 [s]、1 本の上限 [s]（シミュレーションの時刻）
AXES = {"roll90": ("x", 90), "pitch90": ("y", 90), "yaw90": ("z", 90)}


def target(name):
    if name in AXES:
        return Rotation.from_euler(AXES[name][0], AXES[name][1], degrees=True)
    return Rotation.random(24, random_state=40)[int(name[1:])]


def run(ctrl, name, realtime=True):
    sim = Simulator("space_arm2", "space", max_joint_rate=4.0)     # 経路の速さの最大 3 rad/s を制限しない
    R_t = target(name); ctrl.set_target(R_t); ctrl.plan_times.clear(); ctrl.pred_err.clear(); ctrl.used_ahead = 0
    dt = sim.m.opt.timestep; n = round(PERIOD / dt); wall0 = time.monotonic(); late = 0.0; err = []
    while sim.d.time < LIMIT:
        p, o = sim.base_pose(); _, w = sim.base_twist(); q, _, _ = sim.joint_state(); R = Rotation.from_quat(o)
        cmd = ctrl.update(sim.d.time, R, w, q)
        if cmd is not None:
            sim.set_targets(sim.joints, cmd) if not ctrl.whole else None
        path = ctrl.take_path()
        if path is not None:
            sim.set_trajectory(ctrl.joints, path[1], path[2], (name, path[0]))
        err.append(ctrl.error_deg(R))
        if ctrl.state in ("done", "failed"):
            break
        sim.step(n)
        if ctrl.whole and sim.traj_end is not None:
            ctrl.finished(sim.traj_id[1], sim.traj_end)
        if realtime:
            ahead = sim.d.time - (time.monotonic() - wall0)
            if ahead > 0:
                time.sleep(ahead)
            else:
                late = max(late, -ahead)
    wall = time.monotonic() - wall0; pt = np.array(ctrl.plan_times or [0.0])
    return dict(target=name, angle=float(np.degrees(R_t.magnitude())), result=ctrl.state, message=ctrl.message, cycles=ctrl.cycles,
                time=float(sim.d.time), error=float(err[-1]), wall=wall, late=late,
                plan_median=float(np.median(pt)), plan_max=float(pt.max()), plan_sum=float(pt.sum()),
                pred_err=list(ctrl.pred_err), used_ahead=ctrl.used_ahead)


if __name__ == "__main__":
    sync, ahead, whole = ("--" + k in sys.argv for k in ("sync", "ahead", "whole")); tag = "".join("_" + a[6:] for a in sys.argv if a.startswith("--tag="))
    sys.argv = [a for a in sys.argv if not a.startswith("--")]
    names = sys.argv[1:] or ["yaw90", "roll90", "pitch90"] + [f"r{i}" for i in range(6)]
    ctrl = AttitudeController("space_arm2", corridor_deg=5.0, threaded=not sync, ahead=ahead, whole=whole); out = []
    for nm in names:
        r = run(ctrl, nm, realtime=not sync); out.append(r)
        print(f"{nm:8s} {r['angle']:5.1f}° {r['result']:6s} {r['cycles']:3d} 周 {r['time']:6.1f} s（実時間 {r['wall']:6.1f} s、遅れ最大 {r['late']:.2f} s）"
              f" 残り {r['error']:.2f}° | 計画 中央 {r['plan_median']:.2f} 最大 {r['plan_max']:.2f} 合計 {r['plan_sum']:.1f} s"
              f" | 先の計画を使った {r['used_ahead']} 周", flush=True)
    f = ROOT / "data" / "field43" / (("rt_whole" if whole else "rt_sync" if sync else "rt_ahead" if ahead else "rt") + tag + ".json"); f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
