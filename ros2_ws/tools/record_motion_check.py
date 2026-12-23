"""本物の ROS 2 で、姿勢制御の動きを record_motion で記録し、/markers と比べる（段階 48）.

  pixi run python tools/record_motion_check.py <yaw|pitch> 出力.json [秒]     （ROS_DOMAIN_ID を分ければ並べて回せる）
/markers はシミュレーターが別に出している表示用の形状。時刻が付いていないので、届いた時の前後 0.3 秒で一番近い記録と比べる。
合格の基準（回す前に決めた）：
  1. 目標（90°）へ届いた動きが入っている（最後の向きと目標の差が 5° 以内）
  2. 比べた /markers の 99 % 以上が 0.1 mm 以内、すべて 1 mm 以内
  3. 記録の一番長い抜けが 0.05 秒以下
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import QuaternionStamped
from rosgraph_msgs.msg import Clock
from scipy.spatial.transform import Rotation
from visualization_msgs.msg import MarkerArray

from ambac_sim import motion_file as F

AXIS = {"roll": "x", "pitch": "y", "yaw": "z"}


def main(goal, out, sec):
    run = lambda mod, *a: subprocess.Popen([sys.executable, "-m", f"ambac_sim.{mod}", *a])     # noqa: E731
    P = [run("sim_node", "--ros-args", "-r", "__node:=ambac_sim", "-p", "robot:=space_arm2", "-p", "stage:=space", "-p", "demo:=false", "-p", "max_joint_rate:=4.0"),
         run("attitude_node", "--ros-args", "-r", "__node:=ambac_attitude")]
    want, now, seen = Rotation.from_euler(AXIS[goal], 90, degrees=True), [0.0], []
    try:
        rclpy.init(); n = rclpy.create_node("record_check"); pub = n.create_publisher(QuaternionStamped, "target_attitude", 10)
        n.create_subscription(Clock, "/clock", lambda m: now.__setitem__(0, m.clock.sec + m.clock.nanosec * 1e-9), 50)
        n.create_subscription(MarkerArray, "markers", lambda m: seen.append((now[0], [[k.pose.position.x, k.pose.position.y, k.pose.position.z]
                              for k in m.markers if k.ns == "ambac"])), 50)

        def spin(s, stop=lambda: False):
            t = time.time()
            while time.time() - t < s and not stop():
                rclpy.spin_once(n, timeout_sec=0.02)
        spin(45, lambda: pub.get_subscription_count() > 0)
        if not pub.get_subscription_count():
            raise RuntimeError("attitude_node が 45 秒たっても準備できない")
        rec = run("record_motion", out, "--seconds", str(sec)); P.append(rec)
        spin(20, lambda: n.count_subscribers("/joint_states") >= 2); spin(1)
        q = want.as_quat(); m = QuaternionStamped(); m.header.frame_id = "world"
        m.quaternion.x, m.quaternion.y, m.quaternion.z, m.quaternion.w = map(float, q); pub.publish(m)
        spin(sec + 20, lambda: rec.poll() is not None)
        if rec.poll() != 0:
            raise RuntimeError(f"record_motion が正しく終わらなかった（{rec.poll()}）")
    finally:
        for p in P:
            p.kill(); p.wait()
    data = F.load(out); t = np.array(data["time"]); S = np.array([F.shape_positions(data, k) for k in range(len(t))])
    seen, off = [(c, np.array(x)) for c, x in seen if len(x) == S.shape[1]], data["start_time"]
    err = []
    for c, x in seen:
        near = np.abs(t - (c - off)) <= 0.3
        if 0.3 < c - off < t[-1] - 0.3 and near.any():
            err.append(np.linalg.norm(S[near] - x, axis=2).max(axis=1).min() * 1000)
    err = np.array(err); left = np.degrees((want.inv() * Rotation.from_quat(data["base_quat"][-1])).magnitude()); gap = float(np.diff(t).max())
    r = dict(goal=goal, seconds=float(t[-1]), samples=len(t), left_deg=float(left), markers=len(err), within_01mm=float((err <= 0.1).mean()),
             max_mm=float(err.max()), gap_ms=gap * 1000, ok=bool(left <= 5 and (err <= 0.1).mean() >= 0.99 and err.max() <= 1 and gap <= 0.05))
    print("RESULT", json.dumps(r, ensure_ascii=False)); return r


if __name__ == "__main__":
    r = main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 40.0)
    sys.exit(0 if r["ok"] else 1)
