"""回転が残った胴体を、ROS 2 のノードで目標へ向けて保つ（段階 47。B-1）.

  pixi run python tools/attitude_spin_ros.py <番号 i> [cone]     （ROS_DOMAIN_ID を分ければ並べて回せる）
始めの回転 0.5°/s、向きは段階 44 と同じ乱数の i 番。目標はヨー 90°。届いた後 30 秒保つ。結果は data/field47/ros_S<i>.json（cone なら ros_C<i>。環境変数 FIELD=field49 で書き出し先を変える）。
合格の基準（回す前に決めた）：i = 0・1・2 とも 90 秒以内に届き、30 秒保つ間のずれの最大が 4.3° 以下（ROS なしの段階 46 と同じ線）
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import QuaternionStamped
from std_msgs.msg import Float64, String

OUT = Path(__file__).resolve().parents[2] / "data" / os.environ.get("FIELD", "field47"); KEEP = 30.0


def main(i, shapes):
    v = np.random.default_rng(i).normal(size=3); w = [float(x) for x in 0.5 * v / np.linalg.norm(v)]; st, dev = [], []
    P = [subprocess.Popen([sys.executable, "-m", "ambac_sim.sim_node", "--ros-args", "-r", "__node:=ambac_sim", "-p", "robot:=space_arm2", "-p", "stage:=space",
                           "-p", "demo:=false", "-p", "max_joint_rate:=4.0", "-p", f"spin_deg_s:={w}"]),
         subprocess.Popen([sys.executable, "-m", "ambac_sim.attitude_node", "--ros-args", "-r", "__node:=ambac_attitude", "-p", f"shapes:={str(shapes).lower()}"])]
    try:
        rclpy.init(); n = rclpy.create_node("spin_test")
        n.create_subscription(String, "/ambac_attitude/status", lambda m: st.append(m.data), 50)
        n.create_subscription(Float64, "/ambac_attitude/error_deg", lambda m: dev.append(m.data), 50)
        pub = n.create_publisher(QuaternionStamped, "target_attitude", 10)

        def spin(sec, stop=lambda: False):
            t = time.time()
            while time.time() - t < sec and not stop():
                rclpy.spin_once(n, timeout_sec=0.05)
            return time.time() - t
        spin(45, lambda: pub.get_subscription_count() > 0)
        if not pub.get_subscription_count():
            raise RuntimeError("attitude_node が 45 秒たっても準備できない")      # F269
        spin(1)
        m = QuaternionStamped(); m.header.frame_id = "world"; m.quaternion.z = m.quaternion.w = 0.7071068; pub.publish(m)
        t = spin(90, lambda: any("届いた" in s or "失敗" in s for s in st)); ok = any("届いた" in s for s in st); dev.clear()
        if ok:
            spin(KEEP)
        d = np.array(dev or [np.nan]); r = dict(i=i, shapes=shapes, spin=w, ok=ok, time=t, last=[s for s in st if "届いた" in s][:1], n=len(d), dev_max=float(d.max()),
                                               dev_med=float(np.median(d)), in1=float((d <= 1).mean()))
        OUT.mkdir(exist_ok=True); (OUT / f"ros_{'S' if shapes else 'C'}{i}.json").write_text(json.dumps(r, ensure_ascii=False, indent=0), encoding="utf-8"); print("RESULT", r)
    finally:
        for p in P:
            p.kill(); p.wait()


if __name__ == "__main__":
    main(int(sys.argv[1]), "cone" not in sys.argv[2:])
