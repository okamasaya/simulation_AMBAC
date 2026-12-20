"""全部の機体を、1 つの RViz2 の画面で順番に動かして見せる。RViz2 を閉じると終わる.

  ros2 run ambac_sim show_all            全部の機体
  ros2 run ambac_sim show_all tracked_arm twin_track_arm
"""
import subprocess
import sys
import time

import rclpy
from ament_index_python.packages import get_package_share_directory
from rosgraph_msgs.msg import Clock
from visualization_msgs.msg import Marker, MarkerArray

from .motions import SHOW

STAGE = {"space_arm_leg": ("space", 8), **{k: v[:2] for k, v in SHOW.items()}}   # 機体: (ステージ, 見せる時間 [s])
WALL_LIMIT = 45.0   # 計算の遅い機体を打ち切る実時間 [s]


def main():
    robots = sys.argv[1:] or list(STAGE)
    bad = [r for r in robots if r not in STAGE]
    if bad:
        sys.exit(f"機体 {bad} はない（使える機体: {list(STAGE)}）")
    rclpy.init()
    node = rclpy.create_node("ambac_show")
    pub = node.create_publisher(MarkerArray, "/markers", 10)
    now = {"t": None}
    node.create_subscription(Clock, "/clock", lambda m: now.update(t=m.clock.sec + m.clock.nanosec * 1e-9), 10)
    config = get_package_share_directory("ambac_sim") + "/rviz/ambac.rviz"
    rviz = subprocess.Popen(["rviz2", "-d", config, "--ros-args", "-p", "use_sim_time:=true"])
    sim = None
    try:
        while rviz.poll() is None:
            for r in robots:
                stage, length = STAGE[r]
                sim = subprocess.Popen([sys.executable, "-m", "ambac_sim.sim_node", "--ros-args",
                                        "-p", f"robot:={r}", "-p", f"stage:={stage}"])
                now["t"], start, titled = None, None, 0.0
                while rviz.poll() is None and sim.poll() is None:
                    rclpy.spin_once(node, timeout_sec=0.05)
                    w = time.monotonic()
                    if now["t"] is None:
                        continue
                    start = start or w
                    if w - titled > 0.5:
                        mk = Marker(ns="title", id=0, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD, text=r)
                        mk.header.frame_id = "world"
                        mk.pose.position.z, mk.scale.z = 2.3, 0.2
                        mk.color.r = mk.color.g = mk.color.b = mk.color.a = 1.0
                        pub.publish(MarkerArray(markers=[mk]))
                        titled = w
                    if now["t"] >= length or w - start > WALL_LIMIT:
                        break
                if rviz.poll() is None and sim.poll() is not None:
                    sys.exit(f"{r} のノードが途中で終わった")
                print(f"{r}: {now['t'] or 0:.1f} s", flush=True)
                sim.kill()
                sim.wait()
                if rviz.poll() is not None:
                    break
                pub.publish(MarkerArray(markers=[Marker(action=Marker.DELETEALL)]))
    except KeyboardInterrupt:
        pass
    finally:
        for p in (sim, rviz):
            if p is not None and p.poll() is None:
                p.kill()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
