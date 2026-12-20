"""記録した走行（tools/terrain_scan.py の recordings/*.npz）を、RViz2 で実時間の速さで再生する.

  ros2 run ambac_sim replay 記録1.npz 記録2.npz ...   RViz2 を閉じるまで繰り返す（--once で 1 回だけ）

先に計算してあるので、計算の遅い機体もスローにならない。/clock・/joint_states・/odom・TF・/markers を出す。
"""
import json
import subprocess
import sys
import time

import mujoco
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from visualization_msgs.msg import Marker, MarkerArray

from .core import Simulator
from .sim_node import StateNode

HOLD = 2.0    # 終わりの姿勢を見せる時間 [s]
COLOR = {"OK": (0.4, 1.0, 0.4)}   # 題名の色。成功は緑、ほかは赤
RESULT = {"OK": "OK", "転倒": "TIPPED", "停止": "STUCK", "時間切れ": "TIMEOUT", "発散": "DIVERGED"}


class Replay(StateNode):
    def __init__(self):
        super().__init__("ambac_replay")

    def load(self, path):
        with np.load(path) as z:
            self.q, self.dt = z["qpos"].astype(float), float(z["dt"])
            stage, self.result = json.loads(str(z["stage"])), str(z["result"])
            robot, strat = str(z["robot"]), str(z["strat"])
        self.sim = Simulator(robot, stage)
        ob = (stage["obstacles"] or [{"type": "space"}])[0]
        what = {"step": lambda: f"step_{ob['height'] * 100:g}cm\narm_", "slope": lambda: f"slope_{ob['angle']:g}deg\narm_",
                "space": lambda: "target_"}[ob["type"]]()
        self.title = f"{robot}\n{what}{strat}"   # RViz2 は空白を広く描くので、行を分ける

    def show(self, k):
        s = self.sim
        s.d.qpos[:] = self.q[k]
        if 0 < k < len(self.q):
            mujoco.mj_differentiatePos(s.m, s.d.qvel, self.dt, self.q[k - 1], self.q[k])
        else:
            s.d.qvel[:] = 0
        s.d.time = k * self.dt
        mujoco.mj_forward(s.m, s.d)
        s.d.actuator_force[:] = 0   # 力は記録していない
        self.count = 0              # 毎回 /markers も出す
        self.publish()

    def label(self, done):
        mk = Marker(ns="title", id=0, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD,
                    text=self.title + (f"\n{RESULT[self.result]}" if done else "\n "))
        mk.header.frame_id = "world"
        mk.pose.position.x, mk.pose.position.y, mk.pose.position.z, mk.scale.z = 1.2, 1.0, 1.9, 0.16
        mk.color.r, mk.color.g, mk.color.b = COLOR.get(self.result, (1.0, 0.4, 0.4)) if done else (1.0, 1.0, 1.0)
        mk.color.a = 1.0
        self.pub_mk.publish(MarkerArray(markers=[mk]))


def main():
    once = "--once" in sys.argv
    files = [a for a in sys.argv[1:] if a != "--once"]
    if not files:
        sys.exit(__doc__)
    rclpy.init()
    node = Replay()
    config = get_package_share_directory("ambac_sim") + "/rviz/terrain.rviz"
    rviz = subprocess.Popen(["rviz2", "-d", config, "--ros-args", "-p", "use_sim_time:=true"])
    try:
        end = time.monotonic() + 30
        while node.pub_mk.get_subscription_count() == 0 and rviz.poll() is None and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        while rviz.poll() is None:
            for f in files:
                node.load(f)
                node.pub_mk.publish(MarkerArray(markers=[Marker(action=Marker.DELETEALL)]))
                print("再生:", *node.title.split("\n"), node.result, flush=True)
                start, last, titled = time.monotonic(), -1, 0.0
                length = (len(node.q) - 1) * node.dt
                while rviz.poll() is None:
                    t = time.monotonic() - start
                    k = min(int(t / node.dt), len(node.q) - 1)
                    if k != last:
                        node.show(k)
                        last = k
                    if time.monotonic() - titled > 0.3:
                        node.label(t >= length)
                        titled = time.monotonic()
                    if t > length + HOLD:
                        break
                    rclpy.spin_once(node, timeout_sec=0.003)
                if rviz.poll() is not None:
                    break
            if once:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if rviz.poll() is None:
            rviz.kill()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
