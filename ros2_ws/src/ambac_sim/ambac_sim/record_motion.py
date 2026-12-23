"""動いている機体の動きを記録し、Maya などで読めるファイル（ambac-motion）にする.

  ros2 run ambac_sim record_motion 出力.json                       Ctrl+C で終えて保存
  ros2 run ambac_sim record_motion 出力.json --seconds 30          シミュレーションの 30 秒で終える
  ほかの機体は --robot 名前 --stage 名前（sim_node に渡したものと同じにする）

/joint_states と /odom を、同じ時刻どうしで組にして記録する。シミュレーターが最初に戻されたら、そこから記録し直す。
"""
import argparse
import sys

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState

from .core import Simulator
from .motion_file import Recording

GAP_WARN = 0.05    # 記録がこれより長く抜けたら知らせる [s]


class Recorder(Node):
    def __init__(self, robot, stage, rate, seconds):
        super().__init__("ambac_record_motion")
        self.rec, self.dt, self.seconds = Recording(Simulator(robot, stage)), 1.0 / rate if rate else 0.0, seconds
        self.joints, self.wait_js, self.wait_od, self.done, self.error, self.last = self.rec.sim.joints, {}, {}, False, None, -1.0
        self.pairs = self.next = 0
        self.create_subscription(JointState, "joint_states", lambda m: self.on(m, self.wait_js, self.wait_od), 500)
        self.create_subscription(Odometry, "odom", lambda m: self.on(m, self.wait_od, self.wait_js), 500)
        self.get_logger().info(f"記録の用意ができた（{robot}・{stage}）")

    def on(self, msg, mine, other):
        ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if ns * 1e-9 < self.last - 0.5:
            self.get_logger().warning("シミュレーターが最初に戻された。記録し直す")
            self.rec.clear(); self.wait_js.clear(); self.wait_od.clear(); self.last = -1.0
        mine[ns] = msg
        if ns in other:
            self.pair(ns * 1e-9, self.wait_js[ns], self.wait_od[ns])
            for w in (self.wait_js, self.wait_od):      # 相手の来なかった古いものも捨てる
                for k in [k for k in w if k <= ns]:
                    del w[k]

    def pair(self, t, js, od):
        if self.done:
            return
        if sorted(js.name) != sorted(self.joints):
            self.error = f"関節が合わない。流れているのは {list(js.name)}、記録しようとしたのは {self.joints}。--robot を確かめる"
            self.done = True; return
        self.last = t
        self.pairs += 1
        if self.rec.t and self.dt:      # 間引くときは、始めから dt ごとの時刻を過ぎた最初のものを残す（周期の揺れで減りすぎないように。F271）
            if t < self.next:
                return
            self.next += self.dt * (1 + int((t - self.next) / self.dt))
        elif self.dt:
            self.next = t + self.dt
        by, p, o = dict(zip(js.name, js.position)), od.pose.pose.position, od.pose.pose.orientation
        if not self.rec.t:
            self.get_logger().info("記録を始めた")
        self.rec.add(t, [by[j] for j in self.joints], [p.x, p.y, p.z], [o.x, o.y, o.z, o.w])
        self.done = self.seconds is not None and t - self.rec.t[0] >= self.seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("--robot", default="space_arm2"); ap.add_argument("--stage", default="space")
    ap.add_argument("--seconds", type=float); ap.add_argument("--rate", type=float, help="1 秒に残す数のおよその上限。なければ全部残す")
    a = ap.parse_args(remove_ros_args(sys.argv)[1:])
    if (a.rate is not None and not a.rate > 0) or (a.seconds is not None and not a.seconds > 0):
        ap.error("--rate と --seconds は正の数")
    rclpy.init()
    node = None
    try:
        node = Recorder(a.robot, a.stage, a.rate, a.seconds)
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    if node is None:
        sys.exit(1)
    if node.error:
        sys.exit(node.error)
    r = node.rec
    if len(r.t) < 2:
        sys.exit("動きが届かなかった。シミュレーターが動いているか確かめる")
    path = r.save(a.out, a.robot, "ROS 2 /joint_states + /odom")
    print(f"保存した: {path}（{r.t[-1] - r.t[0]:.2f} 秒、{len(r.t)} 時刻（届いた組 {node.pairs}）、一番長い抜け {r.max_gap() * 1000:.0f} ms）", flush=True)
    if r.fixed:
        print("角度が流れていないので固定した関節:", ", ".join(r.fixed), flush=True)
    if r.max_gap() > GAP_WARN:
        print("注意: 抜けた所は、前後をなめらかにつないで再生される", flush=True)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
