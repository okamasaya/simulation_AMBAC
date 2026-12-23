"""MuJoCo の振り子を実時間で進め、/joint_states を 100 Hz で出す最小のノード."""
import time

import mujoco
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState

PERIOD = 0.01      # 100 Hz
XML = """
<mujoco>
  <option timestep="0.001" integrator="RK4"/>
  <worldbody>
    <body>
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.02" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


class MiniSim(Node):
    def __init__(self):
        super().__init__("mini_sim")
        self.m = mujoco.MjModel.from_xml_string(XML)
        self.d = mujoco.MjData(self.m)
        self.d.qpos[0] = 0.5                               # 始めの角度 [rad]
        self.pub = self.create_publisher(JointState, "/joint_states", 10)
        self.t0 = time.monotonic()
        self.n = 0                                         # これまでに出した数
        self.create_timer(PERIOD, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def tick(self):
        # タイマーは 10 ms ちょうどには来ない。遅れた分は、まとめて進めて 1 つずつ出す
        while self.n * PERIOD <= time.monotonic() - self.t0:
            while self.d.time < self.n * PERIOD - 1e-9:
                mujoco.mj_step(self.m, self.d)
            self.publish()
            self.n += 1

    def publish(self):
        msg = JointState()
        msg.header.stamp = Time(nanoseconds=round(self.d.time * 1e9)).to_msg()   # シミュレーションの時刻
        msg.name = ["hinge"]
        msg.position = [float(self.d.qpos[0])]
        msg.velocity = [float(self.d.qvel[0])]
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = MiniSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
