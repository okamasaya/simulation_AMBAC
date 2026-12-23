"""AMBAC のシミュレーターを実時間で進める ROS 2 ノード.

出す   : /clock, /joint_states, /odom, /markers, TF world → base
         /joint_trajectory_done（std_msgs/Header、毎周期）: stamp = 経路を終えた時刻、frame_id = 終えた経路の header.stamp（"秒.ナノ秒"）
受ける : /joint_command（sensor_msgs/JointState、name と position）, /joint_trajectory（trajectory_msgs/JointTrajectory、受けた時からたどる）, /cmd_vel（geometry_msgs/Twist、履帯の機体）
サービス: ~/reset（std_srvs/Trigger）
"""
import math
import time

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rosgraph_msgs.msg import Clock as ClockMsg
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster
from trajectory_msgs.msg import JointTrajectory
from visualization_msgs.msg import Marker, MarkerArray

from . import motions
from .core import Simulator

PERIOD = 0.01         # 状態を出す周期 [s]
MARKER_EVERY = 3      # 表示は 3 回に 1 回（約 33 Hz）
MAX_CATCHUP = 0.05    # 遅れたとき、1 回に進める時間の上限 [s]。超えた分は実時間より遅くなる
CMD_TIMEOUT = 0.5     # /cmd_vel が途切れたら止める [s]


def traj_key(stamp):
    """経路の番号。送った側の header.stamp を使う"""
    return f"{stamp.sec}.{stamp.nanosec:09d}"


KIND = {"box": Marker.CUBE, "sphere": Marker.SPHERE, "cylinder": Marker.CYLINDER}


class StateNode(Node):
    """シミュレーターの状態を出すところまで（実時間の計算と、記録の再生で共用）"""

    def __init__(self, name):
        super().__init__(name)
        self.sim, self.count = None, 0
        self.pub_clock = self.create_publisher(ClockMsg, "/clock", 10)
        self.pub_js = self.create_publisher(JointState, "joint_states", 10)
        self.pub_odom = self.create_publisher(Odometry, "odom", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "markers", 1)
        self.tf = TransformBroadcaster(self)

    def publish(self):
        ns = int(round(self.sim.d.time * 1e9))
        stamp = Time(sec=ns // 10**9, nanosec=ns % 10**9)
        self.pub_clock.publish(ClockMsg(clock=stamp))
        q, v, tau = self.sim.joint_state()
        js = JointState(name=self.sim.joints, position=q.tolist(), velocity=v.tolist(), effort=tau.tolist())
        js.header.stamp = stamp
        self.pub_js.publish(js)

        p, o = self.sim.base_pose()
        lin, ang = self.sim.base_twist()
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, "world", "base"
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = stamp, "world", "base"
        for a, k in enumerate("xyz"):
            setattr(tf.transform.translation, k, float(p[a]))
            setattr(od.pose.pose.position, k, float(p[a]))
            setattr(od.twist.twist.linear, k, float(lin[a]))
            setattr(od.twist.twist.angular, k, float(ang[a]))
        for a, k in enumerate("xyzw"):
            setattr(tf.transform.rotation, k, float(o[a]))
            setattr(od.pose.pose.orientation, k, float(o[a]))
        self.tf.sendTransform(tf)
        self.pub_odom.publish(od)
        if self.count % MARKER_EVERY == 0:
            self.pub_mk.publish(self.markers())

    def markers(self):
        arr = MarkerArray()
        for i, (kind, p, o, s, c) in enumerate(self.sim.shapes()):
            mk = Marker(ns="ambac", id=i, type=KIND[kind], action=Marker.ADD)   # stamp 0 = 最新の TF で表示
            mk.header.frame_id = "world"
            for a, k in enumerate("xyz"):
                setattr(mk.pose.position, k, float(p[a]))
                setattr(mk.scale, k, float(s[a]))
            for a, k in enumerate("xyzw"):
                setattr(mk.pose.orientation, k, float(o[a]))
            for a, k in enumerate("rgba"):
                setattr(mk.color, k, float(c[a]))
            arr.markers.append(mk)
        return arr


class SimNode(StateNode):
    def __init__(self):
        super().__init__("ambac_sim")
        robot = self.declare_parameter("robot", "space_arm_leg").value
        stage = self.declare_parameter("stage", "space").value
        self.demo = self.declare_parameter("demo", True).value
        rate = self.declare_parameter("max_joint_rate", 2.0).value
        self.robot = robot
        spin = self.declare_parameter("spin_deg_s", [0.0, 0.0, 0.0]).value     # 始めに残っている胴体の回転（胴体座標）[deg/s]
        self.sim = Simulator(robot, stage, rate)
        self.sim.set_spin([math.radians(x) for x in spin])
        self._start()
        self.create_subscription(JointState, "joint_command", self.on_joint, 10)
        self.create_subscription(JointTrajectory, "joint_trajectory", self.on_trajectory, 10)
        self.pub_done = self.create_publisher(Header, "joint_trajectory_done", 10)
        self.create_subscription(Twist, "cmd_vel", self.on_vel, 10)
        self.create_service(Trigger, "~/reset", self.on_reset)
        self.last_wall, self.owed = time.monotonic(), 0.0
        self.last_cmd = None
        self.slow_warned = False
        # このノードが /clock を出すので、自分のタイマーは実時間の時計で動かす
        self.timer = self.create_timer(PERIOD, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"robot={robot} stage={stage} joints={self.sim.joints} drive={bool(self.sim.drives)}")

    def _start(self):
        self.show = self.demo and self.robot in motions.SHOW   # 見本の動き。指令を受けたら止める
        if self.demo and self.sim.has_loop:
            self.sim.start_loop()
        elif self.show:
            self.sim.reset(motions.target(self.robot, self.sim.joints, 0.0))
        else:
            self.sim.reset()

    def _stop_show(self):
        if self.show:
            self.show = False
            if self.sim.drives:
                self.sim.set_velocity(0.0)

    def on_joint(self, msg):
        try:
            self.sim.set_targets(list(msg.name), list(msg.position))
            self._stop_show()
        except ValueError as e:
            self.get_logger().warning(str(e))

    def on_trajectory(self, msg):
        try:
            t = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in msg.points]
            if self.sim.set_trajectory(list(msg.joint_names), t, [list(p.positions) for p in msg.points], traj_key(msg.header.stamp)):
                self._stop_show()
        except ValueError as e:
            self.get_logger().warning(str(e))

    def on_vel(self, msg):
        if not self.sim.drives:
            self.get_logger().warning("この機体に走行装置はない", once=True)
            return
        if msg.angular.z and not self.sim.can_turn:
            self.get_logger().warning("この機体は旋回できない（左右 2 本の履帯の twin_track_arm を使う）", once=True)
        try:
            self._stop_show()
            self.sim.set_velocity(msg.linear.x, msg.angular.z)
            self.last_cmd = time.monotonic()
        except ValueError as e:
            self.get_logger().warning(str(e))

    def on_reset(self, _req, res):
        self._start()
        self.last_cmd = None
        res.success = True
        return res

    def tick(self):
        now = time.monotonic()
        self.owed += now - self.last_wall
        self.last_wall = now
        if self.owed > MAX_CATCHUP:
            self.owed = MAX_CATCHUP
            if not self.slow_warned and self.count > 100:
                self.slow_warned = True
                self.get_logger().warning("計算が実時間に追いついていない（シミュレーションの時計が遅れて進む）")
        if self.last_cmd is not None and now - self.last_cmd > CMD_TIMEOUT:
            self.sim.set_velocity(0.0)
            self.last_cmd = None
        if self.show:
            t = self.sim.d.time
            self.sim.set_targets(self.sim.joints, motions.target(self.robot, self.sim.joints, t))
            if self.sim.drives:
                self.sim.set_velocity(*motions.velocity(self.robot, t))
        dt = self.sim.m.opt.timestep
        n = int(self.owed / dt)
        self.owed -= n * dt
        try:
            self.sim.step(n)
        except RuntimeError as e:
            self.get_logger().error(f"{e}。最初の状態に戻す")
            self._start()
        self.publish()
        if self.sim.traj_end is not None and self.sim.traj_id is not None:     # 1 通が届かなくても次で伝わるよう、毎周期出す
            ns = int(round(self.sim.traj_end * 1e9)); h = Header(frame_id=self.sim.traj_id)
            h.stamp = Time(sec=ns // 10**9, nanosec=ns % 10**9); self.pub_done.publish(h)
        self.count += 1


def main():
    rclpy.init()
    node = None
    try:
        node = SimNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
