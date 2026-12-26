"""宇宙の姿勢制御の ROS 2 ノード（段階 43）. sim_node（space_arm2、宇宙）と組み合わせて使う.

受ける : target_attitude（geometry_msgs/QuaternionStamped、世界座標の目標の向き）、odom（胴体の姿勢と角速度）、joint_states
         joint_trajectory_done（std_msgs/Header、sim_node が経路を終えた知らせ）
出す   : joint_trajectory（trajectory_msgs/JointTrajectory、1 周の経路をまとめて。stream:=true なら 10 ms ごとに joint_command）、~/status（std_msgs/String）、~/error_deg（std_msgs/Float64）、
         markers（目標の向きの半透明の箱）
1 周ずつ、測った姿勢から計画して動かす（ambac_sim.attitude_ctrl）。計画は別スレッドで計算し、その間は腕を止めて待つ。
plan_ahead（既定 true）：1 周を動かしている間に、予測した終わりの姿勢から次の 1 周を計画しておき、予測どおりならすぐ使う。

  ros2 launch ambac_sim attitude.launch.py
  ros2 topic pub --once /target_attitude geometry_msgs/msg/QuaternionStamped "{header: {frame_id: world}, quaternion: {z: 0.7071068, w: 0.7071068}}"
"""
import numpy as np
import rclpy
from geometry_msgs.msg import QuaternionStamped
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Header, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

from .attitude_ctrl import AttitudeController
from .sim_node import traj_key

BOX = (0.25, 0.4, 1.0)      # space_arm2 の胴体の寸法 [m]（目標の箱の表示用）


class AttitudeNode(Node):
    def __init__(self):
        super().__init__("ambac_attitude")
        robot = self.declare_parameter("robot", "space_arm2").value
        corridor = self.declare_parameter("corridor_deg", 5.0).value
        tol = self.declare_parameter("tol_deg", 0.5).value
        ahead = self.declare_parameter("plan_ahead", True).value     # 動いている間に次の 1 周を先に計画する（docs/44 の 44.6）
        shapes = self.declare_parameter("shapes", True).value         # 段階 45 の新しい腕の動かし方も使う（docs/46・48）。space_arm2 で道筋の上限があるときだけ
        fast = self.declare_parameter("fast", True).value             # 届く直前の微調整を速い方法で行う（docs/48）
        blend = self.declare_parameter("blend", 0.1).value           # 姿勢の雑音をジャイロでならす強さ。1 でならさない（docs/48）
        bias = self.declare_parameter("gyro_bias", True).value       # ならしに、ジャイロの一定の偏りも推定するフィルタを使う（blend の代わり。docs/50）
        hold = self.declare_parameter("hold", True).value             # 届いた後、回転が残っていても向きを保つ（段階 44、docs/45）
        budget = self.declare_parameter("hold_budget", 0.4).value    # 保つ 1 周の計画に使う時間の上限の目安 [s]。0 で上限なし（docs/50 の F273）
        exact = self.declare_parameter("hold_exact", True).value     # 保つ 1 周の予測に、流れの速さの変化とサーボの遅れを入れる（docs/51 の F275）
        close = self.declare_parameter("close_deg", 5.0).value       # 残りがこれ [deg] より小さくなったら、届くまでの残りも保つ計画に任せる。0 で前の方式（docs/52 の F276）
        reach = self.declare_parameter("reach_exact", True).value   # 道筋からの外れの見積もりに、残っている回転で流れる分を入れる（docs/53 の F277）
        self.stream = self.declare_parameter("stream", False).value   # 前の方式（比べる用）。指令が途切れると経路が崩れる（F267）
        self.get_logger().info("候補の表を読み込む（初回は作るので数分かかる）")
        self.ctrl = AttitudeController(robot, corridor_deg=corridor, tol_deg=tol, ahead=ahead, whole=not self.stream, shapes=shapes and robot == "space_arm2" and corridor > 0, fast=fast, blend=blend, hold=hold, gyro_bias=bias, hold_budget=budget or None, hold_exact=exact, close_deg=close, reach_exact=reach)
        self.odom = None; self.q = None; self.last_state = None; self.box = None
        self.pub_cmd = self.create_publisher(JointState, "joint_command", 10)
        self.pub_traj = self.create_publisher(JointTrajectory, "joint_trajectory", 10); self.sent = {}     # 送った経路の header.stamp → 番号
        self.create_subscription(Header, "joint_trajectory_done", self.on_done, 10)
        self.pub_status = self.create_publisher(String, "~/status", 10)
        self.pub_err = self.create_publisher(Float64, "~/error_deg", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "markers", 1)
        self.create_subscription(QuaternionStamped, "target_attitude", self.on_target, 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(JointState, "joint_states", self.on_joints, 10)
        self.get_logger().info(f"robot={robot} 道筋の上限={corridor}° 合格={tol}° 先に計画={ahead} 新しい動かし方={shapes} 保つ={hold} 送り方={'10 ms ごと' if self.stream else '1 周まとめて'}。target_attitude を待つ")

    def on_target(self, msg):
        q = msg.quaternion; n = np.linalg.norm([q.x, q.y, q.z, q.w])
        if not np.isfinite(n) or n < 1e-6:
            self.get_logger().warning("目標の四元数が不正"); return
        if msg.header.frame_id not in ("", "world"):
            self.get_logger().warning(f"frame_id '{msg.header.frame_id}' は扱えない（world だけ）"); return
        R = Rotation.from_quat([q.x, q.y, q.z, q.w])
        self.ctrl.set_target(R); self.box = R
        self.get_logger().info(f"新しい目標（今から {self.ctrl.error_deg(self._R()):.1f}°）" if self.odom else "新しい目標")

    def on_odom(self, msg):
        self.odom = msg

    def on_done(self, msg):
        if msg.frame_id in self.sent:
            self.ctrl.finished(self.sent[msg.frame_id], msg.stamp.sec + msg.stamp.nanosec * 1e-9)

    def send(self, key, times, points):
        """1 周の経路を送る。送り直すときは同じ header.stamp にする（sim_node が二重にたどらないように）"""
        old = [m for m, k in self.sent.items() if k == key]
        if old:
            msg = self.last_traj; self.get_logger().warning("経路を終えた知らせが来ないので、同じ経路を送り直す")
        else:
            msg = JointTrajectory(joint_names=self.ctrl.joints); msg.header.stamp = Clock(clock_type=ClockType.SYSTEM_TIME).now().to_msg()
            for t, q in zip(times, points):
                p = JointTrajectoryPoint(positions=[float(x) for x in q]); ns = int(round(t * 1e9))
                p.time_from_start.sec, p.time_from_start.nanosec = ns // 10**9, ns % 10**9; msg.points.append(p)
            self.sent = {traj_key(msg.header.stamp): key}; self.last_traj = msg
        self.pub_traj.publish(msg)

    def _R(self):
        o = self.odom.pose.pose.orientation
        return Rotation.from_quat([o.x, o.y, o.z, o.w])

    def on_joints(self, msg):
        """sim_node の joint_states（100 Hz、シミュレーションの時刻）ごとに 1 回進める"""
        if self.odom is None or self.ctrl.target is None:
            return
        try:
            q = np.array([msg.position[list(msg.name).index(j)] for j in self.ctrl.joints])
        except ValueError:
            self.get_logger().error(f"関節の名前が合わない（機体が違う？ 要るもの: {self.ctrl.joints}）", once=True); return
        t = min(s.sec + s.nanosec * 1e-9 for s in (msg.header.stamp, self.odom.header.stamp))     # 姿勢が古いまま測らないよう、古い方の時刻
        a = self.odom.twist.twist.angular; R = self._R()
        cmd = self.ctrl.update(t, R, [a.x, a.y, a.z], q)
        path = self.ctrl.take_path()
        if path is not None:
            self.send(*path)
        elif cmd is not None and self.stream:
            self.pub_cmd.publish(JointState(name=self.ctrl.joints, position=[float(x) for x in cmd]))
        err = self.ctrl.error_deg(R); self.pub_err.publish(Float64(data=err))
        if (self.ctrl.state, self.ctrl.cycles) != self.last_state:     # 先に計画した 1 周は「計画中」を通らないので、周の数も見る
            self.last_state = (self.ctrl.state, self.ctrl.cycles)
            text = {"to_home": "腕を始めの形へ", "planning": f"{self.ctrl.cycles + 1} 周目を計画中", "follow": f"{self.ctrl.cycles} 周目",
                    "closing": f"{self.ctrl.cycles + 1} 周目（仕上げ）を計画中",
                    "done": self.ctrl.message, "hold": self.ctrl.message + "。保っている", "failed": "失敗: " + self.ctrl.message}.get(self.ctrl.state)
            if text:
                self.pub_status.publish(String(data=text if self.ctrl.state in ("done", "hold") else f"{text}（残り {err:.1f}°）"))
                if self.ctrl.state in ("done", "failed", "planning", "closing"):
                    pt = self.ctrl.plan_times
                    extra = f"、前の計画 {pt[-1]:.2f} s" if pt and self.ctrl.state == "planning" else ""
                    self.get_logger().info(text if self.ctrl.state == "done" else f"{text}（残り {err:.2f}°{extra}）")
        if self.box is not None and int(t * 100) % 10 == 0:
            self.pub_mk.publish(self.marker())

    def marker(self):
        p = self.odom.pose.pose.position; x, y, z, w = self.box.as_quat()
        mk = Marker(ns="target", id=0, type=Marker.CUBE, action=Marker.ADD); mk.header.frame_id = "world"
        mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = p.x, p.y, p.z
        mk.pose.orientation.x, mk.pose.orientation.y, mk.pose.orientation.z, mk.pose.orientation.w = map(float, (x, y, z, w))
        mk.scale.x, mk.scale.y, mk.scale.z = BOX
        mk.color.r, mk.color.g, mk.color.b, mk.color.a = 0.2, 0.9, 0.3, 0.35
        return MarkerArray(markers=[mk])


def main():
    rclpy.init()
    node = None
    try:
        node = AttitudeNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
