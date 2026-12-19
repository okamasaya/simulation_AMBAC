"""動いている sim_node（space_arm_leg、demo）と実際に通信して確かめる。ROS 2 の環境で実行する.

別の端末で先に: ros2 launch ambac_sim sim.launch.py
"""
import math
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import MarkerArray


def main():
    rclpy.init()
    n = Node("ambac_check")
    last, count, failed = {}, {}, []

    def sub(key, typ, topic):
        def cb(msg):
            last[key] = msg
            count[key] = count.get(key, 0) + 1
        n.create_subscription(typ, topic, cb, 10)

    sub("clock", Clock, "/clock")
    sub("js", JointState, "/joint_states")
    sub("odom", Odometry, "/odom")
    sub("mk", MarkerArray, "/markers")
    buf = Buffer()
    TransformListener(buf, n)

    def until(cond, limit):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.05)
            if cond():
                return True
        return False

    def check(name, ok, detail=""):
        print("OK  " if ok else "NG  ", name, detail, flush=True)
        if not ok:
            failed.append(name)

    def sim_time():
        c = last["clock"].clock
        return c.sec + c.nanosec * 1e-9

    ready = until(lambda: len(last) == 4, 30)
    check("4 つのトピックを受信", ready, str(sorted(last)))
    if not ready:
        return 1

    reset = n.create_client(Trigger, "/ambac_sim/reset")
    check("reset サービスがある", reset.wait_for_service(timeout_sec=10))
    fut = reset.call_async(Trigger.Request())
    check("reset が成功", until(fut.done, 5) and fut.result().success)
    check("reset で時計が戻る", until(lambda: sim_time() < 1.0, 2))

    t0, w0 = sim_time(), time.monotonic()
    count.clear()
    reached = until(lambda: sim_time() >= 8.0, 20)
    wall = time.monotonic() - w0
    check("ループ 2 周を計算", reached)
    ratio = (sim_time() - t0) / wall
    check("実時間で進む", abs(ratio - 1) < 0.05, f"{ratio:.3f} 倍")
    print("     受信の頻度 [Hz]:", {k: round(v / wall, 1) for k, v in count.items()}, flush=True)
    q = last["odom"].pose.pose.orientation
    deg = math.degrees(2 * math.atan2(-q.y, q.w)) / 2
    check("胴体の回転が Sim02 と合う", abs(deg - 2.9778) < 0.1, f"1 周 {deg:+.3f} deg（基準 +2.978）")
    check("TF world → base", until(lambda: buf.can_transform("world", "base", rclpy.time.Time()), 3))

    pub = n.create_publisher(JointState, "/joint_command", 10)
    until(lambda: pub.get_subscription_count() > 0, 5)
    pub.publish(JointState(name=["arm_pitch", "leg_pitch"], position=[0.5, -0.5]))

    def arrived():
        p = dict(zip(last["js"].name, last["js"].position))
        return abs(p["arm_pitch"] - 0.5) < 0.02 and abs(p["leg_pitch"] + 0.5) < 0.02
    check("関節の指令どおりに動く", until(arrived, 8), str([round(x, 3) for x in last["js"].position]))

    n.destroy_node()
    rclpy.try_shutdown()
    print("失敗:" if failed else "すべて成功", *failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
