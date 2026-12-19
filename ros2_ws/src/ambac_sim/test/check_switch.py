"""見本の動きから指令への切り替えを、履帯の機体で確かめる。ノードは自分で起動して終わらせる.

  pixi run python src/ambac_sim/test/check_switch.py
"""
import os
import subprocess
import sys
import time

os.environ["ROS_DOMAIN_ID"] = "7"   # 動いているほかのデモに影響しないように分ける

import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402


def main():
    proc = subprocess.Popen([sys.executable, "-m", "ambac_sim.sim_node", "--ros-args",
                             "-p", "robot:=tracked_arm", "-p", "stage:=practice"])
    failed = []
    rclpy.init()
    n = rclpy.create_node("ambac_switch_check")
    last = {}
    n.create_subscription(JointState, "/joint_states", lambda m: last.update(js=m), 10)
    n.create_subscription(Odometry, "/odom", lambda m: last.update(od=m), 10)
    pj = n.create_publisher(JointState, "/joint_command", 10)
    pv = n.create_publisher(Twist, "/cmd_vel", 10)
    cli = n.create_client(Trigger, "/ambac_sim/reset")

    def spin(sec, vx=None):
        """sec 秒受信し、その間の関節角の振れ幅（最大）を返す"""
        end, nxt, qs = time.monotonic() + sec, 0.0, []
        while time.monotonic() < end:
            if vx is not None and time.monotonic() >= nxt:
                m = Twist()
                m.linear.x = vx
                pv.publish(m)
                nxt = time.monotonic() + 0.1
            rclpy.spin_once(n, timeout_sec=0.02)
            if "js" in last:
                qs.append(list(last["js"].position))
        return max(max(c) - min(c) for c in zip(*qs)) if qs else 0.0

    def x():
        return last["od"].pose.pose.position.x

    def check(name, ok, detail):
        print("OK  " if ok else "NG  ", name, detail, flush=True)
        if not ok:
            failed.append(name)

    def reset():
        f = cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(n, f, timeout_sec=5)

    try:
        end = time.monotonic() + 30
        while len(last) < 2 and time.monotonic() < end:
            spin(0.1)
        assert len(last) == 2 and cli.wait_for_service(timeout_sec=10), "ノードにつながらない"
        reset()
        s = spin(3)
        check("見本が動く", s > 0.1, f"関節の振れ {s:.2f} rad")
        pj.publish(JointState(name=["nai"], position=[1.0]))
        s = spin(2)
        check("間違った指令では見本が続く", s > 0.1, f"振れ {s:.2f} rad")
        pj.publish(JointState(name=["arm_pitch", "arm_elbow1"], position=[0.9, 0.2]))
        spin(2.5)
        s, x0 = spin(0.1), x()
        s = spin(2)
        q = list(last["js"].position)
        check("関節の指令で見本が止まり、その角度を保つ", s < 0.02 and abs(q[0] - 0.9) < 0.03 and abs(q[1] - 0.2) < 0.03,
              f"角度 {[round(v, 3) for v in q]}、振れ {s:.4f} rad")
        check("見本の走行も止まる", abs(x() - x0) < 0.02, f"移動 {x() - x0:+.4f} m")
        x0 = x()
        spin(3, vx=-0.3)
        check("速度の指令に従う", -1.0 < x() - x0 < -0.7, f"-0.3 m/s で 3 秒: {x() - x0:+.3f} m")
        reset()
        s = spin(3)
        check("reset で見本に戻る", s > 0.1, f"振れ {s:.2f} rad")
        spin(1, vx=0.0)
        s, x0 = spin(0.5), x()
        s = spin(2)
        check("見本の途中に速度 0 を送ると、腕も台車も止まる", s < 0.02 and abs(x() - x0) < 0.02, f"振れ {s:.4f} rad、移動 {x() - x0:+.4f} m")
    finally:
        proc.kill()
        proc.wait()
        n.destroy_node()
        rclpy.try_shutdown()
    print("失敗:" if failed else "すべて成功", *failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
