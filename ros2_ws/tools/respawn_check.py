"""起動ファイルの自動の起動し直し（F269 の対策）を、わざと落として確かめる.

  pixi run python tools/respawn_check.py <att_start|sim_start|att_mid|sim_mid|bad>      （ROS_DOMAIN_ID を分ければ並べて回せる）
基準（回す前に決めた）：
  *_start：起動の直後に落とす。人が何もしなくても、その後に送った 1 つの目標（ヨー 90°）に 60 秒以内に届く
  *_mid  ：動いている途中（目標から 6 秒後）に落とす。戻った後に目標を送り直せば、60 秒以内に届く
  bad    ：機体の名前を間違えて起動すると、起動し直しは 3 回で止まる
  全部   ：Ctrl+C に当たる合図で終わらせると、起動し直さずに 15 秒以内に全部閉じる
"""
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

import rclpy
from geometry_msgs.msg import QuaternionStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String


def alive(pid):
    return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, errors="replace").stdout


def main(case):
    log = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False).name; f = open(log, "w")
    args = ["sim.launch.py", "rviz:=false", "robot:=no_such_robot"] if case == "bad" else ["attitude.launch.py", "rviz:=false"]
    L = subprocess.Popen(["ros2", "launch", "ambac_sim", *args], stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    text = lambda: open(log, encoding="utf-8", errors="replace").read()      # noqa: E731
    pids = lambda i: [int(x) for x in re.findall(rf"python\.exe-{i}\]: process started with pid \[(\d+)\]", text())]      # noqa: E731
    if case == "bad":
        time.sleep(35); k = len(pids(1)); ok = k == 4; print(case, "起動した数（始めの 1 ＋ やり直し）", k, "OK" if ok else "NG")
    else:
        rclpy.init(); n = rclpy.create_node("respawn_check"); st = []; js = []
        n.create_subscription(String, "/ambac_attitude/status", lambda m: st.append(m.data), 50)
        n.create_subscription(JointState, "joint_states", lambda m: js.append(m.header.stamp.sec), 10)
        pub = n.create_publisher(QuaternionStamped, "target_attitude", 10); who, when = case.split("_"); i = 1 if who == "sim" else 2

        def spin(sec, stop=lambda: False):
            t = time.time()
            while time.time() - t < sec and not stop():
                rclpy.spin_once(n, timeout_sec=0.05)
            return time.time() - t

        def target():
            m = QuaternionStamped(); m.header.frame_id = "world"; m.quaternion.z = m.quaternion.w = 0.7071068; st.clear(); pub.publish(m)

        def ready():
            return pub.get_subscription_count() > 0 and len(js) > 20

        def back():
            """戻ったノードが見えるまで待つ。落とした attitude_node の受け口は、通信の上では 20 秒ほど残って見えるので、2 つになるか、残りが消えるまで待つ"""
            k = pub.get_subscription_count() if i == 2 else 0; spin(20, lambda: len(pids(i)) == 2); t = time.time(); js.clear()
            spin(30, lambda: ready() and (i == 1 or pub.get_subscription_count() > k or time.time() - t > 25))
        if when == "start":
            spin(30, lambda: len(pids(i)) == 1); spin(0.3)
        else:
            spin(45, ready); target(); spin(6); print(case, "落とす前:", st[-1] if st else None)
        subprocess.run(["taskkill", "/F", "/PID", str(pids(i)[0])], capture_output=True); t = time.time(); back()
        print(case, "落としてから使えるまで", round(time.time() - t, 1), "秒、起動した数", len(pids(i)))
        target(); s = spin(60, lambda: bool(st) and st[-1].startswith("届いた")); ok = bool(st) and st[-1].startswith("届いた")
        print(case, "目標から", round(s, 1), "秒", st[-1] if st else None, "OK" if ok else "NG")
    P = pids(1) + pids(2); t = time.time(); L.send_signal(signal.CTRL_BREAK_EVENT)
    while time.time() - t < 15 and (L.poll() is None or any(alive(p) for p in P)):
        time.sleep(0.5)
    left = [p for p in P if alive(p)]; print(case, "終了", round(time.time() - t, 1), "秒、残ったプロセス", ["sim" if p in pids(1) else "att" for p in left], "ros2 launch", "動いたまま" if L.poll() is None else "終わった", "OK" if not left and L.poll() is not None else "NG", flush=True)
    if L.poll() is None:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(L.pid)], capture_output=True)
    for p in left:
        subprocess.run(["taskkill", "/F", "/PID", str(p)], capture_output=True)
    f.close(); print(case, "記録", log) if os.environ.get("KEEP") else os.unlink(log)


main(sys.argv[1])
