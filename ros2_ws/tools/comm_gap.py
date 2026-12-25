"""通信だけの試験：10 ms ごとの joint_states → joint_command の往復で、指令のすき間を測る（F267 の出どころを調べる）.

  pixi run python tools/comm_gap.py <出力 json> <条件 shm|udp> <起動の回数> <ROS_DOMAIN_ID の始め> <並べる数>
形は姿勢制御と同じ 3 つのプロセス（sim 役・attitude 役・見る役）。姿勢の計算はしない。毎回、起動し直して 5 秒測り、終わりは kill する（attitude_lag.py と同じ止め方）。
基準（回す前に決めた）：1 回の起動の中で、sim 役が受ける指令のすき間 0.2 s 以上が 3 度以上続けて出たら「再現」。
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# shm = 共有メモリと UDP（2026-12-25 までの設定）、udp = 共有メモリなし。前は FASTDDS_BUILTIN_TRANSPORTS で切り替えたつもりだったが、
# ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST では rmw_fastrtps が共有メモリを足すので、切り替わっていなかった（docs/48 の F269）
ENV = {"shm": {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "FASTRTPS_DEFAULT_PROFILES_FILE": ""},
       "udp": {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SYSTEM_DEFAULT", "FASTRTPS_DEFAULT_PROFILES_FILE": str(Path(__file__).resolve().parents[1] / "config" / "udp_only.xml")}}


def role(kind, sec):
    import rclpy
    from rclpy.clock import Clock, ClockType
    from sensor_msgs.msg import JointState
    rclpy.init(); n = rclpy.create_node(f"gap_{kind}"); got = []
    if kind == "sim":
        p = n.create_publisher(JointState, "joint_states", 10); m = JointState(name=list("abcd"), position=[0.0] * 4)
        n.create_subscription(JointState, "joint_command", lambda _: got.append(time.perf_counter()), 10)
        n.create_timer(0.01, lambda: p.publish(m), clock=Clock(clock_type=ClockType.STEADY_TIME))
    elif kind == "att":
        p = n.create_publisher(JointState, "joint_command", 10)
        n.create_subscription(JointState, "joint_states", lambda m: p.publish(m), 10)
    else:
        n.create_subscription(JointState, "joint_states", lambda _: None, 10)
    t0 = time.perf_counter()
    while (not got if kind == "sim" else True) and time.perf_counter() - t0 < 60:       # 往復がつながるまで
        rclpy.spin_once(n, timeout_sec=0.1)
    first = time.perf_counter() - t0; t1 = time.perf_counter(); got.clear()
    while time.perf_counter() - t1 < sec:
        rclpy.spin_once(n, timeout_sec=0.1)
    g = [b - a for a, b in zip([t1] + got, got + [time.perf_counter()])]
    run = best = 0
    for x in g:
        run = run + 1 if x >= 0.2 else 0; best = max(best, run)
    print(json.dumps(dict(connect=round(first, 2), n=len(got), max=round(max(g), 3), over50=sum(x >= 0.05 for x in g), over200=sum(x >= 0.2 for x in g), row=best)), flush=True)


def once(cond, dom):
    e = dict(os.environ, ROS_DOMAIN_ID=str(dom), **ENV[cond]); me = str(Path(__file__).resolve())
    P = [subprocess.Popen([sys.executable, me, "role", k, "5"], env=e, stdout=subprocess.PIPE if k == "sim" else subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True) for k in ("sim", "att", "watch")]
    try:
        out = P[0].communicate(timeout=70)[0].strip()
        return json.loads(out.splitlines()[-1])
    except Exception as x:       # noqa: BLE001  つながらない・止まった回も結果として残す
        return dict(fail=type(x).__name__)
    finally:
        for p in P:
            p.kill()
        for p in P:
            p.wait()


if __name__ == "__main__":
    if sys.argv[1] == "role":
        role(sys.argv[2], float(sys.argv[3]))
    else:
        out, cond, n, dom, par = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        with ThreadPoolExecutor(par) as ex:
            R = sum(ex.map(lambda k: [once(cond, dom + k) for _ in range(n // par)], range(par)), [])
        out.write_text(json.dumps(dict(cond=cond, runs=R), indent=1), encoding="utf-8")
        ok = [r for r in R if "fail" not in r]
        print(cond, "起動", len(R), "失敗", len(R) - len(ok), "再現", sum(r["row"] >= 3 for r in ok), "| すき間の最大", max(r["max"] for r in ok), "| 0.2 s 以上のある回", sum(r["over200"] > 0 for r in ok),
              "| つながるまで 最大", max(r["connect"] for r in ok), "| 通/5s 最小", min(r["n"] for r in ok))
