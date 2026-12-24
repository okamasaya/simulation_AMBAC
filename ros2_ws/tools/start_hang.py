"""起動だけを何度も回し、止まったプロセスがどこにいるかを記録する（F269：attitude_node が起動の途中で 1 回止まった）.

  pixi run python tools/start_hang.py <出力 json> <起動の回数> <ROS_DOMAIN_ID の始め> <並べる数> [組の数]
1 回 = 3 つのプロセスを同時に起動し、往復がつながるまで。組の数 = 1 つの並びで同時に起動する 3 つ組の数（ドメインは別）。
どれかが落ちるか、15 秒たってもつながらなければ「止まった」とし、各プロセスの居場所（faulthandler）を残す。
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = str(Path(__file__).resolve().parents[2]) + os.sep      # 記録に PC の中のパスを残さない
GAP = float(os.environ.get("START_GAP", 0))      # 3 つを何秒ずらして起動するか


def role(kind):
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(12, repeat=False, file=sys.stderr)
    mark = lambda s: print(f"{time.time():.3f} {s}", flush=True)      # noqa: E731
    mark("python"); import rclpy; from sensor_msgs.msg import JointState; mark("import")      # noqa: E702
    rclpy.init(); mark("init"); n = rclpy.create_node(f"gap_{kind}"); mark("node"); got = []
    if kind == "sim":
        p = n.create_publisher(JointState, "joint_states", 10); n.create_subscription(JointState, "joint_command", got.append, 10); n.create_timer(0.01, lambda: p.publish(JointState()))
    else:
        p = n.create_publisher(JointState, "joint_command" if kind == "att" else "other", 10); n.create_subscription(JointState, "joint_states", lambda m: (got or got.append(m), p.publish(m)), 10)
    mark("topics")
    while not got:
        rclpy.spin_once(n, timeout_sec=0.1)
    mark("linked")
    while True:
        rclpy.spin_once(n, timeout_sec=0.1)


def once(dom):
    e = dict(os.environ, ROS_DOMAIN_ID=str(dom)); me = str(Path(__file__).resolve()); K = ("sim", "att", "watch")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        F = {k: open(f"{d}/{k}.txt", "w") for k in K}; t = time.time()
        P = []
        for k in K:
            P.append(subprocess.Popen([sys.executable, me, "role", k], env=e, stdout=F[k], stderr=subprocess.STDOUT)); time.sleep(GAP)
        ok = False
        while time.time() - t < 15 and not ok and not any(p.poll() is not None for p in P):
            time.sleep(0.1); T = {k: open(f"{d}/{k}.txt", encoding="utf-8", errors="replace").read().replace(ROOT, "") for k in K}; ok = all("linked" in x for x in T.values())
        code = {k: p.poll() for k, p in zip(K, P)}        # None = 生きている
        for p in P:
            p.kill()
        for p in P:
            p.wait()
        for f in F.values():
            f.close()
    return dict(dom=dom, ok=ok, sec=round(time.time() - t, 1), **({} if ok else {"code": code, "log": T}))


if __name__ == "__main__":
    if sys.argv[1] == "role":
        role(sys.argv[2])
    else:
        out, n, dom, par = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        with ThreadPoolExecutor(par) as ex:
            R = sum(ex.map(lambda k: [once(dom + k) for _ in range(n // par)], range(par)), [])
        bad = [r for r in R if not r["ok"]]; out.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        print("起動", len(R), "止まった", len(bad), "| つながるまで 中央", sorted(r["sec"] for r in R)[len(R) // 2], "最大(成功)", max(r["sec"] for r in R if r["ok"]))
        for r in bad:
            print(r["dom"], {k: v if v is None else hex(v & 0xFFFFFFFF) for k, v in r["code"].items()})
            for k, v in r["code"].items():
                if v is not None:
                    print(r["log"][k][-1200:])
