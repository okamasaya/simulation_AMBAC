"""F267（ヨー 90° が 1 回だけ 22 周かかった）の仕組みの確認：共有メモリの受け口に、空に戻らないマスを 1 つ作る.

Fast DDS 2.14.7 の受け口（1 台だけが読むもの）は、入れる前に空だったときだけ相手を起こす。空に戻らないマスが 1 つあると誰も起こさず、
待つ側は自分の見直し（healthy_check_timeout_ms / 3 = 333 ms）ごとにしかデータを取り出せない。その状態を、使い捨てのドメインでわざと作る。

  pixi run python tools/shm_beat.py <出力 json> <名前> <ROS_DOMAIN_ID> <none|sim|att|both> <stream|whole> [shm|udp]
  python tools/shm_beat.py log <ambac_attitude のログ>      … ログの「N 周目を計画中」の間隔が、1 つの刻みに乗るかを見る
stream は 22 周の回と同じ設定（10 ms ごとに送る、新しい腕の形・速い微調整・保つ動きなし）、whole は今の既定。
判定の基準（回す前に決めた）：
  1. 「F267 と同じ形」＝ stream で、8 周以上かかるか 70 s で届かず、1〜4 周目の後の残りが 22 周の回（73.0・58.7・40.1・25.2°）と ±4° 以内、
     かつ周の始まりの間隔が 0.32〜0.36 s の刻みに乗る（そろい方 0.9 以上）
  2. 何も入れない stream は 4〜6 周で届く
  3. whole は、both でも届く
  4. udp では、共有メモリの受け口のファイルが作られない
"""
import json
import mmap
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SHM = Path(os.environ.get("ProgramData", "C:/ProgramData")) / "eprosima" / "fastrtps_interprocess"
WS = Path(__file__).resolve().parents[1]
F267 = [73.01, 58.72, 40.09, 25.17]


def beat(t):
    """時刻の列の間隔が乗る刻み（0.2〜0.6 s）と、そろい方（1 で完全）"""
    d = np.diff(t); T = np.arange(0.2, 0.6, 0.0005)
    r = np.abs(np.exp(2j * np.pi * d[:, None] / T).mean(0)); i = int(r.argmax())
    return round(float(T[i]), 4), round(float(r[i]), 3)


def stick(port):
    """受け口の空きマスの数を 1 つ減らす（PortNode の並びは Fast DDS 2.14.7 の SharedMemGlobal.hpp）"""
    with open(SHM / f"fastrtps_port{port}", "r+b") as f, mmap.mmap(f.fileno(), 0) as b:
        i = -1
        while (i := b.find(struct.pack("<I", port), i + 1)) >= 0:
            if struct.unpack_from("<2I", b, i + 8) == (1000, 333):
                break
        assert i >= 0, "受け口の形が違う"
        node = struct.unpack_from("<I", b, i - 4)[0]
        for _ in range(200):                                   # 空のときに減らす（読み書きの途中を避ける）
            w, free, total, readers = struct.unpack_from("<4I", b, node)
            if free == total:
                struct.pack_into("<I", b, node + 4, free - 1); break
            time.sleep(0.0007)
        time.sleep(0.5); v = struct.unpack_from("<4I", b, node)
    return dict(port=port, total=total, readers=readers, free_after=v[1])


def run(out, name, dom, where, mode, net="shm"):
    base = 7411 + 250 * dom; used = [p for p in SHM.glob("fastrtps_port*") if (m := re.search(r"port(\d+)$", p.name)) and base - 1 <= int(m[1]) < base + 40]
    assert not used, "このドメインの受け口が残っている。別の番号を使う"
    os.environ["ROS_DOMAIN_ID"] = str(dom)
    if net == "shm":
        os.environ.update(ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", FASTRTPS_DEFAULT_PROFILES_FILE="")
    old = ["-p", "stream:=true", "-p", "shapes:=false", "-p", "fast:=false", "-p", "hold:=false", "-p", "gyro_bias:=false", "-p", "blend:=1.0"]
    arg = {"sim": ["-m", "ambac_sim.sim_node", "--ros-args", "-r", "__node:=ambac_sim", "-p", "robot:=space_arm2", "-p", "stage:=space", "-p", "demo:=false", "-p", "max_joint_rate:=4.0"],
           "att": ["-m", "ambac_sim.attitude_node", "--ros-args", "-r", "__node:=ambac_attitude", "-p", "robot:=space_arm2", "-p", "corridor_deg:=5.0"] + (old if mode == "stream" else [])}
    P = {}
    try:
        for k in ("sim", "att"):                               # 順に起動して、受け口の番号を決める（sim が base、att が base+2）
            P[k] = subprocess.Popen([sys.executable] + arg[k], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(3)
        import rclpy
        from geometry_msgs.msg import QuaternionStamped
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        rclpy.init(); n = rclpy.create_node("beat_run"); st = []; js = []
        n.create_subscription(String, "/ambac_attitude/status", lambda m: st.append((time.time(), m.data)), 50)
        n.create_subscription(JointState, "joint_states", lambda m: js.append(time.time()), 10)
        pub = n.create_publisher(QuaternionStamped, "target_attitude", 10); t0 = time.time()
        while time.time() - t0 < 30 and not (js and pub.get_subscription_count()):
            rclpy.spin_once(n, timeout_sec=0.1)
        assert js, "つながらない"
        files = sorted(p.name for p in SHM.glob("fastrtps_port*") if (m := re.search(r"port(\d+)$", p.name)) and base - 1 <= int(m[1]) < base + 40)
        stuck = [stick(base + 2 * i) for i, k in enumerate(("sim", "att")) if where in (k, "both")]
        m = QuaternionStamped(); m.header.frame_id = "world"; m.quaternion.z = m.quaternion.w = 0.7071068; pub.publish(m); t0 = time.time()
        while time.time() - t0 < 70 and not (st and ("届いた" in st[-1][1] or "失敗" in st[-1][1])):
            rclpy.spin_once(n, timeout_sec=0.1)
        wall = time.time() - t0
    finally:
        for p in P.values():
            p.kill()
        for p in P.values():
            p.wait()
    done = bool(st) and "届いた" in st[-1][1]; laps = {}
    for t, s in st:                                            # 「N 周目を計画中（残り x°）」か「N 周目（残り x°）」の、早い方
        if (g := re.match(r"(\d+) 周目.*残り ([\d.]+)°", s)):
            laps.setdefault(int(g[1]), (t, float(g[2])))
    left = [laps[i][1] for i in sorted(laps)][1:]; T = [laps[i][0] for i in sorted(laps)]
    per, fit = beat(T) if len(T) > 5 else (None, None)
    r = dict(name=name, where=where, mode=mode, net=net, reached=done, laps=max(laps) if laps else 0, wall=round(wall, 1), left=left, beat=per, beat_fit=fit, stuck=stuck, shm_ports=len(files), last=st[-1][1] if st else None)
    r["f267_form"] = mode == "stream" and (not done or r["laps"] >= 8) and len(left) >= 4 and all(abs(a - b) <= 4 for a, b in zip(left, F267)) and per is not None and 0.32 <= per <= 0.36 and fit >= 0.9
    out = Path(out); R = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    out.write_text(json.dumps([x for x in R if x["name"] != name] + [r], ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(r, ensure_ascii=False), flush=True)
    os._exit(0)


if __name__ == "__main__":
    if sys.argv[1] == "log":
        t = [float(x) for x in re.findall(r"\[INFO\] \[([\d.]+)\] \[ambac_attitude\]: \d+ 周目を計画中", Path(sys.argv[2]).read_text(encoding="utf-8"))]
        print(len(t), "周、刻みとそろい方", beat(t))
    else:
        a = sys.argv[1:]; run(a[0], a[1], int(a[2]), *a[3:])
