"""ノードを 1 つ作って閉じるだけを繰り返し、落ちる割合を数える（F269）.

  pixi run python tools/node_crash.py <出力 json> <秒> <並べる数> <same|alone>
same  = 並べたプロセスが全部同じドメイン（ほかのノードが出入りしている中で作る）、alone = ドメインを分ける（ほかに誰もいない中で作る）
"""
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

CODE = "import rclpy; rclpy.init(); n = rclpy.create_node('c'); n.destroy_node(); rclpy.shutdown()"


def loop(k, end, same):
    c = Counter(); e = dict(os.environ, ROS_DOMAIN_ID=str(60 if same else 61 + k))
    while time.time() < end:
        try:
            r = subprocess.run([sys.executable, "-c", CODE], env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20).returncode
            c[hex(r & 0xFFFFFFFF)] += 1
        except subprocess.TimeoutExpired:
            c["timeout"] += 1
    return c


if __name__ == "__main__":
    out, sec, par, mode = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; end = time.time() + sec
    with ThreadPoolExecutor(par) as ex:
        c = sum(ex.map(lambda k: loop(k, end, mode == "same"), range(par)), Counter())
    json.dump(dict(mode=mode, par=par, codes=c), open(out, "w", encoding="utf-8"), indent=1); print(mode, sum(c.values()), dict(c))
