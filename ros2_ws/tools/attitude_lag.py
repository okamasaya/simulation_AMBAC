"""姿勢制御のノードで、指令の遅れと途切れを測る（F267：同じヨー 90° が 1 回だけ 22 周かかった原因を調べる）.

sim_node と attitude_node を継承して、時刻を記録するだけのノードを動かす（元のノードは変えない）。
負荷は、2 つのノードと空回しのプロセスを同じ 1 コアに固定して作る（PC 全体には掛けない）。

  pixi run python tools/attitude_lag.py run <出力フォルダ> <名前> <コア番号。-1 で固定しない> <空回しの数> [sim|att|both] [stream|whole] [none|gap|drop]
  pixi run python tools/attitude_lag.py report <出力フォルダ>
並べて回すときは ROS_DOMAIN_ID とコア番号を分ける。

測るもの（シミュレーションの時刻）：
  途切れ gap：腕を動かしている間に、sim_node が指令を受けた間隔の最大
  遅れ age  ：指令のもとになった joint_states の時刻から、sim_node がその指令を受けるまでの最大
判定の基準（回す前に決めた）：
  1. 再現：8 周以上かかる回が 1 つ以上出る
  2. 途切れが原因と言えるのは、予測の外れが 1° を超えた周の 8 割以上で gap が 0.1 s 以上、かつ外れが 0.6° 未満の周の 8 割以上で 0.1 s 未満のとき
  3. 遅れが原因と言えるのは、同じことが age 0.3 s（落ち着くまで待つ時間）で成り立つとき
  1 を満たさなければ、原因は未確定のままとする。

対策（1 周の経路をまとめて送る）の試験：[both] の後ろに <送り方 stream|whole> <途切れ none|gap|drop> を付ける。
  gap ：sim_node が受けた指令を溜め、0.4 秒ごとにだけ渡す（1 点の指令は最後のものだけ、経路は全部）
  drop：同じ経路の 1 通目を必ず捨てる
対策の基準（回す前に決めた）：
  a. gap で、stream は 8 周以上か届かない（試験が F267 の形を作れている）
  b. gap で、whole は 3 回とも届き、4〜6 周、途切れなしの whole の時間の中央値の 1.25 倍以下
  c. 途切れなしで、whole は 3 回とも 5 周、stream の時間の 1.10 倍以下
  d. drop で、whole は届く（時間は問わない）
"""
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LIMIT = 60.0     # 目標を送ってから打ち切るまで [s]


def probe(kind, path, fault="none"):
    import numpy as np
    import rclpy
    from ambac_sim import attitude_node, sim_node
    f = open(path, "w", encoding="utf-8", buffering=1 << 14)

    def put(**k):
        f.write(json.dumps(k) + "\n")

    class Sim(sim_node.SimNode):
        def on_joint(self, msg):
            if fault == "gap" and not getattr(self, "opened", False):
                self.held = [m for m in getattr(self, "held", []) if not hasattr(m, "position")] + [msg]; return
            put(k="cmd", t=self.sim.d.time, w=time.time(), q=list(msg.position)); super().on_joint(msg)

        def on_trajectory(self, msg):
            if fault == "gap" and not getattr(self, "opened", False):
                self.held = getattr(self, "held", []) + [msg]; return
            key = sim_node.traj_key(msg.header.stamp); seen = self.__dict__.setdefault("seen", set())
            if fault == "drop" and key not in seen:
                seen.add(key); put(k="drop", t=self.sim.d.time); return
            put(k="traj", t=self.sim.d.time, w=time.time(), n=len(msg.points)); super().on_trajectory(msg)

        def tick(self):
            if fault == "gap" and self.sim.d.time >= getattr(self, "next_open", 0.0):
                self.next_open = self.sim.d.time + 0.4; self.opened = True; held, self.held = getattr(self, "held", []), []
                for m in held:
                    (self.on_joint if hasattr(m, "position") else self.on_trajectory)(m)
                self.opened = False
            super().tick(); put(k="tick", t=self.sim.d.time, w=time.time())
            if self.count % 50 == 0:
                f.flush()

    class Att(attitude_node.AttitudeNode):
        def on_joints(self, msg):
            c = self.ctrl; n = len(c.pred_err); w = time.time(); keep = c.update; out = []
            c.update = lambda *a: out.append(keep(*a)) or out[-1]
            try:
                super().on_joints(msg)
            finally:
                del c.update
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            put(k="upd", t=t, w=w, dur=time.time() - w, s=c.state, c=c.cycles, q=None if not out or out[0] is None else np.asarray(out[0]).tolist(),
                miss=c.pred_err[-1] if len(c.pred_err) > n else None, planning=bool(c._busy and not c._busy["done"].is_set()),
                err=c.error_deg(self._R()) if self.odom and c.target is not None else None)
            if c.state in ("done", "failed"):
                f.flush()

    rclpy.init(); rclpy.spin((Sim if kind == "sim" else Att)())


def run(out, name, core, burn, who="both", mode="stream", fault="none"):
    import rclpy
    from geometry_msgs.msg import QuaternionStamped
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    out = Path(out); out.mkdir(parents=True, exist_ok=True); me = str(Path(__file__).resolve()); P = {}
    ros = {"sim": ["-r", "__node:=ambac_sim", "-p", "robot:=space_arm2", "-p", "stage:=space", "-p", "demo:=false", "-p", "max_joint_rate:=4.0"],
           "att": ["-r", "__node:=ambac_attitude", "-p", "robot:=space_arm2", "-p", "corridor_deg:=5.0", "-p", f"stream:={str(mode == 'stream').lower()}"]}
    for k in ros:
        P[k] = subprocess.Popen([sys.executable, me, "probe", k, str(out / f"{name}_{k}.jsonl"), fault, "--ros-args"] + ros[k])
    for i in range(burn):
        P[f"burn{i}"] = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    try:
        if core >= 0:
            for k, p in P.items():
                if k.startswith("burn") or who in (k, "both"):
                    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(int(p._handle)), ctypes.c_size_t(1 << core))
        rclpy.init(); n = rclpy.create_node("lag_run"); st = []; js = []
        n.create_subscription(String, "/ambac_attitude/status", lambda m: st.append(m.data), 50)
        n.create_subscription(JointState, "joint_states", lambda m: js.append(1), 10)
        pub = n.create_publisher(QuaternionStamped, "target_attitude", 10); t0 = time.time()
        while time.time() - t0 < 45 and not (js and pub.get_subscription_count()):
            rclpy.spin_once(n, timeout_sec=0.1)
        m = QuaternionStamped(); m.header.frame_id = "world"; m.quaternion.z = m.quaternion.w = 0.7071068; pub.publish(m); t0 = time.time()
        while time.time() - t0 < LIMIT and not (st and ("届いた" in st[-1] or "失敗" in st[-1])):
            rclpy.spin_once(n, timeout_sec=0.1)
        (out / f"{name}.json").write_text(json.dumps(dict(name=name, core=core, burn=burn, who=who, mode=mode, fault=fault, wall=time.time() - t0, last=st[-1] if st else None),
                                                     ensure_ascii=False), encoding="utf-8"); time.sleep(1)
    finally:
        for p in P.values():
            p.kill()
        for p in P.values():
            p.wait()


def rows(path):
    r = []
    for line in open(path, encoding="utf-8"):
        try:
            r.append(json.loads(line))
        except ValueError:
            pass       # 止めたときに切れた最後の行
    return r


def cycles(out, name):
    """1 周ごとの、予測の外れ・途切れ・遅れ"""
    upd = [u for u in rows(Path(out) / f"{name}_att.jsonl") if u["k"] == "upd"]; cmd = [c for c in rows(Path(out) / f"{name}_sim.jsonl") if c["k"] == "cmd"]
    sent = [u for u in upd if u["q"] is not None]; j = 0; res = []
    for c in cmd:        # 指令の値が同じものを順に対応させる（途中で捨てられた指令は飛ばす）
        for k in range(j, min(j + 200, len(sent))):
            if max(abs(a - b) for a, b in zip(sent[k]["q"], c["q"])) < 1e-12:
                c.update(age=c["t"] - sent[k]["t"], c=sent[k]["c"], s=sent[k]["s"]); j = k + 1; break
    miss = {u["c"] - (u["s"] == "follow"): u["miss"] for u in upd if u["miss"] is not None}      # 測った更新の中で次の周に進むことがある
    for i in sorted({u["c"] for u in upd if u["c"] > 0}):
        cc = [c for c in cmd if c.get("c") == i and c.get("s") == "follow"]; uu = [u for u in upd if u["c"] == i and u["s"] == "follow"]
        if len(cc) > 1:
            res.append(dict(cycle=i, miss=miss.get(i), gap=max(b["t"] - a["t"] for a, b in zip(cc, cc[1:])), age=max(c["age"] for c in cc),
                            upd_gap=max([b["t"] - a["t"] for a, b in zip(uu, uu[1:])] or [0]), dur=max(u["dur"] for u in uu), n=len(cc)))
    return res


def report(out):
    every = []
    for f in sorted(Path(out).glob("*.json")):
        if f.stem == "summary":
            continue
        r = json.loads(f.read_text(encoding="utf-8")); cy = cycles(out, r["name"]); every += [dict(run=r["name"], **c) for c in cy]
        print(f"{r['name']}（{r['who']}、コア {r['core']}、空回し {r['burn']}）{r['wall']:.1f} s 最後: {r['last']}")
        for c in cy[:7]:
            print(f"   {c['cycle']:2d} 周目 外れ {c['miss'] if c['miss'] is None else round(c['miss'], 2)}° 途切れ {c['gap']:.3f} 遅れ {c['age']:.3f}"
                  f" ノード側の間隔 {c['upd_gap']:.3f} s 指令 {c['n']}")
    k = [c for c in every if c["miss"] is not None]; bad = [c for c in k if c["miss"] > 1]; good = [c for c in k if c["miss"] < 0.6]
    for key, lim in (("gap", 0.1), ("age", 0.3)):
        print(f"{key} >= {lim}: 外れ > 1° の周 {sum(c[key] >= lim for c in bad)}/{len(bad)}、外れ < 0.6° の周 {sum(c[key] >= lim for c in good)}/{len(good)}")
    (Path(out) / "summary.json").write_text(json.dumps(every, indent=0), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "probe":
        probe(a[1], a[2], a[3])
    elif a[0] == "run":
        run(a[1], a[2], int(a[3]), int(a[4]), *a[5:8])
    else:
        report(a[1])
