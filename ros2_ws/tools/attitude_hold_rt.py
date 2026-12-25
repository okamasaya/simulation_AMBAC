"""ノードの核（attitude_ctrl）に入れた「向きを保つ動き」と「新しい腕の動かし方」を、ROS なしで確かめる（段階 46）.

シミュレーターは sim_node の核。100 Hz で測り、1 周の経路をまとめて渡す（ノードと同じ）。計画はその場で計算し、
かかった時間だけシミュレーションの時刻で待たせる（virtual）。計算の間に胴体が流れることは実時間と同じで、実時間より速く回せる。

  .venv の python で: python ros2_ws/tools/attitude_hold_rt.py [train|main|free|fast|robust|blend|bias|slowtrain|slow|summary main]
構成：C 円錐だけ / S 新しい動かし方も（KC）。始めの回転 0 か 0.5°/s（向きは段階 44 と同じ乱数）。届いた後 60 秒保つ。
目標は種 40 の始めの 12 通り（段階 44 と同じ）。ずれは 0.01 秒ごとに、届いてから 60 秒の間（周の途中も含む）。

合格の基準（回す前に決めた）：
  1. 4 つの構成とも 12/12 が届き（残り 0.5° 未満）、60 秒保つ
  2. 回転 0.5°/s：保つ間のずれの最大が C・S とも 4.3° 以下（計画の間は時間を止めた段階 44 の 3.46° の 1.25 倍）
  3. 回転 0.5°/s：1° 以内にいた時間の中央値が C・S とも 65 % 以上（段階 44 は 72 %）
  4. 回転なし：保つ間のずれの最大が 0.5° 以下
  5. 回転なしで届く時間：S / C の目標ごとの比の中央値が 0.90 以下（計画の時間を入れない段階 45 では 0.825）
  6. 腕と胴体の隙間 1.9 cm 以上
free（本番の後に足した。基準 5 を満たさなかった理由を調べる）：計画の時間をほぼ 0 にして、回転なしの 24 本を回す。
  予想（回す前に書いた）：計画の時間が原因なら、S / C の比の中央値は段階 45 と同じくらい（0.85 以下）になる
fast（段階 47。計画を軽くした Cg・Sg を、main の C・S と同じ 24 通りずつで回す。結果は data/field47/fast.json）の基準（本番の前に決めた）：
  7. Cg・Sg とも 24/24 が届いて 60 秒保つ。保つ間のずれの最大は 0.5°/s で 4.3° 以下、回転なしで 0.5° 以下。隙間 1.9 cm 以上
  8. 回転なしで届く時間：Cg / C（main）の目標ごとの比の中央値が 1.00 以下
  9. 回転なしで届く時間：Sg / Cg の比の中央値が 0.90 以下
  10. 0.5°/s で届く時間：Sg / Cg の比の中央値が 1.00 以下
  11. 届くまでの計画 1 回の最大が 1.0 秒以下（6 並列）
  7・8 を満たせば fast を、7・9・10 も満たせば shapes も既定にする
robust（段階 47。Sg・始めの回転 0.5°/s を、機体や測定が違う条件で回す。結果は data/field47/robust.json）の条件：
  noise 姿勢 0.2°（段階 40・41 と同じ）とジャイロ 0.02°/s の雑音（軸ごとの標準偏差、10 ms ごとに独立）／ mass 胴体の質量 −20 %（制御の側は知らない）
  delay 測定が 50 ms 遅れて届く ／ all 3 つすべて
  基準（回す前に決めた。ずれと残りは、雑音のない本当の姿勢で測る）：
  12. 4 条件とも 12/12 が届いて 60 秒保つ
  13. どの条件でも、保つ間のずれの最大が 5.0° 以下、1° 以内の時間の中央値が 60 % 以上
  14. 届いたと判定したときの本当の残りが 1.0° 以下
  15. 届く時間の、fast の Sg との目標ごとの比の中央値が 1.25 以下
blend（F270 の対策：姿勢の雑音をジャイロでならす。blend = 0.1 と先に決めた。結果は data/field47/blend.json）の基準（回す前に決めた）：
  16. noise・all で、基準 12〜15 をすべて満たす
  17. 雑音などのない条件で、届く時間の fast の Sg との比の中央値が 1.05 以下、保つ間のずれの最大が 4.3° 以下
bias（段階 49。ジャイロの一定の偏り 0.3°/s（向きは乱数）を推定する BiasFilter。強さは雑音の大きさから決め、調整しない。結果は data/field49/bias.json）：
  条件 bias = noise ＋ 偏り。今のならし方（blend 0.1）と BiasFilter（kf）を比べる
  基準（回す前に決めた）：
  18. kf は bias で、基準 12〜15 をすべて満たす
  19. kf は、偏りのない条件（雑音なし・noise）でも基準 12〜15 を満たし、届く時間の blend 0.1（blend.json）との比の中央値が 1.05 以下
  予想：今のならし方は、bias で 1° 以内の時間が 60 % を切る。姿勢のずれは小さい（偏り × 0.1 秒）が、残っている回転を偏りの分だけ間違えるため
slow（F273 の対策：保つ計画に時間の上限 hold_budget を付ける。結果は data/field49/slow.json）：条件は bias、フィルタは BiasFilter。
  「×2」は、計算が 2 倍遅い PC のまね（計画の時間を 2 倍にし、上限はその PC の時計で同じ秒数）。中央値では 1 本だけの悪化が見えなかったので、1 本ごとの線を足す
  基準（回す前に決めた）：
  20. 上限ありは ×1 で、基準 12〜15 を満たし、1° 以内の時間がどの目標でも 50 % 以上
  21. 上限ありは ×2 で、基準 12〜15 を満たし、1° 以内の時間がどの目標でも 40 % 以上
  22. 上限なしの ×1・×2 と ×3 は、比べるために回す（合否は付けない）
  上限の秒数は練習用で決める（slowtrain。0.6・0.4・0.25 秒のうち、×1 と ×2 の「1 番悪い目標の 1° 以内」の小さい方が最大のもの）
調整は練習用の種 41 の 6 通りだけで行う。結果は data/field46/。
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", ""); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "ros2_ws" / "src" / "ambac_sim")]
from ambac_sim.attitude_ctrl import AttitudeController  # noqa: E402
from ambac_sim.core import Simulator  # noqa: E402
from ambac.field.assembly import load  # noqa: E402

OUT = ROOT / "data" / "field46"; PERIOD = 0.01; KEEP = 60.0; LIMIT = 300.0; N_PROC = 6; BUDGET = 0.4


def run(job, _memo={}):
    cfg = job["cfg"]; key = (cfg, json.dumps(job.get("kw", {})))
    if key not in _memo:
        _memo[key] = AttitudeController("space_arm2", corridor_deg=5.0, ahead=True, whole=True, hold=True, shapes=cfg[0] == "S", fast=cfg.endswith("g"), **dict(dict(virtual=1.0), **job.get("kw", {})))
    c = _memo[key]; c.state = "idle"; c._busy = c._job = c._fin = c._out = None; c._new = False; c._est = None; c.kf is not None and c.kf.reset(); c._lat = 0.2; c.hold_cycles = c.used_ahead = c.resent = 0
    for x in (c.plan_times, c.hold_times, c.hold_miss, c.pred_err):
        x.clear()
    case = job.get("case", ""); spec = load("robots", "space_arm2"); rng = np.random.default_rng(1000 + job["i"]); late = []; off = np.zeros(3)
    if case in ("mass", "all"):
        spec["base"]["mass"] *= 0.8
    if case == "bias":
        off = rng.normal(size=3); off *= np.radians(0.3) / np.linalg.norm(off)
    sim = Simulator(spec, "space", max_joint_rate=4.0); T = Rotation.random(24, random_state=job["seed"])[job["i"]]
    if job["w0"]:
        v = np.random.default_rng(job["i"]).normal(size=3); sim.d.qvel[3:6] = np.radians(job["w0"]) * v / np.linalg.norm(v)
    c.set_target(T); n = round(PERIOD / sim.m.opt.timestep); dev = []; t_ok = None; clear = np.inf; k = 0; wall = time.time()
    while sim.d.time < LIMIT:
        R = Rotation.from_quat(sim.base_pose()[1]); q = sim.joint_state()[0]; Rm, w = R, sim.base_twist()[1]
        if case in ("noise", "all", "bias"):
            Rm = R * Rotation.from_rotvec(rng.normal(0, np.radians(0.2), 3)); w = w + rng.normal(0, np.radians(0.02), 3) + off
        late.append((sim.d.time, Rm, w, q)); m = late.pop(0) if len(late) > (5 if case in ("delay", "all") else 0) else late[0]
        c.update(*m); p = c.take_path()
        if p is not None:
            sim.set_trajectory(c.joints, p[1], p[2], (id(c), p[0]))
        if c.state == "failed":
            break
        if t_ok is None and c.state in ("done", "hold"):
            t_ok = sim.d.time; err = c.error_deg(R)
        if t_ok is not None:
            dev.append(c.error_deg(R))
            if sim.d.time - t_ok >= KEEP:
                break
        if k % 20 == 0:
            clear = min(clear, c.plan.b.clearance(q))
        k += 1; sim.step(n)
        if sim.traj_end is not None:
            c.finished(sim.traj_id[1], sim.traj_end)
    job = dict(job, bias_err=float(np.degrees(np.linalg.norm(c.kf.b - off)))) if c.kf else job
    out = dict(job, t_ok=t_ok, cycles=c.cycles, message=c.message, clear=float(clear), plan_median=float(np.median(c.plan_times or [0])), plan_max=float(max(c.plan_times or [0])), wall=time.time() - wall)
    if t_ok is None:
        return dict(out, result="届かず")
    d = np.array(dev)
    return dict(out, result="OK", error=float(err), held=float(sim.d.time - t_ok), dev_max=float(d.max()), dev_med=float(np.median(d)), in1=float((d <= 1).mean()),
                in05=float((d <= 0.5).mean()), hold_cycles=c.hold_cycles, hold_plan_median=float(np.median(c.hold_times or [0])), hold_plan_max=float(max(c.hold_times or [0])),
                hold_miss_median=float(np.median(c.hold_miss or [0])), hold_replans=len(c.hold_times) - c.hold_cycles)


def summary(name):
    rows = {}
    for r in json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")):
        rows.setdefault((r["cfg"] + r.get("case", ""), r["w0"], json.dumps(r.get("kw", {}))), []).append(r)
    for (c, w0, kw), rs in rows.items():
        ok = [r for r in rs if r["result"] == "OK" and r["held"] >= KEEP - 0.1]; g = lambda k: np.array([r[k] for r in ok])
        print(f"{c} {w0}°/s {kw}: {len(ok)}/{len(rs)}" + (f" | 届く 中央 {np.median(g('t_ok')):.1f} 最大 {g('t_ok').max():.1f} s 残り最大 {g('error').max():.2f}° | ずれ 最大 {g('dev_max').max():.2f}°"
              f"（各本の最大の中央 {np.median(g('dev_max')):.2f}）中央 {np.median(g('dev_med')):.2f}° | 1°以内 中央 {np.median(g('in1')) * 100:.0f}% 最小 {g('in1').min() * 100:.0f}%"
              f" | 保つ周 {np.median(g('hold_cycles')):.0f} 計画 {np.median(g('hold_plan_median')):.2f}/{g('hold_plan_max').max():.2f} s 予測の外れ {np.median(g('hold_miss_median')):.2f}° やり直し {np.median(g('hold_replans')):.0f}"
              f" | 届くまでの計画 {np.median(g('plan_median')):.2f}/{g('plan_max').max():.2f} s | 隙間 {g('clear').min() * 100:.2f} cm | 計算 最大 {g('wall').max():.0f} s" if ok else ""),
              "" if len(ok) == len(rs) else " 失敗 " + " ".join(f"#{r['i']}:{r['message']}" for r in rs if r not in ok))
    a, b = ({r["i"]: r["t_ok"] for r in rows.get((c, 0.0, next((k[2] for k in rows if k[1] == 0.0), "")), []) if r["t_ok"]} for c in "CS")
    if a and b:
        x = np.array([b[i] / a[i] for i in a if i in b]); print(f"届く時間 S / C: 中央 {np.median(x):.3f} 最大 {x.max():.3f} 速い {(x < 1).sum()}/{len(x)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "summary":
        summary(sys.argv[2]); sys.exit()
    seed, n = (41, 6) if cmd in ("train", "slowtrain") else (40, 12); OUT.mkdir(exist_ok=True); t0 = time.time(); res = []
    jobs = [dict(cfg=c, seed=seed, i=i, w0=w) for w in (0.5, 0.0) for c in "CS" for i in range(n)]
    if cmd == "train" and len(sys.argv) > 2:       # 例: train C 0.5 '{"hold_accept_deg": 0.6}'
        jobs = [dict(cfg=sys.argv[2], seed=seed, i=i, w0=float(sys.argv[3]), kw=json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}) for i in range(n)]
        cmd = "train_try"
    if cmd == "free":
        jobs = [dict(cfg=c, seed=seed, i=i, w0=0.0, kw=dict(virtual=1e-6)) for c in "CS" for i in range(n)]
    if cmd == "robust":
        OUT = ROOT / "data" / "field47"; jobs = [dict(cfg="Sg", seed=seed, i=i, w0=0.5, case=k) for k in ("noise", "mass", "delay", "all") for i in range(n)]
    if cmd == "blend":
        OUT = ROOT / "data" / "field47"; jobs = [dict(cfg="Sg", seed=seed, i=i, w0=0.5, case=k, kw=dict(blend=0.1)) for k in ("", "noise", "all") for i in range(n)]
    if cmd == "bias":
        OUT = ROOT / "data" / "field49"; kf = dict(gyro_bias=True)
        jobs = [dict(cfg="Sg", seed=seed, i=i, w0=0.5, case=k, kw=w) for k, w in (("bias", dict(blend=0.1)), ("bias", kf), ("noise", kf), ("", kf)) for i in range(n)]
    if cmd in ("slowtrain", "slow"):
        OUT = ROOT / "data" / "field49"; kf = lambda v, b: dict(gyro_bias=True, virtual=v, hold_budget=b)      # noqa: E731
        kws = [kf(v, b) for b in (None, 0.6, 0.4, 0.25) for v in (1.0, 2.0)] if cmd == "slowtrain" else [kf(v, b) for b in (None, BUDGET) for v in (1.0, 2.0, 3.0)]
        jobs = [dict(cfg="Sg", seed=seed, i=i, w0=0.5, case="bias", kw=k) for k in kws for i in range(n)]
    if cmd == "fast":
        OUT = ROOT / "data" / "field47"; OUT.mkdir(exist_ok=True)
        jobs = [dict(cfg=c, seed=seed, i=i, w0=w) for w in (0.0, 0.5) for c in ("Cg", "Sg") for i in range(n)]
    with Pool(N_PROC) as pool:
        for r in pool.imap_unordered(run, jobs):
            res.append(r); print(r["cfg"], r["w0"], r["i"], r["result"], r["message"], f"{r.get('dev_max', -1):.2f}° {time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: (-r["w0"], r["cfg"], r.get("case", ""), r["i"]))
    (OUT / f"{cmd}.json").write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n"); summary(cmd)
