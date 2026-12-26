"""ノードの核（attitude_ctrl）に入れた「向きを保つ動き」と「新しい腕の動かし方」を、ROS なしで確かめる（段階 46）.

シミュレーターは sim_node の核。100 Hz で測り、1 周の経路をまとめて渡す（ノードと同じ）。計画はその場で計算し、
かかった時間だけシミュレーションの時刻で待たせる（virtual）。計算の間に胴体が流れることは実時間と同じで、実時間より速く回せる。

  .venv の python で: python ros2_ws/tools/attitude_hold_rt.py [train|main|free|fast|robust|blend|bias|slowtrain|slow|worktrain 12 fix|work 12 fix|summary main]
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
work（F274：保つ計画の上限が、形の調整の途中では効いていなかった。直す前 old と直した後 fix を比べる。結果は data/field50/）：条件は bias
  時間は計算の量から決める（WorkClock）。遅さは「空いている PC の何倍か」で、×3・×6・×12。目標は、これまで一度も使っていない種 42 の 12 通り
  基準（練習用の種 41 で直した後、種 42 を回す前に決めた）：
  23. fix は ×3・×6・×12 のどれでも、12/12 が届いて 60 秒保ち、本当の残りは 1.0° 以下、ずれの最大は 4.3° 以下（雑音のない条件と同じ線）
  24. fix の 1° 以内の時間は、どの遅さでも中央値 60 % 以上。どの目標でも ×3・×6 は 50 % 以上、×12 は 40 % 以上
  25. fix の保つ計画 1 回は、どの遅さでも最大 0.6 秒以下（上限 0.4 秒 ＋ 最後の確かめ）
  26. old は比べるために回す（合否は付けない）。予想：×3・×6 は fix とほぼ同じ、×12 は 24 の線を切る目標が出る
  結果：23・24 は不合格。×12 で 3 本が届かず、×3 でも 1° 以内が 37 %・42 % の目標があった。原因は遅さではなく、1 周の予測の外れ（F275）。種 42 は原因調べに使ったので、以後は練習扱いにする
work2（F275：保つ 1 周の予測に、流れの速さの変化とサーボの遅れを入れる。hold_exact。exact と呼ぶ）：条件は work と同じ。目標は新しい種 43 の 12 通り
  基準（種 43 を回す前に決めた）：
  27. exact は ×3・×6 で 12/12 が届いて 60 秒保つ。本当の残りは 1.0° 以下
  28. exact は ×3・×6・×12 とも、届いた目標のずれの最大が 4.3° 以下、1° 以内の時間は中央値 70 % 以上、どの目標でも 50 % 以上
  29. exact の保つ計画 1 回は最大 0.6 秒以下、1 周の予測の外れは、どの目標でも中央値 0.2° 以下
  30. ×12 で届く本数には線を引かない（届くまでの計画は今回直していないので、×12 では届かない目標が出ると予想する）
  old・fix は比べるために回す
work3（exact は制御の側のモデルの質量とサーボを信じるので、モデルが違うときに悪くならないか）：×3、種 43 の 12 通り。条件は mass（胴体の質量 −20 %）と all（質量・雑音・遅れ 50 ms）
  基準（回す前に決めた。満たせば hold_exact をノードの既定にする）：
  31. exact は mass・all とも、基準 12〜14 を満たす（12/12、ずれの最大 5.0° 以下、1° 以内の中央値 60 % 以上、本当の残り 1.0° 以下）
  32. exact の 1° 以内の時間は、中央値も一番悪い目標も、fix より 3 ポイントを超えて悪くならない
reach（段階 51、F276：残り 5° からは保つ計画に任せ、動き出す時刻を先に決めて計画する。close_deg。close と呼ぶ。直す前は exact）：時間は WorkClock。結果は data/field51/
  条件は bias、始めの回転 0.5°/s、×1・×3・×6・×12。練習は種 41 の 12 通り（reachtrain）、本試験は新しい種 44 の 12 通り。ほかに all（×3）と、始めの回転なし（×1・×12）
  close_deg = 5° は、道筋の上限 5° と同じにしただけで、調整していない（目標から 5° 以内なら、道筋からも 5° 以内）
  基準（種 44 を回す前に決めた。満たせば close をノードの既定にする）：
  33. close は、上のどの条件でも 12/12 が届いて 60 秒保つ。届いたときの本当の残りは 1.0° 以下、隙間 1.9 cm 以上
  34. bias の close の届く時間は、×12 でも最大 120 秒以下、中央は close の ×1 の 1.5 倍以下
  35. ×1 で、close / exact の届く時間の比の中央値が 1.10 以下（速い PC で遅くしない。回転あり・なしとも）
  36. 届いた後は段階 50 の線のまま：ずれの最大 4.3° 以下（all は 5.0° 以下）、1° 以内の中央値 70 % 以上・どの目標でも 50 % 以上（all は中央 60 % 以上）。回転なしはずれの最大だけ
  37. 届くまでの道筋からの外れは、×1・×12 とも、中央値が exact より 0.5° を超えて悪くならない
path（段階 52、F277：周を選ぶときの道筋からの外れの見積もりに、残っている回転で流れる分とサーボの遅れを入れる。reach_exact。path と呼ぶ。直す前は close）：結果は data/field52/
  条件は reach と同じ。練習は種 41 と 44、本試験は新しい種 45 の 12 通り。bias の ×1・×6・×12、all の ×3、始めの回転なしの ×1
  基準（種 45 を回す前に決めた。満たせば path をノードの既定にする）：
  38. path は、どの条件でも 12/12 が届いて 60 秒保つ。届いたときの本当の残りは 1.0° 以下、隙間 1.9 cm 以上
  39. 届くまでの道筋からの外れの最大は、bias はどの遅さでも 6.0° 以下（上限 5° ＋ 仕上げの余裕 0.5° ＋ 測定と計算の誤差 0.5°）、all は 7.5° 以下で close より小さい
  40. path / close の届く時間の比の中央値は、×1 の bias と回転なしで 1.05 以下、all で 1.15 以下。×12 の最大は 120 秒以下
  41. 届いた後は基準 36 と同じ線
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
from ambac_sim import attitude_ctrl  # noqa: E402
from ambac_sim.attitude_ctrl import AttitudeController  # noqa: E402
from ambac.field import attitude_hold  # noqa: E402
from ambac.field.attitude_corridor import off_path  # noqa: E402
from ambac_sim.core import Simulator  # noqa: E402
from ambac.field.assembly import load  # noqa: E402

OUT = ROOT / "data" / "field46"; PERIOD = 0.01; KEEP = 60.0; LIMIT = 300.0; N_PROC = 6; BUDGET = 0.4


class WorkClock:
    """計算の量から時間を決める時計（段階 50）。実際の時間で測ると、PC の空き具合で「×3」の中身が変わったため（docs/51）.

    空いている PC で測った時間を slow 倍する：保つ計画は 5 ms ＋ 表の候補 1 つ 5.2 µs ＋ 経路の点 1 つ 8.1 µs、
    届くまでの計画は 100 ms ＋ 点 1 つ 2.6 µs ＋ 衝突の確かめ 1 回 40 ms（形が自由な候補の部品は確かめが重い）"""
    def __init__(self, c, slow, old_table):
        self.now = 0.0; k, b, h = c.keeper, c.plan.b, c.keeper.p.b
        def wrap(o, name, cost):
            f = getattr(o, name)
            def g(*a, **kw):
                self.now += slow * cost(*a, **kw); return f(*a, **kw)
            setattr(o, name, g)
        wrap(k, "choose", lambda *a, **kw: 5e-3); wrap(c.plan, "choose", lambda *a, **kw: 0.1 if c.plan.exact is None else 0.135)     # 流れを入れた外れの見積もりは 35 ms 重い（段階 52）
        if old_table:          # 段階 49 のまま：表を全部採点し、形の調整の途中では止まらない（F274）
            f0 = k._refine; k._refine = lambda Y0, w, m0, until=np.inf: f0(Y0, w, m0)
            wrap(k, "top", lambda *a: 5.2e-6 * len(k.moves))
        else:
            wrap(k, "_peak", lambda q, w, r, m: 5.2e-6 * len(r))
        wrap(h, "turn_quats", lambda p: 8.1e-6 * len(p)); wrap(h, "allowed", lambda p: 5.7e-6 * len(p)); wrap(h, "drift_quats", lambda p, dt, w: 10.7e-6 * len(p))
        assert b is not h; wrap(b, "turn_quats", lambda p: 2.6e-6 * len(p)); wrap(b, "allowed", lambda p: 0.04)

    def perf_counter(self):
        return self.now


def run(job, _memo={}):
    cfg = job["cfg"]; key = (cfg, json.dumps(job.get("kw", {})), json.dumps(job.get("work")))
    if key not in _memo:
        _memo[key] = AttitudeController("space_arm2", corridor_deg=5.0, ahead=True, whole=True, hold=True, shapes=cfg[0] == "S", fast=cfg.endswith("g"), **dict(dict(virtual=1.0), **job.get("kw", {})))
        if job.get("work"):
            _memo[key].clock = WorkClock(_memo[key], **job["work"])
    c = _memo[key]; attitude_ctrl.time = attitude_hold.time = getattr(c, "clock", time); c.state = "idle"; c.message = ""; c._busy = c._job = c._fin = c._out = None; c._new = False; c._est = None; c.kf is not None and c.kf.reset(); c._lat = 0.2; c.hold_cycles = c.used_ahead = c.resent = 0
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
    c.set_target(T); n = round(PERIOD / sim.m.opt.timestep); dev = []; t_ok = None; clear = np.inf; off_max = 0.0; off_at = None; k = 0; wall = time.time()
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
        if t_ok is None and c.plan.R0 is not None and c._begun:       # 届くまでの、道筋からの外れ（本当の姿勢で）
            o = float(np.degrees(off_path((c.plan.R0.inv() * R).as_quat(), c.plan.n)))
            if o > off_max:
                off_max, off_at = o, (c.state, c.cycles, bool(c._closing))
        if k % 20 == 0:
            clear = min(clear, c.plan.b.clearance(q))
        k += 1; sim.step(n)
        if sim.traj_end is not None:
            c.finished(sim.traj_id[1], sim.traj_end)
    job = dict(job, bias_err=float(np.degrees(np.linalg.norm(c.kf.b - off)))) if c.kf else job
    out = dict(job, t_ok=t_ok, cycles=c.cycles, message=c.message, clear=float(clear), off_max=off_max, off_at=off_at, plan_median=float(np.median(c.plan_times or [0])), plan_max=float(max(c.plan_times or [0])), wall=time.time() - wall)
    if t_ok is None:
        return dict(out, result="届かず")
    d = np.array(dev)
    return dict(out, result="OK", error=float(err), held=float(sim.d.time - t_ok), dev_max=float(d.max()), dev_med=float(np.median(d)), in1=float((d <= 1).mean()),
                in05=float((d <= 0.5).mean()), hold_cycles=c.hold_cycles, hold_plan_median=float(np.median(c.hold_times or [0])), hold_plan_max=float(max(c.hold_times or [0])),
                hold_miss_median=float(np.median(c.hold_miss or [0])), hold_replans=len(c.hold_times) - c.hold_cycles)


def summary(name):
    rows = {}
    for r in json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")):
        rows.setdefault((r["cfg"] + r.get("case", ""), r["w0"], json.dumps(r.get("kw", {})) + (json.dumps(r["work"]) if r.get("work") else "")), []).append(r)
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
    if cmd in ("worktrain", "work", "work2", "work3"):          # 例: worktrain 12 new / work 12 old。old 段階 49 のまま、fix 上限を直した後、exact 予測も直した後
        OUT = ROOT / "data" / "field50"; OUT.mkdir(exist_ok=True); slow, how = float(sys.argv[2]), sys.argv[3]
        kw = dict(dict(gyro_bias=True, hold_budget=BUDGET), **(dict(hold_exact=True) if how == "exact" else {})); sets = dict(worktrain=[(41, 6)], work=[(42, 12)], work2=[(43, 12)], work3=[(43, 12)])[cmd]
        jobs = [dict(cfg="Sg", seed=s, i=i, w0=0.5, case=case, kw=kw, work=dict(slow=slow, old_table=how == "old")) for case in (("mass", "all") if cmd == "work3" else ("bias",)) for s, m in sets for i in range(m)]; cmd += f"_{slow:g}_{sys.argv[3]}"
    if cmd in ("reachtrain", "reach", "pathtrain", "path"):          # 例: reach 12 close / reach 3 close all。exact 段階 50 のまま、close 届く直前を保つ計画に任せる、path 道筋の外れの見積もりも直した後（段階 52。例: path 1 path）
        OUT = ROOT / "data" / ("field51" if cmd.startswith("reach") else "field52"); OUT.mkdir(exist_ok=True); slow, how, case, w0 = float(sys.argv[2]), sys.argv[3], (sys.argv[4:] or ["bias"])[0], float((sys.argv[5:] or [0.5])[0])
        kw = dict(gyro_bias=True, hold_budget=BUDGET, hold_exact=True, **dict(exact={}, close=dict(close_deg=5.0), path=dict(close_deg=5.0, reach_exact=True))[how]); cmd += f"_{slow:g}_{how}_{case}_{w0:g}"
        jobs = [dict(cfg="Sg", seed=41 if "train" in cmd else 44 if cmd.startswith("reach") else 45, i=i, w0=w0, case=case, kw=kw, work=dict(slow=slow, old_table=False)) for i in range(12)]
    if cmd == "fast":
        OUT = ROOT / "data" / "field47"; OUT.mkdir(exist_ok=True)
        jobs = [dict(cfg=c, seed=seed, i=i, w0=w) for w in (0.0, 0.5) for c in ("Cg", "Sg") for i in range(n)]
    with Pool(N_PROC) as pool:
        for r in pool.imap_unordered(run, jobs):
            res.append(r); print(r["cfg"], r["w0"], r["i"], r["result"], r["message"], f"{r.get('dev_max', -1):.2f}° {time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: (-r["w0"], r["cfg"], r.get("case", ""), r["i"]))
    (OUT / f"{cmd}.json").write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n"); summary(cmd)
