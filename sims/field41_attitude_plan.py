"""Field41: 腕の周回による姿勢制御の改良 ―― 2 周先を読む・時間で選ぶ・両腕を同時に動かす・途中の振れを制限する（段階 41）.

段階 40（field40）と同じ機体・関節の速さ・合格の線（0.5°）で、計画だけを替える。
調整は練習用の目標（種 41）だけで行い、比べるのは段階 40 と同じ目標（種 40）。
実行: python field41_attitude_plan.py [train|main|hold|robust|summary]
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import copy
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.spatial.transform import Rotation

from common import DATA
from ambac import frames as F
from ambac.field import attitude as A
from ambac.field.attitude_plan import Planner
from ambac.field.assembly import load
import field40_space_attitude as f40

OUT = DATA / "field41"; CACHE = OUT / "cache"; D = np.degrees; R = np.radians
N_PROC = 6
CFG = {"段階40": None, "時間で選ぶ": dict(pairs=False, look=1), "2 周先": dict(pairs=False), "2 周先＋両腕": dict(pairs=True),
       "振れ 10°": dict(pairs=True, swing=10), "振れ 5°": dict(pairs=True, swing=5), "振れ 3°": dict(pairs=True, swing=3)}
TWO = ("2 周先＋両腕", "振れ 10°", "振れ 5°", "振れ 3°")


def plan_of(robot, cfg, _memo={}):
    if (robot, cfg) not in _memo:
        b = A.Body(robot); c = dict(CFG[cfg] or {})
        if "swing" in c:
            c["swing"] = R(c["swing"])
        _memo[robot, cfg] = A.Cyclic(b) if CFG[cfg] is None else Planner(b, cache=CACHE, **c)
    return _memo[robot, cfg]


def run(job):
    plan = plan_of(job["robot"], job["cfg"]); T = Rotation.random(f40.N_TARGET, random_state=job["seed"])[job["i"]]; kw = {}
    rng = np.random.default_rng(job["i"])
    if job.get("w0"):
        v = rng.normal(size=3); kw["w0"] = R(job["w0"]) * v / np.linalg.norm(v)
    spec = copy.deepcopy(load("robots", job["robot"])); p = f40.PERTURB.get(job.get("case"), {})     # 動かす側だけの違い
    for a in spec["arms"]:
        a["payload"] = p.get("payload", 0)
    spec["base"]["mass"] *= p.get("base", 1.0)
    sense = (lambda Rb: Rb * Rotation.from_rotvec(rng.normal(0, R(p["noise"]), 3))) if p.get("noise") else None
    pl = A.Plant(spec, plan.home, **kw); pl.rec_dt = 0.05; cut = [0]; follow = pl.follow

    def mark(path, rate):
        follow(path, rate); cut.append(len(pl.rec))
    pl.follow = mark; out = dict(job, angle=float(D(T.magnitude())))
    try:
        s = A.slew(plan, pl, T, max_cycles=120, sense=sense, keep=60.0 if job.get("w0") else 0.0,
                   hold_plan=plan_of(job["robot"], "段階40") if job.get("hold") else None)
    except RuntimeError as e:
        return dict(out, result=str(e))
    Q = F.rot(np.array([q[3:7] for q in pl.rec])); e = D((Q.inv() * T).magnitude()); sw = []
    for a, b in zip(cut[:-1], cut[1:]):      # 動いた記録から測る、周の途中の振れ
        if b - a > 2:
            sw.append(D(min((np.minimum((Q[a].inv() * Q[a:b]).magnitude(), (Q[b - 1].inv() * Q[a:b]).magnitude()).max()), np.pi)))
    clear = min(plan.b.clearance(q[7:]) for q in pl.rec[::2])
    s.pop("moves"); s.pop("predict_error")
    return dict(out, **s, swing=sw, clear=float(clear), back=float((e - np.minimum.accumulate(e)).max()), L=float(np.linalg.norm(pl.momentum() - pl.L0)))


def campaign(name, jobs):
    t0 = time.time(); OUT.mkdir(exist_ok=True); tmp = OUT / f"{name}.part.jsonl"
    ident = lambda r: json.dumps([r[k] for k in ("robot", "cfg", "seed", "i")] + [r.get("w0", 0), r.get("hold", 0), r.get("case", "")], ensure_ascii=False)
    res = [json.loads(x) for x in tmp.read_text(encoding="utf-8").splitlines()] if tmp.exists() else []
    done = {ident(r) for r in res}; todo = [j for j in jobs if ident(j) not in done]
    for r in {j["robot"] for j in jobs}:
        for c in {j["cfg"] for j in jobs if j["robot"] == r}:
            plan_of(r, c)                 # 候補の表を先に作っておく
    with Pool(N_PROC) as pool, tmp.open("a", encoding="utf-8") as fo:
        for r in pool.imap_unordered(run, todo):
            res.append(r); fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
    order = {ident(j): n for n, j in enumerate(jobs)}; res.sort(key=lambda r: order[ident(r)])
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8"); tmp.unlink()
    print(f"{time.time() - t0:.0f} s"); summary(name)


def summary(name):
    rows = {}
    for r in json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")):
        rows.setdefault((r["robot"], r["cfg"] + (f"・{r['case']}" if r.get("case") else ""), r.get("w0", 0)), []).append(r)
    for (rb, c, w), rs in rows.items():
        ok = [r for r in rs if r["result"] == "OK"]; t = np.array([r["t_ok"] for r in ok]); sw = [x for r in ok for x in r["swing"]]
        print(f"{rb} {c} {f'始め {w}°/s ' if w else ''}: {len(ok)}/{len(rs)}", end="")
        if ok:
            print(f" | 時間 平均 {t.mean():.1f} 中央 {np.median(t):.1f} 最大 {t.max():.1f} s | 周 中央 {np.median([r['cycles'] for r in ok]):.0f} | 途中の振れ 最大 {max(sw):.1f}°"
                  f" | 振れ戻り 最大 {max(r['back'] for r in ok):.1f}° | 終わり 最大 {max(r['error'][-1] for r in ok):.2f}° | 隙間 最小 {min(r['clear'] for r in ok) * 100:.1f} cm | L {max(r['L'] for r in ok):.0e}"
                  + (f" | 保つ間 中央 {np.median([x for r in ok for x in r['kept']]):.2f} 最大 {max(x for r in ok for x in r['kept']):.2f}°" if w else ""), end="")
        print("" if len(ok) == len(rs) else "  失敗 " + " ".join(f"#{r['i']}:{r['result']}" for r in rs if r["result"] != "OK"))


def jobs(seed, n):
    J = [dict(robot="space_arm1", cfg=c, seed=seed, i=i) for c in ("段階40", "時間で選ぶ", "2 周先") for i in range(n)]
    return J + [dict(robot="space_arm2", cfg=c, seed=seed, i=i) for c in ("段階40", "2 周先") + TWO for i in range(n)]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "train":
        campaign("train", jobs(41, 6))
    elif cmd == "main":
        campaign("main", jobs(40, 24) + [dict(robot="space_arm1", cfg="2 周先", seed=40, i=i, w0=0.5) for i in range(12)])
    elif cmd == "robust":
        campaign("robust", [dict(robot="space_arm2", cfg="2 周先＋両腕", seed=40, i=i, case=c) for c in ("荷物 1 kg", "胴体 −20 %", "姿勢の雑音 0.2°") for i in range(12)])
    elif cmd == "hold":      # 保つ間だけ段階 40 の選び方に戻す（main の結果を見てから足した）
        campaign("hold", [dict(robot="space_arm1", cfg="2 周先", seed=40, i=i, w0=0.5, hold=1) for i in range(12)])
    else:
        summary(sys.argv[2] if len(sys.argv) > 2 else "main")
