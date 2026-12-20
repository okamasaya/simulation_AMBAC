"""Field42: 目標までの道筋から外れない周回の計画（段階 42）.

段階 41 の「振れの制限」は 1 周の中だけに効き、道筋からは 10° 以上外れた。道筋そのものに上限（corridor）を付ける。
機体・目標（種 40 の 24 通り）・合格の線（0.5°）・関節の速さは段階 41 と同じ。新しい調整の値はない（上限だけを変える）。
合格の基準（回す前に決めた）：腕 2 本で上限 5° のとき 24/24 が届き、動いた記録での外れが最大 5.5° 以下。隙間 2 cm 以上。
実行: python field42_attitude_corridor.py [smoke|main|summary]
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.spatial.transform import Rotation

from common import DATA
from ambac import frames as F
from ambac.field import attitude as A
from ambac.field.attitude_corridor import Corridor, off_path
from ambac.field.attitude_plan import Planner
import field40_space_attitude as f40

OUT = DATA / "field42"; CACHE = DATA / "field41" / "cache"; D = np.degrees; R = np.radians
N_PROC = 6
CFG = {"段階40": None, "2 周先＋両腕": {}, "振れ 5°": dict(swing=5),
       "道筋 10°": dict(corridor=10), "道筋 5°": dict(corridor=5), "道筋 3°": dict(corridor=3), "道筋 5°＋振れ 5°": dict(corridor=5, swing=5)}


def plan_of(robot, cfg, _memo={}):
    if (robot, cfg) not in _memo:
        b = A.Body(robot); c = {k: R(v) for k, v in (CFG[cfg] or {}).items()}
        if CFG[cfg] is None:
            p = A.Cyclic(b)
        elif "corridor" in c:
            p = Corridor(b, c.pop("corridor"), cache=CACHE, **c)
        else:
            p = Planner(b, cache=CACHE, **c)
        _memo[robot, cfg] = p
    return _memo[robot, cfg]


def run(job):
    plan = plan_of(job["robot"], job["cfg"]); T = Rotation.random(f40.N_TARGET, random_state=job["seed"])[job["i"]]
    pl = A.Plant(job["robot"], plan.home); pl.rec_dt = 0.05; cut = [0]; follow = pl.follow; t0 = time.time()

    def mark(path, rate):
        follow(path, rate); cut.append(len(pl.rec))
    pl.follow = mark; out = dict(job, angle=float(D(T.magnitude())))
    try:
        s = A.slew(plan, pl, T, max_cycles=150)
    except RuntimeError as e:
        return dict(out, result=str(e))
    Q = F.rot(np.array([q[3:7] for q in pl.rec])); sw = []
    for a, b in zip(cut[:-1], cut[1:]):      # 動いた記録から測る、周の途中の振れ
        if b - a > 2:
            sw.append(D(min((np.minimum((Q[a].inv() * Q[a:b]).magnitude(), (Q[b - 1].inv() * Q[a:b]).magnitude()).max()), np.pi)))
    n = T.as_rotvec() / np.linalg.norm(T.as_rotvec())       # 始めは単位姿勢
    off = D(off_path(Q.as_quat(), n))
    clear = min(plan.b.clearance(q[7:]) for q in pl.rec[::2])
    s.pop("moves"); s.pop("predict_error")
    return dict(out, **s, swing=sw, off=float(off.max()), clear=float(clear), L=float(np.linalg.norm(pl.momentum() - pl.L0)), wall=time.time() - t0)


def campaign(name, jobs):
    t0 = time.time(); OUT.mkdir(exist_ok=True); tmp = OUT / f"{name}.part.jsonl"
    ident = lambda r: json.dumps([r[k] for k in ("robot", "cfg", "seed", "i")], ensure_ascii=False)
    res = [json.loads(x) for x in tmp.read_text(encoding="utf-8").splitlines()] if tmp.exists() else []
    done = {ident(r) for r in res}; todo = [j for j in jobs if ident(j) not in done]
    for c in {j["cfg"] for j in jobs}:
        plan_of("space_arm2", c)                 # 候補の表を先に作っておく
    with Pool(N_PROC) as pool, tmp.open("a", encoding="utf-8") as fo:
        for r in pool.imap_unordered(run, todo):
            res.append(r); fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
    order = {ident(j): n for n, j in enumerate(jobs)}; res.sort(key=lambda r: order[ident(r)])
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8"); tmp.unlink()
    print(f"{time.time() - t0:.0f} s"); summary(name)


def summary(name):
    rows = {}
    for r in json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")):
        rows.setdefault((r["robot"], r["cfg"]), []).append(r)
    for (rb, c), rs in rows.items():
        ok = [r for r in rs if r["result"] == "OK"]
        print(f"{rb} {c} : {len(ok)}/{len(rs)}", end="")
        if ok:
            t = np.array([r["t_ok"] for r in ok]); sw = [x for r in ok for x in r["swing"]]; off = np.array([r["off"] for r in ok])
            print(f" | 時間 中央 {np.median(t):.1f} 最大 {t.max():.1f} s | 周 中央 {np.median([r['cycles'] for r in ok]):.0f} | 道筋からの外れ 中央 {np.median(off):.1f} 最大 {off.max():.1f}°"
                  f" | 途中の振れ 最大 {max(sw):.1f}° | 終わり 最大 {max(r['error'][-1] for r in ok):.2f}° | 隙間 最小 {min(r['clear'] for r in ok) * 100:.1f} cm"
                  f" | L {max(r['L'] for r in ok):.0e} | 計算 最大 {max(r['wall'] for r in ok):.0f} s", end="")
        print("" if len(ok) == len(rs) else "  失敗 " + " ".join(f"#{r['i']}:{r['result']}" for r in rs if r["result"] != "OK"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "smoke":
        campaign("smoke", [dict(robot="space_arm2", cfg=c, seed=41, i=i) for c in ("2 周先＋両腕", "道筋 5°") for i in range(3)])
    elif cmd == "main":
        campaign("main", [dict(robot="space_arm2", cfg=c, seed=40, i=i) for c in CFG for i in range(24)])
    else:
        summary(sys.argv[2] if len(sys.argv) > 2 else "main")
