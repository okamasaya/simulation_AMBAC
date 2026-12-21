"""Field44: 回転が残ったまま、目標の向きを保つ（段階 44）.

段階 41 では、腕 1 本・始めに 0.5°/s で回っているとき、届いた後 60 秒保つ間のずれは最大 1.66°〜4.58° だった（周と周の間で測った値）。
腕 2 本・道筋の上限つき（段階 42 の「道筋 5°」）で保つことは試していない。ここでは、保ち方だけを替えて比べる。

  B0 道筋 5° のまま  : これまでの slew の keep。ずれが 0.5° を超えたら、道筋 5° の計画で 1 周する
  B1 保つ間は段階 40 : 同じく、保つ間だけ段階 40 の選び方（段階 41 で一番良かった案）
  K  途中を見て保つ  : attitude_hold.Keeper。途中のずれ（流れも含めた予測）が cap を超えない周の中で、終わりのずれが一番小さい周を選ぶ。
                      ずれが 0.5° の中なら待つ。cap = 3.5° は練習用の目標で決めた（train。途中のずれの最大だけを小さくする最初の版は F257）

目標までは 3 つとも同じ（道筋 5° の計画）。機体 space_arm2、目標は種 40 の始めの 12 通り、始めの回転 0.5°/s（向きは段階 41 と同じ乱数）。
ずれは、動いた記録（0.05 秒ごと）から、届いた時刻から 60 秒の間で測る（周の途中も含む。段階 41 の値は周と周の間だけ）。

合格の基準（回す前に決めた）：
  1. K は 12/12 が届き、60 秒保つ
  2. 保つ間のずれの最大（12 本の中の最大）が、B0 と B1 の良い方の半分以下
  3. 保つ間に 1° 以内にいた時間の割合（12 本の中央値）が、B0 と B1 のどちらよりも大きいか同じ
  4. 回転が残っていない（0°/s）12 本でも、K の保つ間のずれの最大が 0.5° 以下（何もしないのが正しい場合に、悪くしない）
  5. 腕と胴体の隙間 2 cm 以上、角運動量が保存する（Plant.hold が確かめる）
調整（end_weight・n_refine・cap）は練習用の目標（種 41 の 6 通り）だけで行う。
実行: python field44_attitude_hold.py [train|main|summary]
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
from ambac.field.attitude_corridor import Corridor
from ambac.field.attitude_hold import Keeper, keep
import field40_space_attitude as f40

OUT = DATA / "field44"; CACHE = DATA / "field41" / "cache"; D = np.degrees; R = np.radians
N_PROC = 6; ROBOT = "space_arm2"; KEEP = 60.0; DEFAULT = dict(end_weight=0.3, idle=0.5, n_refine=4, cap=R(3.5))     # cap は練習用の目標で決めた（docs/45）
CFGS = ("B0 道筋 5° のまま", "B1 保つ間は段階 40", "K 途中を見て保つ")


def plans(_memo={}):
    if not _memo:
        b = A.Body(ROBOT); c = Corridor(b, R(5), cache=CACHE)
        _memo.update(corridor=c, stage40=A.Cyclic(b), keeper=Keeper(c, cache=CACHE))
    return _memo


def run(job):
    P = plans(); T = Rotation.random(f40.N_TARGET, random_state=job["seed"])[job["i"]]; kw = {}
    if job["w0"]:
        v = np.random.default_rng(job["i"]).normal(size=3); kw["w0"] = R(job["w0"]) * v / np.linalg.norm(v)
    for k, v in dict(DEFAULT, **job.get("kw", {})).items():       # 調整の値は 1 本ごとに戻す（工程は使い回す）
        setattr(P["keeper"], k, v)
    pl = A.Plant(ROBOT, P["corridor"].home, **kw); pl.rec_dt = 0.05; t0 = time.time(); out = dict(job)
    K = job["cfg"].startswith("K")
    try:
        s = A.slew(P["corridor"], pl, T, max_cycles=400, keep=0.0 if K else KEEP,
                   hold_plan=P["stage40"] if job["cfg"].startswith("B1") else None)
        if K and s["result"] == "OK":
            s.update(keep(P["keeper"], pl, T, KEEP))
    except RuntimeError as e:
        return dict(out, result=str(e))
    out.update({k: v for k, v in s.items() if k not in ("moves", "predict_error", "kept")})
    if s["result"] != "OK":
        return dict(out, wall=time.time() - t0)
    Q = F.rot(np.array([q[3:7] for q in pl.rec])); t = np.arange(len(Q)) * pl.rec_dt
    win = (t >= s["t_ok"]) & (t <= s["t_ok"] + KEEP); dev = D((T.inv() * Q[win]).magnitude())
    out.update(held=float(t[win][-1] - s["t_ok"]), dev_max=float(dev.max()), dev_med=float(np.median(dev)),
               in1=float((dev <= 1.0).mean()), in05=float((dev <= 0.5).mean()), kept_max=float(max(s["kept"], default=0.0)) if not K else None,
               clear=float(min(P["corridor"].b.clearance(q[7:]) for q in pl.rec[::4])),
               L=float(np.linalg.norm(pl.momentum() - pl.L0)), wall=time.time() - t0)
    return out


def campaign(name, jobs):
    t0 = time.time(); OUT.mkdir(exist_ok=True); tmp = OUT / f"{name}.part.jsonl"
    ident = lambda r: json.dumps([r[k] for k in ("cfg", "seed", "i", "w0")] + [r.get("kw", {})], ensure_ascii=False)
    res = [json.loads(x) for x in tmp.read_text(encoding="utf-8").splitlines()] if tmp.exists() else []
    if (OUT / f"{name}.json").exists():         # 前に回した分は使い回す（案を足したとき）
        res += json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
    res = [r for r in res if ident(r) in {ident(j) for j in jobs}]
    done = {ident(r) for r in res}; todo = [j for j in jobs if ident(j) not in done]
    plans()                         # 候補の表を先に作っておく
    with Pool(N_PROC) as pool, tmp.open("a", encoding="utf-8") as fo:
        for r in pool.imap_unordered(run, todo):
            res.append(r); fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
    order = {ident(j): n for n, j in enumerate(jobs)}; res.sort(key=lambda r: order[ident(r)])
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8"); tmp.unlink()
    print(f"{time.time() - t0:.0f} s"); summary(name)


def summary(name):
    rows = {}
    for r in json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")):
        rows.setdefault((r["cfg"], r["w0"], json.dumps(r.get("kw", {}))), []).append(r)
    for (c, w0, kw), rs in rows.items():
        ok = [r for r in rs if r["result"] == "OK" and r.get("held", 0) >= KEEP - 0.1]
        print(f"{c} {w0}°/s {kw if kw != '{}' else ''}: {len(ok)}/{len(rs)}", end="")
        if ok:
            g = lambda k: np.array([r[k] for r in ok])
            print(f" | ずれ 最大 {g('dev_max').max():.2f}° (各本の最大の中央 {np.median(g('dev_max')):.2f}) | 中央 {np.median(g('dev_med')):.2f}°"
                  f" | 1°以内 中央 {np.median(g('in1')) * 100:.0f}% 最小 {g('in1').min() * 100:.0f}% | 0.5°以内 中央 {np.median(g('in05')) * 100:.0f}%"
                  f" | 届く 中央 {np.median(g('t_ok')):.1f} s | 保つ周 中央 {np.median([r.get('hold_cycles', r['cycles']) for r in ok]):.0f}"
                  f" | 隙間 {g('clear').min() * 100:.1f} cm | L {g('L').max():.0e} | 計算 最大 {g('wall').max():.0f} s", end="")
        print("" if len(ok) == len(rs) else "  失敗 " + " ".join(f"#{r['i']}:{r['result']}" for r in rs if r not in ok))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "train":
        kws = [{}] + [dict(end_weight=x) for x in (1.0, 3.0)] + [dict(end_weight=1.0, n_refine=8)] + [dict(cap=R(x)) for x in (1.5, 2.0, 3.0, 3.5, 4.0)]
        campaign("train", [dict(cfg=CFGS[2], seed=41, i=i, w0=0.5, kw=k) for k in kws for i in range(6)]
                 + [dict(cfg=c, seed=41, i=i, w0=0.5) for c in CFGS[:2] for i in range(6)])
    elif cmd == "main":
        campaign("main", [dict(cfg=c, seed=40, i=i, w0=0.5) for c in CFGS for i in range(12)]
                 + [dict(cfg=CFGS[2], seed=40, i=i, w0=0.0) for i in range(12)])
    else:
        summary(sys.argv[2] if len(sys.argv) > 2 else "main")
