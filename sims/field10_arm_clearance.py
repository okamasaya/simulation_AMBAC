"""Field10 の確認: 段階 8・10 の走行をやり直し、腕・荷物と、段・床・自分の車体とのすき間を測る（段階 8・10 の訂正）.

腕と荷物には当たり判定がないため、「下ろす」「能動」の姿勢では、段と車体にめり込んだまま走っていた。
元の走行を再現してすき間を測り、さらに、めり込まない「前に伸ばす」と、低めに出す low20（肩 −20°、肘 0°）で、機体の形を変えた段差を段の位置 3 通りで試す。
実行: cd sims && python field10_arm_clearance.py（10 並列で約 2 時間） / 表だけ: python field10_arm_clearance.py report
出力: data/field10_arm_clearance.json（すき間は cm。負ならめり込み。50 は 50 cm 以上）
"""
import os, sys, json, time
os.environ["MUJOCO_GL"] = ""; os.environ["PYOPENGL_PLATFORM"] = ""      # 描画はしない
os.environ["OMP_NUM_THREADS"] = "1"
from multiprocessing import Pool
import mujoco, numpy as np
import field08_steps as f8, field10_linked_track as f10
from common import DATA
from ambac.field.assembly import build
from ambac.field.drive import run_drive
from ambac.field.ground import pitch_yaw
for _f in (f8, f10): _f.POSES["low20"] = {"arm_pitch": np.radians(-20), "arm_elbow1": 0.0}   # 実際に取れる「低めに前へ」
OUT = DATA / "field10_arm_clearance.json"

class Gap:
    def __init__(s): s.m = None
    def __call__(s, m, d):
        if s.m is None:
            s.m = m; nm = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
            s.arm = [g for g in range(m.ngeom) if nm(g).startswith("arm_")]
            s.terr = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0]
            s.own = [g for g in range(m.ngeom) if g not in s.arm and g not in s.terr]
            s.ia = [i for i in range(m.nu) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i).startswith("arm_")]
        r = []
        for grp in (s.terr, s.own):
            best, who = 0.5, -1
            for a in s.arm:
                for b in grp:
                    if m.geom_type[b] != 0 and np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best: continue
                    g = mujoco.mj_geomDistance(m, d, a, b, best, None)
                    if g < best: best, who = g, b
            r += [best, who]
        return (r[0], r[2], float(np.abs(d.actuator_force[s.ia]).max()), -np.degrees(pitch_yaw(d.qpos)[0]), r[3])

def job(a):
    mode, stage, kind, v, strat, shape, dx = a
    if stage == 8:
        f, robot, T, wr, rec_n = f8, f8.ROBOT, 25.0 if kind == "step" else 16.0, f8.WR, 20
        st = f8.step_stage(v) if kind == "step" else f8.slope_stage(v)
    else:
        f, robot, T, wr, rec_n = f10, f10.variant(shape), f10.T_RUN, f10.RS, 200
        st = f10.stage_of(kind, v)
    st["obstacles"][0]["x"] += dx
    xml, joints = build(robot, st)
    every = [0]; g = Gap(); n_log = 5 if stage == 8 else 1
    def log(m, d):                       # 段階 8 は記録が細かいので 5 回に 1 回だけ測る
        every[0] += 1
        return g(m, d) if every[0] % n_log == 1 or n_log == 1 else (9, 9, 0, 0, -1)
    rec, s = run_drive(xml, joints, f.POSES.get(strat, f.POSES["down"]), 0.15, T, wr, pose_fun=f.active if strat == "active" else None, record_every=rec_n, log_fun=log)
    ok = (s["progress_m"] > 1.7 if kind == "step" else s["final_z_m"] > 1.5 * np.sin(np.radians(v)) * 0.9) and not s["tipped"]
    tag = "発散" if s["diverged"] else "OK" if ok else "転倒" if s["tipped"] else "引っかかり" if kind == "step" else "滑落/停止"
    L = rec["log"]; use = L[:, 0] < 9
    pre = use & (np.maximum.accumulate(np.where(use, L[:, 3], -99)) < 45)      # 後ろに倒れ始めるまで（機首 45° 未満）
    t = rec["t"]; hit = np.flatnonzero(pre & (L[:, 0] < 0) & (t > 0))
    q = L[pre]
    return dict(mode=mode, stage=stage, kind=kind, v=v, strat=strat, shape=shape, dx=dx, result=tag, progress=round(s["progress_m"], 3), max_pitch=round(s["max_pitch_deg"], 1),
                start_terr=round(float(L[0, 0]) * 100, 1), start_own=round(float(L[0, 1]) * 100, 1), gap_terr=round(float(q[:, 0].min()) * 100, 1), gap_own=round(float(q[:, 1].min()) * 100, 1),
                hit_t=round(float(t[hit[0]]), 1) if len(hit) else None, hit_x=round(float(rec["x"][hit[0]]), 2) if len(hit) else None,
                hit_frac=round(len(hit) / max(1, int((pre & (t > 0)).sum())), 2), torque=round(float(q[:, 2].max())))

def jobs():
    S4, H8 = ["down", "forward", "back", "active"], [0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25]
    H10 = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]; J = []
    J += [("asis", 8, "step", h, s, "base", 0.0) for s in S4 for h in H8] + [("asis", 8, "slope", a, s, "base", 0.0) for s in S4[:3] for a in (10, 20, 25, 28, 31, 34)]
    J += [("asis", 10, "step", h, s, "base", 0.0) for s in S4 for h in H10] + [("asis", 10, "slope", a, s, "base", 0.0) for s in S4[:3] for a in (15, 20, 25, 28, 31, 34)]
    SH = ["lowcom", "long", "long+lowcom"]
    J += [("asis", 10, "step", h, s, sh, 0.0) for sh in SH for s in ("down", "active") for h in (0.20, 0.25, 0.30)]
    J += [("asis", 10, "step", h, "forward", sh, dx) for sh in ["base"] + SH for h in (0.15, 0.20, 0.25, 0.30) for dx in (0.0, 0.013, 0.027) if not (sh == "base" and dx == 0)]
    J += [("asis", 8, "step", h, "low20", "base", 0.0) for h in H8]
    J += [("asis", 10, "step", h, "low20", sh, dx) for sh in ["base"] + SH for h in (0.15, 0.20, 0.25, 0.30) for dx in (0.0, 0.013, 0.027)]
    FINE = {"base": (0.16, 0.17, 0.18), "lowcom": (0.21, 0.22, 0.23, 0.24), "long": (0.26, 0.27, 0.28, 0.29, 0.295), "long+lowcom": (0.26, 0.27, 0.28, 0.29, 0.295)}
    J += [("asis", 10, "step", h, "forward", sh, dx) for sh, H in FINE.items() for h in H for dx in (0.0, 0.013, 0.027)]      # 境目を細かく
    J += [("asis", 8, "step", 0.125, "forward", "base", s * dx) for dx in (1e-9, 1e-6, 1e-4, 1e-3, 0.005, 0.01) for s in (1, -1)]   # 段の位置をわずかに変えたときの揺れ
    return J

def report():
    R = json.load(open(OUT, encoding="utf-8")); print(len(R), "runs")
    o8 = json.load(open(DATA / "field08_steps.json", encoding="utf-8")); o10 = json.load(open(DATA / "field10_linked_track.json", encoding="utf-8"))["results"]
    same=diff=0
    for r in R:
        if r["dx"]: continue
        if r["stage"]==8: old=o8["steps" if r["kind"]=="step" else "slopes"].get(f"{r['strat']}_{r['v']}")
        else: old=o10.get("_".join([r["kind"],str(r["v"]),r["strat"]]+([] if r["shape"]=="base" else [r["shape"]])))
        if old is None: continue
        if old["result"]==r["result"]: same+=1
        else: diff+=1; print("DIFF",r["stage"],r["kind"],r["v"],r["strat"],r["shape"],"old",old["result"],"new",r["result"])
    print("reproduced",same,"different",diff)
    G={}
    for r in R: G.setdefault((r["stage"],r["kind"],r["shape"],r["strat"]),{}).setdefault(r["v"],[]).append(r)
    for k in sorted(G):
        print(k, " ".join(f"{v}:{'/'.join(x['result'] for x in sorted(c,key=lambda x:x['dx']))}[段{min(x['gap_terr'] for x in c)} 体{min(x['gap_own'] for x in c)}]" for v,c in sorted(G[k].items())))

if __name__ == "__main__":
    if "report" in sys.argv: report(); sys.exit()
    J = jobs(); t0 = time.time()
    assert len(J) == len(set(J)); J.sort(key=lambda a: a[1] == 8)
    print(len(J), "runs", flush=True); res = []
    with Pool(10, maxtasksperchild=8) as p:
        for r in p.imap_unordered(job, J, chunksize=1):
            res.append(r); json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
            if len(res) % 20 == 0: print(len(res), f"{time.time() - t0:.0f} s", flush=True)
    print("DONE", f"{time.time() - t0:.0f} s")
    report()
