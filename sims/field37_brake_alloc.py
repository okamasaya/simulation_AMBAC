"""段階 37: 止める動作の割り振り（docs/36）.

番外編 10 の右腕＋フレイムセイバー（肩 sy・se・sr、肘 el、前腕 pr、手首 wf・wd）を MuJoCo で順動力学で振り、
振りの途中で「止まれ」を出す。止め方を 2 つ比べる。
  A: 関節ごとに、自分の速さだけを見て全力で止める（いまのやり方）
  C: ambac_py.braking.l2_allocate（質量行列で全部の関節のブレーキを一度に決める）
予想は 2 つ。
  L1: ambac_py.braking.l1_assess（関節ごとの余り）。「止まれ」の時刻の状態から、範囲の端を越える関節を予想する
  L2: C の最初のブレーキの刻みの解から、受け止める（端を越える）関節を予想する

範囲の端の先には段階 35 の靭帯の形のストッパー（ambac_py.limits.Stopper の lig35、長さ 20°）、その先は硬い端。
胴体は固定（番外編 10 の trunk='fixed' から自由な関節を外す）。左腕は外す（胴体が固定なので右腕と独立）。

実行: python field37_brake_alloc.py [check|main|summary|sys|posthoc|confirm|ext|wrist|m3|all]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

os.environ.setdefault("MUJOCO_GL", "disable")
import mujoco  # noqa: E402

import bangai10_trinity as B10  # noqa: E402
from ambac_py.braking import (  # noqa: E402
    BrakeJoint, l1_assess, l2_allocate, lookahead, lookahead_engine, per_joint_brake, whip_assess)
from ambac_py.engine.mujoco import MujocoEngine  # noqa: E402
from ambac_py.limits import Stopper  # noqa: E402
from common import DATA, ROOT  # noqa: E402

D = np.radians
OUTD = DATA / "field37"
OUTD.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "figures" / "field"

JN = B10.JN                       # sy se sr el pr wf wd
# 右腕の可動域 [deg]（MuJoCo の関節の向き）。36.1 の表と出典
RANGE_R = dict(sy=(-120.0, 45.0), se=(-60.0, 168.8), sr=(-90.0, 70.0), el=(0.0, 144.6),
               pr=(-85.0, 80.0), wf=(-70.0, 80.0), wd=(-20.0, 35.0))
STROKE = D(20.0)                  # ストッパーの長さ（段階 36 の S_REF）
T0 = 0.56                         # 番外編 10 のセイバー単独の最速の時間（名目、prop）
SNAP = 0.8                        # 手首のスナップの大きさ（範囲の端に計画が触れないように 0.8 倍、36.1）
DT_PHYS = 1e-4
CTRL_HZ = 1000.0
TC = 0.01                         # ブレーキの時定数（A と C で同じ）
WN, ZETA = 40.0, 1.0              # 「止まれ」までの追従（計算トルク法）
TAIL = 0.6                        # ブレーキを始めてから見る時間 [s]
TOL = D(1.0)                      # 「範囲の端を越えた」の判定: 端の先へ 1° より深く
FS = (0.5, 1.0, 1.5, 2.0)         # 速さの倍率（T = T0 / f）
TDS = (0.02, 0.05)                # 遅れ
PHIS = (0.3, 0.5, 0.7, 0.85)      # 「止まれ」を出す時刻（振りの時間 T に対する割合）
N_BODY = 5                        # 名目 + 4 つの個体（番外編 10 の sample_params）
SEED = 37
LA_H = 0.3                        # 続き（36.11）: 先読みの長さ [s]
SEED_EXT = 39                     # 続き（36.11）: 新しい体 5 つ
WD_VARIANTS = dict(lig20=None, fuse20=("fuse", 20.0), lig40=("lig35", 40.0), fuse40=("fuse", 40.0))


def bodies(n=N_BODY, seed=SEED):
    rng = np.random.default_rng(seed)
    out = [B10.nominal_params("prop")]
    for _ in range(n - 1):
        out.append(B10.sample_params(rng, "prop"))
    for p in out:
        p["snap_amp"] = SNAP
    return out


def build(p):
    xml, info = B10.build_xml(p, "fixed", weapons=("R",))
    xml = xml.replace('<freejoint name="root"/>', "")
    # 左腕は外す（胴体が固定なので右腕と独立。ぶら下げた腕は sy と sr の軸が重なり質量行列が特異になる）
    i0 = xml.index('<body name="uaL"')
    depth, i = 0, i0
    while True:
        a, b = xml.find("<body", i), xml.find("</body>", i)
        if a != -1 and a < b:
            depth += 1
            i = a + 5
        else:
            depth -= 1
            i = b + 7
            if depth == 0:
                break
    xml = xml[:i0] + xml[i:]
    xml = re.sub(r'timestep="[0-9.e-]+"', f'timestep="{DT_PHYS:g}"', xml)
    return xml, info


class Arm:
    def __init__(self, p, dt=DT_PHYS, ctrl_hz=CTRL_HZ, kind="lig35", wd=None):
        self.p = p
        xml, self.info = build(p)
        xml = re.sub(r'timestep="[0-9.e-]+"', f'timestep="{dt:g}"', xml)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.m.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        self.d = mujoco.MjData(self.m)
        self.dt = dt
        self.nsub = max(1, int(round(1.0 / (ctrl_hz * dt))))
        jid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j + "R") for j in JN]
        self.qa = {"R": np.array([self.m.jnt_qposadr[i] for i in jid])}
        self.va = {"R": np.array([self.m.jnt_dofadr[i] for i in jid])}
        assert self.m.nv == 7
        lim = B10.limits(p, "R")
        self.tp = np.array([lim[j][0] for j in JN])
        self.tn = np.array([lim[j][1] for j in JN])
        self.lo = D(np.array([RANGE_R[j][0] for j in JN]))
        self.hi = D(np.array([RANGE_R[j][1] for j in JN]))
        self.kind = kind
        # 続き（36.11）: 手首の尺屈・橈屈（wd）だけストッパーの形と長さを替える。wd = (kind, 長さ [deg])
        self.kinds = [kind] * 7
        self.stroke = np.full(7, STROKE)
        if wd is not None:
            self.kinds[6], self.stroke[6] = wd[0], D(wd[1])

    def mats(self):
        M = np.zeros((self.m.nv, self.m.nv))
        mujoco.mj_fullM(self.m, self.d, M)
        v = self.va["R"]
        return M[np.ix_(v, v)], self.d.qfrc_bias[v].copy()

    def reset(self, q0R):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[self.qa["R"]] = q0R
        mujoco.mj_forward(self.m, d)
        M, _ = self.mats()
        # ストッパーの寸法: 計画の始めの姿勢の質量行列の対角と、その端へ向かう動きを止める向きの上限
        I = np.diag(M)
        self.st_hi = [Stopper(self.kinds[i], I[i], self.tn[i], self.stroke[i]) for i in range(7)]
        self.st_lo = [Stopper(self.kinds[i], I[i], self.tp[i], self.stroke[i]) for i in range(7)]
        self.k_hard = 50.0 * np.maximum(self.tp, self.tn) / D(1.0)      # 硬い端: 1° で上限の 50 倍
        self.I0 = I

    def passive(self, q, v):
        """範囲の端の先のストッパーと硬い端のトルク."""
        tq = np.zeros(7)
        for i in range(7):
            ph, pl = q[i] - self.hi[i], self.lo[i] - q[i]
            if ph > 0:
                tq[i] += self.st_hi[i].torque(ph, v[i])
                if ph > self.stroke[i]:
                    tq[i] -= self.k_hard[i] * (ph - self.stroke[i]) + 2 * np.sqrt(self.k_hard[i] * self.I0[i]) * max(v[i], 0)
            elif pl > 0:
                tq[i] -= self.st_lo[i].torque(pl, -v[i])
                if pl > self.stroke[i]:
                    tq[i] += self.k_hard[i] * (pl - self.stroke[i]) + 2 * np.sqrt(self.k_hard[i] * self.I0[i]) * max(-v[i], 0)
        return tq


def joints_for(arm):
    return [BrakeJoint(j, arm.lo[i], arm.hi[i], arm.tp[i], arm.tn[i], arm.stroke[i]) for i, j in enumerate(JN)]


def plan_R(T, t):
    q, qd, qdd = B10.trajectory("A", "R", T, t, snap_amp=SNAP)
    return (np.array([q[j] for j in JN]).T, np.array([qd[j] for j in JN]).T, np.array([qdd[j] for j in JN]).T)


W_FLOOR = 0.25          # 事後（36.7）: 重みの下限


def l2_weights(strat, q, v, arm):
    """C: 事前登録の重み（"dist" = 1/max(端までの角, 2°) を最大 1 に）. Cu・Cf は事後（36.8）."""
    if strat == "C":
        return "dist"
    if strat == "Cu":
        return np.ones(7)
    dist = np.where(v >= 0, arm.hi - q, q - arm.lo)
    w = 1.0 / np.maximum(dist, D(2.0))
    return np.maximum(w / w.max(), W_FLOOR)


def run(p, f, td, phi, strat, arm=None, tc=TC, record=False, extra=False, extra2=False, nominal=None, extra3=False):
    """1 回の試行. strat: 'A'（関節ごと）、'C'（L2、事前登録）、'Cu'・'Cf'（L2 の重みを替えた事後の版）."""
    arm = arm or Arm(p)
    T = T0 / f
    ts = phi * T
    tb = ts + td
    tend = tb + TAIL
    tgrid = np.arange(-0.05, tend + 1e-12, arm.nsub * arm.dt)   # 制御の刻み
    Q, QD, QDD = plan_R(T, tgrid)
    arm.reset(Q[0])
    d, m = arm.d, arm.m
    vR, qR = arm.va["R"], arm.qa["R"]
    kp, kd = WN * WN, 2 * ZETA * WN
    joints = joints_for(arm)
    pen_max = np.zeros(7)              # 「止まれ」以後の、範囲の端の先への深さの最大 [rad]
    hard = np.zeros(7, bool)
    tq_st = np.zeros(7)                # ストッパーのトルクの最大 [N m]
    l1 = l2 = pred = pred2 = pred3 = None
    stop_t = np.full(7, np.nan)
    rec = [] if record else None
    for k, t in enumerate(tgrid):
        q, v = d.qpos[qR].copy(), d.qvel[vR].copy()
        M, h = arm.mats()
        if t >= ts and l1 is None:
            l1 = l1_assess(joints, q, v, np.diag(M), h, td)
            l1_state = dict(q=q.tolist(), v=v.tolist())
        if t < tb:
            a = QDD[k] + kp * (Q[k] - q) + kd * (QD[k] - v)
            tau = np.clip(M @ a + h, -arm.tn, arm.tp)
            if extra and t >= ts and pred is None:
                # 続き（36.11）: 「止まれ」の時刻の予想 2 つ。L1w（振られの項）と先読み（M・h を固定、0.3 s）
                lw = whip_assess(joints, q, v, M, h, td)
                pol = "per_joint" if strat == "A" else "l2"
                kw = {} if strat == "A" else dict(weights=l2_weights(strat, q, v, arm))
                la = lookahead(joints, q, v, M, h, policy=pol, td=td, tau0=tau, horizon=LA_H, dt=1.0 / CTRL_HZ,
                               tc=tc, tol=TOL, **kw)
                pred = dict(l1w_layer=lw.layer, la_over=la.over.tolist(),
                            la_pen_deg=np.degrees(la.pen_max).round(3).tolist())
            if extra2 and t >= ts and pred2 is None:
                # M3（36.15）: エンジンを回す先読み。同じモデル（lae）と、名目の体のモデル（lan、体 1〜4 だけ）
                pol = "per_joint" if strat == "A" else "l2"
                kw = {} if strat == "A" else dict(weights=l2_weights(strat, q, v, arm))
                names = [j + "R" for j in JN]
                w = MujocoEngine.attach(arm.m, d, names)
                le = lookahead_engine(w, joints, policy=pol, td=td, tau0=tau, horizon=LA_H, ctrl_dt=1.0 / CTRL_HZ,
                                      tc=tc, tol=TOL, **kw)
                pred2 = dict(lae_over=le.over.tolist(), lae_pen_deg=np.degrees(le.pen_max).round(3).tolist())
                if nominal is not None:
                    dn = mujoco.MjData(nominal.m)
                    dn.qpos[:], dn.qvel[:] = d.qpos, d.qvel
                    wn = MujocoEngine.attach(nominal.m, dn, names)
                    kwn = {} if strat == "A" else dict(weights=l2_weights(strat, q, v, nominal))
                    ln = lookahead_engine(wn, joints_for(nominal), policy=pol, td=td, tau0=tau, horizon=LA_H,
                                          ctrl_dt=1.0 / CTRL_HZ, tc=tc, tol=TOL, **kwn)
                    pred2.update(lan_over=ln.over.tolist(), lan_pen_deg=np.degrees(ln.pen_max).round(3).tolist())
            if extra3 and t >= ts and pred3 is None:
                # 事後（36.16）: 先読みに (s) ストッパー、(t) 遅れの間の計画への追従、を足して、外れの原因を分ける
                pred3 = {}
                names = [j + "R" for j in JN]
                for tag, use_s, use_t in (("s", True, False), ("t", False, True), ("st", True, True)):
                    for mtag, A_ in (("e", arm), ("n", nominal)):
                        if A_ is None:
                            continue
                        if A_ is arm:
                            w = MujocoEngine.attach(arm.m, d, names)
                        else:
                            dn = mujoco.MjData(A_.m)
                            dn.qpos[:], dn.qvel[:] = d.qpos, d.qvel
                            w = MujocoEngine.attach(A_.m, dn, names)
                        jj = joints_for(A_)
                        if use_s:
                            w = w.clone()
                            w.set_passive(A_.passive)
                        cnt = [k]

                        def pol(qq, vv, MM, hh, _A=A_, _jj=jj, _cnt=cnt, _use_t=use_t):
                            kk = _cnt[0]
                            _cnt[0] += 1
                            if _use_t and tgrid[min(kk, len(tgrid) - 1)] < tb and kk < len(tgrid):
                                aa = QDD[kk] + kp * (Q[kk] - qq) + kd * (QD[kk] - vv)
                                return np.clip(MM @ aa + hh, -_A.tn, _A.tp)
                            if strat == "A":
                                return per_joint_brake(_jj, vv, MM, hh, tc)
                            return l2_allocate(_jj, qq, vv, MM, hh, tc=tc, weights=l2_weights(strat, qq, vv, _A)).tau
                        la3 = lookahead_engine(w, jj, policy=pol, td=0.0 if use_t else td, tau0=tau, horizon=LA_H,
                                               ctrl_dt=1.0 / CTRL_HZ, tc=tc, tol=TOL, passive=use_s)
                        pred3[f"la{mtag}_{tag}_over"] = la3.over.tolist()
        elif strat == "A":
            # 関節ごと: 自分の速さだけを見る。ゲインはほかの関節を自由にしたときの慣性 1/(M^-1)_jj
            # （M の対角だと 1 kHz で不安定になる、36.5）
            Ie = 1.0 / np.diag(np.linalg.inv(M))
            tau = np.clip(h - Ie * v / tc, -arm.tn, arm.tp)
        else:
            r = l2_allocate(joints, q, v, M, h, tc=tc, weights=l2_weights(strat, q, v, arm))
            tau = r.tau
            if l2 is None:
                l2 = r
        for _ in range(arm.nsub):
            qq, vv = d.qpos[qR], d.qvel[vR]
            ps = arm.passive(qq, vv)
            d.qfrc_applied[vR] = tau + ps
            mujoco.mj_step(m, d)
            if t >= ts:
                qq = d.qpos[qR]
                pen = np.maximum(qq - arm.hi, arm.lo - qq)
                pen_max = np.maximum(pen_max, pen)
                hard |= pen > arm.stroke
                tq_st = np.maximum(tq_st, np.abs(ps))
        if t >= tb:
            vv = d.qvel[vR]
            newly = np.isnan(stop_t) & (np.abs(vv) < 0.05)
            stop_t[newly] = t - tb
        if record:
            rec.append(dict(t=float(t), q=d.qpos[qR].tolist(), v=d.qvel[vR].tolist(), tau=tau.tolist()))
    out = dict(f=f, td=td, phi=phi, strat=strat, T=T,
               pen_deg=np.degrees(pen_max).round(3).tolist(), over=(pen_max > TOL).tolist(),
               hard=hard.tolist(), tq_stop=tq_st.round(3).tolist(),
               l1_layer=l1.layer, l1_reserve_deg=np.degrees(l1.reserve).round(3).tolist(),
               l1_v=l1_state["v"],
               stop_t=[None if np.isnan(x) else round(float(x), 4) for x in stop_t])
    if pred is not None:
        out.update(pred)
    if pred2 is not None:
        out.update(pred2)
    if pred3 is not None:
        out.update(pred3)
    if l2 is not None:
        out["l2_layer"] = l2.layer
        out["l2_stopdist_deg"] = [None if not np.isfinite(x) else round(float(np.degrees(x)), 3) for x in l2.stop_dist]
    if record:
        out["rec"] = rec
    return out


def conditions(n_body=N_BODY):
    return [(b, f, td, phi) for b in range(n_body) for f in FS for td in TDS for phi in PHIS]


_BODIES = {}
_ARMS = {}


def _one(args):
    b, f, td, phi, strat, kw = args
    seed = kw.get("seed", SEED)
    if seed not in _BODIES:
        _BODIES[seed] = bodies(seed=seed)
    key = (seed, b, kw.get("dt", DT_PHYS), kw.get("ctrl_hz", CTRL_HZ), kw.get("kind", "lig35"), kw.get("wd"))
    if key not in _ARMS:
        _ARMS[key] = Arm(_BODIES[seed][b], dt=key[2], ctrl_hz=key[3], kind=key[4], wd=key[5])
    nominal = None
    if (kw.get("extra2") or kw.get("extra3")) and b != 0:
        nkey = (seed, 0) + key[2:]
        if nkey not in _ARMS:
            _ARMS[nkey] = Arm(_BODIES[seed][0], dt=key[2], ctrl_hz=key[3], kind=key[4], wd=key[5])
        nominal = _ARMS[nkey]
        nominal.reset(np.zeros(7))
    r = run(_BODIES[seed][b], f, td, phi, strat, arm=_ARMS[key], tc=kw.get("tc", TC), extra=kw.get("extra", False),
            extra2=kw.get("extra2", False), nominal=nominal, extra3=kw.get("extra3", False))
    r["body"] = b
    return r


def pool(jobs, workers=4):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_one, jobs, chunksize=2))


def save(name, obj):
    with open(OUTD / f"{name}.json", "w") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- 判定（36.2、事前登録）
def jaccard(pred, act):
    pred, act = np.asarray(pred, bool), np.asarray(act, bool)
    u = (pred | act).sum()
    return float((pred & act).sum() / u) if u else float("nan")


def metrics(rows, cs="C"):
    A = {(r["body"], r["f"], r["td"], r["phi"]): r for r in rows if r["strat"] == "A"}
    C = {(r["body"], r["f"], r["td"], r["phi"]): r for r in rows if r["strat"] == cs}
    keys = sorted(set(A) & set(C))
    l1p = np.array([[x != "control" for x in A[k]["l1_layer"]] for k in keys])
    aov = np.array([A[k]["over"] for k in keys])
    cov = np.array([C[k]["over"] for k in keys])
    l2p = np.array([[x != "control" for x in C[k]["l2_layer"]] for k in keys])
    nA, nC = int(aov.sum()), int(cov.sum())
    out = dict(n_cond=len(keys), n_pairs=int(aov.size), N_A=nA, N_C=nC,
               hard_A=int(sum(np.sum(A[k]["hard"]) for k in keys)), hard_C=int(sum(np.sum(C[k]["hard"]) for k in keys)),
               pen_sum_A=float(sum(np.sum(A[k]["pen_deg"]) for k in keys)),
               pen_sum_C=float(sum(np.sum(C[k]["pen_deg"]) for k in keys)),
               P1_jaccard=jaccard(l1p, aov), P1_acc=float((l1p == aov).mean()),
               P1_recall=float((l1p & aov).sum() / max(aov.sum(), 1)), P1_precision=float((l1p & aov).sum() / max(l1p.sum(), 1)),
               P1_trivial_acc=float((~aov).mean()),
               P2_reduction=float((nA - nC) / nA) if nA else float("nan"),
               P3_jaccard=jaccard(l2p, cov), P3_acc=float((l2p == cov).mean()),
               by_joint_A=aov.sum(0).tolist(), by_joint_C=cov.sum(0).tolist(),
               by_joint_L1=l1p.sum(0).tolist(), by_joint_L2=l2p.sum(0).tolist())
    out["P1"] = bool(nA >= 10 and out["P1_jaccard"] >= 0.9)
    out["P2"] = bool(nA >= 10 and out["P2_reduction"] >= 0.30)
    out["P3"] = bool((nC + l2p.sum()) >= 10 and out["P3_jaccard"] >= 0.8)
    out["enough_events"] = bool(nA >= 10)
    out["diverged_C"] = int(sum(max(C[k]["pen_deg"]) > 360 for k in keys))
    out["diverged_A"] = int(sum(max(A[k]["pen_deg"]) > 360 for k in keys))
    return out


# ---------------------------------------------------------------- 実行
def run_check():
    """回す前に見てよいもの: 名目の体の形・上限・計画が範囲に収まるか・1 回の試行の時間（判定には使わない）."""
    p = bodies()[0]
    arm = Arm(p)
    t = np.arange(0, T0 + 1e-9, 1e-3)
    Q, _, _ = plan_R(T0, t)
    inside = bool(np.all((Q >= arm.lo - 1e-9) & (Q <= arm.hi + 1e-9)))
    marg = np.degrees(np.minimum(Q.min(0) - arm.lo, arm.hi - Q.max(0)))
    arm.reset(Q[0])
    M, h = arm.mats()
    t0 = time.time()
    chk = {}
    for st in "AC":
        r = run(p, 1.0, 0.02, 0.5, st, arm=arm, record=True)
        tt = np.array([x["t"] for x in r["rec"]])
        qq = np.array([x["q"] for x in r["rec"]])
        sel = tt < 0.5 * T0
        Qp, _, _ = plan_R(T0, tt[sel])
        # 見るのは追従の誤差と、全部の関節が止まったかだけ（端を越えたかは見ない）
        chk[st] = dict(track_err_deg=float(np.degrees(np.abs(qq[sel] - Qp).max()).round(3)),
                       all_stopped=all(x is not None for x in r["stop_t"]))
    el = (time.time() - t0) / 2
    out = dict(nv=arm.m.nv, plan_inside=inside, plan_margin_deg=dict(zip(JN, marg.round(2).tolist())),
               I0=dict(zip(JN, np.diag(M).round(4).tolist())), tau_pos=dict(zip(JN, arm.tp.round(2).tolist())),
               tau_neg=dict(zip(JN, arm.tn.round(2).tolist())), sec_per_trial=round(el, 2), trial_check=chk,
               n_trials=2 * len(conditions()))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    save("check", out)


def run_main(workers=4):
    jobs = [(b, f, td, phi, s, {}) for (b, f, td, phi) in conditions() for s in "AC"]
    t0 = time.time()
    rows = pool(jobs, workers)
    save("main", dict(rows=rows, sec=round(time.time() - t0, 1)))
    print(json.dumps(metrics(rows), indent=1))


SYS = dict(dt_half=dict(dt=5e-5), ctrl500=dict(ctrl_hz=500.0), tc5=dict(tc=0.005), tc20=dict(tc=0.02),
           quad=dict(kind="quad"))


def run_sys(workers=4):
    out = {}
    cond = [c for c in conditions() if c[0] == 0]
    for name, kw in SYS.items():
        rows = pool([(b, f, td, phi, s, kw) for (b, f, td, phi) in cond for s in "AC"], workers)
        out[name] = metrics(rows)
        print(name, {k: out[name][k] for k in ("N_A", "N_C", "P1_jaccard", "P2_reduction", "P3_jaccard")})
    base = [r for r in json.load(open(OUTD / "main.json"))["rows"] if r["body"] == 0]
    out["base_body0"] = metrics(base)
    save("sys", out)


def run_posthoc(workers=4):
    """事後（36.7）: 重みを替えた L2（Cu: 一様、Cf: 下限 0.25）を、本番と同じ 160 条件で回す."""
    jobs = [(b, f, td, phi, s, {}) for (b, f, td, phi) in conditions() for s in ("Cu", "Cf")]
    rows = pool(jobs, workers)
    base = json.load(open(OUTD / "main.json"))["rows"]
    out = {cs: metrics(base + rows, cs) for cs in ("C", "Cu", "Cf")}
    save("posthoc", dict(rows=rows, metrics=out))
    for cs, m in out.items():
        print(cs, {k: m[k] for k in ("N_A", "N_C", "hard_A", "hard_C", "diverged_C", "P2_reduction", "P3_jaccard")})


SEED_CONFIRM = 38


def run_confirm(workers=4):
    """確認（36.8、事前登録。P2c: 30 % 以上減り、硬い端が A 以下、発散 0）: 新しい体 5 つ（seed 38）で A と Cu を比べる."""
    kw = dict(seed=SEED_CONFIRM)
    rows = pool([(b, f, td, phi, s, kw) for (b, f, td, phi) in conditions() for s in ("A", "Cu")], workers)
    m = metrics(rows, "Cu")
    m["P2c"] = bool(m["N_A"] >= 10 and m["P2_reduction"] >= 0.30 and m["hard_C"] <= m["hard_A"] and m["diverged_C"] == 0)
    save("confirm", dict(rows=rows, metrics=m))
    print(json.dumps({k: v for k, v in m.items() if not k.startswith("by_")}, indent=1))


def ext_metrics(rows):
    """続き（36.11）の判定の値. 予想と、同じ止め方での実際（越えた組）の Jaccard."""
    out = {}
    for st in ("A", "Cu"):
        rr = [r for r in rows if r["strat"] == st]
        act = np.array([r["over"] for r in rr])
        d = dict(n=len(rr), N=int(act.sum()), hard=int(np.sum([r["hard"] for r in rr])),
                 by_joint=act.sum(0).tolist())
        for name, pred in (("l1", [[x != "control" for x in r["l1_layer"]] for r in rr]),
                           ("l1w", [[x != "control" for x in r["l1w_layer"]] for r in rr]),
                           ("la", [r["la_over"] for r in rr])):
            pred = np.array(pred)
            d[name] = dict(jaccard=jaccard(pred, act), recall=float((pred & act).sum() / max(act.sum(), 1)),
                           precision=float((pred & act).sum() / max(pred.sum(), 1)), by_joint=pred.sum(0).tolist())
        out[st] = d
    return out


def run_ext(workers=4):
    """続き（36.11、事前登録）: 新しい体（seed 39）で A・Cu を回し、L1・L1w・先読みの予想を判定する."""
    kw = dict(seed=SEED_EXT, extra=True)
    t0 = time.time()
    rows = pool([(b, f, td, phi, s, kw) for (b, f, td, phi) in conditions() for s in ("A", "Cu")], workers)
    m = ext_metrics(rows)
    m["Q1"] = bool(m["A"]["N"] >= 10 and m["A"]["l1w"]["jaccard"] >= 0.7)
    m["Q2"] = bool(m["A"]["N"] >= 10 and m["A"]["la"]["jaccard"] >= 0.8)
    m["Q3"] = bool(m["Cu"]["N"] >= 10 and m["Cu"]["la"]["jaccard"] >= 0.8)
    save("ext", dict(rows=rows, metrics=m, sec=round(time.time() - t0, 1)))
    print(json.dumps({k: v for k, v in m.items()}, indent=1))


def run_wrist(workers=4):
    """続き（36.11、事前登録）: 手首（wd）のストッパーを替えて、2 倍の速さでの硬い端が消えるか（seed 39、A・Cu）."""
    out, allrows = {}, {}
    for name, wd in WD_VARIANTS.items():
        kw = dict(seed=SEED_EXT, wd=wd)
        rows = pool([(b, f, td, phi, s, kw) for (b, f, td, phi) in conditions() for s in ("A", "Cu")], workers)
        allrows[name] = rows
        res = {}
        for st in ("A", "Cu"):
            rr = [r for r in rows if r["strat"] == st]
            f2 = [r for r in rr if r["f"] == 2.0]
            hj = np.sum([r["hard"] for r in f2], 0)
            res[st] = dict(hard_wd_f2=int(hj[6]), hard_other_f2=int(hj[:6].sum()),
                           hard_all=int(np.sum([r["hard"] for r in rr])),
                           wd_pen_max_f2=float(max(r["pen_deg"][6] for r in f2)),
                           wd_over=int(sum(r["over"][6] for r in rr)))
        out[name] = res
    for name in WD_VARIANTS:
        if name == "lig20":
            continue
        ok = {}
        for st in ("A", "Cu"):
            b0, v = out["lig20"][st], out[name][st]
            # 基準の事象が 5 未満なら判定できない（None）
            ok[st] = None if b0["hard_wd_f2"] < 5 else bool(v["hard_wd_f2"] <= 0.2 * b0["hard_wd_f2"]
                                                             and v["hard_other_f2"] <= b0["hard_other_f2"])
        out[name]["Q4"] = ok
    keep = ("body", "f", "td", "phi", "strat", "pen_deg", "hard")   # 大きくしないため、行は要る欄だけ
    save("wrist", dict(metrics=out, rows={k: [{x: r[x] for x in keep} for r in v] for k, v in allrows.items()}))
    print(json.dumps(out, indent=1))


def m3_metrics(rows):
    """M3（36.15）の判定の値."""
    out = {}
    for st in ("A", "Cu"):
        rr = [r for r in rows if r["strat"] == st]
        act = np.array([r["over"] for r in rr])
        d = dict(N=int(act.sum()))
        for name in ("la", "lae"):
            pred = np.array([r[name + "_over"] for r in rr])
            d[name] = dict(jaccard=jaccard(pred, act), recall=float((pred & act).sum() / max(act.sum(), 1)),
                           precision=float((pred & act).sum() / max(pred.sum(), 1)),
                           by_joint=[jaccard(pred[:, j], act[:, j]) for j in range(7)])
        sub = [r for r in rr if r["body"] != 0]
        acts = np.array([r["over"] for r in sub])
        d["N_sub"] = int(acts.sum())
        for name in ("la", "lae", "lan"):
            pred = np.array([r[name + "_over"] for r in sub])
            d[name + "_sub"] = dict(jaccard=jaccard(pred, acts), recall=float((pred & acts).sum() / max(acts.sum(), 1)),
                                    precision=float((pred & acts).sum() / max(pred.sum(), 1)))
        out[st] = d
    out["Q5"] = {st: bool(out[st]["N"] >= 10 and out[st]["lae"]["jaccard"] >= 0.8) for st in ("A", "Cu")}
    out["Q6"] = {st: bool(out[st]["N_sub"] >= 10 and out[st]["lan_sub"]["jaccard"] >= 0.7) for st in ("A", "Cu")}
    return out


def run_m3(workers=4):
    """M3（36.15、事前登録）: seed 39 の 160 条件で、エンジンを回す先読み（同じモデル・名目のモデル）を判定する."""
    kw = dict(seed=SEED_EXT, extra=True, extra2=True)
    t0 = time.time()
    rows = pool([(b, f, td, phi, s, kw) for (b, f, td, phi) in conditions() for s in ("A", "Cu")], workers)
    m = m3_metrics(rows)
    keep = ("body", "f", "td", "phi", "strat", "over", "pen_deg", "la_over", "lae_over", "lan_over",
            "la_pen_deg", "lae_pen_deg", "lan_pen_deg")
    save("m3", dict(metrics=m, rows=[{k: r[k] for k in keep if k in r} for r in rows], sec=round(time.time() - t0, 1)))
    print(json.dumps(m, indent=1))


def run_m3_posthoc(workers=4):
    """事後（36.16）: 先読みの外れを、ストッパー（s）と遅れの間の追従（t）に分ける. seed 39、A・Cu."""
    kw = dict(seed=SEED_EXT, extra3=True)
    rows = pool([(b, f, td, phi, s, kw) for (b, f, td, phi) in conditions() for s in ("A", "Cu")], workers)
    out = {}
    for st in ("A", "Cu"):
        rr = [r for r in rows if r["strat"] == st]
        act = np.array([r["over"] for r in rr])
        sub = [r for r in rr if r["body"] != 0]
        acts = np.array([r["over"] for r in sub])
        res = {}
        for tag in ("s", "t", "st"):
            res["e_" + tag] = jaccard(np.array([r[f"lae_{tag}_over"] for r in rr]), act)
            res["n_" + tag + "_sub"] = jaccard(np.array([r[f"lan_{tag}_over"] for r in sub]), acts)
            res["e_" + tag + "_sub"] = jaccard(np.array([r[f"lae_{tag}_over"] for r in sub]), acts)
        out[st] = res
    keep = ("body", "f", "td", "phi", "strat", "over")
    save("m3_posthoc", dict(metrics=out, rows=[{k: v for k, v in r.items() if k in keep or k.startswith("la")
                                                 and k.endswith("_over")} for r in rows]))
    print(json.dumps(out, indent=1))


def run_summary():
    rows = json.load(open(OUTD / "main.json"))["rows"]
    out = dict(all=metrics(rows))
    for td in TDS:
        out[f"td{int(td * 1000)}"] = metrics([r for r in rows if r["td"] == td])
    for f in FS:
        out[f"f{f}"] = metrics([r for r in rows if r["f"] == f])
    save("summary", out)
    print(json.dumps(out["all"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="check")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.what in ("check",):
        run_check()
    if a.what in ("main", "all"):
        run_main(a.workers)
    if a.what in ("summary", "all"):
        run_summary()
    if a.what in ("sys", "all"):
        run_sys(a.workers)
    if a.what == "posthoc":
        run_posthoc(a.workers)
    if a.what == "confirm":
        run_confirm(a.workers)
    if a.what == "ext":
        run_ext(a.workers)
    if a.what == "wrist":
        run_wrist(a.workers)
    if a.what == "m3":
        run_m3(a.workers)
    if a.what == "m3post":
        run_m3_posthoc(a.workers)
