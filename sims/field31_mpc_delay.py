"""Field31: サーボの遅れを見込んだ下半身の MPC（下半身の段 13、ユーザーの順番の (c)）.

段階 29（field29_mpc.py）の MPC は「重心は目標どおりに動く」と仮定していた。実際は位置サーボで動くので、重心は目標から遅れる。
その遅れを、測った値と比べるたびに「押された」と勘違いして内部の状態に入れると、目標そのものが遅れて積み重なった（F56）。
段階 29 は不感帯（4・6 cm）と足首の戦略で応急に抑えたが、前後 40 N·s・歩ける範囲 0.67 で、前もって作る計画（50 N·s、0.79）に届かなかった。

ここでは、次の順で調べる（docs/24。24.1〜24.4 は回す前に書いた事前登録）。
  ident : 押さない歩行で、重心の目標 → 実際の重心の 1 次遅れ（時定数 τ、ゲイン g）を同定する（較正。運動学のフィットと同じ考え方の順番の較正）
  tune  : 3 つのやり方 × 不感帯 × κ を、較正用の組（段階 23 と同じ 24 通りの歩き方＋決まった時刻の押し）で選ぶ
            B0  段階 29 のまま（測った値を、内部の状態そのものと比べる）
            OBS 測った値を「指令を 1 次遅れ τ̂ に通したもの」と比べる（遅れを見込んだ比較）
            LEAD OBS ＋ 指令を内部の位置 + τ̂ × 内部の速度にする（遅れの打ち消し）
  test  : 選んだ設定を、較正に使っていない組（別の 48 通りの歩き方、押す時刻を 5 通りずらした 100 通りの押し）で比べる
  sys   : 系統: τ̂ を 0.5・2 倍にする、サーボの硬さ kp を 1e4・1e5 にする（個体差。τ̂ を同定し直す・し直さない）、osqp の許容誤差（計算の誤差）
  sense : 感覚: 遅れ d_s 20・50 ms（補償あり・なし）、状態推定（段階 26 の推定器）
  summary / figure
実行: python field31_mpc_delay.py [ident|tune|test|sys|sense|summary|figure]
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import field21_walk as W
import field23_stabilizer as F23
import field27_push_estimated as F27
import field29_mpc as M
from common import DATA, smooth_step

T0 = time.time()
OUTD = DATA / "field31"
OUTD.mkdir(parents=True, exist_ok=True)
ARMS = {"arms": {"A": F23.A_STAR}}

# 較正（tune）の組: 段階 23 の 24 通り、押す時刻はいつも（4 歩目の片脚支持の中ごろ）、400・500・600 N
CAL_GAITS = [(L, T) for L in F23.LS for T in F23.TS]
# 試験（test）の組: 較正に使っていない歩き方（間の値）
TEST_GAITS = [(L, T) for L in (0.20, 0.30, 0.40, 0.50) for T in (1.1, 0.9, 0.75, 0.65, 0.56, 0.48, 0.42, 0.38, 0.34, 0.47, 0.62, 0.85)]
DIRS = {"fwd": (1, 0), "back": (-1, 0), "lat_swing": (0, 1), "lat_stance": (0, -1)}
CAL_FS = [400, 500, 600]
TEST_FS = [300, 400, 500, 600, 700]
TEST_DT = [-0.04, -0.02, 0.01, 0.02, 0.04]       # 押す時刻のずれ（0 は較正で使ったので外す）
DEADS = [0.02, 0.04, 0.06]
KAPPAS = [0.5, 1.0]
METHODS = ["B0", "OBS", "LEAD"]


def tau_hat():
    p = OUTD / "ident.json"
    if not p.exists():
        return None
    r = json.load(open(p))
    return tuple(r["tau_hat"])


def method_kw(meth, dead, kappa, tau=None, tau_scale=1.0):
    kw = dict(kappa=kappa, mix_state=True, dead=dead, K_stab=1.0)
    th = tau or tau_hat()
    if meth in ("OBS", "LEAD"):
        th = tuple(t * tau_scale for t in th)
        kw["obs_tau"] = th
    if meth == "LEAD":
        kw["lead"] = th
    return kw


def run_one(a):
    """a = (タグ, Cfg の上書き, MPC の引数, 押し or None)"""
    tag, over, kw, push = a
    ex = dict(ARMS)
    if push:
        ex["push"] = push
    t0 = time.time()
    try:
        o = M.execute_mpc(W.Cfg(extra=ex, **over), w=M.WW, **kw)
    except Exception as e:  # noqa: BLE001
        o = dict(ok=False, fell=True, err=str(e))
    return dict(tag=tag, ok=bool(o["ok"]), fell=bool(o["fell"]), sec=time.time() - t0, est_rms=o.get("est_rms"))


def pool_map(jobs):
    with Pool(4) as p:
        return p.map(run_one, jobs, chunksize=1)


def push_jobs(tag, kw, fs, dts, over=None):
    tp = F23.push_time(0.8)
    return [((tag, dn, f, dt), {"T_step": 0.8, **(over or {})}, kw, {"t": tp + dt, "F": [dx * f, dy * f], "dur": 0.1})
            for dn, (dx, dy) in DIRS.items() for f in fs for dt in dts]


def gait_jobs(tag, kw, gaits, over=None):
    return [((tag, "gait", L, T), {"L": L, "T_step": T, **(over or {})}, kw, None) for L, T in gaits]


# ---------------------------------------------------------------- ident
def lag_sim(r, tau, g, dt=0.01):
    a = np.exp(-dt / tau); y = np.zeros_like(r); y[0] = r[0]
    for k in range(1, len(r)):
        y[k] = a * y[k - 1] + (1 - a) * g * r[k - 1]
    return y


def fit_lag(rs, cs, skip=50):
    """rs, cs: 歩き方ごとの (指令, 実際) の列。τ を 1 ms 刻みで探し、各 τ でゲイン g は最小 2 乗（オフセットは歩き方ごとに引く）"""
    best = None
    for tau in np.arange(0.005, 0.200, 0.001):
        num = den = 0.0; ss = 0.0; nn = 0
        ys = []
        for r, c in zip(rs, cs):
            y = lag_sim(r - r[0], tau, 1.0) + 0.0
            ys.append((y[skip:], c[skip:] - c[0]))
        for y, c in ys:
            num += y @ c; den += y @ y
        g = num / den
        for y, c in ys:
            ss += np.sum((c - g * y) ** 2); nn += len(c)
        rms = np.sqrt(ss / nn)
        if best is None or rms < best[0]:
            best = (rms, float(tau), float(g))
    return best


def _ident_run(a):
    L, T, over = a
    o = M.execute_mpc(W.Cfg(L=L, T_step=T, extra=dict(ARMS), **over), w=M.WW, record=True, kappa=0.0)
    rec = o["rec"]
    return dict(L=L, T=T, ok=o["ok"], ref=np.array(rec["ref"]).tolist(), com=np.array(rec["com"]).tolist())


def ident(over=None, name="ident", gaits=None):
    """押さない歩行（MPC 開ループ: 指令 = 内部の状態）で、指令 → 実際の重心の 1 次遅れを同定する。
    使うのは歩けた歩き方だけ。統計の誤差は歩き方のブートストラップ（1000 回）。比べるモデル: 遅れなし（g だけ）"""
    gaits = gaits or CAL_GAITS
    with Pool(4) as p:
        rr = p.map(_ident_run, [(L, T, over or {}) for L, T in gaits], chunksize=1)
    ok = [r for r in rr if r["ok"]]
    out = dict(n_ok=len(ok), n=len(rr), gaits=[(r["L"], r["T"]) for r in ok], axes=[])
    if not ok:           # 開ループで 1 つも歩けない（kp 1e5 で起きた: F97）。24.5 の変更: 立ったままの同定に替える
        st = ident_step(over, name=f"{name}_step")
        out["tau_hat"] = [a_["tau"] for a_ in st]; out["fallback"] = "ident_step"
        print(f"  歩けた 0/{len(rr)}。立ったままの同定に替える: τ̂ = {out['tau_hat']}")
        json.dump(out, open(OUTD / f"{name}.json", "w"), indent=1)
        return out
    rng = np.random.default_rng(0)
    for ax in range(2):
        rs = [np.array(r["ref"])[:, ax] for r in ok]; cs = [np.array(r["com"])[:, ax] for r in ok]
        rms, tau, g = fit_lag(rs, cs)
        rms0 = np.sqrt(np.mean(np.concatenate([(c - c[0] - (r - r[0]))[50:] ** 2 for r, c in zip(rs, cs)])))
        bt = []
        for _ in range(200):
            idx = rng.integers(0, len(rs), len(rs))
            bt.append(fit_lag([rs[i] for i in idx], [cs[i] for i in idx])[1:])
        bt = np.array(bt)
        # 歩き方ごとの τ（ばらつき＝モデルの足りなさの目安）
        per = [fit_lag([r], [c])[1] for r, c in zip(rs, cs)]
        out["axes"].append(dict(tau=tau, g=g, rms=rms, rms_nolag=float(rms0), tau_sd_boot=float(bt[:, 0].std()),
                                g_sd_boot=float(bt[:, 1].std()), tau_per_gait=per, tau_per_sd=float(np.std(per))))
        print(f"  軸 {'前後' if ax == 0 else '左右'}: τ = {tau * 1e3:.0f} ± {bt[:, 0].std() * 1e3:.1f} ms（ブートストラップ）、"
              f"g = {g:.3f} ± {bt[:, 1].std():.3f}、残差 {rms * 100:.2f} cm（遅れなし {rms0 * 100:.2f} cm）、"
              f"歩き方ごとの τ のばらつき SD {np.std(per) * 1e3:.0f} ms（範囲 {min(per) * 1e3:.0f}〜{max(per) * 1e3:.0f}）", flush=True)
    out["tau_hat"] = [a_["tau"] for a_ in out["axes"]]
    print(f"  歩けた {len(ok)}/{len(rr)}、τ̂ = {out['tau_hat']}")
    json.dump(out, open(OUTD / f"{name}.json", "w"), indent=1)
    return out


def ident_step(over=None, name="ident_step"):
    """独立な確かめ: 両脚で立ったまま、重心の目標を前に 2 cm・横に 1 cm、0.4 s かけて動かしたときの応答から τ を測る"""
    import mujoco
    c = W.Cfg(extra=dict(ARMS), **(over or {})); s = c.s
    rk = W.Robot(c); rb = W.Robot(c); m, d = rb.m, rb.d
    steps, T_end, ah = W.footsteps(c)
    feet0, _ = W.feet_at(0.0, c, steps, ah); z_hip = ah + c.z_hip * s
    q0, _ = rk.ik((0, 0, z_hip), feet0, rk.d.qpos.copy())
    act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in W.JOINTS]
    adr = [rk.qa[j] for j in W.JOINTS]
    if rk.arm:
        act += [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"sh{sd}") for sd in "LR"]
        adr += [rk.arm[sd] for sd in "LR"]
    kp = c.kp * s**3
    out = []
    for ax, amp in ((0, 0.02), (1, 0.01)):
        mujoco.mj_resetData(m, d); d.qpos[:] = q0; mujoco.mj_forward(m, d)
        com0 = rk.com(q0)[:2].copy(); q = q0.copy(); xy = q[0:2].copy()
        nc = int(round(0.01 / m.opt.timestep)); ts = []; cs = []; rs = []
        for kk in range(int(round(1.5 / m.opt.timestep))):
            if kk % nc == 0:
                r = com0.copy()
                r[ax] += amp * smooth_step(np.clip((d.time - 0.5) / 0.4, 0, 1))[0]   # 0.4 s かけて滑らかに（段にすると ZMP が逆へ振れる）
                q, _ = rk.pelvis_for_com(r, z_hip, feet0, q, xy); xy = q[0:2].copy()
                u_ = q[adr].copy(); u_[:len(W.JOINTS)] += rk.static_torques(q, "LR") / kp
                mujoco.mj_subtreeVel(m, d); ts.append(d.time); cs.append(d.subtree_com[1][ax]); rs.append(r[ax])
            d.ctrl[act] = u_
            mujoco.mj_step(m, d)
        rs = np.array(rs); cs = np.array(cs)
        rms, tau, g = fit_lag([rs], [cs], skip=0)
        out.append(dict(tau=tau, g=g, rms=rms))
        print(f"  立って滑らかに動かす（{'前後' if ax == 0 else '左右'} {amp * 100:.0f} cm）: τ = {tau * 1e3:.0f} ms、g = {g:.3f}、残差 {rms * 1e3:.2f} mm")
    json.dump(out, open(OUTD / f"{name}.json", "w"), indent=1)
    return out


# ---------------------------------------------------------------- tune / test
def tune():
    jobs = []
    for meth in METHODS:
        for dead in DEADS:
            for kap in KAPPAS:
                kw = method_kw(meth, dead, kap); tag = f"{meth}|{dead}|{kap}"
                jobs += gait_jobs(tag, kw, CAL_GAITS)
                jobs += push_jobs(tag, kw, CAL_FS, [0.0])
    res = pool_map(jobs)
    out = {}
    for meth in METHODS:
        for dead in DEADS:
            for kap in KAPPAS:
                tag = f"{meth}|{dead}|{kap}"; rr = [r for r in res if r["tag"][0] == tag]
                wg = np.mean([r["ok"] for r in rr if r["tag"][1] == "gait"]); pu = np.mean([r["ok"] for r in rr if r["tag"][1] != "gait"])
                out[tag] = dict(walk=float(wg), push=float(pu), score=float(0.5 * (wg + pu)))
                print(f"  {tag:16s} 歩けた {wg:.2f}  押し {pu:.2f}  点 {0.5 * (wg + pu):.3f}", flush=True)
    best = {}
    for meth in METHODS:
        cand = [(v["score"], -k_, d_, f"{meth}|{d_}|{k_}") for t, v in out.items() if t.startswith(meth + "|")
                for d_, k_ in [(float(t.split("|")[1]), float(t.split("|")[2]))]]
        cand.sort(reverse=True)      # 点が同じなら κ が小さい方、次に不感帯が大きい方（事前登録の決まり）
        best[meth] = cand[0][3]
        print(f"  選んだ設定 {meth}: {best[meth]}（点 {cand[0][0]:.3f}）")
    json.dump(dict(grid=out, best=best), open(OUTD / "tune.json", "w"), indent=1)


def parse(tag):
    m_, d_, k_ = tag.split("|")
    return m_, float(d_), float(k_)


def eval_set(label, kw, over=None):
    jobs = gait_jobs(label, kw, TEST_GAITS, over) + push_jobs(label, kw, TEST_FS, TEST_DT, over)
    return jobs


def summarize_items(rr):
    g = [r for r in rr if r["tag"][1] == "gait"]; p = [r for r in rr if r["tag"][1] != "gait"]
    out = dict(walk=float(np.mean([r["ok"] for r in g])), push=float(np.mean([r["ok"] for r in p])),
               items={json.dumps(r["tag"][1:]): r["ok"] for r in rr}, sec=float(np.mean([r["sec"] for r in rr])))
    for dn in DIRS:
        out[dn] = {str(f): float(np.mean([r["ok"] for r in p if r["tag"][1] == dn and r["tag"][2] == f])) for f in TEST_FS}
    return out


def test():
    tb = json.load(open(OUTD / "tune.json"))["best"]
    jobs = []
    for meth in METHODS:
        _, dead, kap = parse(tb[meth])
        jobs += eval_set(meth, method_kw(meth, dead, kap))
    # 段階 29 で選んだ設定そのもの（不感帯 6 cm、κ 0.5）も、比べるために回す
    jobs += eval_set("B0_stage29", method_kw("B0", 0.06, 0.5))
    res = pool_map(jobs)
    out = {}
    for lab in METHODS + ["B0_stage29"]:
        out[lab] = summarize_items([r for r in res if r["tag"][0] == lab])
        print(f"  {lab:10s} 歩けた {out[lab]['walk']:.3f}  押し {out[lab]['push']:.3f}  1 本 {out[lab]['sec']:.1f} s", flush=True)
    json.dump(out, open(OUTD / "test.json", "w"), indent=1)


def best_kw(meth=None, **extra):
    tb = json.load(open(OUTD / "tune.json"))["best"]
    t = json.load(open(OUTD / "test.json"))
    if meth is None:          # 事前登録: 試験で点（歩けた＋押し の平均）が一番よいやり方
        meth = max(METHODS, key=lambda k: 0.5 * (t[k]["walk"] + t[k]["push"]))
    _, dead, kap = parse(tb[meth])
    return meth, dead, kap


def sys_runs():
    meth, dead, kap = best_kw()
    if meth == "B0":
        meth = "LEAD"; _, dead, kap = parse(json.load(open(OUTD / "tune.json"))["best"]["LEAD"])
    print(f"  系統を見るやり方: {meth} 不感帯 {dead} κ {kap}")
    jobs = []
    for sc in (0.5, 2.0):
        jobs += eval_set(f"tau×{sc}", method_kw(meth, dead, kap, tau_scale=sc))
    jobs += eval_set("osqp1e-8", {**method_kw(meth, dead, kap), "osqp_eps": 1e-8})
    for kp in (1e4, 1e5):
        jobs += eval_set(f"kp{kp:.0e}_B0", method_kw("B0", *parse(json.load(open(OUTD / "tune.json"))["best"]["B0"])[1:]), {"kp": kp})
        jobs += eval_set(f"kp{kp:.0e}_noreid", method_kw(meth, dead, kap), {"kp": kp})
    res = pool_map(jobs)
    # kp を変えたロボットで τ を同定し直す
    for kp in (1e4, 1e5):
        print(f"  kp {kp:.0e} で同定し直す")
        idt = ident({"kp": kp}, name=f"ident_kp{kp:.0e}")
        res += pool_map(eval_set(f"kp{kp:.0e}_reid", method_kw(meth, dead, kap, tau=tuple(idt["tau_hat"])), {"kp": kp}))
    out = dict(meth=meth, dead=dead, kappa=kap)
    for lab in sorted({r["tag"][0] for r in res}):
        out[lab] = summarize_items([r for r in res if r["tag"][0] == lab])
        print(f"  {lab:14s} 歩けた {out[lab]['walk']:.3f}  押し {out[lab]['push']:.3f}", flush=True)
    json.dump(out, open(OUTD / "sys.json", "w"), indent=1)


def sense():
    meth, dead, kap = best_kw()
    if meth == "B0":
        meth = "LEAD"; _, dead, kap = parse(json.load(open(OUTD / "tune.json"))["best"]["LEAD"])
    print(f"  感覚を見るやり方: {meth} 不感帯 {dead} κ {kap}")
    base = method_kw(meth, dead, kap)
    jobs = []
    for ds in (0.02, 0.05):
        jobs += eval_set(f"ds{int(ds * 1e3)}_nocomp", {**base, "d_s": ds})
        jobs += eval_set(f"ds{int(ds * 1e3)}_comp", {**base, "d_s": ds, "ds_comp": True})
    jobs += eval_set("est", {**base, "est_cfg": F27.EST})
    jobs += eval_set("B0_est", {**method_kw("B0", *parse(json.load(open(OUTD / "tune.json"))["best"]["B0"])[1:]), "est_cfg": F27.EST})
    res = pool_map(jobs)
    out = dict(meth=meth, dead=dead, kappa=kap)
    for lab in sorted({r["tag"][0] for r in res}):
        rr = [r for r in res if r["tag"][0] == lab]
        out[lab] = summarize_items(rr)
        er = [r["est_rms"] for r in rr if r.get("est_rms")]
        if er:
            out[lab]["est_rms"] = np.mean(er, 0).tolist()
        print(f"  {lab:14s} 歩けた {out[lab]['walk']:.3f}  押し {out[lab]['push']:.3f}", flush=True)
    json.dump(out, open(OUTD / "sense.json", "w"), indent=1)


def posthoc():
    """事後の解析（事前登録の外。24.7）: 感覚の遅れ・推定で崩れたのは、足首の戦略 K 1 が遅れた・雑音のある DCM のずれを直に使うからか"""
    meth, dead, kap = best_kw()
    base = method_kw(meth, dead, kap)
    jobs = []
    for K in (0.0, 0.3):
        jobs += eval_set(f"K{K}", {**base, "K_stab": K})
        jobs += eval_set(f"K{K}_ds50_comp", {**base, "K_stab": K, "d_s": 0.05, "ds_comp": True})
        jobs += eval_set(f"K{K}_est", {**base, "K_stab": K, "est_cfg": F27.EST})
    res = pool_map(jobs)
    out = dict(meth=meth, dead=dead, kappa=kap)
    for lab in sorted({r["tag"][0] for r in res}):
        out[lab] = summarize_items([r for r in res if r["tag"][0] == lab])
        print(f"  {lab:14s} 歩けた {out[lab]['walk']:.3f}  押し {out[lab]['push']:.3f}", flush=True)
    json.dump(out, open(OUTD / "posthoc.json", "w"), indent=1)


# ---------------------------------------------------------------- 統計
def paired(a, b, nboot=4000, seed=1):
    """同じ試験の項目どうしの差 b − a（歩けた・押し・点）。誤差は項目のブートストラップ（歩き方と押しを別々に）"""
    ka = a["items"]; kb = b["items"]; keys = sorted(set(ka) & set(kb))
    g = [k for k in keys if json.loads(k)[0] == "gait"]; p = [k for k in keys if json.loads(k)[0] != "gait"]
    dg = np.array([kb[k] - ka[k] for k in g], float); dp = np.array([kb[k] - ka[k] for k in p], float)
    rng = np.random.default_rng(seed); bg = []; bp = []
    for _ in range(nboot):
        bg.append(dg[rng.integers(0, len(dg), len(dg))].mean()); bp.append(dp[rng.integers(0, len(dp), len(dp))].mean())
    bg = np.array(bg); bp = np.array(bp); bs = 0.5 * (bg + bp)
    return dict(dwalk=float(dg.mean()), dwalk_se=float(bg.std()), dpush=float(dp.mean()), dpush_se=float(bp.std()),
                dscore=float(0.5 * (dg.mean() + dp.mean())), dscore_se=float(bs.std()))


def se_frac(x, n):
    return np.sqrt(max(x * (1 - x), 0.25 / n) / n)


def summary():
    t = json.load(open(OUTD / "test.json")); tb = json.load(open(OUTD / "tune.json"))
    print("=== 較正（tune）で選んだ設定 ===")
    for k, v in tb["best"].items():
        print(f"  {k}: {v}  {tb['grid'][v]}")
    ng = len(TEST_GAITS); npush = len(DIRS) * len(TEST_FS) * len(TEST_DT)
    print(f"=== 試験（較正に使っていない {ng} 通りの歩き方、{npush} 通りの押し） ===")
    for lab, v in t.items():
        print(f"  {lab:10s} 歩けた {v['walk']:.3f} ± {se_frac(v['walk'], ng):.3f}  押し {v['push']:.3f} ± {se_frac(v['push'], npush):.3f}  "
              + "  ".join(f"{dn} " + "".join(f"{v[dn][str(f)]:.1f} " for f in TEST_FS) for dn in DIRS))
    print("=== 対の差（B0 からの差。ブートストラップの SE） ===")
    for lab in ("OBS", "LEAD", "B0_stage29"):
        d = paired(t["B0"], t[lab])
        print(f"  {lab} − B0: 歩けた {d['dwalk']:+.3f} ± {d['dwalk_se']:.3f}  押し {d['dpush']:+.3f} ± {d['dpush_se']:.3f}  点 {d['dscore']:+.3f} ± {d['dscore_se']:.3f}")
    d = paired(t["OBS"], t["LEAD"])
    print(f"  LEAD − OBS: 歩けた {d['dwalk']:+.3f} ± {d['dwalk_se']:.3f}  押し {d['dpush']:+.3f} ± {d['dpush_se']:.3f}  点 {d['dscore']:+.3f} ± {d['dscore_se']:.3f}")
    for fn in ("sys", "sense", "posthoc"):
        p = OUTD / f"{fn}.json"
        if not p.exists():
            continue
        sv = json.load(open(p)); meth = sv["meth"]
        print(f"=== {fn}（基準 = 試験の {meth}） ===")
        for lab, v in sv.items():
            if not isinstance(v, dict):
                continue
            ref = t[meth]
            if lab.startswith("kp") and lab.endswith("_B0"):
                ref = t["B0"]
            if lab == "B0_est":
                ref = t["B0"]
            d = paired(ref, v)
            print(f"  {lab:14s} 歩けた {v['walk']:.3f}  押し {v['push']:.3f}  差 歩けた {d['dwalk']:+.3f} ± {d['dwalk_se']:.3f}  押し {d['dpush']:+.3f} ± {d['dpush_se']:.3f}"
                  + (f"  推定の RMS {np.round(v['est_rms'], 3).tolist()}" if v.get("est_rms") else ""))


def figure():
    import matplotlib.pyplot as plt
    t = json.load(open(OUTD / "test.json")); idt = json.load(open(OUTD / "ident.json"))
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw={"width_ratios": [1, 0.8, 1, 1.1]})
    # (a) 同定: 1 つの歩き方の、指令からの遅れ（前後）
    r = _ident_run((0.25, 0.8, {}))
    ref = np.array(r["ref"])[:, 0]; com = np.array(r["com"])[:, 0]; tt = np.arange(len(ref)) * 0.01
    a0 = idt["axes"][0]
    y = lag_sim(ref - ref[0], a0["tau"], 1.0) * a0["g"] + com[0]
    ax[0].axhline(0, color="k", lw=0.8, ls="--", label="command (MPC CoM)")
    ax[0].plot(tt, (com - ref) * 100, "tab:red", lw=1.5, label="actual CoM - command")
    ax[0].plot(tt, (y - ref) * 100, "tab:blue", lw=1, label=f"1st-order lag tau={a0['tau'] * 1e3:.0f} ms, g={a0['g']:.2f}")
    ax[0].set_xlim(1.0, 8.0); ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("forward deviation from command [cm]"); ax[0].legend(fontsize=7)
    ax[0].set_title("(a) servo lag: command -> actual CoM (L 0.25, T 0.8)", fontsize=9)
    labs = ["B0_stage29", "B0", "OBS", "LEAD"]; col = ["tab:gray", "k", "tab:blue", "tab:green"]
    ng = len(TEST_GAITS); npush = len(DIRS) * len(TEST_FS) * len(TEST_DT)
    for j, lab in enumerate(labs):
        v = t[lab]
        ax[1].bar(j - 0.2, v["walk"], 0.38, yerr=se_frac(v["walk"], ng), color=col[j], alpha=0.5)
        ax[1].bar(j + 0.2, v["push"], 0.38, yerr=se_frac(v["push"], npush), color=col[j])
    ax[1].set_xticks(range(len(labs))); ax[1].set_xticklabels(["B0\n(stage 29)", "B0\n(retuned)", "OBS", "LEAD"], fontsize=7)
    ax[1].set_ylabel("success fraction (light: 48 test gaits, dark: 100 pushes)"); ax[1].set_title("(b) held-out test", fontsize=9)
    for j, lab in enumerate(labs):
        for k, dn in enumerate(["fwd", "back", "lat_swing"]):
            ax[2].plot(TEST_FS, [t[lab][dn][str(f)] for f in TEST_FS], ["-o", "--s", ":^"][k], color=col[j], ms=3,
                       label=f"{lab} {dn}" if True else None)
    ax[2].set_xlabel("push force for 0.1 s [N] (impulse = F/10 N s)"); ax[2].set_ylabel("success over 5 push times")
    ax[2].legend(fontsize=5, ncol=2); ax[2].set_title("(c) push recovery by direction", fontsize=9)
    # (d) 系統・感覚・事後: LEAD（試験）からの点の差
    sv = json.load(open(OUTD / "sys.json")); se_ = json.load(open(OUTD / "sense.json")); ph = json.load(open(OUTD / "posthoc.json"))
    rows = [("solver tol 1e-8 (comp. error)", sv["osqp1e-8"]), ("tau x0.5", sv["tau×0.5"]), ("tau x2", sv["tau×2.0"]),
            ("kp 1e4, same tau", sv["kp1e+04_noreid"]), ("kp 1e4, re-identified", sv["kp1e+04_reid"]), ("kp 1e5 (all fell)", sv["kp1e+05_reid"]),
            ("sensor delay 20 ms, comp", se_["ds20_comp"]), ("sensor delay 20 ms, no comp", se_["ds20_nocomp"]),
            ("sensor delay 50 ms, comp", se_["ds50_comp"]), ("estimator (stage 26), K 1", se_["est"]),
            ("[post hoc] K 0.3, true state", ph["K0.3"]), ("[post hoc] K 0.3, estimator", ph["K0.3_est"]),
            ("[post hoc] K 0.3, delay 50 ms", ph["K0.3_ds50_comp"]), ("[post hoc] K 0, true state", ph["K0.0"])]
    ds = [paired(t["LEAD"], v) for _, v in rows]
    ax[3].barh(range(len(rows)), [d["dscore"] for d in ds], xerr=[2 * d["dscore_se"] for d in ds],
               color=["tab:gray"] + ["tab:orange"] * 5 + ["tab:purple"] * 4 + ["tab:cyan"] * 4)
    ax[3].set_yticks(range(len(rows))); ax[3].set_yticklabels([n for n, _ in rows], fontsize=7); ax[3].invert_yaxis()
    ax[3].axvline(0, color="k", lw=0.8); d0 = paired(t["B0"], t["LEAD"])["dscore"]
    ax[3].axvline(-d0, color="tab:green", ls=":", lw=1); ax[3].text(-d0, len(rows) - 0.3, " B0 level", fontsize=6, color="tab:green")
    ax[3].set_xlabel("score change vs LEAD (held-out test), error bar 2 SE"); ax[3].set_title("(d) systematic, sensing, post hoc", fontsize=9)
    fig.tight_layout(); fig.savefig(W.OUT / "field31_mpc_delay.png", dpi=130)
    print("図 → figures/field/field31_mpc_delay.png")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if arg == "ident":
        ident(); ident_step()
    else:
        {"tune": tune, "test": test, "sys": sys_runs, "sense": sense, "summary": summary, "figure": figure, "posthoc": posthoc}[arg]()
    print(f"[{time.time() - T0:.0f} s]")
