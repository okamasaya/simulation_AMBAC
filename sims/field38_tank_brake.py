"""段階 38：戦車型の自然な止まり方（docs/37）.

  python sims/field38_tank_brake.py check     # 事前に見ること（モデルの検算・固有周期）
  python sims/field38_tank_brake.py main      # 本番：A/B/C/M、D の格子探索と選択（種 38）、H3
  python sims/field38_tank_brake.py confirm   # 新しい個体 200 体（種 138）で D を確認、エネルギーの行き先
  python sims/field38_tank_brake.py sys       # 系統：地面・緩和長・転がり抵抗・質量の見込み違い・初速・刻み
結果は data/field38/*.json。
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from common import DATA
from ambac.tank_brake import (G, MU_PK, NOMINAL, Strategy, derived, make_params, mu_curve, mu_peak,
                              sample_bodies, simulate)

OUT = DATA / "field38"
OUT.mkdir(exist_ok=True)

# 低い砲塔型（上半身を低く・硬く載せた比較用。滑りが先に限界になる車体）
LOW = dict(w_z=0.05, l_u=0.10, k_w=3000.0)
# 事前登録の制約
LIM = dict(tw=120.0, sway=2.0, cop=0.9, skid=0.05)


def save(name, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))
    (OUT / f"{name}.json").write_text(json.dumps(obj, default=conv, ensure_ascii=False, indent=1))


def summary(o, keys=("stop_t", "stop_x", "sway", "tw_max", "cop_max", "slip_max", "s_max_dur", "tipped",
                     "E_regen", "E_brake", "E_slip", "E_susp", "E_waist", "E_motor_in", "resid", "th_min", "ph_max")):
    return {k: np.asarray(o[k]) for k in keys}


def feasible(o):
    """事前登録の制約（全部満たして True）."""
    ok = (~o["tipped"]) & np.isfinite(o["stop_x"])
    ok &= o["tw_max"] <= LIM["tw"]
    ok &= o["cop_max"] <= LIM["cop"]
    ok &= o["s_max_dur"] < LIM["skid"]
    ok &= np.nan_to_num(o["sway"], nan=99) <= LIM["sway"]
    return ok


def period_free(p, phi0=np.radians(2.0), T=4.0):
    """止まった車体（ブレーキで保持）で上半身を 2° 傾けて離したときの周期."""
    p = dict(p); p["v0"] = np.zeros(p["n"])
    from ambac import tank_brake as tb
    d = derived(p)
    y = tb.init_state(p, d); y[:, 3] = phi0
    st = Strategy("brake", level=1.0)
    dt = 5e-4; t = 0.0; ph = []
    for _ in range(int(T / dt)):
        k1 = tb.rhs(t, y, p, d, st, 110.0); k2 = tb.rhs(t + dt / 2, y + dt / 2 * k1, p, d, st, 110.0)
        k3 = tb.rhs(t + dt / 2, y + dt / 2 * k2, p, d, st, 110.0); k4 = tb.rhs(t + dt, y + dt * k3, p, d, st, 110.0)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += dt; ph.append(y[:, 3].copy())
    ph = np.array(ph)
    out = []
    for i in range(p["n"]):
        z = np.where((ph[:-1, i] > 0) & (ph[1:, i] <= 0))[0]
        out.append(np.mean(np.diff(z)) * dt if len(z) > 2 else np.nan)
    return np.array(out)


# ------------------------------------------------------------------ check
def check():
    res = {}
    for g in ("dry", "wet", "soil"):
        s, m = mu_peak(g)
        res[f"mu_{g}"] = dict(s_peak=s, mu_peak=m, mu_lock=float(mu_curve(1.0, g)))
    p = make_params(1); d = derived(p)
    Tu = period_free(p)[0]
    res["T_u_coupled"] = Tu
    res["f_u_fixed_hull"] = float(d["f_u"][0])
    h_com = float((NOMINAL["m_h"] * d["z0"][0] + NOMINAL["m_u"] * (d["z0"][0] + NOMINAL["w_z"] + NOMINAL["l_u"]))
                  / d["m_tot"][0])
    res["h_com"] = h_com
    res["a_tip_static_g"] = NOMINAL["a"] / h_com
    pl = make_params(1, **LOW); dl = derived(pl)
    hl = float((NOMINAL["m_h"] * dl["z0"][0] + NOMINAL["m_u"] * (dl["z0"][0] + LOW["w_z"] + LOW["l_u"])) / dl["m_tot"][0])
    res["low_h_com"] = hl; res["low_a_tip_static_g"] = NOMINAL["a"] / hl
    # V1/V2: エネルギーの残差と刻み半分（B と C）
    strats = {"B": Strategy("brake", level=0.5 * G),
              "C": Strategy("profile", a_p=0.3 * G, T_on=0.5, T_off=0.5, blend=False)}
    for name, st in strats.items():
        o1 = simulate(make_params(1), st, T=5.0, dt=5e-4)
        o2 = simulate(make_params(1), st, T=5.0, dt=2.5e-4)
        res[f"V_{name}"] = dict(stop_x=o1["stop_x"][0], stop_x_half=o2["stop_x"][0],
                                sway=o1["sway"][0], sway_half=o2["sway"][0],
                                tw=o1["tw_max"][0], tw_half=o2["tw_max"][0], resid=o1["resid"][0])
    # V3: 低い車体、モーターだけの最大回生 → 動力と トルクの上限からの解析解と比べる
    o = simulate(make_params(1, **LOW), Strategy("motor"), T=4.0)
    m_eq = NOMINAL["m_h"] + NOMINAL["m_u"] + NOMINAL["J"] / NOMINAL["r"] ** 2
    F = NOMINAL["tau_m"] / NOMINAL["r"]; P = NOMINAL["P_m"]; v0 = NOMINAL["v0"]; v1 = P / F
    s_an = m_eq * (v0**3 - v1**3) / (3 * P) + m_eq * v1**2 / (2 * F)
    res["V3_motor_low"] = dict(stop_x=o["stop_x"][0], analytic=s_an, rel=o["stop_x"][0] / s_an - 1,
                               tipped=o["tipped"][0], slip_max=o["slip_max"][0], resid=o["resid"][0])
    res["slip_ideal_x"] = v0**2 / (2 * MU_PK["dry"] * G)
    save("check", res)
    print(json.dumps(res, indent=1, default=float, ensure_ascii=False))


# ------------------------------------------------------------------ main
GRID = dict(a_p=np.round(np.arange(0.10, 0.801, 0.05), 3), T_on=np.round(np.arange(0.0, 1.201, 0.15), 3),
            T_off=np.round(np.arange(0.0, 1.801, 0.15), 3))


def run_grid(p_over, ground="dry", T=7.0):
    A, B, C = np.meshgrid(GRID["a_p"], GRID["T_on"], GRID["T_off"], indexing="ij")
    a_p, T_on, T_off = A.ravel(), B.ravel(), C.ravel()
    n = len(a_p)
    p = make_params(n, ground, **p_over)
    o = simulate(p, Strategy("profile", a_p=a_p * G, T_on=T_on, T_off=T_off), T=T)
    return a_p, T_on, T_off, o


def eval_on_bodies(params, bodies, T=7.0):
    """params: [(a_p[g], T_on, T_off)] を個体ごとに評価. 返り値 [候補][個体]."""
    nb = bodies["n"]; nc = len(params)
    p = {k: (np.tile(v, nc) if isinstance(v, np.ndarray) else v) for k, v in bodies.items()}
    p["n"] = nb * nc
    a = np.repeat([q[0] for q in params], nb); t1 = np.repeat([q[1] for q in params], nb)
    t2 = np.repeat([q[2] for q in params], nb)
    o = simulate(p, Strategy("profile", a_p=a * G, T_on=t1, T_off=t2), T=T, light=True)
    return {k: (np.asarray(v).reshape(nc, nb) if np.ndim(v) == 1 and len(v) == nb * nc else v)
            for k, v in o.items() if k not in ("t", "ph", "th", "x")}


def baselines(p_over=None, ground="dry", n_bodies=None, seed=None, T=7.0):
    p_over = p_over or {}
    S = {"A": Strategy("brake"),
         "B": Strategy("brake", level=0.5 * G),
         "C": Strategy("profile", a_p=0.3 * G, T_on=0.5, T_off=0.5, blend=False),
         "M": Strategy("motor")}
    out = {}
    for k, st in S.items():
        p = sample_bodies(n_bodies, seed, ground) if n_bodies else make_params(1, ground)
        for kk, vv in p_over.items():
            p[kk] = np.full(p["n"], float(vv))
        o = simulate(p, st, T=T)
        out[k] = summary(o)
    return out


def main():
    t0 = time.time()
    res = {"limits": LIM, "grid": {k: v.tolist() for k, v in GRID.items()}}
    # 1) 基準の止め方（名目の体、背の高い車体と低い車体、乾いた路面）
    res["base_tall"] = baselines()
    res["base_low"] = baselines(LOW)
    print("baselines", time.time() - t0)
    # 2) D の格子（名目の体）
    a_p, T_on, T_off, o = run_grid({})
    ok = feasible(o)
    res["grid_tall"] = dict(a_p=a_p, T_on=T_on, T_off=T_off, ok=ok, **summary(o))
    print("grid", time.time() - t0, "feasible", ok.sum(), "/", len(ok))
    # 3) 上位 30 を訓練の個体 50 体（種 38）で評価し、全部を満たす中で平均の距離が最短のもの
    idx = np.where(ok)[0]
    top = idx[np.argsort(o["stop_x"][idx])][:30]
    cands = [(a_p[i], T_on[i], T_off[i]) for i in top]
    bodies = sample_bodies(50, 38)
    ev = eval_on_bodies(cands, bodies)
    fe = np.stack([feasible({k: ev[k][c] for k in ev}) for c in range(len(cands))])
    sway_ok = np.nan_to_num(ev["sway"], nan=99) <= LIM["sway"]
    hard_ok = fe | ((~sway_ok) & ~ev["tipped"] & (ev["tw_max"] <= LIM["tw"]) & (ev["cop_max"] <= LIM["cop"])
                    & (ev["s_max_dur"] < LIM["skid"]))
    pass_c = (hard_ok.mean(1) == 1.0) & (sway_ok.mean(1) >= 0.95)
    mean_x = np.nanmean(ev["stop_x"], 1)
    res["train"] = dict(cands=cands, pass_c=pass_c, mean_x=mean_x, sway_rate=sway_ok.mean(1),
                        hard_rate=hard_ok.mean(1))
    if pass_c.any():
        j = int(np.argmin(np.where(pass_c, mean_x, np.inf)))
        res["D_opt"] = dict(a_p=cands[j][0], T_on=cands[j][1], T_off=cands[j][2], mean_x=mean_x[j])
    else:
        res["D_opt"] = None
    print("train", time.time() - t0, res["D_opt"])
    # 4) 名目の体の D_opt と、低い車体の D（同じ格子・同じ手順を名目の体だけで）
    a2, b2, c2, o2 = run_grid(LOW)
    ok2 = feasible(o2)
    res["grid_low"] = dict(a_p=a2, T_on=b2, T_off=c2, ok=ok2, **summary(o2))
    print("grid low", time.time() - t0)
    save("main", res)


def train_pass(ev):
    sway_ok = np.nan_to_num(ev["sway"], nan=99) <= LIM["sway"]
    hard_ok = (~ev["tipped"].astype(bool)) & np.isfinite(ev["stop_x"]) & (ev["tw_max"] <= LIM["tw"]) \
        & (ev["cop_max"] <= LIM["cop"]) & (ev["s_max_dur"] < LIM["skid"])
    return hard_ok, sway_ok


def select2():
    """事後（37.7）：名目で制約を満たす格子点（重複を除いた 544）を、訓練の体の最初の 10 体で評価し、
    硬い制約を全部・揺れを 9/10 以上で満たすものを距離の順に 30 → 50 体で、事前登録と同じ合格の決まりで選ぶ."""
    m = json.loads((OUT / "main.json").read_text())
    g = m["grid_tall"]
    a, t1, t2, ok = (np.array(g[k]) for k in ("a_p", "T_on", "T_off", "ok"))
    hold = NOMINAL["v0"] / (a * G) - 0.5 * (t1 + t2)
    aeff = np.where(hold < 0, NOMINAL["v0"] / (0.5 * (t1 + t2) + 1e-9) / G, a)
    key = np.round(np.c_[aeff, t1, t2], 4)
    _, first = np.unique(key[ok], axis=0, return_index=True)
    idx = np.where(ok)[0][np.sort(first)]
    cands = [(float(a[i]), float(t1[i]), float(t2[i])) for i in idx]
    b50 = sample_bodies(50, 38)
    b10 = {k: (v[:10] if isinstance(v, np.ndarray) else v) for k, v in b50.items()}; b10["n"] = 10
    t0 = time.time()
    ev = {}
    for c0 in range(0, len(cands), 136):
        e = eval_on_bodies(cands[c0:c0 + 136], b10)
        for k, v in e.items():
            if isinstance(v, np.ndarray) and v.ndim == 2:
                ev.setdefault(k, []).append(v)
        print("stage1", c0, time.time() - t0, flush=True)
    ev = {k: np.concatenate(v, 0) for k, v in ev.items()}
    hard, sw = train_pass(ev)
    pass1 = (hard.mean(1) == 1.0) & (sw.mean(1) >= 0.9)
    mx = np.nanmean(ev["stop_x"], 1)
    order = [i for i in np.argsort(mx) if pass1[i]][:30]
    c2 = [cands[i] for i in order]
    e2 = eval_on_bodies(c2, b50)
    hard2, sw2 = train_pass(e2)
    pass2 = (hard2.mean(1) == 1.0) & (sw2.mean(1) >= 0.95)
    mx2 = np.nanmean(e2["stop_x"], 1)
    res = dict(n_unique=len(cands), stage1=dict(cands=cands, hard_rate=hard.mean(1), sway_rate=sw.mean(1), mean_x=mx),
               stage2=dict(cands=c2, pass_c=pass2, mean_x=mx2, sway_rate=sw2.mean(1), hard_rate=hard2.mean(1)))
    if pass2.any():
        j = int(np.argmin(np.where(pass2, mx2, np.inf)))
        res["D_opt"] = dict(a_p=c2[j][0], T_on=c2[j][1], T_off=c2[j][2], mean_x=mx2[j], rule="posthoc 37.7")
    else:
        res["D_opt"] = None
    print("D_opt", res["D_opt"], time.time() - t0)
    save("select2", res)


def h3():
    """H3：同じ止まる距離で、段差状のブレーキ B と、抜きの付いたブレーキ B'（摩擦ブレーキだけ）を比べる."""
    res = {}
    Tu = json.loads((OUT / "check.json").read_text())["T_u_coupled"]
    oB = simulate(make_params(1), Strategy("brake", level=0.5 * G), T=6.0)
    xB = oB["stop_x"][0]
    # B'：T_on = 0、T_off = 1.5 T_u、a_p を二分法で xB に合わせる
    lo, hi = 0.3, 1.2
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        o = simulate(make_params(1), Strategy("profile", a_p=mid * G, T_on=0.0, T_off=1.5 * Tu, use_motor=False), T=6.0)
        if not np.isfinite(o["stop_x"][0]) or o["stop_x"][0] < xB:
            hi = mid
        else:
            lo = mid
    o = simulate(make_params(1), Strategy("profile", a_p=lo * G, T_on=0.0, T_off=1.5 * Tu, use_motor=False), T=6.0)
    res = dict(T_u=Tu, B=summary(oB), Bp=summary(o), Bp_a_p_g=lo)
    save("h3", res)
    print(json.dumps(res, default=lambda v: np.asarray(v).tolist(), indent=0)[:3000])


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def d_opt():
    m = json.loads((OUT / "main.json").read_text())["D_opt"]
    if m is None:
        m = json.loads((OUT / "select2.json").read_text())["D_opt"]
    return Strategy("profile", a_p=m["a_p"] * G, T_on=m["T_on"], T_off=m["T_off"]), m


def confirm():
    st, m = d_opt()
    res = {"D_opt": m}
    bodies = sample_bodies(200, 138)
    S = {"D": st, "B": Strategy("brake", level=0.5 * G),
         "C": Strategy("profile", a_p=0.3 * G, T_on=0.5, T_off=0.5, blend=False), "A": Strategy("brake")}
    for k, s in S.items():
        o = simulate(dict(bodies), s, T=7.0)
        sm = summary(o)
        sm["feasible"] = feasible(o)
        sm["boot_x"] = boot(o["stop_x"][~o["tipped"]])
        sm["boot_sway"] = boot(o["sway"][~o["tipped"]])
        res[k] = sm
        print(k, "done")
    # 計算の誤差：名目の D_opt で刻み半分
    o1 = simulate(make_params(1), st, T=7.0); o2 = simulate(make_params(1), st, T=7.0, dt=2.5e-4)
    res["dt_D"] = dict(x=o1["stop_x"][0], x_half=o2["stop_x"][0], sway=o1["sway"][0], sway_half=o2["sway"][0],
                       resid=o1["resid"][0])
    res["nominal_D"] = summary(o1)
    res["low_A"] = summary(simulate(make_params(1, **LOW), Strategy("brake"), T=7.0))
    save("confirm", res)


def sysrun():
    st, m = d_opt()
    variants = {"nominal": ({}, "dry", {}), "wet": ({}, "wet", {}), "soil": ({}, "soil", {}),
                "sigma0.03": ({"sigma": 0.03}, "dry", {}), "sigma0.10": ({"sigma": 0.10}, "dry", {}),
                "crr0.03": ({"crr": 0.03}, "dry", {}), "v0_2": ({"v0": 2.0}, "dry", {}), "v0_4": ({"v0": 4.0}, "dry", {}),
                "Ks70k": ({"K_s": 70000.0}, "dry", {}),
                "mass_est+20": ({}, "dry", {"nominal": 1.2 * 110.0}), "mass_est-20": ({}, "dry", {"nominal": 0.8 * 110.0}),
                "Kv10": ({}, "dry", {"K_v": 10.0}), "Kv40": ({}, "dry", {"K_v": 40.0})}
    res = {}
    for name, (over, ground, extra) in variants.items():
        row = {}
        S = {"A": Strategy("brake"), "B": Strategy("brake", level=0.5 * G),
             "C": Strategy("profile", a_p=0.3 * G, T_on=0.5, T_off=0.5, blend=False),
             "D": Strategy("profile", a_p=m["a_p"] * G, T_on=m["T_on"], T_off=m["T_off"], K_v=extra.get("K_v", 20.0))}
        for k, s in S.items():
            o = simulate(make_params(1, ground, **over), s, T=8.0, nominal=extra.get("nominal"))
            sm = {kk: float(np.asarray(v)[0]) for kk, v in summary(o).items()}
            sm["feasible"] = bool(feasible(o)[0])
            row[k] = sm
        res[name] = row
        print(name, {k: (round(v["stop_x"], 3), round(v["sway"], 2), v["feasible"]) for k, v in row.items()})
    save("sys", res)


if __name__ == "__main__":
    {"check": check, "main": main, "h3": h3, "confirm": confirm, "sys": sysrun, "select2": select2}[sys.argv[1]]()
