"""段階 39：ブレーキ中の腰（docs/38）。段階 38 の戦車型（sims/field38_tank_brake.py）に腰のサーボを足す.

  python sims/field39_tank_waist.py check    # 事前に見ること（名目の体、数条件）
  python sims/field39_tank_waist.py main     # 腰 4 通り × 減速の形 297 通り × 訓練の体 20（種 39）、それぞれの最良
  python sims/field39_tank_waist.py confirm  # 新しい体 200（種 139）で最良を確認、刻み半分
  python sims/field39_tank_waist.py sys      # 系統（記述だけ）
結果は data/field39/*.json。
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from common import DATA
from ambac.tank_brake import G, Strategy, Waist, make_params, sample_bodies, simulate

OUT = DATA / "field39"
OUT.mkdir(exist_ok=True)
LIM = dict(tw=120.0, sway=2.0, cop=0.9, skid=0.05)
WAISTS = {
    "W0": None,                                                   # 受け身（段階 38）
    "W1": dict(K_a=2000.0, C_a=130.0, kappa=0.0, lead=0.0),       # 固めるだけ
    "W2": dict(K_a=2000.0, C_a=130.0, kappa=1.0, lead=0.0),       # 後ろへ傾ける（振り子のつり合いの角）
    "W2L": dict(K_a=2000.0, C_a=130.0, kappa=1.0, lead=0.15),     # 0.15 s 先回りして傾ける
}
GRID = dict(a_p=np.round(np.arange(0.2, 1.001, 0.1), 3), T_on=np.array([0.0, 0.15, 0.3]),
            T_off=np.round(np.arange(0.0, 1.501, 0.15), 3))
KEYS = ("stop_x", "sway", "tw_max", "cop_max", "slip_max", "s_max_dur", "tipped", "E_regen", "E_brake", "E_slip",
        "E_susp", "E_waist", "W_waist_pos", "W_waist_neg", "T_sat", "resid", "ph_max", "th_min")


def wobj(name, **over):
    w = WAISTS[name]
    if w is None:
        return None
    kw = dict(w); kw.update(over)
    return Waist(**kw)


def save(name, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))
    (OUT / f"{name}.json").write_text(json.dumps(obj, default=conv, ensure_ascii=False, indent=1))


def hard_ok(o, wname):
    ok = (~np.asarray(o["tipped"], bool)) & np.isfinite(o["stop_x"]) & (o["cop_max"] <= LIM["cop"]) \
        & (o["s_max_dur"] < LIM["skid"])
    if wname == "W0":                       # 受け身の腰は 120 Nm を超えたら過負荷。サーボは上限で切られる
        ok &= o["tw_max"] <= LIM["tw"]
    return ok


def sway_ok(o):
    return np.nan_to_num(o["sway"], nan=99) <= LIM["sway"]


def grid_points():
    A, B, C = np.meshgrid(GRID["a_p"], GRID["T_on"], GRID["T_off"], indexing="ij")
    return A.ravel(), B.ravel(), C.ravel()


def run_many(bodies, a, t1, t2, wname, T=7.0, nominal=None, **wover):
    """候補 (a, t1, t2) × 体 を一度に。返り値は [候補][体]."""
    nb, nc = bodies["n"], len(a)
    p = {k: (np.tile(v, nc) if isinstance(v, np.ndarray) else v) for k, v in bodies.items()}
    p["n"] = nb * nc
    st = Strategy("profile", a_p=np.repeat(a, nb) * G, T_on=np.repeat(t1, nb), T_off=np.repeat(t2, nb),
                  waist=wobj(wname, **wover))
    o = simulate(p, st, T=T, light=True, nominal=nominal)
    return {k: np.asarray(o[k]).reshape(nc, nb) for k in KEYS}


def check():
    res = {}
    for prof in [(0.35, 0.0, 1.05), (0.6, 0.15, 0.6), (0.9, 0.15, 0.45)]:
        for w in WAISTS:
            o = run_many(make_params(1), np.array([prof[0]]), np.array([prof[1]]), np.array([prof[2]]), w)
            res[f"{prof}_{w}"] = {k: float(v[0, 0]) for k, v in o.items()}
    save("check", res)
    for k, v in res.items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items() if kk in ("stop_x", "sway", "cop_max", "tipped", "T_sat")})


def main():
    a, t1, t2 = grid_points()
    bodies = sample_bodies(20, 39)
    res = {"grid": {k: v.tolist() for k, v in GRID.items()}, "limits": LIM}
    t0 = time.time()
    for w in WAISTS:
        parts = []
        for c0 in range(0, len(a), 99):
            sl = slice(c0, c0 + 99)
            parts.append(run_many(bodies, a[sl], t1[sl], t2[sl], w))
            print(w, c0, round(time.time() - t0), flush=True)
        o = {k: np.concatenate([p_[k] for p_ in parts], 0) for k in KEYS}
        hk = hard_ok(o, w); sk = sway_ok(o)
        passc = (hk.mean(1) == 1.0) & (sk.mean(1) >= 0.95)
        mx = np.nanmean(np.where(np.isfinite(o["stop_x"]), o["stop_x"], np.nan), 1)
        best = int(np.argmin(np.where(passc, mx, np.inf))) if passc.any() else None
        res[w] = dict(a_p=a, T_on=t1, T_off=t2, pass_c=passc, mean_x=mx, hard_rate=hk.mean(1), sway_rate=sk.mean(1),
                      mean_sway=np.nanmean(o["sway"], 1), mean_cop=o["cop_max"].mean(1), tip_rate=o["tipped"].mean(1),
                      best=None if best is None else dict(a_p=a[best], T_on=t1[best], T_off=t2[best], mean_x=mx[best]))
        print(w, "best", res[w]["best"], "pass", passc.sum(), flush=True)
    save("main", res)


def best_of(m, w):
    b = m[w]["best"]
    return (b["a_p"], b["T_on"], b["T_off"])


def confirm():
    m = json.loads((OUT / "main.json").read_text())
    w2s = min(("W2", "W2L"), key=lambda w: m[w]["best"]["mean_x"] if m[w]["best"] else np.inf)
    bodies = sample_bodies(200, 139)
    res = {"W2star": w2s}
    for w in ("W0", "W1", w2s):
        if m[w]["best"] is None:
            continue
        pr = best_of(m, w)
        o = run_many(bodies, np.array([pr[0]]), np.array([pr[1]]), np.array([pr[2]]), w)
        o = {k: v[0] for k, v in o.items()}
        o["hard"] = hard_ok(o, w); o["sway_ok"] = sway_ok(o); o["profile"] = pr
        res[w] = o
        print(w, pr, "x", np.nanmean(o["stop_x"]), "hard", o["hard"].mean(), "sway", o["sway_ok"].mean(), flush=True)
    # 段階 38 の D（受け身）も同じ体で
    o = run_many(bodies, np.array([0.35]), np.array([0.0]), np.array([1.05]), "W0")
    res["D38"] = {k: v[0] for k, v in o.items()}
    # 計算の誤差：W2* の名目で刻み半分
    pr = best_of(m, w2s)
    st = Strategy("profile", a_p=pr[0] * G, T_on=pr[1], T_off=pr[2], waist=wobj(w2s))
    o1 = simulate(make_params(1), st, T=7.0); o2 = simulate(make_params(1), st, T=7.0, dt=2.5e-4)
    res["dt"] = dict(x=o1["stop_x"][0], x_half=o2["stop_x"][0], sway=o1["sway"][0], sway_half=o2["sway"][0],
                     resid=o1["resid"][0])
    save("confirm", res)


def sysrun():
    m = json.loads((OUT / "main.json").read_text())
    c = json.loads((OUT / "confirm.json").read_text())
    w2s = c["W2star"]; pr = best_of(m, w2s); pr0 = best_of(m, "W0")
    V = {"nominal": ({}, "dry", {}, {}), "K_a1000": ({}, "dry", {}, dict(K_a=1000.0, C_a=92.0)),
         "K_a4000": ({}, "dry", {}, dict(K_a=4000.0, C_a=184.0)), "tau80": ({}, "dry", {}, dict(tau_max=80.0)),
         "tau200": ({}, "dry", {}, dict(tau_max=200.0)), "phi15": ({}, "dry", {}, dict(phi_max=np.radians(15))),
         "phi35": ({}, "dry", {}, dict(phi_max=np.radians(35))), "wet": ({}, "wet", {}, {}), "soil": ({}, "soil", {}, {}),
         "mass+20": ({}, "dry", {"nominal": 132.0}, {}), "mass-20": ({}, "dry", {"nominal": 88.0}, {}),
         "v0_2": ({"v0": 2.0}, "dry", {}, {}), "v0_4": ({"v0": 4.0}, "dry", {}, {})}
    res = {}
    for name, (over, ground, ex, wover) in V.items():
        row = {}
        for w, pp in ((w2s, pr), ("W0", pr0)):
            if w == "W0" and wover:
                continue
            o = run_many(make_params(1, ground, **over), np.array([pp[0]]), np.array([pp[1]]), np.array([pp[2]]), w,
                         T=8.0, nominal=ex.get("nominal"), **(wover if w != "W0" else {}))
            o = {k: float(v[0, 0]) for k, v in o.items()}
            o["hard"] = bool(hard_ok({k: np.array([v]) for k, v in o.items()}, w)[0])
            o["sway_ok"] = o["sway"] <= LIM["sway"]
            row[w] = o
        res[name] = row
        print(name, {k: (round(v["stop_x"], 3), round(v["sway"], 2), v["hard"], v["sway_ok"]) for k, v in row.items()},
              flush=True)
    save("sys", res)


if __name__ == "__main__":
    {"check": check, "main": main, "confirm": confirm, "sys": sysrun}[sys.argv[1]]()
