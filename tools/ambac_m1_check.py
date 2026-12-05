"""ambac-py（import 名 ambac_py）の M1 の関門：切り出した推定の部品が、元のスクリプトとビット単位で同じ結果を出すかを確かめる.

  bangai02: 番外編 02 の合成データ n 回 × 4 通り（UKF / EKF × 白色 / AR(1)）で、
            sims/bangai02_uc_ukf.run_filter と ambac_py.models.pendulum.period_filter の出力（時間 sec を除く）が完全に一致するか
  field30 : 段階 30 の歩行を、推定器の種類ごとに 1 回ずつ回し、毎ステップの推定器の入力（c_kin、足圧中心、dt）を
            横取りして ambac_py.models.lipm の推定器にも渡し、出力（c, v）が毎ステップ完全に一致するか
  field36 : 段階 36 の関節の表（data/field36/table.json）で、余力の式 omega_c・theta_m、ストッパーの設計と力が
            sims/field36_beyond.py と完全に一致するか（速さ・遅れ・押し込み・速さの格子で）
  field04c: 段階 4 の kinematic fit（sims/field04c_kinfit.kinfit・sequential）と ambac_py.calib.kinematic_fit・sequential_fit が、
            同じ合成データで完全に一致するか（推定値・共分散・χ²・ndf）
実行: python tools/ambac_m1_check.py [bangai02|field30|field36|field04c|all] [--n 8] [--n-kinfit 3]
（ambac-py は pip install -e <ambac-py のクローン>、UC-AutoMaiL 0.4.1a3、MuJoCo 4.1.0）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sims"))


import ambac_py  # noqa: E402  ambac-py（このリポジトリの src/ambac とは別のパッケージ）
from ambac_py.models import lipm as L  # noqa: E402
from ambac_py.models import pendulum as PD  # noqa: E402


def check_bangai02(n):
    import bangai01_bar_imu as B
    import bangai02_uc_ukf as B2
    bad = []; cmp = 0
    for i in range(n):
        rng = np.random.default_rng([20261126, i])      # 番外編 02 の toy(i) と同じ合成データ
        phones, _ = B.synth_pendulum(rng, theta0_deg=rng.uniform(7, 13), tau2=rng.uniform(0.1, 0.6), gam=rng.uniform(0.001, 0.006),
                                     beta=rng.uniform(0.0, 0.03), source="ode")
        D, P = B.prepare_pendulum(*phones, B.default_config("pendulum"))
        sel = (D["t1"] >= P["t_a"]) & (D["t1"] <= P["t_b"])
        t, y = D["t1"][sel], D["w1"][sel]
        for method in ("ukf", "ekf"):
            for noise in ("white", "ar1"):
                a = B2.run_filter(t, y, P, method, noise)
                b = PD.period_filter(t, y, x0=P["x0"], static=P["static"], method=method, noise=noise)
                for k in a:
                    if k == "sec":
                        continue
                    cmp += 1
                    if a[k] != b[k] and not (np.isnan(a[k]) and np.isnan(b[k])):
                        bad.append((i, method, noise, k, a[k], b[k]))
        print(f"  toy {i}: done", flush=True)
    return dict(n_toys=n, n_compared=cmp, mismatches=bad)


def check_field30():
    import field21_walk as W
    import field30_uc_automail as F30
    cases = [("lipm", {}), ("uc_ekf_lin", {}), ("uc_ukf_lin", {}), ("uc_ekf_aug", {"om_scale": F30.OM_OFF}),
             ("uc_ukf_aug", {"om_scale": F30.OM_OFF})]
    out = []
    for typ, extra in cases:
        est = {"type": typ, **F30.BASE, **extra}
        rec = {"n": 0, "bad": 0, "maxdiff": 0.0}
        orig_step = F30.UCEstimator.step

        def step(self, d, feet, support, dt, _rec=rec):
            # 入力を横取りする（c_kin と cop は乱数を使うので、元の呼び出しの値をそのまま記録する）
            seen = {}
            ck_f, cop_f = self.c_kin, self.cop

            def c_kin(*a, **k):
                r = ck_f(*a, **k); seen["ck"] = r[0].copy(); return r

            def cop(*a, **k):
                r = cop_f(*a, **k); seen["p"] = None if r is None else r.copy(); return r
            self.c_kin, self.cop = c_kin, cop
            try:
                c, v = orig_step(self, d, feet, support, dt)
            finally:
                del self.c_kin, self.cop
            if not hasattr(self, "_ambac"):
                cf = self.cfg; t = cf.get("type", "lipm")
                if t == "lipm":
                    self._ambac = L.LipmKF(self.om, sw=cf.get("sw", 1.0), sr=cf.get("sr", 0.005))
                else:
                    self._ambac = L.LipmUC(self.om, method=t[3:6], aug=t.endswith("_aug"), sw=cf.get("sw", 1.0),
                                           sr=cf.get("sr", 0.005), sw_w=cf.get("sw_w", 0.05), w_sd=cf.get("w_sd", 0.3))
            c2, v2 = self._ambac.step(seen["ck"], seen.get("p"), dt)
            _rec["n"] += 1
            if not (np.array_equal(c, c2) and np.array_equal(v, v2)):
                _rec["bad"] += 1
                _rec["maxdiff"] = max(_rec["maxdiff"], float(np.max(np.abs(np.r_[c - c2, v - v2]))))
            return c, v

        F30.UCEstimator.step = step
        t0 = time.time()
        try:
            r = F30.run(({"L": 0.35, "T_step": 0.8}, est, None))
        finally:
            F30.UCEstimator.step = orig_step
        out.append(dict(type=typ, extra=extra, steps=rec["n"], mismatched_steps=rec["bad"], max_abs_diff=rec["maxdiff"],
                        walk_ok=bool(r.get("ok")), sec=round(time.time() - t0, 1)))
        print(f"  {typ}{extra}: {rec['n']} steps, mismatched {rec['bad']}, walk ok={r.get('ok')}", flush=True)
    return out


def check_field36():
    import field36_beyond as F36
    from ambac_py import limits as LM
    js = json.load(open(ROOT / "data" / "field36" / "table.json"))["joints"]
    n = 0; bad = []
    for k, v in js.items():
        I, tau = v["I"], v["tau"]
        for s in (F36.S_REF, np.radians(10.0), np.radians(35.0)):
            a, b = F36.omega_c(I, tau, s), LM.omega_c(I, tau, s); n += 1
            if a != b:
                bad.append((k, "omega_c", s, a, b))
        wc = F36.omega_c(I, tau)
        for td in F36.TDS:
            for f in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                w = f * wc
                a, b = F36.theta_m(w, I, tau, td), LM.theta_m(w, I, tau, td); n += 1
                if a != b:
                    bad.append((k, "theta_m", w, td, a, b))
        for kind in F36.KINDS:
            pa = F36.stopper_params(kind, I, tau); st = LM.Stopper(kind, I, tau, F36.S_REF); n += 1
            if pa != st.params:
                bad.append((k, kind, "params", pa, st.params))
            for q in np.linspace(-0.05, 2 * F36.S_REF, 41):
                for vv in (-3.0, 0.0, 0.5 * wc, 2 * wc):
                    # 元の run_impact の中の式（ts）をそのまま書き写したもの
                    p = pa; ts = 0.0
                    if kind != "hard" and q > 0:
                        if kind == "fuse":
                            ts = -p["tf"] if vv > 0 else 0.0
                        elif kind == "lin":
                            ts = -p["k"] * q
                        elif kind == "quad":
                            ts = -p["k"] * q * q
                        elif kind == "lig35":
                            ts = -(p["k"] * q * q + p["c"] * max(vv, 0.0))
                    n += 1
                    if ts != st.torque(q, vv):
                        bad.append((k, kind, float(q), vv, ts, st.torque(q, vv)))
    print(f"  比べた値 {n}、不一致 {len(bad)}")
    return dict(n_compared=n, mismatches=bad[:20], n_mismatch=len(bad))


def check_field04c(n_trials):
    import field04_calibration as F
    import field04b_error_budget as E
    import field04c_kinfit as K
    from ambac_py.calib import kinematic_fit, sequential_fit
    dt = 1 / F.FS
    kw = dict(constraint=lambda Q, th, d: (d["gyro"][1:-1] - th[3] - K.model_rate(Q, th[:3], dt)) / K.SW,
              constraint_pattern=lambda n: [[2 * (i + s) + c for s in (-1, 0, 1) for c in range(2)] for i in range(1, n - 1)],
              sigma_meas=K.SQ, bounds=([0.5, 1.0, 0.3, -0.05], [15, 40, 3.0, 0.05]), x_scale=[1, 1, 0.1, 0.01], meas_key="enc")
    out = []
    for i in range(n_trials):
        rng = np.random.default_rng([4242, i])         # field04c の job("rk4", i) と同じ合成データ
        p = F.NOMINAL * np.array([rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15), rng.uniform(0.9, 1.1)])
        raw = E.simulate(p, integ="RK4")
        bias = rng.uniform(-F.BIAS_MAX, F.BIAS_MAX)
        data = E.sensors(raw, rng, bias=bias)
        a = K.kinfit(data)
        b = kinematic_fit(data, x0=np.r_[F.NOMINAL, 0.0], **kw)
        same = bool(np.array_equal(a["x"], b["x"]) and np.array_equal(a["cov"], b["cov"]) and a["chi2"] == b["chi2"]
                    and a["ndf"] == b["ndf"] and a["nfev"] == b["nfev"])
        row = dict(trial=i, batch_identical=same, max_abs_dx=float(np.max(np.abs(a["x"] - b["x"]))), chi2=a["chi2"], ndf=a["ndf"])
        if i == 0:
            sa = K.sequential(data); sb = sequential_fit(data, x0=np.r_[F.NOMINAL, 0.0], **kw)
            row["sequential_identical"] = all(np.array_equal(u["x"], v["x"]) and np.array_equal(u["cov"], v["cov"]) and u["chi2"] == v["chi2"]
                                              for u, v in zip(sa, sb))
            row["n_loops"] = len(sa)
        out.append(row)
        print(f"  trial {i}: batch identical={same}" + (f", sequential identical={row['sequential_identical']}" if i == 0 else ""), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", nargs="?", default="all"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--n-kinfit", type=int, default=3)
    a = ap.parse_args()
    import mujoco
    import uc_automail as UC
    res = dict(ambac_py=ambac_py.__version__, uc_automail=UC.__version__, mujoco=mujoco.__version__, numpy=np.__version__)
    if a.what in ("bangai02", "all"):
        print("=== 番外編 02 ==="); res["bangai02"] = check_bangai02(a.n)
        print(f"  比べた値 {res['bangai02']['n_compared']}、不一致 {len(res['bangai02']['mismatches'])}")
    if a.what in ("field30", "all"):
        print("=== 段階 30 ==="); res["field30"] = check_field30()
    if a.what in ("field36", "all"):
        print("=== 段階 36 ==="); res["field36"] = check_field36()
    if a.what in ("field04c", "all"):
        print("=== 段階 4（kinematic fit） ==="); res["field04c"] = check_field04c(a.n_kinfit)
    out = ROOT / "data" / "ambac_m1_check.json"
    if a.what != "all" and out.exists():      # 一部だけ回したときは、前の結果に足す
        old = json.load(open(out)); old.update(res); res = old
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False, default=float)
    print(f"→ {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
