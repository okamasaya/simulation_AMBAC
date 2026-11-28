"""番外編 09: 感覚の誤差と遅れがあるとき、最後の微調整はいつ決めるのがよいか（事前登録のブラインド検証、docs/23）.

番外編 07（docs/20）の S1（最後の微調整、桑田型）は「状態が完全に分かる」上限だった。ここでは選手の感覚に
誤差（ばらつき・偏り）と遅れを入れ、判断の時刻 t_c を 0〜0.55 s で振って、成功率が一番高い時刻を探す。
腕と肩の制約（番外編 04・08）は「この 3A ですでに出している力を超えない」（相対の力の決まり）で入れる。

外乱: 番外編 07 と同じ（強: δL σ 2.0、δt σ 0.02 s、傾き σ 6°。乱数の種 11 で同じ組）。
感覚（観測の時間 τ = max(0, t_c − d_s) の分だけ情報がたまる。事前分布 = 外乱の分布）
  回転の速さ ω の知覚 → L̂:  0.1 s あたり相対 σ_ω = 10 % × k、知覚の偏り b（ω を (1+b) 倍に感じる）
  滞空時間 T̂:             0.1 s あたり σ_T = 20 ms × k
  傾きのベクトル（2 成分）: 0.1 s あたり 1 成分 σ_θ = 3° × k
  ベイズの更新: w = σp² / (σp² + σm²·0.1/τ)、推定 = 事前の平均 + w·(観測 − 事前の平均)
遅れ: ループの遅れ D = d_s（感覚）+ d_m（運動）。主は d_s = d_m = D/2
判断: t_c で、体の中のモデル（準静的、番外編 06・07）で開く時刻 t_o を選ぶ。
  t_o ∈ [max(t_c + d_m, 0.15), T̂ − T_open − σ_T,post]（σ_T,post: 着氷の時刻の安全の余裕）
  t_c + d_m ≥ 0.58（いつもの開く時刻）なら、もう開き始めているので判断は効かない（S0 と同じ）
腕（B のみ）: 片腕の非対称 a ∈ {0.25, 0.5}（a ≥ 0.75 は相対の力の決まりを超える。check で確認）を t_a = t_c + d_m から。
  選び方は「体の中の MuJoCo」（推定した L̂・T̂・傾きで試す）+ 開く時刻の線形の補正。番外編 07 の S3 の、感覚あり版
判定（番外編 07 と同じ + 1 つ）: |N − 3.43| < 0.25、着氷の傾き < 10°、腕が開ききる（開く動きの進み ≥ 0.9）

使い方: python bangai09_sense_delay.py [check|run A_strong|A_main|A_seed12|B_k1|summary|posthoc|figure]
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import bangai03_axel_arms as A
import bangai07_robust as R
from common import DATA, ROOT

OUT = ROOT / "figures" / "field"
DDIR = DATA / "bangai09"
N_TGT, ROT_TOL, TILT_TOL = R.N_TGT, R.ROT_TOL, R.TILT_TOL
T_OPEN = R.T_OPEN_TR             # 0.10 s（これより速く開くと相対の力の決まりを超える。check）
T_NOM_OPEN = A.T_AIR_NOM - R.LEAD    # いつもの開く時刻 0.58 s
T_MIN = R.T_TR + 0.05            # 締め終わってから
OPEN_DONE = 0.9                  # 着氷で開く動きの進み ≥ 0.9 なら「開ききった」
TC = np.round(np.arange(0.0, 0.551, 0.05), 3)
DS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
KS = (0.25, 0.5, 1.0, 2.0)
SIG = dict(w=0.10, T=0.020, th=3.0)   # k = 1、0.1 s あたり
ASYM_A = (0.25, 0.5)
N_TRIAL = 200

# 実行の単位（グループ）。各条件 = (名前, dict)。条件は t_c × D の格子（var で一部だけ変える）
BASE = dict(level="strong", k=1.0, bias=0.0, split=0.5, margin=1.0, seed=11, nseed=101, asym=False)


def groups():
    """グループ = 同じ外乱の組（A は開く時刻だけなので、試行ごとの「本当の結果の表」を共有できる）."""
    G = {}
    G["A_strong"] = [dict(BASE, k=k, D=D) for k in KS for D in DS] + \
        [dict(BASE, D=0.10, **v) for v in (dict(bias=+0.03), dict(bias=-0.03), dict(split=1.0), dict(split=0.0),
                                           dict(margin=0.0), dict(margin=2.0))]
    G["A_main"] = [dict(BASE, level="main", D=D) for D in DS]
    G["A_seed12"] = [dict(BASE, D=D, seed=12, nseed=102) for D in DS]
    G["B_k1"] = [dict(BASE, asym=True, D=D) for D in (0.0, 0.10, 0.20)]
    return G


def cname(c):
    s = f"{c['level']}_k{c['k']:g}_D{int(round(c['D'] * 1e3))}"
    for key, dv in (("bias", 0.0), ("split", 0.5), ("margin", 1.0), ("seed", 11)):
        if c[key] != dv:
            s += f"_{key}{c[key]:g}"
    return s + ("_asym" if c["asym"] else "")


# ---------------------------------------------------------------- 体の中のモデル（準静的、ベクトル化）
def _S(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def qs_turns(L, t_air, t_o, dt=1e-3):
    t = np.arange(0, t_air + dt / 2, dt)
    lam = _S(t / R.T_TR) * (1 - _S((t - t_o) / T_OPEN))
    I = np.interp(lam, R.LAM, R.icurve())
    return float(np.trapezoid(L / I, t) / (2 * np.pi))


def choose_t_o(L, t_air, lo, hi):
    if hi < lo:
        hi = lo
    f = lambda x: qs_turns(L, t_air, x) - N_TGT
    if f(lo) >= 0:
        return lo
    if f(hi) <= 0:
        return hi
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- 感覚（ベイズの更新）
def post(prior_mu, prior_sd, x_meas_true, z, sd_unit, tau):
    """観測の時間 tau の観測（真値 + 誤差）で事前分布を更新. 返り値: (推定, 事後の SD)."""
    if tau <= 0:
        return prior_mu, prior_sd
    sm = sd_unit * np.sqrt(0.1 / tau)
    w = prior_sd**2 / (prior_sd**2 + sm**2)
    return prior_mu + w * (x_meas_true + sm * z - prior_mu), float(np.sqrt(w) * sm)


def estimates(tr, c, tc):
    lv = R.LEVELS[c["level"]]
    tau = max(0.0, tc - c["split"] * c["D"])
    k = c["k"]
    Lh, sdL = post(A.L_NOM, lv["sL"], tr["L"] * (1 + c["bias"]), tr["zL"], A.L_NOM * SIG["w"] * k, tau)
    Th, sdT = post(A.T_AIR_NOM, lv["sT"], tr["t_air"], tr["zT"], SIG["T"] * k, tau)
    v = np.array([tr["th"] * np.cos(tr["ph"]), tr["th"] * np.sin(tr["ph"])])
    sp = lv["sth"] / np.sqrt(2)
    vh = np.array([post(0.0, sp, v[j], tr["zth"][j], SIG["th"] * k, tau)[0] for j in range(2)])
    return dict(L=float(Lh), T=float(Th), sdT=sdT, th=float(np.hypot(*vh)), ph=float(np.arctan2(vh[1], vh[0])))


# ---------------------------------------------------------------- 1 回の試行（1 つの条件、すべての t_c）
def _fly(L, t_air, th, ph, t_o, asym=None):
    return R.fly(L, t_air, th, ph, t_o=t_o, asym=asym)


def decide(tr, c, tc, cache):
    """t_c での判断 → (t_o, asym, 推定)."""
    dm = (1 - c["split"]) * c["D"]
    if tc + dm >= T_NOM_OPEN:
        return T_NOM_OPEN, None, None
    e = estimates(tr, c, tc)
    lo = max(tc + dm, T_MIN)
    hi = e["T"] - T_OPEN - c["margin"] * e["sdT"]
    t_o = choose_t_o(e["L"], e["T"], lo, hi)
    if not c["asym"]:
        return t_o, None, e
    # 片腕: 体の中の MuJoCo で試す（推定した状態で）。開く時刻は準静的の傾きで線形に補正
    ta = max(tc + dm, T_MIN)
    h = 2e-3
    dNdt = (qs_turns(e["L"], e["T"], min(t_o + h, e["T"])) - qs_turns(e["L"], e["T"], t_o - h)) / (2 * h)
    m0 = _fly(e["L"], e["T"], e["th"], e["ph"], t_o)
    best = (m0["tilt"] / TILT_TOL + abs(m0["N"] - N_TGT) / ROT_TOL, t_o, None)
    for side in "LR":
        for a in ASYM_A:
            if ta + R.T_TR > t_o:
                continue
            mm = _fly(e["L"], e["T"], e["th"], e["ph"], t_o, (side, a, ta))
            t2 = float(np.clip(t_o - (mm["N"] - m0["N"]) / dNdt if dNdt != 0 else t_o, max(lo, ta + R.T_TR), max(hi, lo)))
            Npred = mm["N"] + dNdt * (t2 - t_o)
            cost = mm["tilt"] / TILT_TOL + abs(Npred - N_TGT) / ROT_TOL
            if cost < best[0]:
                best = (cost, t2, (side, a, ta))
    return best[1], best[2], e


TO_GRID = np.round(np.arange(0.15, 0.7001, 0.01), 3)   # 本当の結果の表（開く時刻 → N・傾き、3 次スプライン）


def truth_table(tr):
    from scipy.interpolate import CubicSpline
    f = [_fly(tr["L"], tr["t_air"], tr["th"], tr["ph"], x) for x in TO_GRID]
    return CubicSpline(TO_GRID, [r["N"] for r in f]), CubicSpline(TO_GRID, [r["tilt"] for r in f])


def outcome(tr, t_o, asym, cache):
    """本当の飛行の結果. 片腕なしは表から（cache["table"]）、片腕ありは MuJoCo で直接."""
    key = (round(t_o, 9), None if asym is None else tuple(asym))
    if key not in cache:
        prog = float(_S((tr["t_air"] - t_o) / T_OPEN))
        if asym is None and cache.get("table") is not None and TO_GRID[0] <= t_o <= TO_GRID[-1]:
            cN, cT = cache["table"]
            cache[key] = dict(N=float(cN(t_o)), tilt=float(cT(t_o)), open=prog)
        else:
            r = _fly(tr["L"], tr["t_air"], tr["th"], tr["ph"], t_o, asym)
            cache[key] = dict(N=r["N"], tilt=r["tilt"], open=prog)
    return cache[key]


def trial_all(args):
    tr, conds = args
    cache = {"table": truth_table(tr) if not any(c["asym"] for c in conds) else None}
    out = {}
    s0 = outcome(tr, T_NOM_OPEN, None, cache)
    out["S0"] = dict(s0, t_o=T_NOM_OPEN)
    for c in conds:
        rows = []
        for tc in TC:
            t_o, asym, e = decide(tr, c, float(tc), cache)
            r = outcome(tr, t_o, asym, cache)
            rows.append(dict(r, t_o=t_o, asym=None if asym is None else list(asym),
                             Lh=None if e is None else e["L"], Th=None if e is None else e["T"]))
        out[cname(c)] = rows
    return out


def draw(level, seed, nseed, n=N_TRIAL):
    cfg = R.LEVELS[level]
    rng = np.random.default_rng(seed)          # 番外編 07 と同じ順（同じ外乱の組）
    L = A.L_NOM + cfg["sL"] * rng.standard_normal(n)
    ta = A.T_AIR_NOM + cfg["sT"] * rng.standard_normal(n)
    th = np.abs(cfg["sth"] * rng.standard_normal(n))
    ph = rng.uniform(0, 2 * np.pi, n)
    z = np.random.default_rng(nseed).standard_normal((n, 4))   # 感覚の誤差（条件の間で共通）
    return [dict(i=i, L=float(L[i]), t_air=float(ta[i]), th=float(th[i]), ph=float(ph[i]),
                 zL=float(z[i, 0]), zT=float(z[i, 1]), zth=[float(z[i, 2]), float(z[i, 3])]) for i in range(n)]


def run(group, n=N_TRIAL):
    DDIR.mkdir(parents=True, exist_ok=True)
    conds = groups()[group]
    # 外乱の組ごとに分けて回す
    keys = sorted({(c["level"], c["seed"], c["nseed"]) for c in conds})
    res = {}
    t0 = time.time()
    for key in keys:
        cs = [c for c in conds if (c["level"], c["seed"], c["nseed"]) == key]
        trials = draw(*key, n=n)
        with Pool(4) as p:
            rows = []
            for j, r in enumerate(p.imap(trial_all, [(tr, cs) for tr in trials], chunksize=1)):
                rows.append(r)
                if (j + 1) % 20 == 0:
                    print(f"{group} {key} {j + 1}/{n}  {time.time() - t0:.0f} s", flush=True)
        for c in cs:
            res[cname(c)] = dict(cond=c, rows=[r[cname(c)] for r in rows])
        res[f"S0_{key[0]}_{key[1]}"] = dict(trials=trials, rows=[r["S0"] for r in rows])
        json.dump(res, open(DDIR / f"{group}.json", "w"))   # 途中経過（外乱の組ごと）
    print(f"{group} 完了 {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- 判定
def ok_arr(rows, tol=TILT_TOL, open_done=OPEN_DONE):
    N = np.array([r["N"] for r in rows]); tl = np.array([r["tilt"] for r in rows]); op = np.array([r["open"] for r in rows])
    return (np.abs(N - N_TGT) < ROT_TOL) & (tl < tol) & (op >= open_done)


def load_all():
    D = {}
    for f in sorted(DDIR.glob("[AB]_*.json")):     # 計算の結果だけ（summary・check・事後の解析は除く）
        D.update(json.load(open(f)))
    return D


def curve(entry, **kw):
    """成功の行列 (n 試行 × t_c)."""
    rows = entry["rows"]
    return np.array([ok_arr([rw[j] for rw in rows], **kw) for j in range(len(TC))]).T


def boot_opt(M, nb=2000, seed=5):
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    opt = []
    for _ in range(nb):
        idx = rng.integers(0, n, n)
        p = M[idx].mean(0)
        opt.append(TC[np.flatnonzero(p == p.max())].mean())     # 同点は平均
    return np.array(opt)


def summary():
    D = load_all()
    out = {}
    for name, e in D.items():
        if name.startswith("S0_"):
            continue
        c = e["cond"]
        M = curve(e)
        s0 = ok_arr(D[f"S0_{c['level']}_{c['seed']}"]["rows"])
        p = M.mean(0)
        j = int(np.argmax(p))
        bo = boot_opt(M)
        # 対応のある差（最良の t_c − S0、最良 − 両端）の SE
        def dse(a, b):
            d = a.astype(float) - b.astype(float)
            return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        Nbest = np.array([rw[j]["N"] for rw in e["rows"]])
        out[name] = dict(cond=c, p=p.tolist(), se=np.sqrt(p * (1 - p) / M.shape[0]).tolist(), tc_best=float(TC[j]),
                         p_best=float(p[j]), p_S0=float(s0.mean()), gain=dse(M[:, j], s0),
                         vs_first=dse(M[:, j], M[:, 0]), vs_last=dse(M[:, j], M[:, -1]),
                         boot_med=float(np.median(bo)), boot_lo=float(np.percentile(bo, 16)), boot_hi=float(np.percentile(bo, 84)),
                         dN_mean_best=float((Nbest - N_TGT).mean()), dN_sd_best=float((Nbest - N_TGT).std(ddof=1)),
                         p_tilt5=curve(e, tol=5.0).mean(0).tolist(), p_tilt15=curve(e, tol=15.0).mean(0).tolist(),
                         p_open_full=curve(e, open_done=1.0 - 1e-9).mean(0).tolist(), p_open_none=curve(e, open_done=-1).mean(0).tolist(),
                         fail_open=float(np.mean([rw[j]["open"] < OPEN_DONE for rw in e["rows"]])))
        o = out[name]
        print(f"{name:34s} 最良 t_c {o['tc_best']:.2f}（boot {o['boot_med']:.2f} [{o['boot_lo']:.2f}, {o['boot_hi']:.2f}]）"
              f" 成功 {o['p_best'] * 100:.1f}%  S0 {o['p_S0'] * 100:.1f}%  差 {o['gain'][0] * 100:+.1f} ± {o['gain'][1] * 100:.1f}"
              f"  ΔN {o['dN_mean_best']:+.3f} ± {o['dN_sd_best']:.3f}")
    json.dump(out, open(DDIR / "summary.json", "w"), indent=1)
    return out


# ---------------------------------------------------------------- 計算の確認（回す前）
def check():
    sk = R.skater()
    out = {}
    # 1. 腕の動きの力（相対の力の決まり）: いつもの 3A の最大（肩のトルクの大きさ・肘）を超えないか
    def tq(plan):
        rr = sk.fly(None, A.L_NOM, A.T_AIR_NOM, dt=2e-3, plan=plan, tau_samples=True)
        ta = rr["tau_all"]
        sh = np.maximum(np.linalg.norm(ta[:, :3], axis=1), np.linalg.norm(ta[:, 4:7], axis=1))
        return dict(sh=float(sh.max()), el=float(np.abs(ta[:, [3, 7]]).max()), N=rr["turns"], tilt=rr["tilt_land"])
    ref = tq(R.make_plan(sk))
    out["effort_ref"] = ref
    acts = {}
    for To in (0.06, 0.08, 0.10, 0.12):
        R.T_OPEN_TR = To
        acts[f"open_{To:g}"] = tq(R.make_plan(sk, 1.0, A.T_AIR_NOM - 0.12))
    R.T_OPEN_TR = T_OPEN
    for a in (0.25, 0.5, 0.75, 1.0):
        acts[f"asym_{a:g}"] = tq(R.make_plan(sk, 1.0, None, asym=("L", a, 0.25)))
    for k, v in acts.items():
        v["ok"] = bool(v["sh"] <= ref["sh"] * 1.001 and v["el"] <= ref["el"] * 1.001)
    out["effort"] = acts
    # 2. 準静的の速さと、番外編 07 の choose_t_o と同じになるか
    t0 = time.time()
    a = choose_t_o(33.5, 0.70, 0.35, 0.60)
    out["qs_time_ms"] = (time.time() - t0) * 1e3
    out["qs_vs_b07"] = [a, R.choose_t_o(33.5, 0.70)]
    # 3. 感覚の推定の事後の SD（k = 1、強）: τ ごと
    out["post_sd"] = {f"{tau:g}": dict(L=post(A.L_NOM, 2.0, A.L_NOM, 0, A.L_NOM * SIG["w"], tau)[1],
                                       T=post(A.T_AIR_NOM, 0.02, A.T_AIR_NOM, 0, SIG["T"], tau)[1])
                      for tau in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)}
    # 4. S0 が番外編 07 の強の S0 と同じ組か（最初の 5 試行）
    tr = draw("strong", 11, 101, n=5)
    b07 = json.load(open(DATA / "bangai07_strong.json"))["trials"][:5] if (DATA / "bangai07_strong.json").exists() else None
    out["same_draw"] = None if b07 is None else bool(all(abs(t["L"] - b["L"]) < 1e-12 for t, b in zip(tr, b07)))
    # 5. 1 試行の時間（A: 1 条件 = 12 の t_c、B: 片腕あり）
    c = dict(BASE, D=0.10)
    t0 = time.time(); trial_all((tr[0], [c])); out["trial_A_s"] = time.time() - t0
    # 表（スプライン）と直接の飛行の差
    cN, cT = truth_table(tr[1])
    xs = np.random.default_rng(0).uniform(0.16, 0.69, 10)
    dd = [_fly(tr[1]["L"], tr[1]["t_air"], tr[1]["th"], tr[1]["ph"], x) for x in xs]
    out["table_err"] = dict(N=float(max(abs(cN(x) - r["N"]) for x, r in zip(xs, dd))),
                            tilt=float(max(abs(cT(x) - r["tilt"]) for x, r in zip(xs, dd))))
    t0 = time.time(); trial_all((tr[0], [dict(c, asym=True)])); out["trial_B_s"] = time.time() - t0
    print(json.dumps(out, indent=1, ensure_ascii=False))
    DDIR.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(DDIR / "check.json", "w"), indent=1)


def posthoc():
    """事後の解析（事前登録にない、docs/23 の 23.7）: 最良の t_c と対応のある差で 2 SE 以内の t_c の幅（良い時刻の窓）と、t_c* と D のスピアマンの ρ."""
    from scipy.stats import spearmanr
    D = load_all()
    S = json.load(open(DDIR / "summary.json"))
    out = {}
    for k in KS:
        meds = []
        for d in DS:
            n = f"strong_k{k:g}_D{int(round(d * 1e3))}"
            M = curve(D[n])
            j = int(np.argmax(M.mean(0)))
            win = []
            for i in range(len(TC)):
                dd = M[:, j].astype(float) - M[:, i]
                se = dd.std(ddof=1) / np.sqrt(len(dd))
                if dd.mean() <= 2 * se:
                    win.append(float(TC[i]))
            out[n] = dict(window=[min(win), max(win)])
            meds.append(S[n]["boot_med"])
        out[f"k{k:g}_rho"] = float(spearmanr(DS, meds)[0])
    print(json.dumps(out, indent=1))
    json.dump(out, open(DDIR / "posthoc_window.json", "w"), indent=1)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    S = json.load(open(DDIR / "summary.json"))
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axs[0]
    for j, D in enumerate(DS):
        o = S[f"strong_k1_D{int(round(D * 1e3))}"]
        ax.errorbar(TC, np.array(o["p"]) * 100, yerr=np.array(o["se"]) * 100 if D == 0.10 else None, color=plt.cm.viridis(j / (len(DS) - 1)),
                    marker="o", ms=3, capsize=2, label=f"遅れ {D * 1e3:.0f} ms")
    ax.axhline(S["strong_k1_D0"]["p_S0"] * 100, color="k", ls="--", label="S0 開ループ")
    ax.set_xlabel("判断の時刻 t_c [s]"); ax.set_ylabel("成功率 [%]"); ax.set_title("(a) 判断の時刻と遅れ（感覚 k = 1、強い外乱。誤差棒は 100 ms のみ）")
    ax.legend(fontsize=7)
    ax = axs[1]
    for j, k in enumerate(KS):
        g = [S[f"strong_k{k:g}_D{int(round(D * 1e3))}"]["gain"][0] * 100 for D in DS]
        e = [S[f"strong_k{k:g}_D{int(round(D * 1e3))}"]["gain"][1] * 100 for D in DS]
        ax.errorbar(np.array(DS) * 1e3, g, yerr=e, marker="o", capsize=2, label=f"感覚の誤差 k = {k:g}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("ループの遅れ D [ms]"); ax.set_ylabel("最良の t_c での成功率 − S0 [pt]")
    ax.set_title("(b) 微調整の得: 感覚の質と遅れ"); ax.legend(fontsize=7)
    ax = axs[2]
    for j, k in enumerate(KS):
        o = [S[f"strong_k{k:g}_D{int(round(D * 1e3))}"] for D in DS]
        med = np.array([x["boot_med"] for x in o]); lo = np.array([x["boot_lo"] for x in o]); hi = np.array([x["boot_hi"] for x in o])
        x = np.array(DS) * 1e3 + (j - 1.5) * 4
        ax.errorbar(x, med, yerr=[med - lo, hi - med], marker="o", capsize=2, label=f"k = {k:g}")
    ax.plot(np.array(DS) * 1e3, S["strong_k1_D0"]["boot_med"] - np.array(DS) / 2, "k:", label="t_c*(0) − D/2（H2 の予想）")
    W = DDIR / "posthoc_window.json"
    if W.exists():       # 事後の解析: 最良と 2 SE 以内で区別できない t_c の幅（k = 1）
        w = json.load(open(W))
        lo = [w[f"strong_k1_D{int(round(D * 1e3))}"]["window"][0] for D in DS]
        hi = [w[f"strong_k1_D{int(round(D * 1e3))}"]["window"][1] for D in DS]
        ax.fill_between(np.array(DS) * 1e3, lo, hi, color="C2", alpha=0.15, label="良い時刻の窓 k = 1（事後）")
    if "strong_k1_D100_asym" in S:
        ax = axs[0]
        o = S["strong_k1_D100_asym"]
        ax.plot(TC, np.array(o["p"]) * 100, "s--", color="C3", ms=3, label="遅れ 100 ms + 片腕（B）")
        ax.legend(fontsize=7)
        ax = axs[2]
        xs = [0, 100, 200]
        ax.plot(xs, [S[f"strong_k1_D{x}_asym"]["boot_med"] for x in xs], "s--", color="k", label="k = 1 + 片腕（B）")
    ax.set_xlabel("ループの遅れ D [ms]"); ax.set_ylabel("最良の判断の時刻 t_c* [s]（ブートストラップの中央値と 68%）")
    ax.set_title("(c) 最良の判断の時刻"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "bangai09_sense_delay.png", dpi=130)
    print("図 → figures/field/bangai09_sense_delay.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "run":
        run(sys.argv[2], *(int(x) for x in sys.argv[3:]))
    else:
        {"check": check, "summary": summary, "posthoc": posthoc, "figure": figure}[mode]()
