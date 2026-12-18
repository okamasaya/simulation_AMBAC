"""サンプルデータの「答え合わせ」用ベースライン（データが意図どおりの難しさかを確かめる）.

使い方: python sims/ucdata/baselines.py [--data data/uc_automail_samples] [--uc]
--uc を付けると UC-AutoMaiL（pip install --upgrade UC_AutoMaiL）でも確認する（数分）。
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def rms(x):
    return float(np.sqrt(np.nanmean(np.asarray(x, float) ** 2)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "uc_automail_samples"))
    ap.add_argument("--uc", action="store_true")
    a = ap.parse_args(argv)
    D = Path(a.data)
    out = []
    say = lambda s: (print(s), out.append(s))  # noqa: E731

    # ---- A2: 教師なし（scikit-learn の素朴な方法）
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import adjusted_rand_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler
    f = pd.read_csv(D / "ucA2_sensor_cycles.csv")
    lab = pd.read_csv(D / "ucA2_labels.csv")
    X = StandardScaler().fit_transform(f.drop(columns=["cycle_id", "task_id"]))
    ari = [adjusted_rand_score(lab.true_regime, KMeans(4, n_init=10, random_state=s).fit_predict(X)) for s in range(10)]
    say(f"A2 KMeans(k=4) ARI vs true_regime = {np.mean(ari):.3f} ± {np.std(ari):.3f} (10 seeds)")
    s = -IsolationForest(random_state=0).fit(X).score_samples(X)
    say(f"A2 IsolationForest ROC-AUC (all anomalies) = {roc_auc_score(lab.true_is_anomaly, s):.3f}")
    for t in ["collision", "encoder_spike", "current_stuck"]:
        m = (lab.true_anomaly_type == t) | (lab.true_is_anomaly == 0)
        say(f"   {t:14s} AUC = {roc_auc_score(lab.true_is_anomaly[m], s[m]):.3f} (n={int((lab.true_anomaly_type == t).sum())})")

    # ---- A3: 方策ごとの成績
    a3 = pd.read_csv(D / "ucA3_rl_transitions.csv")
    e = a3.groupby("episode_id").agg(pol=("policy", "first"), R=("reward", "sum"), out=("outcome", "last"))
    for pol, g in e.groupby("pol"):
        say(f"A3 {pol:13s} episodes={len(g):3d} return={g.R.mean():8.1f} ± {g.R.std():6.1f} success={np.mean(g.out == 'success'):.2f}")

    # ---- B1: 温度による熱変位補正（1 回目の運転で当てはめ、2 回目で評価）
    b1 = pd.read_csv(D / "ucB1_thermal_drift.csv")
    ok = b1.err_um.notna()
    t_split = b1.time_min[b1.phase == "idle"].min()
    tr, te = ok & (b1.time_min < t_split), ok & (b1.time_min > t_split)

    def A(d):
        return np.c_[np.ones(len(d)), d.temp_screw_nut_C, d.feed_mm_s, d.feed_mm_s * d.temp_screw_nut_C]
    w = np.linalg.lstsq(A(b1[tr]), b1.err_um[tr], rcond=None)[0]
    say(f"B1 run2 err RMS raw = {rms(b1.err_um[te]):.2f} um -> temperature-compensated = "
        f"{rms(b1.err_um[te] - A(b1[te]) @ w):.2f} um (noise floor 0.8 um)")

    # ---- B2: アブソリュートエンコーダ＋バックラッシ補正
    b2 = pd.read_csv(D / "ucB2_reciprocating_drift.csv")
    e_abs = b2.err_um - (b2.abs_enc_pos_mm - b2.cmd_pos_mm) * 1000
    bl = e_abs[b2.direction == -1].mean() - e_abs[b2.direction == 1].mean()
    say(f"B2 err RMS raw = {rms(b2.err_um):.1f} um, abs-encoder corrected = {rms(e_abs):.1f} um, "
        f"+ constant backlash ({bl:.1f} um) = {rms(e_abs + b2.direction * bl / 2):.1f} um "
        f"(stepouts={int(b2.true_stepout.sum())}, homings={int(b2.homing.sum())})")

    # ---- B3: 内部モデル（FK）と外部カメラ、どちらも真値からずれる
    b3 = pd.read_csv(D / "ucB3_external_sensor.csv")
    say(f"B3 |FK - true| RMS = {rms(np.hypot(b3.x_fk_mm - b3.true_x_mm, b3.y_fk_mm - b3.true_y_mm)):.2f} mm, "
        f"|camera - true| RMS = {rms(np.hypot(b3.x_cam_mm - b3.true_x_mm, b3.y_cam_mm - b3.true_y_mm)):.2f} mm, "
        f"camera NaN = {int(b3.x_cam_mm.isna().sum())}, laser rows = {int(b3.y_laser_mm.notna().sum())}")

    # ---- B4: Sim2Real の差
    b4 = pd.read_csv(D / "ucB4_sim2real.csv")
    say(f"B4 RMS(q_sim - q_real) = {rms(b4.err1_sim_minus_real):.4f}, {rms(b4.err2_sim_minus_real):.4f} rad "
        f"(trials={b4.trial.nunique()})")

    if a.uc:
        import uc_automail as u
        tmp = Path(tempfile.mkdtemp())
        a1 = pd.read_csv(D / "ucA1_imitation.csv")
        a1.drop(columns=["u1_next", "u2_next", "tau1_next", "tau2_next", "action_name", "phase"]).to_csv(tmp / "a1.csv", index=False)
        u.select_csv(str(tmp / "a1.csv"), "action_class", str(tmp / "o1"), bootstrap_repeats=200, group_column="episode_id")
        cv = pd.read_excel(tmp / "o1" / "report.xlsx", sheet_name="SL_CV_Mean")
        sd = pd.read_excel(tmp / "o1" / "report.xlsx", sheet_name="SL_CV_SD")
        for (_, r), (_, q) in zip(cv.iterrows(), sd.iterrows()):
            say(f"UC A1 select_csv {r.Model:20s} macro-F1 = {r.F1:.3f} ± {q.F1:.3f} (grouped CV by episode)")
        f.merge(lab).drop(columns=["cycle_id", "true_is_anomaly", "true_anomaly_type"]).to_csv(tmp / "a2.csv", index=False)
        u.repeat_clustering_csv(str(tmp / "a2.csv"), "true_regime", str(tmp / "o2"))
        ss = pd.read_excel(tmp / "o2" / "report.xlsx", sheet_name="UL_Seed_Summary")
        for _, r in ss[ss.Cluster == 4].iterrows():
            say(f"UC A2 repeat_clustering {r.Model:6s} k=4 Target ARI = {r['Target ARI_mean']:.3f} ± {r['Target ARI_std']:.3f}")
        st = []
        for _, g in a1.groupby("episode_id"):
            st += list(g.phase) + [None]
        fm = u.forecast_markov(st[:-1], horizons=(1, 3, 5))
        P = fm["fitted"]["probabilities"]
        say("UC A1 forecast_markov phase transition P (rows=from " + "/".join(fm["states"]) + "): "
            + "; ".join(" ".join(f"{x:.2f}" for x in row) for row in P))
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
