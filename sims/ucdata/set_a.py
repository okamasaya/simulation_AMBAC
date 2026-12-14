"""セット A: ロボット制御・物理シミュレーションのサンプルデータ（状態・行動・報酬）.

A1 教師あり（模倣学習）  ucA1_imitation.csv
A2 教師なし（潜在表現・異常検知・クラスタリング） ucA2_sensor_cycles.csv + ucA2_labels.csv（正解は別ファイル）
A3 強化学習（遷移ログ）  ucA3_rl_transitions.csv  ＋ 環境そのもの env.py（ArmReachEnv）

列名の約束: true_ で始まる列は「隠れた正解」。特徴量に使わず、答え合わせだけに使う。

使い方:
    python sims/ucdata/set_a.py --rows 1000 --seed 0 --out data/uc_automail_samples
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph  # noqa: E402
from env import OBS_NAMES, ArmReachEnv, u_to_discrete  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = {i: f"j1{'-0+'[i // 3]}_j2{'-0+'[i % 3]}" for i in range(9)}


# ---------------------------------------------------------------- A1
def make_a1(rows, seed, noise=0.08):
    """熟練者（IK＋関節 PD）のデモ。実行は DART 流にノイズを足し、ラベルはノイズなしの熟練者行動。"""
    env = ArmReachEnv()
    rng = np.random.default_rng(seed + 101)
    out, ep = [], 0
    while len(out) < rows:
        obs, info = env.reset(seed=seed * 100_000 + ep)
        prev = np.zeros(2)
        done = False
        while not done and len(out) < rows:
            u = env.expert_u()
            tau = u + ph.gravity(env.p, env.q)
            dist = float(np.linalg.norm(obs[8:10]))
            v = ph.jacobian(env.p, env.q) @ env.dq
            speed = float(np.linalg.norm(v))
            if dist < 0.02 and speed < 0.05:
                phase = "hold"
            elif speed > 0.05 and float(u @ env.dq) < 0:
                phase = "brake"   # 行動が今の関節速度を打ち消す向き = 止めにいく
            else:
                phase = "approach"
            row = {"episode_id": ep, "step": env.t, "payload_kg": round(env.p.payload, 4)}
            row.update({k: v for k, v in zip(OBS_NAMES, obs)})
            row.update({"prev_u1": prev[0], "prev_u2": prev[1],
                        "u1_next": u[0], "u2_next": u[1], "tau1_next": tau[0], "tau2_next": tau[1],
                        "action_class": u_to_discrete(u), "action_name": CLASS_NAMES[u_to_discrete(u)],
                        "phase": phase})
            out.append(row)
            u_exec = np.clip(u + rng.normal(0, noise, 2), -env.u_max, env.u_max)
            obs, _, te, tr, _ = env.step(u_exec)
            prev = u_exec
            done = te or tr
        ep += 1
    return pd.DataFrame(out)


# ---------------------------------------------------------------- A2
TASKS = [  # (開始姿勢, 終了姿勢) の関節角 [rad]
    ((-1.2, 1.0), (-0.2, 0.8)),
    ((-0.2, 0.8), (-1.2, 1.0)),
    ((-0.9, 1.6), (0.3, 0.6)),
    ((0.3, 0.6), (-0.9, 1.6)),
]
REGIMES = ["normal", "payload", "worn_friction", "loose_joint2"]


def minjerk(q0, q1, s):
    s = np.clip(s, 0, 1)
    return q0 + (q1 - q0) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def sim_cycle(task, regime, anomaly, rng, nominal, dt=0.01, T_move=0.7, T_hold=0.3):
    q0, q1 = np.array(TASKS[task][0]), np.array(TASKS[task][1])
    p = nominal.with_(payload=rng.uniform(0.0, 0.05))
    deadzone = 0.0
    if regime == "payload":
        p = p.with_(payload=rng.uniform(0.3, 0.5))
    elif regime == "worn_friction":
        k = rng.uniform(2.5, 3.5)
        p = p.with_(b1=p.b1 * k, b2=p.b2 * k, fc1=p.fc1 * k, fc2=p.fc2 * k)
    elif regime == "loose_joint2":
        deadzone = rng.uniform(0.35, 0.55)
    p = p.with_(b1=p.b1 * rng.uniform(0.95, 1.05), b2=p.b2 * rng.uniform(0.95, 1.05))
    n = int(round((T_move + T_hold) / dt))
    t_col = int(rng.integers(int(0.3 * n), int(0.7 * n)))
    q, dq = q0 + rng.normal(0, 0.003, 2), np.zeros(2)
    kp, kd = np.array([60.0, 12.0]), np.array([4.0, 0.4])
    Q, QR, TAU, V = [], [], [], []
    stuck_val = None
    for k in range(n):
        qr = minjerk(q0, q1, (k * dt) / T_move)
        qr_p = minjerk(q0, q1, (k * dt + dt) / T_move)
        qr_m = minjerk(q0, q1, (k * dt - dt) / T_move)
        qdr, qddr = (qr_p - qr_m) / (2 * dt), (qr_p - 2 * qr + qr_m) / dt**2
        q_meas = q + rng.normal(0, 2e-4, 2)
        if anomaly == "encoder_spike" and k == t_col:
            q_meas = q_meas + np.array([0.0, 0.25])
        # 名目モデルの逆動力学フィードフォワード＋PD（負荷・摩擦の変化は知らない）
        tau = ph.mass_matrix(nominal, qr) @ qddr + ph.bias(nominal, qr, qdr) + ph.friction(nominal, qdr) \
            + kp * (qr - q_meas) + kd * (qdr - dq)
        tau = np.clip(tau, -p.tau_max, p.tau_max)
        tau_eff = tau.copy()
        if deadzone:  # ガタ（バックラッシ）を関節 2 のトルク不感帯で近似
            tau_eff[1] = tau[1] - np.clip(tau[1], -deadzone, deadzone)
        ext = np.array([-30.0, 15.0]) if (anomaly == "collision" and t_col <= k < t_col + 5) else None
        q, dq = ph.step(p, q, dq, tau_eff, dt, substeps=4, ext=ext)
        Q.append(q_meas), QR.append(qr), TAU.append(tau), V.append(ph.jacobian(p, q) @ dq)
        if anomaly == "current_stuck" and k == int(0.25 * n):
            stuck_val = tau[0]
        if stuck_val is not None:
            TAU[-1] = np.array([stuck_val, tau[1]])
    Q, QR, TAU, V = map(np.array, (Q, QR, TAU, V))
    kt = 2.5  # N m/A（モータ定数×減速比の等価値）
    cur = TAU / kt + rng.normal(0, 0.02, TAU.shape)
    if stuck_val is not None:
        cur[int(0.25 * n):, 0] = stuck_val / kt
    acc = np.diff(V, axis=0, prepend=V[:1]) / dt + rng.normal(0, 0.15, V.shape)
    if deadzone:  # ガタ打ちの微小振動（加速度計にだけ出る）
        acc += rng.normal(0, 1.5, V.shape)
    err = QR - Q
    ee_err = np.linalg.norm(ph.fk(nominal, q1) - ph.fk(p, q))
    moving = np.linalg.norm(err, axis=1) > 0.02
    settle = (np.max(np.nonzero(moving)[0]) + 1) * dt if moving.any() else 0.0
    return {
        "err_rms_q1": np.sqrt(np.mean(err[:, 0] ** 2)), "err_rms_q2": np.sqrt(np.mean(err[:, 1] ** 2)),
        "err_max": np.max(np.abs(err)), "final_err_mm": ee_err * 1e3, "settle_time_s": settle,
        "cur_rms1": np.sqrt(np.mean(cur[:, 0] ** 2)), "cur_rms2": np.sqrt(np.mean(cur[:, 1] ** 2)),
        "cur_peak1": np.max(np.abs(cur[:, 0])), "cur_peak2": np.max(np.abs(cur[:, 1])),
        "cur_std1": np.std(cur[:, 0]), "cur_std2": np.std(cur[:, 1]),
        "energy_J": float(np.sum(np.abs(TAU * np.diff(Q, axis=0, prepend=Q[:1])))),
        "acc_rms": np.sqrt(np.mean(acc**2)), "acc_peak": np.max(np.abs(acc)),
        "vel_peak": np.max(np.linalg.norm(V, axis=1)),
    }


def make_a2(rows, seed, p_anom=0.03):
    rng = np.random.default_rng(seed + 202)
    nominal = ph.ArmParams()
    # 状態は塊で続く（機械の状態はすぐには変わらない）: 50〜150 サイクルの区間
    seq = []
    while len(seq) < rows:
        seq += [REGIMES[int(rng.choice(4, p=[0.4, 0.2, 0.2, 0.2]))]] * int(rng.integers(50, 151))
    seq = seq[:rows]
    feats, labels = [], []
    anomalies = ["collision", "encoder_spike", "current_stuck"]
    for c in range(rows):
        task = int(rng.integers(4))
        an = anomalies[int(rng.integers(3))] if rng.random() < p_anom else "none"
        f = sim_cycle(task, seq[c], an, rng, nominal)
        feats.append({"cycle_id": c, "task_id": task, **{k: float(v) for k, v in f.items()}})
        labels.append({"cycle_id": c, "true_regime": seq[c], "true_is_anomaly": int(an != "none"),
                       "true_anomaly_type": an})
    return pd.DataFrame(feats), pd.DataFrame(labels)


# ---------------------------------------------------------------- A3
def make_a3(rows, seed):
    """3 種類の方策（熟練者＋ノイズ / 未熟（ゲイン不足・速度項なし）/ ランダム）の遷移ログ。"""
    env = ArmReachEnv()
    rng = np.random.default_rng(seed + 303)
    out, ep = [], 0
    pols = ["expert_noisy", "novice", "random"]
    while len(out) < rows:
        pol = pols[ep % 3]
        obs, info = env.reset(seed=seed * 100_000 + 50_000 + ep)
        done, ret = False, 0.0
        sig = float(rng.choice([0.02, 0.05, 0.1]))  # 熟練者の手ぶれの大きさ（エピソードごと）
        while not done:
            if pol == "expert_noisy":
                u = env.expert_u() + rng.normal(0, sig, 2)
            elif pol == "novice":
                u = env.expert_u(kp=(4.0, 1.5), kd=(0.0, 0.0)) + rng.normal(0, 0.3, 2)
            else:
                u = rng.uniform(-env.u_max, env.u_max, 2)
            u = np.clip(u, -env.u_max, env.u_max)
            nobs, r, te, tr, inf = env.step(u)
            ret += r
            row = {"episode_id": ep, "policy": pol, "step": env.t - 1}
            row.update({k: v for k, v in zip(OBS_NAMES, obs)})
            row.update({"u1": u[0], "u2": u[1], "action_discrete": u_to_discrete(u), "reward": r})
            row.update({"next_" + k: v for k, v in zip(OBS_NAMES, nobs)})
            row.update({"terminated": int(te), "truncated": int(tr), "done": int(te or tr),
                        "outcome": inf["outcome"], "return_to_date": ret,
                        "true_payload_kg": env.p.payload})
            out.append(row)
            obs, done = nobs, te or tr
        ep += 1
    df = pd.DataFrame(out)
    # 1 エピソードを途中で切らない（行数は rows を少し超えることがある）
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "uc_automail_samples"))
    ap.add_argument("--only", default="a1,a2,a3")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fmt = "%.6g"
    if "a1" in a.only:
        make_a1(a.rows, a.seed).to_csv(out / "ucA1_imitation.csv", index=False, float_format=fmt)
    if "a2" in a.only:
        f, l = make_a2(a.rows, a.seed)
        f.to_csv(out / "ucA2_sensor_cycles.csv", index=False, float_format=fmt)
        l.to_csv(out / "ucA2_labels.csv", index=False)
    if "a3" in a.only:
        make_a3(a.rows, a.seed).to_csv(out / "ucA3_rl_transitions.csv", index=False, float_format=fmt)
    print("written to", out)


if __name__ == "__main__":
    main()
