"""UC-AutoMaiL のデスクトップ版（GUI、bp_desktop）でそのまま読める形に書き出す.

GUI の仕様（UC-AutoMaiL 0.4.1a3 の src/diy_automl/bp_desktop_workflow.py・bp_series.py・bp_reinforcement.py で確認）:
- 教師あり: 正解列を 1 つ選ぶと、**残りの列すべてが特徴量**になる。文字列の列・欠損があると止まる。分類のみ（回帰なし）。
  行ごとの層化 80/20 分割（エピソード単位にはできない）。
- 教師なし: 正解列（任意）以外の列すべてが特徴量。数値のみ・欠損なし・5000 行まで。
- 強化学習: state, action, next_state, reward の 4 列の「表形式で決定的な環境」。同じ (state, action) に違う遷移は不可。
  next_state が state 列にない状態なら終端。Q-learning と SARSA を比べる（最大 30 ステップ、割引 0.95）。
- 時系列: 日時列 1 つと数値列 1 つの単変量の予測。日時は厳密に増える等間隔の数値か ISO 8601。
  数値の日時列は列名が time / step / date などなら自動で選ばれる。欠損は連続 2 件までしか補完できない。

使い方: python sims/ucdata/gui_export.py [--rows 1000] [--seed 0]
出力: data/uc_automail_samples/gui/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import set_a  # noqa: E402
import set_b  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
A1_FEATURES = ["payload_kg", "q1", "q2", "dq1", "dq2", "ee_x", "ee_y", "goal_x", "goal_y", "dx", "dy",
               "prev_u1", "prev_u2"]


def rl_table(n_theta=21, n_omega=15, dt=0.1, goal_deg=30.0):
    """1 関節の腕（長さ 0.35 m・1.2 kg の一様棒、重力あり）を、角度×角速度のマスに区切った決定的な環境。

    行動は重力補償に足す残差トルク: push_down (-1.0) / coast (0) / push_up (+1.0) N m。
    各マスの中心から dt 秒だけ RK4 で動かし、行き先のマスを next_state にする（決定的）。
    目標角 ±4.5° 以内かつ |ω| < 0.2 rad/s に入ったら GOAL（終端、+10）。可動域 ±90° を出たら LIMIT（終端、−10）。
    それ以外の報酬: −|角度の誤差|[rad] − 0.05|u|。止めて保持できないと GOAL に入れない（docs/40 §40.3 と同じ考え）。
    """
    m, L, b = 1.2, 0.35, 0.08
    I = m * L**2 / 3
    th_edges = np.linspace(-np.pi / 2, np.pi / 2, n_theta + 1)
    om_edges = np.linspace(-3.0, 3.0, n_omega + 1)
    th_c = (th_edges[:-1] + th_edges[1:]) / 2
    om_c = (om_edges[:-1] + om_edges[1:]) / 2
    goal = np.deg2rad(goal_deg)
    actions = {"push_down": -1.0, "coast": 0.0, "push_up": 1.0}

    def f(x, u):
        th, om = x
        # 重力は補償済み（環境側）。残るのは残差トルクと粘性摩擦
        return np.array([om, (u - b * om) / I])

    def name(i, j):
        return f"th{np.rad2deg(th_c[i]):+04.0f}_om{om_c[j]:+.1f}"

    rows = []
    for i in range(n_theta):
        for j in range(n_omega):
            for a, u in actions.items():
                x = np.array([th_c[i], om_c[j]])
                h = dt / 10
                for _ in range(10):
                    k1 = f(x, u); k2 = f(x + h / 2 * k1, u); k3 = f(x + h / 2 * k2, u); k4 = f(x + h * k3, u)
                    x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                th, om = x
                r = -abs(th - goal) - 0.05 * abs(u)
                if abs(th) > np.pi / 2:
                    nxt, r = "LIMIT", r - 10.0
                elif abs(th - goal) < np.deg2rad(4.5) and abs(om) < 0.2:
                    nxt, r = "GOAL", r + 10.0
                else:
                    ii = int(np.clip(np.searchsorted(th_edges, th) - 1, 0, n_theta - 1))
                    jj = int(np.clip(np.searchsorted(om_edges, om) - 1, 0, n_omega - 1))
                    nxt = name(ii, jj)
                rows.append({"state": name(i, j), "action": a, "next_state": nxt, "reward": round(r, 6),
                             "theta_deg": round(np.rad2deg(th_c[i]), 3), "omega_rad_s": round(om_c[j], 3)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "uc_automail_samples" / "gui"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fmt = "%.6g"
    N, s = a.rows, a.seed

    # ---- 教師あり（分類）
    a1 = set_a.make_a1(N, s)
    a1[A1_FEATURES + ["action_class"]].to_csv(out / "gui_sl_A1_action_class.csv", index=False, float_format=fmt)
    a1[A1_FEATURES + ["phase"]].to_csv(out / "gui_sl_A1_phase.csv", index=False, float_format=fmt)
    feats, labels = set_a.make_a2(N, s)
    x2 = feats.drop(columns=["cycle_id", "task_id"])
    x2.assign(regime=labels.true_regime).to_csv(out / "gui_sl_A2_regime.csv", index=False, float_format=fmt)
    # ---- 教師なし（番号の列を抜いた版。正解は別ファイル）
    x2.to_csv(out / "gui_ul_A2_sensor.csv", index=False, float_format=fmt)
    labels.to_csv(out / "gui_ul_A2_labels_answer.csv", index=False)
    # ---- 強化学習（表形式の環境）
    rl_table().to_csv(out / "gui_rl_arm_hold_env.csv", index=False)
    # ---- 時系列（欠損なし・等間隔・日時列は step）
    b1 = set_b.make_b1(N, s, measure_idle=True)
    b1.insert(0, "step", np.arange(len(b1)))
    b1[["step", "time_min", "err_um", "temp_screw_nut_C", "temp_motor_C", "temp_ambient_C", "motor_current_A",
        "true_thermal_um"]].to_csv(out / "gui_ts_B1_thermal.csv", index=False, float_format=fmt)
    b2 = set_b.make_b2(N, s)
    b2.insert(0, "step", np.arange(len(b2)))
    b2[["step", "direction", "err_um", "abs_enc_pos_mm", "strokes_since_homing", "true_lost_um_cum"]].to_csv(
        out / "gui_ts_B2_reciprocating.csv", index=False, float_format=fmt)
    b3 = set_b.make_b3(N, s, cam_dropout=0.0)
    b3.insert(0, "step", np.arange(len(b3)))
    b3 = b3.assign(cam_minus_fk_y_mm=b3.y_cam_mm - b3.y_fk_mm, cam_minus_fk_x_mm=b3.x_cam_mm - b3.x_fk_mm)
    b3[["step", "time_s", "payload_nominal_kg", "y_fk_mm", "y_cam_mm", "cam_minus_fk_y_mm", "cam_minus_fk_x_mm",
        "true_link_defl_mm"]].to_csv(out / "gui_ts_B3_external.csv", index=False, float_format=fmt)
    b4 = set_b.make_b4(N, s, n_trials=1)
    b4.insert(0, "step", np.arange(len(b4)))
    b4[["step", "time_s", "q2_ref", "q2_sim", "q2_real", "err2_sim_minus_real", "err1_sim_minus_real"]].to_csv(
        out / "gui_ts_B4_sim2real.csv", index=False, float_format=fmt)
    print("written to", out)


if __name__ == "__main__":
    main()
