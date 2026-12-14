"""セット B: 「測定値と理論値のズレ」が時間とともに育つ時系列（4 現象）.

B1 熱変位（数十分〜数時間で徐々にズレ、冷えると戻る）    ucB1_thermal_drift.csv
B2 往復でズレが溜まる（バックラッシ・脱調・パルス抜け）  ucB2_reciprocating_drift.csv
B3 外部センサーとだけ合わない（たわみ・キャリブ誤差）     ucB3_external_sensor.csv
B4 Sim2Real（摩擦・慣性の同定誤差）                        ucB4_sim2real.csv

列名の約束: true_ で始まる列は「隠れた正解（原因パラメータ）」。補正法の答え合わせにだけ使う。

使い方:
    python sims/ucdata/set_b.py --rows 1000 --seed 0 --out data/uc_automail_samples
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- B1
def make_b1(rows, seed, dt=15.0, measure_idle=False):
    """ボールねじ直動軸（ストローク 400 mm、鋼ねじ）。2 節点の熱回路（モータ・ねじ）。

    計測: 軸が一定速度で 300 mm を通過する瞬間の位置をレーザー干渉計で測る（理論値 = 300 mm）。
    誤差 = ねじの熱膨張（+、温まるほど伸びる） + 追従遅れ（-、グリースが冷えて硬いほど大きい） + ノイズ。
    1 回目の運転は冷間起動（ウォームアップなし）、休止で冷え、2 回目は 15 分のウォームアップ後に本運転。
    """
    rng = np.random.default_rng(seed + 401)
    t = np.arange(rows) * dt
    T_total = t[-1]
    # 運転スケジュール（全体時間に対する比率で決めるので rows を変えても形が保たれる）
    f = t / T_total
    phase = np.where(f < 0.04, "off",
            np.where(f < 0.55, "run",
            np.where(f < 0.80, "idle",
            np.where(f < 0.86, "warmup", "run"))))
    feed = np.select([phase == "run", phase == "warmup"], [rng.uniform(95, 105, rows), 30.0], 0.0)  # mm/s
    # 環境温度: 22 ℃ に 1 日周期の緩いゆらぎ＋エアコンの小さなうねり
    Ta = 22.0 + 0.8 * np.sin(2 * np.pi * (t / 86400 + 0.1)) + 0.25 * np.sin(2 * np.pi * t / 1900)
    Cm, Cs = 1800.0, 4000.0            # J/K 熱容量（モータ、ねじ＋ナット）
    Rma, Rsa, Rms = 0.55, 0.85, 2.5    # K/W
    Tm, Ts = Ta[0], Ta[0]
    alpha, L = 11.5e-6, 0.300          # 1/K、計測点までのねじ長さ [m]
    mu0, beta, T0 = 1.0, 0.035, 22.0   # グリース粘度（相対）の温度係数
    lag_coef = 0.32                     # µm/(mm/s) 名目粘度での追従遅れ
    out = []
    Tm_s, Ts_s = Tm, Ts                 # センサー（応答遅れ 60 s）
    for k in range(rows):
        mu = mu0 * np.exp(-beta * (Ts - T0))
        P_m = 0.0035 * feed[k] ** 2 * (0.7 + 0.3 * mu)   # 銅損（W）
        P_s = 0.09 * feed[k] * mu                         # ナット・ベアリングの摩擦発熱（W）
        Tm += dt / Cm * (P_m - (Tm - Ta[k]) / Rma - (Tm - Ts) / Rms)
        Ts += dt / Cs * (P_s - (Ts - Ta[k]) / Rsa + (Tm - Ts) / Rms)
        Tm_s += (Tm - Tm_s) * (1 - np.exp(-dt / 60))
        Ts_s += (Ts - Ts_s) * (1 - np.exp(-dt / 60))
        thermal = alpha * L * (Ts - T0) * 1e6           # µm
        lag = -lag_coef * mu * feed[k]                  # µm（動いていないときは 0）
        moving = feed[k] > 0
        # 止まっている間は計測しない（measure_idle=True なら止めたまま測る: 追従遅れなし。GUI 用）
        measured = moving or measure_idle
        meas_err = thermal + lag + rng.normal(0, 0.8) if measured else np.nan
        cur = (0.4 + 0.012 * feed[k] * (0.7 + 0.3 * mu)) if moving else 0.0
        out.append({
            "time_s": t[k], "time_min": t[k] / 60, "phase": phase[k], "feed_mm_s": feed[k],
            "cmd_pos_mm": 300.0, "meas_pos_mm": 300.0 + meas_err / 1000 if measured else np.nan,
            "err_um": meas_err, "motor_current_A": cur + (rng.normal(0, 0.02) if moving else 0.0),
            "temp_ambient_C": Ta[k] + rng.normal(0, 0.05),
            "temp_motor_C": Tm_s + rng.normal(0, 0.1), "temp_screw_nut_C": Ts_s + rng.normal(0, 0.1),
            "true_T_motor_C": Tm, "true_T_screw_C": Ts, "true_thermal_um": thermal,
            "true_grease_visc_rel": mu, "true_lag_um": lag,
        })
    return pd.DataFrame(out)


# ---------------------------------------------------------------- B2
def make_b2(rows, seed):
    """ステッピングモータ（1.8°、16 分割）＋リード 5 mm のねじ。0 ↔ 100 mm を往復。

    1 行 = 1 ストローク終点。外部リニアスケールで実位置を測る。
    - バックラッシ: 反転方向で位置が遅れる。摩耗で 18 → 30 µm へ少しずつ増える。
    - 脱調: 速度・加速度・負荷が高いほど起きやすい。1 回で 4 フルステップ（100 µm）を失う（進行方向の手前で止まる）。
    - パルス抜け: 配線ノイズで ±1 マイクロステップ（1.5625 µm）がまれに抜ける。
    - 原点復帰: 100 ストロークごと（＋脱調が見つかった直後の作業者判断で不定期）に実施。失ったステップを 0 に戻す。
    モータ軸のアブソリュートエンコーダ abs_enc は脱調とパルス抜けを見るが、ねじ側のバックラッシは見えない。
    """
    rng = np.random.default_rng(seed + 402)
    step_um, micro_um = 25.0, 25.0 / 16
    lost_um = 0.0          # 失ったステップ量（モータ回転の不足、+ 方向に正）
    out = []
    since = 0
    job_speed, job_acc, job_load = 60.0, 500.0, 20.0
    for s in range(rows):
        if s % 120 == 0:   # 段取り替え: 加工条件が変わる
            job_speed = float(rng.choice([40.0, 60.0, 90.0, 120.0]))
            job_acc = float(rng.choice([300.0, 600.0, 1200.0]))
            job_load = float(rng.uniform(10, 60))
        direction = 1 if s % 2 == 0 else -1
        cmd = 100.0 if direction == 1 else 0.0
        homing = 0
        if since >= 100 or (s > 0 and out[-1]["true_stepout"] and rng.random() < 0.3):
            homing, lost_um, since = 1, 0.0, 0
        backlash = 18.0 + 12.0 * s / max(rows - 1, 1) + rng.normal(0, 0.3)
        # 脱調の起こりやすさ（トルク余裕の不足でロジスティック）
        margin = 1.0 - (job_load / 80.0 + job_acc / 2500.0 + (job_speed / 150.0) ** 2) * 0.75
        p_out = 1 / (1 + np.exp(margin / 0.06)) * 0.15
        stepout = rng.random() < p_out
        if stepout:
            lost_um += direction * 4 * step_um
        miss = int(rng.random() < 0.02) * int(rng.choice([-1, 1]))
        lost_um += miss * micro_um
        motor_pos_um = cmd * 1000 - lost_um                    # モータ軸が実際に回った位置
        table_um = motor_pos_um - direction * backlash / 2     # ねじ・テーブル（反転で遅れる）
        meas = table_um + rng.normal(0, 1.0)                   # リニアスケール（1 µm）
        out.append({
            "stroke_id": s, "cycle_id": s // 2, "direction": direction,
            "speed_mm_s": job_speed, "accel_mm_s2": job_acc, "load_N": round(job_load, 2),
            "cmd_pos_mm": cmd, "pulse_cmd_pos_mm": cmd,  # 開ループのパルス数で数えた位置（= 指令どおり）
            "abs_enc_pos_mm": np.round(motor_pos_um / micro_um) * micro_um / 1000,
            "meas_pos_mm": meas / 1000, "err_um": meas - cmd * 1000,
            "homing": homing, "strokes_since_homing": since,
            "true_backlash_um": backlash, "true_lost_um_cum": lost_um, "true_stepout": int(stepout),
            "true_pulse_miss": miss, "true_p_stepout": p_out,
        })
        since += 1
    return pd.DataFrame(out)


# ---------------------------------------------------------------- B3
def make_b3(rows, seed, dt=0.1, cam_delay_frames=0, cam_dropout=0.02):
    """2 リンクアーム（physics.ArmParams の寸法）でピック＆プレース。内部エンコーダはモータ側で正確。

    実際の先端 = 順運動学(エンコーダ角) + 関節のねじれ（減速機のばね、トルク/剛性）+ リンクのたわみ（片持ち梁）。
    外部カメラ: 外部パラメータの誤差（平行移動・回転・倍率）＋ノイズ＋ときどき欠測（NaN）。
    cam_delay_frames=1 にすると 1 フレーム（0.1 s）遅れも入る（既定は 0: 遅れが他の原因を覆い隠すため、docs/40 F246）。
    レーザー変位計: 先端の高さ y だけを高精度で測る（固定点の近くだけ届く: 範囲外は NaN）。
    """
    rng = np.random.default_rng(seed + 403)
    p = ph.ArmParams()
    k_j = np.array([1800.0, 900.0])           # N m/rad 関節ねじれ剛性
    EI = np.array([95.0, 60.0])               # N m^2 リンク曲げ剛性
    cam_off = np.array([1.2e-3, -0.8e-3])     # m
    cam_rot = np.deg2rad(0.35)
    cam_scale = 1.0025
    R = np.array([[np.cos(cam_rot), -np.sin(cam_rot)], [np.sin(cam_rot), np.cos(cam_rot)]])
    poses = [np.array(x) for x in [(-0.9, 1.4), (-0.3, 1.0), (0.2, 0.6), (-1.2, 1.9), (0.1, 1.2)]]
    payloads_nom = [0.0, 0.5, 1.0, 1.5]
    q = poses[0].copy()
    seg_len = 40
    out = []
    cam_hist = []
    for k in range(rows):
        seg = k // seg_len
        q_from, q_to = poses[seg % len(poses)], poses[(seg + 1) % len(poses)]
        s = min((k % seg_len) / (0.6 * seg_len), 1.0)
        q = q_from + (q_to - q_from) * (10 * s**3 - 15 * s**4 + 6 * s**5)
        pay_nom = payloads_nom[(seg // 2) % 4]
        pay_true = pay_nom * (1 + 0.06 * np.sin(seg))       # 実物の重さは公称と少し違う
        pp = p.with_(payload=pay_true)
        tau = ph.gravity(pp, q)                              # 準静的（ゆっくり動かす）
        dth = tau / k_j                                      # 関節ねじれ（エンコーダはモータ側なので見えない）
        ql = q + dth
        # リンクの曲げ: 重力の垂直成分による片持ち梁のたわみ角を先端の位置ずれへ
        c1, c12 = np.cos(ql[0]), np.cos(ql[0] + ql[1])
        w1, w2 = p.m1 * p.g / p.l1, p.m2 * p.g / p.l2
        F2 = pay_true * p.g
        d2 = (w2 * p.l2**4 / (8 * EI[1]) + F2 * p.l2**3 / (3 * EI[1])) * c12
        M1 = (p.m2 + pay_true) * p.g * p.l1  # リンク1先端にかかる力（概算）
        d1 = (w1 * p.l1**4 / (8 * EI[0]) + M1 / p.l1 * p.l1**3 / (3 * EI[0])) * c1
        th1 = (w1 * p.l1**3 / (6 * EI[0]) + M1 / p.l1 * p.l1**2 / (2 * EI[0])) * c1   # リンク1先端のたわみ角
        n1 = np.array([np.sin(ql[0]), -np.cos(ql[0])])        # 下向き法線
        n12 = np.array([np.sin(ql[0] + ql[1]), -np.cos(ql[0] + ql[1])])
        true_xy = ph.fk(p, ql) + d1 * n1 + (d2 + th1 * p.l2) * n12
        enc = np.round(q / (2 * np.pi / 2**17)) * (2 * np.pi / 2**17)   # 17 bit
        fk_xy = ph.fk(p, enc)
        cam_now = cam_scale * R @ true_xy + cam_off + rng.normal(0, 0.3e-3, 2)
        cam_hist.append(cam_now)
        cam = cam_hist[max(0, len(cam_hist) - 1 - cam_delay_frames)]
        if rng.random() < cam_dropout:
            cam = np.array([np.nan, np.nan])
        laser = true_xy[1] + rng.normal(0, 0.02e-3) if abs(true_xy[0] - 0.40) < 0.08 else np.nan
        out.append({
            "time_s": k * dt, "segment": seg, "payload_nominal_kg": pay_nom,
            "q1_enc_rad": enc[0], "q2_enc_rad": enc[1],
            "tau1_meas_Nm": tau[0] + rng.normal(0, 0.03), "tau2_meas_Nm": tau[1] + rng.normal(0, 0.03),
            "x_fk_mm": fk_xy[0] * 1e3, "y_fk_mm": fk_xy[1] * 1e3,
            "x_cam_mm": cam[0] * 1e3, "y_cam_mm": cam[1] * 1e3, "y_laser_mm": laser * 1e3,
            "true_x_mm": true_xy[0] * 1e3, "true_y_mm": true_xy[1] * 1e3,
            "true_payload_kg": pay_true, "true_joint_twist1_mrad": dth[0] * 1e3,
            "true_joint_twist2_mrad": dth[1] * 1e3, "true_link_defl_mm": (d1 + d2 + th1 * p.l2) * 1e3,
            "true_cam_off_x_mm": cam_off[0] * 1e3, "true_cam_off_y_mm": cam_off[1] * 1e3,
            "true_cam_rot_deg": np.rad2deg(cam_rot), "true_cam_scale": cam_scale,
        })
    return pd.DataFrame(out)


# ---------------------------------------------------------------- B4
def make_b4(rows, seed, n_trials=5, dt=0.02):
    """同じ参照軌道・同じ制御器（名目モデルの逆動力学 FF＋PD）を、シミュレータと「実機」で動かす。

    シミュレータ = 同定した名目パラメータ（ArmParams() そのまま）。
    実機 = 真のパラメータ: 第 2 リンク質量 +18%、先端に未申告の 0.12 kg、粘性摩擦 ×2.2、クーロン摩擦 ×2.5、
           ストライベック（低速で摩擦が増える）、トルク応答の遅れ 1 次 15 ms、センサーノイズ。
    実機の真値は試行ごとに少しゆらぐ（温度・個体差）。ドメインランダマイゼーションの幅の答え合わせ用。
    """
    rng = np.random.default_rng(seed + 404)
    sim_p = ph.ArmParams(tau_max=12.0)
    per = int(np.ceil(rows / n_trials))
    kp, kd = np.array([60.0, 12.0]), np.array([4.0, 0.4])
    out = []
    for tr in range(n_trials):
        jit = rng.normal(1, 0.06, 4)
        real_p = sim_p.with_(m2=sim_p.m2 * 1.18 * jit[0], payload=0.12 * jit[1],
                             b1=sim_p.b1 * 2.2 * jit[2], b2=sim_p.b2 * 2.2 * jit[2],
                             fc1=sim_p.fc1 * 2.5 * jit[3], fc2=sim_p.fc2 * 2.5 * jit[3])
        stribeck = 0.6 * real_p.fc1
        tau_lag = 0.015
        A = rng.uniform(0.25, 0.6, 2)
        w = rng.uniform(1.0, 3.0, 2)
        phs = rng.uniform(0, 2 * np.pi, 2)
        qc = np.array([-0.6, 1.1])

        def ref(t):
            return qc + A * np.sin(w * t + phs) - A * np.sin(phs)

        qs, dqs = ref(0.0), np.zeros(2)
        qr_, dqr_ = ref(0.0), np.zeros(2)
        tau_r = np.zeros(2)
        for k in range(per):
            t = k * dt
            r0, r1, rm = ref(t), ref(t + 1e-3), ref(t - 1e-3)
            qd, qdd = (r1 - rm) / 2e-3, (r1 - 2 * r0 + rm) / 1e-6
            ff = ph.mass_matrix(sim_p, r0) @ qdd + ph.bias(sim_p, r0, qd) + ph.friction(sim_p, qd)
            # シミュレータ
            tau_s = np.clip(ff + kp * (r0 - qs) + kd * (qd - dqs), -12, 12)
            qs_n, dqs_n = ph.step(sim_p, qs, dqs, tau_s, dt, substeps=8)
            # 実機（測定値で制御、トルクは遅れて立ち上がる、ストライベック摩擦）
            q_meas = qr_ + rng.normal(0, 3e-4, 2)
            dq_meas = dqr_ + rng.normal(0, 5e-3, 2)
            tau_c = np.clip(ff + kp * (r0 - q_meas) + kd * (qd - dq_meas), -12, 12)
            tau_r = tau_r + (tau_c - tau_r) * (1 - np.exp(-dt / tau_lag))
            strb = stribeck * np.exp(-(dqr_ / 0.1) ** 2) * np.tanh(dqr_ / 0.02)
            qr_n, dqr_n = ph.step(real_p, qr_, dqr_, tau_r - strb, dt, substeps=8)
            out.append({
                "trial": tr, "time_s": t, "q1_ref": r0[0], "q2_ref": r0[1],
                "tau1_ff": ff[0], "tau2_ff": ff[1],
                "q1_sim": qs[0], "q2_sim": qs[1], "dq1_sim": dqs[0], "dq2_sim": dqs[1],
                "tau1_sim": tau_s[0], "tau2_sim": tau_s[1],
                "q1_real": q_meas[0], "q2_real": q_meas[1], "dq1_real": dq_meas[0], "dq2_real": dq_meas[1],
                "tau1_cmd_real": tau_c[0], "tau2_cmd_real": tau_c[1],
                "cur1_real_A": tau_r[0] / 2.5 + rng.normal(0, 0.01), "cur2_real_A": tau_r[1] / 2.5 + rng.normal(0, 0.01),
                "err1_sim_minus_real": qs[0] - q_meas[0], "err2_sim_minus_real": qs[1] - q_meas[1],
                "sim_m2": sim_p.m2, "sim_payload": sim_p.payload, "sim_b1": sim_p.b1, "sim_b2": sim_p.b2,
                "sim_fc1": sim_p.fc1, "sim_fc2": sim_p.fc2,
                "true_m2": real_p.m2, "true_payload": real_p.payload, "true_b1": real_p.b1, "true_b2": real_p.b2,
                "true_fc1": real_p.fc1, "true_fc2": real_p.fc2, "true_stribeck": stribeck, "true_tau_lag_s": tau_lag,
            })
            qs, dqs, qr_, dqr_ = qs_n, dqs_n, qr_n, dqr_n
    return pd.DataFrame(out).iloc[:rows]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "uc_automail_samples"))
    ap.add_argument("--only", default="b1,b2,b3,b4")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fmt = "%.6g"
    jobs = {"b1": (make_b1, "ucB1_thermal_drift.csv"), "b2": (make_b2, "ucB2_reciprocating_drift.csv"),
            "b3": (make_b3, "ucB3_external_sensor.csv"), "b4": (make_b4, "ucB4_sim2real.csv")}
    for key, (fn, name) in jobs.items():
        if key in a.only:
            fn(a.rows, a.seed).to_csv(out / name, index=False, float_format=fmt)
    print("written to", out)


if __name__ == "__main__":
    main()
