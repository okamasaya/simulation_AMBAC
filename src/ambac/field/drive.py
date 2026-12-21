"""走行の試験メニュー: 履帯の台車（base.type = "tracked"）を、腕の姿勢を保ったまま一定の速さで走らせる."""
from __future__ import annotations

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover
    mujoco = None

from .ground import pitch_yaw, roll


def run_drive(xml, joints, pose, speed, T, wheel_radius, settle=0.5, record_every=20, pose_fun=None, speed_fun=None, tip_stop=True, ctrl_fun=None, log_fun=None):
    """腕・腰を pose（{関節名: 角度}）に保ち、転輪の周速を speed [m/s] にして T 秒走る。
    pose_fun(t, state) を渡すと、走行中に姿勢を変えられる（state は下の speed_fun と同じ）。
    speed_fun(t, state) を渡すと、左右の履帯の周速 (v_left, v_right) [m/s] を時刻と状態ごとに決められる（旋回・向きの制御）。
    名前に "_L_" / "_R_" を含む駆動に与える。state: {"x", "z", "pitch", "yaw"（連続化した向き）, "yaw_rate", "heading_rate"}
    yaw_rate は胴体の z 軸まわりの角速度（機体座標）。車体が傾くと、向き yaw の変化率とずれる。
    heading_rate は yaw の変化率（ZYX のオイラー角の式。2026-12-22 に追加。yaw_rate は過去の結果を変えないため残す）
    ctrl_fun(m, d, t) を渡すと、毎ステップの最後に任意の制御を加えられる（円盤のトルクなど）。
    log_fun(m, d) を渡すと、記録のたびにその値を rec["log"] に残す
    戻り値: 時系列（t, 車体の位置 x・z, pitch）と要約（進んだ距離、最大の pitch、最終の高さ、転倒したか、計算が発散したか）"""
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joints]
    act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in joints]
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    drv = [i for i, n in enumerate(names) if n.startswith("drive_")]
    drvL = [i for i in drv if "_L_" in names[i]]; drvR = [i for i in drv if "_R_" in names[i]]
    q = np.array([pose.get(j, 0.0) for j in joints])
    d.qpos[adr] = q; d.ctrl[act] = q
    mujoco.mj_forward(m, d)
    rec = {k: [] for k in ("t", "x", "y", "z", "pitch", "roll", "yaw", "com_z")}
    n = int(round((settle + T) / m.opt.timestep))
    diverged = False; t_prev = d.time; yaw_prev = [pitch_yaw(d.qpos)[1]]
    for k in range(n + 1):
        t = d.time - settle
        d.ctrl[drv] = (speed / wheel_radius) if t > 0 else 0.0
        if speed_fun is not None or pose_fun is not None:
            p_, y_ = pitch_yaw(d.qpos)
            yaw_c = yaw_prev[0] + ((y_ - yaw_prev[0] + np.pi) % (2 * np.pi) - np.pi); yaw_prev[0] = yaw_c
            r_ = roll(d.qpos); wx_, wy_, wz_ = d.qvel[3:6]       # 自由関節の角速度は機体座標
            state = {"x": d.qpos[0], "z": d.qpos[2], "pitch": p_, "yaw": yaw_c, "yaw_rate": d.qvel[5],
                     "heading_rate": (wy_ * np.sin(r_) + wz_ * np.cos(r_)) / np.cos(p_)}
        if speed_fun is not None:
            vl, vr = speed_fun(max(t, 0.0), state) if t > 0 else (0.0, 0.0)
            d.ctrl[drvL] = vl / wheel_radius; d.ctrl[drvR] = vr / wheel_radius
        if pose_fun is not None and t > 0:
            newpose = pose_fun(t, state)
            d.ctrl[act] = [newpose.get(j, pose.get(j, 0.0)) for j in joints]
        if ctrl_fun is not None:
            ctrl_fun(m, d, t)
        if k % record_every == 0:
            if log_fun is not None:
                rec.setdefault("log", []).append(log_fun(m, d))
            p, yw = pitch_yaw(d.qpos)
            rec["t"].append(t); rec["x"].append(d.qpos[0]); rec["y"].append(d.qpos[1]); rec["z"].append(d.qpos[2]); rec["pitch"].append(p)
            rec["roll"].append(roll(d.qpos)); rec["yaw"].append(yw)
            rec["com_z"].append(d.subtree_com[1][2])
        mujoco.mj_step(m, d)
        if d.time < t_prev or not np.isfinite(d.qpos).all():   # 発散すると MuJoCo は状態を初期化する（時刻が戻る）
            diverged = True; break
        t_prev = d.time
        if tip_stop and (abs(pitch_yaw(d.qpos)[0]) > np.radians(80) or abs(roll(d.qpos)) > np.radians(80)):
            break
    rec = {k: np.array(v) for k, v in rec.items()}
    mv = rec["t"] >= 0
    yaw = np.unwrap(rec["yaw"])
    s = dict(progress_m=float(rec["x"][-1] - rec["x"][mv][0]), max_pitch_deg=float(np.degrees(np.abs(rec["pitch"][mv]).max())),
             max_roll_deg=float(np.degrees(np.abs(rec["roll"][mv]).max())), net_yaw_deg=float(np.degrees(yaw[-1] - yaw[mv][0])),
             final_z_m=float(rec["z"][-1]), diverged=diverged, tipped=bool(max(np.degrees(np.abs(rec["pitch"][-1])), np.degrees(np.abs(rec["roll"][-1]))) > 60))
    rec["yaw"] = yaw
    return rec, s
