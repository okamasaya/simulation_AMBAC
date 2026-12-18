"""機体ごとの見本の動き（ROS に依存しない）"""
import math

# 機体: (ステージ, 見せる時間 [s]（シミュレーションの時刻）, 走る速さ [m/s], 旋回 [rad/s], {関節: (中心, 振幅, 周期)})
SHOW = {   # space_arm_leg は core.py のループ（Sim02）を使う
    "arm_only": ("practice", 12, 0.0, 0.0, {"pitch": (0.3, 0.7, 6), "yaw": (0.0, 0.8, 8), "elbow1": (0.5, 0.5, 4)}),
    "tank_arm": ("practice", 12, 0.0, 0.0, {"pitch": (0.6, 0.5, 6), "elbow1": (0.5, 0.5, 6)}),
    "tank_waist_3axis": ("practice", 12, 0.0, 0.0, {"waist": (0.0, 0.2, 6), "yaw": (0.0, 0.6, 8), "pitch": (0.3, 0.5, 6), "elbow1": (0.5, 0.4, 4)}),
    "biped_waist": ("practice", 12, 0.0, 0.0, {"waist": (0.0, 0.08, 6), "pitch": (-1.3, 0.2, 6)}),
    "tracked_arm": ("practice", 12, 0.3, 0.0, {"pitch": (0.6, 0.4, 6), "elbow1": (0.5, 0.4, 6)}),
    "linked_track_arm": ("practice", 6, 0.3, 0.0, {"pitch": (0.6, 0.3, 6), "elbow1": (0.5, 0.3, 6)}),
    "twin_track_arm": ("practice", 6, 0.2, 0.8, {"yaw": (0.0, 0.4, 6), "pitch": (0.6, 0.2, 6), "elbow1": (0.5, 0.2, 6)}),
}


def target(robot, joints, t):
    """時刻 t での目標角。中心の姿勢から始め、最初の 2 秒で滑らかに振れを大きくする"""
    s = min(max(t / 2.0, 0.0), 1.0)
    s = s * s * (3 - 2 * s)
    out = []
    for j in joints:
        c, a, p = next((v for k, v in SHOW[robot][4].items() if j == k or j.endswith("_" + k)), (0.0, 0.0, 1.0))
        out.append(c + s * a * math.sin(2 * math.pi * t / p))
    return out


def velocity(robot, t):
    """最初の 1 秒は止まり、前半は前進（旋回）、後半は後退（逆に旋回）。T 秒ごとに繰り返す"""
    _, T, vx, wz, _ = SHOW[robot]
    t = t % T
    if t < 1.0 or t > T - 0.5:
        return 0.0, 0.0
    return (vx, wz) if t < T / 2 else (-vx, -wz)
