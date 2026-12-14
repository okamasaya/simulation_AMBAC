"""UC-AutoMaiL サンプルデータ用の物理モデル（numpy のみ、外部依存なし）.

鉛直面内の 2 リンクアーム（重力あり、粘性＋クーロン摩擦、トルク制限、先端荷重）。
運動方程式はラグランジュ形式の標準形  M(q) q'' + C(q,q') q' + G(q) + F(q') = tau 。
角度 q1 は水平 x 軸から反時計回り、q2 は第 1 リンクに対する相対角。重力は -y 方向。

検算: sims/ucdata/check_mujoco.py で同じアームを MuJoCo 4.1.0 に組み、
摩擦なし・同じトルク列で軌道が一致することを確かめる（docs/40 §40.2）。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

G0 = 9.81


@dataclass(frozen=True)
class ArmParams:
    m1: float = 1.2      # kg  第1リンク質量
    m2: float = 0.8      # kg  第2リンク質量
    l1: float = 0.35     # m
    l2: float = 0.30     # m
    payload: float = 0.0  # kg 先端の点質量
    b1: float = 0.08     # N m s/rad 粘性摩擦
    b2: float = 0.05
    fc1: float = 0.15    # N m クーロン摩擦
    fc2: float = 0.10
    tau_max: float = 8.0  # N m トルク制限
    g: float = G0

    def with_(self, **kw) -> "ArmParams":
        return replace(self, **kw)

    # 一様棒＋先端点質量を、第2リンクの等価質量・重心・慣性にまとめる
    def link2(self):
        m = self.m2 + self.payload
        lc = (self.m2 * self.l2 / 2 + self.payload * self.l2) / m
        I = self.m2 * self.l2**2 / 12 + self.m2 * (self.l2 / 2 - lc) ** 2 + self.payload * (self.l2 - lc) ** 2
        return m, lc, I


def mass_matrix(p: ArmParams, q):
    m1, l1 = p.m1, p.l1
    lc1, I1 = l1 / 2, m1 * l1**2 / 12
    m2, lc2, I2 = p.link2()
    c2 = np.cos(q[1])
    a = I1 + m1 * lc1**2 + I2 + m2 * (l1**2 + lc2**2 + 2 * l1 * lc2 * c2)
    b = I2 + m2 * (lc2**2 + l1 * lc2 * c2)
    d = I2 + m2 * lc2**2
    return np.array([[a, b], [b, d]])


def bias(p: ArmParams, q, dq):
    """C(q,dq) dq + G(q)."""
    m1, l1 = p.m1, p.l1
    lc1 = l1 / 2
    m2, lc2, _ = p.link2()
    h = m2 * l1 * lc2 * np.sin(q[1])
    cor = np.array([-h * (2 * dq[0] * dq[1] + dq[1] ** 2), h * dq[0] ** 2])
    g1 = (m1 * lc1 + m2 * l1) * p.g * np.cos(q[0]) + m2 * lc2 * p.g * np.cos(q[0] + q[1])
    g2 = m2 * lc2 * p.g * np.cos(q[0] + q[1])
    return cor + np.array([g1, g2])


def gravity(p: ArmParams, q):
    return bias(p, q, np.zeros(2))


def friction(p: ArmParams, dq, eps=0.02):
    return np.array([p.b1, p.b2]) * dq + np.array([p.fc1, p.fc2]) * np.tanh(dq / eps)


def accel(p: ArmParams, q, dq, tau, ext=None):
    """ext: 先端に加わる外力 (Fx, Fy) [N]（衝突などの外乱）。"""
    rhs = tau - bias(p, q, dq) - friction(p, dq)
    if ext is not None:
        rhs = rhs + jacobian(p, q).T @ np.asarray(ext)
    return np.linalg.solve(mass_matrix(p, q), rhs)


def step(p: ArmParams, q, dq, tau, dt, substeps=10, ext=None):
    """RK4 で dt 進める（トルクはゼロ次ホールド）。"""
    tau = np.clip(tau, -p.tau_max, p.tau_max)
    h = dt / substeps
    for _ in range(substeps):
        k1q, k1v = dq, accel(p, q, dq, tau, ext)
        k2q, k2v = dq + h / 2 * k1v, accel(p, q + h / 2 * k1q, dq + h / 2 * k1v, tau, ext)
        k3q, k3v = dq + h / 2 * k2v, accel(p, q + h / 2 * k2q, dq + h / 2 * k2v, tau, ext)
        k4q, k4v = dq + h * k3v, accel(p, q + h * k3q, dq + h * k3v, tau, ext)
        q = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        dq = dq + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return q, dq


def fk(p: ArmParams, q):
    x = p.l1 * np.cos(q[0]) + p.l2 * np.cos(q[0] + q[1])
    y = p.l1 * np.sin(q[0]) + p.l2 * np.sin(q[0] + q[1])
    return np.array([x, y])


def jacobian(p: ArmParams, q):
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array([[-p.l1 * s1 - p.l2 * s12, -p.l2 * s12], [p.l1 * c1 + p.l2 * c12, p.l2 * c12]])


def ik(p: ArmParams, xy, elbow=1):
    x, y = xy
    c2 = (x * x + y * y - p.l1**2 - p.l2**2) / (2 * p.l1 * p.l2)
    c2 = np.clip(c2, -1, 1)
    q2 = elbow * np.arccos(c2)
    q1 = np.arctan2(y, x) - np.arctan2(p.l2 * np.sin(q2), p.l1 + p.l2 * np.cos(q2))
    return np.array([q1, q2])


def energy(p: ArmParams, q, dq):
    """運動エネルギー＋位置エネルギー（摩擦なしの保存則の検算用）。"""
    T = 0.5 * dq @ mass_matrix(p, q) @ dq
    m2, lc2, _ = p.link2()
    y1 = p.l1 / 2 * np.sin(q[0])
    y2 = p.l1 * np.sin(q[0]) + lc2 * np.sin(q[0] + q[1])
    return T + p.g * (p.m1 * y1 + m2 * y2)


def expert_torque(p: ArmParams, q, dq, q_goal, kp=(60.0, 40.0), kd=(9.0, 6.0)):
    """熟練者の制御則: 重力補償＋関節 PD（目標速度 0）。名目パラメータを使う。"""
    e = q_goal - q
    tau = np.array(kp) * e - np.array(kd) * dq + gravity(p, q) + np.array([p.fc1, p.fc2]) * np.tanh(dq / 0.02)
    return np.clip(tau, -p.tau_max, p.tau_max)
