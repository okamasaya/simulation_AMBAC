"""強化学習用の小さな物理環境: 2 リンクアームのリーチング（gym 互換の reset/step）.

gymnasium には依存しない。API は gymnasium.Env と同じ形:
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)

行動 action = 重力補償に足す残差トルク u [N m]（2 次元、[-4, 4] に切る）。
discrete=True にすると 9 通り（各関節 {-2, 0, +2} N m）の離散行動になる。
gravity_assist=False にすると重力補償なしの生トルク制御（難しい版）。

報酬（1 ステップ dt=0.05 s）:
    r = -dist/0.10  - 0.01*|u|^2  - 0.2*|v_ee|      （距離・労力・先端速度）
        + 1.0   （目標 2 cm 以内かつ先端速度 0.05 m/s 未満 = 「止まって保持」）
    10 ステップ続けて保持できたら成功: +10 で terminated
    関節 2 が [0.05, 2.9] rad の外（肘の可動域外）: -10 - 3*(残りステップ数) で terminated
    60 ステップ（3 s）で truncated
「止める」（ブレーキ）ができないと保持ボーナスが入らない設計にしている（docs/40 §40.3）。
"""
from __future__ import annotations

import numpy as np

try:
    from . import physics as ph
except ImportError:  # スクリプトとして直接読んだとき
    import physics as ph

OBS_NAMES = ["q1", "q2", "dq1", "dq2", "ee_x", "ee_y", "goal_x", "goal_y", "dx", "dy"]
DISCRETE_LEVELS = (-2.0, 0.0, 2.0)


class ArmReachEnv:
    dt = 0.05
    max_steps = 60
    hold_steps = 10
    u_max = 4.0

    def __init__(self, params: ph.ArmParams | None = None, discrete=False, gravity_assist=True,
                 payload_range=(0.0, 0.5), obs_noise=0.0):
        self.p0 = params or ph.ArmParams()
        self.discrete = discrete
        self.gravity_assist = gravity_assist
        self.payload_range = payload_range
        self.obs_noise = obs_noise
        self.rng = np.random.default_rng()
        self.n_actions = 9 if discrete else None

    # --- gym 互換 API ---------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r = self.rng
        self.p = self.p0.with_(payload=float(r.uniform(*self.payload_range)))
        self.q = np.array([r.uniform(-1.4, -0.6), r.uniform(0.3, 1.2)])
        self.dq = np.zeros(2)
        while True:  # 届く範囲の目標
            g = np.array([r.uniform(0.15, 0.55), r.uniform(-0.35, 0.40)])
            if 0.12 < np.linalg.norm(g) < 0.60:
                break
        self.goal = g
        self.t = 0
        self.held = 0
        return self._obs(), {"payload": self.p.payload}

    def action_to_u(self, action):
        if self.discrete:
            a = int(action)
            return np.array([DISCRETE_LEVELS[a // 3], DISCRETE_LEVELS[a % 3]])
        return np.clip(np.asarray(action, float), -self.u_max, self.u_max)

    def step(self, action):
        u = self.action_to_u(action)
        tau = u + (ph.gravity(self.p, self.q) if self.gravity_assist else 0.0)
        self.q, self.dq = ph.step(self.p, self.q, self.dq, tau, self.dt, substeps=10)
        self.t += 1
        ee = ph.fk(self.p, self.q)
        v = ph.jacobian(self.p, self.q) @ self.dq
        dist = float(np.linalg.norm(self.goal - ee))
        speed = float(np.linalg.norm(v))
        r = -dist / 0.10 - 0.01 * float(u @ u) - 0.2 * speed
        holding = dist < 0.02 and speed < 0.05
        self.held = self.held + 1 if holding else 0
        r += 1.0 if holding else 0.0
        terminated, truncated, outcome = False, False, ""
        if not (0.05 <= self.q[1] <= 2.9):
            # 早く壊れたほうが得、にならないよう残りステップ分の罰も科す（docs/40 F244）
            r -= 10.0 + 3.0 * (self.max_steps - self.t)
            terminated, outcome = True, "joint_limit"
        elif self.held >= self.hold_steps:
            r += 10.0
            terminated, outcome = True, "success"
        elif self.t >= self.max_steps:
            truncated, outcome = True, "timeout"
        info = {"dist": dist, "ee_speed": speed, "holding": holding, "outcome": outcome,
                "tau1": float(tau[0]), "tau2": float(tau[1])}
        return self._obs(), float(r), terminated, truncated, info

    # --- 補助 -----------------------------------------------------------
    def _obs(self):
        ee = ph.fk(self.p, self.q)
        o = np.concatenate([self.q, self.dq, ee, self.goal, self.goal - ee])
        if self.obs_noise:
            o = o + self.rng.normal(0, self.obs_noise, o.shape)
        return o

    def expert_u(self, kp=(8.0, 3.0), kd=(1.2, 0.4)):
        """参考方策: IK で目標関節角を出し、関節 PD（重力補償は環境側）。"""
        qg = ph.ik(self.p, self.goal, elbow=1)
        u = np.array(kp) * (qg - self.q) - np.array(kd) * self.dq
        return np.clip(u, -self.u_max, self.u_max)


def u_to_discrete(u, dead=0.3):
    """連続の残差トルクを 9 クラスへ（|u|<dead は 0、それ以外は符号）。"""
    idx = [0 if x < -dead else (2 if x > dead else 1) for x in u]
    return idx[0] * 3 + idx[1]


if __name__ == "__main__":
    env = ArmReachEnv()
    for name, pol in [("expert", lambda e: e.expert_u()), ("zero", lambda e: np.zeros(2))]:
        res = []
        for s in range(20):
            env.reset(seed=s)
            R, done = 0.0, False
            while not done:
                _, r, te, tr, info = env.step(pol(env))
                R += r
                done = te or tr
            res.append((R, info["outcome"]))
        Rs = np.array([r for r, _ in res])
        print(f"{name}: return {Rs.mean():.1f} ± {Rs.std():.1f}, success {sum(o == 'success' for _, o in res)}/20")
