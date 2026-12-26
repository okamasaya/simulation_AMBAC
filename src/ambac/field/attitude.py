"""宇宙での 3 次元姿勢制御: 手足の動きだけで、胴体を四元数で与えた目標の姿勢へ向ける.

全角運動量 L = 0 のとき  H_b(q) ω + H_j(q) q' = 0  なので  ω = −M(q) q',  M = H_b⁻¹ H_j
（ω: 胴体の角速度・機体座標。H は MuJoCo の mj_angmomMat。世界座標の行列だが、胴体を単位姿勢に置けば機体座標になる）

1. Direct  : M の擬似逆行列で q' を求め、胴体を直接回す。3 軸以上の関節が要る。腕が動く範囲のぶんしか回せない
2. Cyclic  : 腕で円錐を 1 周描いて元の姿勢へ戻す（Sim07）。1 周ごとに少し回る。2 軸の腕 1 本でも、何周もして大きく回せる
   1 周終わるごとに姿勢を測り、残りの誤差に合う円錐（軸と半頂角と向き）を選び直す
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ..frames import error_body
from .assembly import build, load

N_PATH = 72          # 1 周の経路を分ける数
CLEAR = 0.02         # 腕と胴体・ほかの腕の間に空ける距離 [m]
YAW_MAX, PITCH_MAX = np.radians(170), np.radians(75)    # 肩の範囲。俯仰 ±90° は旋回の軸と重なる（ジンバルロック）


def smooth(s):
    """0 → 1、両端で速度と加速度が 0（最小ジャーク）"""
    s = np.clip(s, 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s)


class Body:
    """制御の側が持つ機体のモデル（動かす側のモデルとは別。質量の誤差を試すため）"""

    def __init__(self, robot):
        robot = load("robots", robot) if isinstance(robot, str) else robot
        self.robot = robot
        xml, self.joints = build(robot, load("stages", "space"))
        self.m = mujoco.MjModel.from_xml_string(xml); self.d = mujoco.MjData(self.m)
        self.nj = len(self.joints); self.n_arm = self.nj // 2
        self.H = np.zeros((3, self.m.nv))
        name = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in self.m.geom_bodyid]
        self.arm_geoms = [[g for g, n in enumerate(name) if n.startswith(a["name"] + "_")] for a in robot["arms"]]
        self.base_geom = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "base")

    def _set(self, q):
        self.d.qpos[:3] = 0; self.d.qpos[3:7] = [1, 0, 0, 0]; self.d.qpos[7:] = q
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)

    def M(self, q):
        """ω = −M(q) q'（L = 0）"""
        self._set(q); mujoco.mj_angmomMat(self.m, self.d, self.H, 0)
        return np.linalg.solve(self.H[:, 3:6], self.H[:, 6:])

    def clearance(self, q):
        """腕と、胴体・ほかの腕の間の最短距離 [m]"""
        self._set(q); ft = np.zeros(6); g = [1.0]
        for i, A in enumerate(self.arm_geoms):
            others = [self.base_geom] + [b for B in self.arm_geoms[i + 1:] for b in B]
            g += [mujoco.mj_geomDistance(self.m, self.d, a, b, 1.0, ft) for a in A for b in others]
        return min(g)

    def allowed(self, path):
        """関節の範囲と隙間を、経路のすべての点で満たすか"""
        if np.abs(path[:, 0::2]).max() > YAW_MAX or np.abs(path[:, 1::2]).max() > PITCH_MAX:
            return False
        return all(self.clearance(q) >= CLEAR for q in path)

    def turn_quats(self, path):
        """経路の各点での胴体の姿勢（始めの機体座標から見た四元数 xyzw の列、始めは単位）。
        Rotation を 1 歩ずつ作ると遅いので、四元数のまま掛ける（段階 43。結果は Rotation の掛け算と丸め誤差の範囲で同じ）"""
        H = np.empty((len(path) - 1, 3, self.m.nv))
        for i, q in enumerate((path[:-1] + path[1:]) / 2):      # M を 1 つずつ解かず、まとめて解く
            self._set(q); mujoco.mj_angmomMat(self.m, self.d, H[i], 0)
        r = -np.linalg.solve(H[:, :, 3:6], np.einsum("nij,nj->ni", H[:, :, 6:], np.diff(path, axis=0))[..., None])[..., 0]
        return self._chain(r)

    def drift_quats(self, path, dt, w):
        """turn_quats と同じだが、回転が残っているとき。関節が path の各点を dt（点の間の時間の列）でたどる。w: 始めの胴体の角速度（関節は止まっている）
        角運動量 L = H_b(始め) w が一定なので、腕の形が変わると流れの速さも変わる（段階 50）。L の向きは、1 回目の計算で出した姿勢で直す"""
        H = np.empty((len(path), 3, self.m.nv))
        for i, q in enumerate(np.vstack([path[:1], (path[:-1] + path[1:]) / 2])):
            self._set(q); mujoco.mj_angmomMat(self.m, self.d, H[i], 0)
        L = H[0, :, 3:6] @ w; H = H[1:]; b = np.empty((len(H), 3, 2)); b[..., 0] = -np.einsum("nij,nj->ni", H[:, :, 6:], np.diff(path, axis=0))
        b[..., 1] = L; x = np.linalg.solve(H[:, :, 3:6], b); Q = self._chain(x[..., 0] + x[..., 1] * dt[:, None])
        b[..., 1] = Rotation.from_quat(Q[:-1]).inv().apply(L); x = np.linalg.solve(H[:, :, 3:6], b)
        return self._chain(x[..., 0] + x[..., 1] * dt[:, None])

    @staticmethod
    def _chain(r):
        """小さい回転 r（回転ベクトルの列）を順に掛けた四元数（始めは単位）"""
        th = np.linalg.norm(r, axis=1); k = np.where(th > 1e-12, np.sin(th / 2) / np.maximum(th, 1e-300), 0.5)
        dq = np.c_[r * k[:, None], np.cos(th / 2)]; out = np.empty((len(r) + 1, 4)); out[0] = (0, 0, 0, 1)
        x, y, z, w = 0.0, 0.0, 0.0, 1.0
        for i, (b1, b2, b3, b0) in enumerate(dq.tolist(), 1):     # q ← q ⊗ dq（右から掛ける = Rotation の R * dR）
            x, y, z, w = (w * b1 + x * b0 + y * b3 - z * b2, w * b2 - x * b3 + y * b0 + z * b1,
                          w * b3 + x * b2 - y * b1 + z * b0, w * b0 - x * b1 - y * b2 - z * b3)
            out[i] = (x, y, z, w)
        return out

    def turn(self, path):
        """関節がこの経路をたどったときの、胴体の回転（Rotation、始めの機体座標から見た終わりの姿勢）。速さによらない"""
        return Rotation.from_quat(self.turn_quats(path)[-1])


def duration(path, rate, settle):
    """経路をたどって落ち着くまでの時間 [s]（1.875 = 最小ジャークの最大速度 / 平均速度）"""
    return 1.875 * np.abs(np.diff(path, axis=0)).max(1).sum() / rate + settle


def cone_path(home, p, n=N_PATH):
    """home（ψ, α）→ 円錐の上の一番近い点 → 1 周 → home。p = (軸の方位角, 軸の仰角, 半頂角, 向き ±1)"""
    az, el, beta, sgn = p
    axis = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    u0 = np.array([np.cos(home[1]) * np.cos(home[0]), np.cos(home[1]) * np.sin(home[0]), np.sin(home[1])])
    e1 = u0 - (u0 @ axis) * axis
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.cross(axis, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
    ph = np.linspace(0, 2 * np.pi, n + 1)[:, None] * sgn
    u = np.cos(beta) * axis + np.sin(beta) * (np.cos(ph) * e1 + np.sin(ph) * e2)
    yaw = np.unwrap(np.r_[home[0], np.arctan2(u[:, 1], u[:, 0])]); pitch = np.arcsin(np.clip(u[:, 2], -1, 1))
    start = np.array([yaw[1], pitch[0]]); s = np.linspace(0, 1, n // 6 + 1)[:, None]
    go = np.asarray(home) + s * (start - home)
    loop = np.c_[yaw[1:], pitch]
    if abs(loop[-1, 0] - loop[0, 0]) > 1e-6:      # 旋回の軸を囲む円錐は、旋回が 1 周ずれて戻れない
        return None
    return np.vstack([go[:-1], loop, go[::-1][1:]])


class Cyclic:
    """1 周ごとに円錐を選ぶ計画"""

    def __init__(self, body, home=None):
        self.b = body; k = body.n_arm
        sides = [np.sign(a["mount"][1]) for a in body.robot["arms"]]
        self.home = np.ravel([[s * np.radians(50), 0.0] for s in sides]) if home is None else np.asarray(home, float)
        self.lib = []
        for arm in range(k):
            for az in np.radians(np.arange(0, 181, 15)) * sides[arm]:
                for el in np.radians(np.arange(-75, 76, 15)):
                    for beta in np.radians(np.arange(10, 71, 10)):
                        path = self.path([(arm, (az, el, beta, 1))])
                        if path is not None and body.allowed(path):
                            for sgn in (1, -1):
                                p = (az, el, beta, sgn)
                                self.lib.append((arm, p, body.turn(self.path([(arm, p)]))))
        self.turns = Rotation.concatenate([x[2] for x in self.lib])
        self.travel = np.array([duration(self.path([x[:2]]), 1.0, 0.0) for x in self.lib])     # rate 1 rad/s のときの時間
        self.max_turn = np.degrees(self.turns.magnitude().max())

    def path(self, moves):
        """moves: [(腕の番号, 円錐)]。順に動かす経路（関節 nj 個）。動かさない腕は home のまま"""
        out = []
        for arm, p in moves:
            i = slice(2 * arm, 2 * arm + 2); c = cone_path(self.home[i], p)
            if c is None:
                return None
            q = np.tile(self.home, (len(c), 1)); q[:, i] = c; out.append(q)
        return np.vstack(out)

    def choose(self, e, w=None, rate=3.0, settle=0.3, refine_below=1.3):
        """残りの誤差 e（機体座標の回転ベクトル）を一番減らす 1 周を返す。(経路, 予測の回転, 円錐) か None（減らせない）
        w: 腕を止めているときの胴体の角速度（機体座標、ジャイロ）。0 でないとき、1 周の間に w × 時間だけ流れる分を見込む"""
        T = Rotation.from_rotvec(e); now = np.linalg.norm(e); w = np.zeros(3) if w is None else np.asarray(w)
        drift = lambda sec: Rotation.from_rotvec(np.multiply.outer(sec, w))
        rest = ((self.turns * drift(self.travel / rate + settle)).inv() * T).magnitude()
        if w.any():
            now = np.linalg.norm((drift(np.median(self.travel) / rate + settle).inv() * T).as_rotvec())    # 何もしないとき
        k = int(np.argmin(rest)); arm, p, R = self.lib[k]; best = rest[k]
        if now < np.radians(self.max_turn) * refine_below:    # 終わりに近いときは、円錐の形を連続に調整する
            for k2 in np.argsort(rest)[:4]:
                a2, p2, _ = self.lib[k2]

                def cost(x):
                    path = self.path([(a2, (x[0], x[1], x[2], p2[3]))])
                    if path is None or not 0.02 < x[2] < 1.3:
                        return 10.0
                    return ((self.b.turn(path) * drift(duration(path, rate, settle))).inv() * T).magnitude()
                s = minimize(cost, p2[:3], method="Nelder-Mead",
                             options=dict(maxfev=90, initial_simplex=np.array(p2[:3]) + np.vstack([np.zeros(3), 0.15 * np.eye(3)])))
                if s.fun < best and self.b.allowed(self.path([(a2, (*s.x, p2[3]))])):
                    arm, p, best = a2, (*s.x, p2[3]), s.fun
        if best >= now:
            return None
        path = self.path([(arm, p)])
        return path, self.b.turn(path) * drift(duration(path, rate, settle)), (arm, p)


class Direct:
    """胴体の角速度を直接指令する（関節 3 軸以上）。余った自由度で home に近い姿勢を保つ"""

    def __init__(self, body, home, gain=2.0, rate_max=2.0, damp=1e-3, home_gain=0.5):
        self.b, self.home, self.gain, self.rate_max, self.damp, self.home_gain = body, home, gain, rate_max, damp, home_gain

    def rate(self, q, e):
        M = self.b.M(q); J = -M
        P = J.T @ np.linalg.inv(J @ J.T + self.damp**2 * np.eye(3))
        null = np.eye(len(q)) - P @ J
        qd = P @ (self.gain * e) + null @ (self.home_gain * (self.home - q))
        return qd / max(1.0, np.abs(qd).max() / self.rate_max)


class Plant:
    """動かす側（MuJoCo）。spec は制御の側のモデルと違ってよい"""

    def __init__(self, robot, home, R0=None, w0=None, dt=5e-4, integrator="RK4"):
        robot = load("robots", robot) if isinstance(robot, str) else robot
        xml, _ = build(robot, load("stages", "space"), timestep=dt)
        self.m = mujoco.MjModel.from_xml_string(xml); self.d = mujoco.MjData(self.m)
        self.m.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + integrator.upper())
        self.d.qpos[7:] = home; self.d.ctrl[:] = home
        if R0 is not None:
            self.d.qpos[3:7] = R0.as_quat(scalar_first=True)
        if w0 is not None:
            self.d.qvel[3:6] = w0
        mujoco.mj_forward(self.m, self.d)
        self.tau = 0.0; self.rec = []; self.rec_dt = None; self.L0 = self.momentum()

    @property
    def R(self):
        return Rotation.from_quat(self.d.qpos[3:7], scalar_first=True)

    def step(self, ctrl):
        self.d.ctrl[:] = ctrl; mujoco.mj_step(self.m, self.d)
        if self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or not np.isfinite(self.d.qpos).all():
            raise RuntimeError("計算が発散した")
        self.tau = max(self.tau, float(np.abs(self.d.actuator_force).max()))
        if self.rec_dt and self.d.time >= len(self.rec) * self.rec_dt:
            self.rec.append(self.d.qpos.copy())

    def momentum(self):
        mujoco.mj_forward(self.m, self.d); mujoco.mj_subtreeVel(self.m, self.d)
        return self.d.subtree_angmom[1].copy()

    def follow(self, path, rate):
        """経路を、関節の速さの最大が rate [rad/s] になる時間でたどる（始めと終わりは止まる）"""
        s = np.r_[0, np.cumsum(np.abs(np.diff(path, axis=0)).max(1))]
        T = 1.875 * s[-1] / rate; t0 = self.d.time      # 1.875 = 最小ジャークの最大速度 / 平均速度
        keep = np.r_[True, np.diff(s) > 1e-12]
        while (t := self.d.time - t0) < T:
            x = s[-1] * smooth(t / T)
            self.step([np.interp(x, s[keep], path[keep, j]) for j in range(path.shape[1])])

    def hold(self, sec):
        c = self.d.ctrl.copy(); t0 = self.d.time
        while self.d.time - t0 < sec - 1e-9:
            self.step(c)
        if np.linalg.norm(self.momentum() - self.L0) > 0.02:      # 外力はないので、変わったら計算の誤り
            raise RuntimeError(f"角運動量が保存していない（{self.momentum()}）")


def slew(plan, plant, R_target, tol=np.radians(0.5), rate=3.0, max_cycles=200, settle=0.3, sense=None, drift=True, keep=0.0, hold_plan=None):
    """1 周ごとに姿勢を測って目標へ向ける。drift: 残っている回転（ジャイロの値）を見込むか
    keep: 届いた後、この時間 [s] だけ目標を保ち続ける（ずれが tol を超えたら 1 周する）
    hold_plan: 保つ間だけ使う計画（省略時は plan）。戻り値: 記録の辞書"""
    sense = sense or (lambda R: R)
    log = [np.degrees(np.linalg.norm(error_body(plant.R, R_target)))]; pred = []; moves = []
    reason = "周の上限"; t_ok = None; kept = []
    if hasattr(plan, "begin"):      # 始めと目標を知らせる（段階 42: 道筋からの外れを測るため）
        plan.begin(sense(plant.R), R_target)
    while len(pred) < max_cycles:
        e = error_body(sense(plant.R), R_target)
        if t_ok is not None:
            kept.append(np.degrees(np.linalg.norm(error_body(plant.R, R_target))))
        if np.linalg.norm(e) < tol:
            reason = "OK"; t_ok = plant.d.time if t_ok is None else t_ok
            if plant.d.time - t_ok >= keep:
                break
            plant.hold(0.1); continue
        if t_ok is not None and plant.d.time - t_ok >= keep:
            break
        w = plant.d.qvel[3:6].copy() if drift else np.zeros(3)
        c = (hold_plan if hold_plan and t_ok is not None else plan).choose(e, w if np.linalg.norm(w) > np.radians(0.02) else None, rate, settle)
        if c is None:
            reason = "これ以上減らせない"; break
        path, R, mv = c; before = plant.R
        plant.follow(path, rate); plant.hold(settle)
        pred.append(np.degrees(((before * R).inv() * plant.R).magnitude())); moves.append(mv)
        log.append(np.degrees(np.linalg.norm(error_body(plant.R, R_target))))
    return dict(result=reason, cycles=len(pred), time=float(plant.d.time), t_ok=t_ok, kept=kept, error=log, predict_error=pred, moves=moves, tau=plant.tau)


def point(direct, plant, R_target, T=4.0, sense=None):
    """直接回して、目標へ細かく合わせる。関節の範囲か隙間の限界に来たら、そこで止まる。戻り値: (結果, 残りの誤差 [deg])"""
    sense = sense or (lambda R: R)
    c = plant.d.ctrl.copy(); every = round(0.01 / plant.m.opt.timestep); reason = "OK"
    for k in range(round(T / plant.m.opt.timestep)):
        if k % every == 0:
            new = c + direct.rate(c, error_body(sense(plant.R), R_target)) * 0.01
            if not direct.b.allowed(new[None]):
                reason = "腕の限界"; break
            c = new
        plant.step(c)
    plant.hold(0.5)
    return reason, float(np.degrees(np.linalg.norm(error_body(plant.R, R_target))))


def direct_reach(direct, axis, step=np.radians(0.25), limit=np.radians(60)):
    """direct で、機体座標の軸 axis まわりに回せる角度 [rad]（home から、腕の限界まで。動力学は入れない）"""
    q = direct.home.copy(); R = Rotation.identity(); axis = np.asarray(axis, float) / np.linalg.norm(axis); ang = 0.0
    while ang < limit:
        e = error_body(R, Rotation.from_rotvec((ang + step) * axis))
        M = direct.b.M(q); J = -M; P = np.linalg.pinv(J, rcond=1e-3)
        dq = P @ e + (np.eye(len(q)) - P @ J) @ (0.02 * (direct.home - q))
        if np.abs(dq).max() > np.radians(15) or not direct.b.allowed((q + dq)[None]):
            break
        R = R * Rotation.from_rotvec(-direct.b.M(q + dq / 2) @ dq); q = q + dq; ang += step
    return ang
