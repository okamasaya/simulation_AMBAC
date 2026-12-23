"""ROS 2 に依存しない、1 ステップずつ進められるシミュレーターの核.

機体とステージは ambac.field.assembly（configs/field/ の JSON）から組み立てる。
ROS がない環境（Windows など）でもこのファイルだけで試験できる。
"""
from __future__ import annotations

import mujoco
import numpy as np

from ambac.field.assembly import build, load

# Sim02 の腕＋脚の長方形ループ（度）。1 周（4 秒）で胴体が約 +2.98° 回る
LOOP_DEG = np.array([[-90, -90], [90, -90], [90, -30], [-90, -30], [-90, -90]], float)
LOOP_SEG = 1.0  # 1 辺の時間 [s]


def loop_target(t):
    """Sim02 のループの、時刻 t [s] での目標角（腕・脚）[rad]"""
    t = t % (4 * LOOP_SEG)
    k = min(int(t // LOOP_SEG), 3)
    s = np.clip(t / LOOP_SEG - k, 0.0, 1.0)
    s = 10 * s**3 - 15 * s**4 + 6 * s**5
    return np.radians(LOOP_DEG[k] + (LOOP_DEG[k + 1] - LOOP_DEG[k]) * s)


class Simulator:
    def __init__(self, robot="space_arm_leg", stage="space", max_joint_rate=2.0):
        """robot, stage: configs/field/ の名前、または同じ形の辞書
        max_joint_rate: 外から受けた目標角へ近づける速さの上限 [rad/s]（目標の急変で発散させないため）"""
        spec = load("robots", robot) if isinstance(robot, str) else robot
        stage_spec = load("stages", stage) if isinstance(stage, str) else stage
        xml, self.joints = build(spec, stage_spec)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        if stage_spec.get("gravity", 9.80665) == 0:
            # 無重力では角運動量の保存が要るので、1 次の implicitfast ではなく RK4 を使う（docs/13）
            self.m.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        J, A = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR
        jid = [mujoco.mj_name2id(self.m, J, j) for j in self.joints]
        self.qadr = self.m.jnt_qposadr[jid]
        self.vadr = self.m.jnt_dofadr[jid]
        self.act = np.array([mujoco.mj_name2id(self.m, A, j) for j in self.joints], int)
        names = [mujoco.mj_id2name(self.m, A, i) for i in range(self.m.nu)]
        self.drives = [i for i, n in enumerate(names) if n.startswith("drive_")]
        self.drive_side = [1 if "_L_" in names[i] else -1 if "_R_" in names[i] else 0 for i in self.drives]
        self.can_turn = any(self.drive_side)
        track = spec["base"].get("track", {})
        linked = spec["base"]["type"] == "linked_track"
        self.drive_radius = track.get("sprocket_radius", 0.10) if linked else track.get("wheel_radius", 0.08)
        self.gauge = track.get("gauge", 0.45)
        self.floating = self.m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
        self.base_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.has_loop = self.joints == ["arm_pitch", "leg_pitch"]
        self.loop = False
        limit = np.full(len(self.joints), float(max_joint_rate))
        k = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_NUMERIC, "speed_limit")
        if k >= 0:
            a = self.m.numeric_adr[k]
            v = self.m.numeric_data[a:a + len(limit)]
            limit = np.where(v > 0, np.minimum(limit, v), limit)
        self.rate = limit
        self.spin = np.zeros(3)      # 最初の状態での胴体の角速度（胴体座標）[rad/s]。reset のたびに与える
        self.reset()

    def reset(self, q=None):
        mujoco.mj_resetData(self.m, self.d)
        q = np.zeros(len(self.joints)) if q is None else np.asarray(q, float)
        self.d.qpos[self.qadr] = q
        self.d.ctrl[self.act] = q
        if self.floating:
            self.d.qvel[3:6] = self.spin
        self.target = q.copy()
        self.loop = False
        self.traj = None; self.traj_id = None; self.traj_end = None
        mujoco.mj_forward(self.m, self.d)

    def set_spin(self, w):
        """最初の状態に、胴体の回転 w [rad/s]（胴体座標）を残す。宇宙のステージで、浮いている機体だけ"""
        w = np.asarray(w, float)
        if w.shape != (3,) or not np.isfinite(w).all():
            raise ValueError("回転は有限の値 3 つで与える")
        if w.any() and (not self.floating or self.m.opt.gravity.any()):
            raise ValueError("始めの回転は、宇宙のステージの浮いている機体だけで使える")
        self.spin = w
        self.reset()

    def start_loop(self):
        """Sim02 のループを最初から繰り返す（腕 1 本＋脚 1 本の機体だけ）"""
        if not self.has_loop:
            raise ValueError("ループの手本は space_arm_leg の機体だけで使える")
        self.reset(loop_target(0.0))
        self.loop = True

    def set_targets(self, names, positions):
        """関節の目標角 [rad] を名前で指定する（指定しなかった関節はそのまま）。不正な指令は ValueError で、何も変えない"""
        if len(names) != len(positions):
            raise ValueError("name と position の数が違う")
        new = self.target.copy()
        for n, p in zip(names, positions):
            if n not in self.joints:
                raise ValueError(f"関節 {n} はない（使える関節: {self.joints}）")
            if not np.isfinite(p):
                raise ValueError(f"関節 {n} の目標角が有限の値ではない")
            new[self.joints.index(n)] = p
        if self.loop:   # 手本のループから、いまの目標角を起点に引き継ぐ
            self.loop = False
        self.traj = None
        self.target = new

    def set_trajectory(self, names, times, positions, key=None):
        """関節の経路をまとめて受け、今から自分の時計でたどる（指令が途切れても形が崩れない。docs/44 の F267）.
        times: 受けた時からの時刻 [s]、positions: 時刻ごとの目標角 [rad]。key が今の（終えた）経路と同じなら、送り直しとみて何もしない。
        終わると traj_end に終わった時刻が入る。不正な経路は ValueError で、何も変えない"""
        if key is not None and key == self.traj_id:
            return False
        t, p = np.asarray(times, float), np.asarray(positions, float)
        bad = [n for n in names if n not in self.joints]
        if bad or len(set(names)) != len(names):
            raise ValueError(f"関節の名前が正しくない（{bad or names}。使える関節: {self.joints}）")
        if t.ndim != 1 or len(t) == 0 or p.shape != (len(t), len(names)):
            raise ValueError("経路の点と時刻・関節の数が合わない")
        if not (np.isfinite(t).all() and np.isfinite(p).all()) or t[0] < 0 or (np.diff(t) <= 0).any():
            raise ValueError("経路の時刻は 0 以上で増えていくこと。値は有限であること")
        full = np.tile(self.target, (len(t), 1))
        full[:, [self.joints.index(n) for n in names]] = p
        if t[0] > 0:
            t, full = np.r_[0.0, t], np.vstack([self.target, full])
        self.loop = False
        self.traj, self.traj_id, self.traj_end = (self.d.time, t, full), key, None
        return True

    def set_velocity(self, vx, wz=0.0):
        """台車の速さ vx [m/s] と旋回 wz [rad/s]。旋回は左右 2 本の履帯の機体だけ（滑るので実際の旋回は遅くなる）"""
        if not (np.isfinite(vx) and np.isfinite(wz)):
            raise ValueError("速度が有限の値ではない")
        for i, side in zip(self.drives, self.drive_side):
            self.d.ctrl[i] = (vx - side * wz * self.gauge / 2) / self.drive_radius

    def step(self, n=1):
        dt = self.m.opt.timestep
        for _ in range(n):
            if self.loop:
                self.target = loop_target(self.d.time)
                self.d.ctrl[self.act] = self.target
            else:
                if self.traj is not None:
                    t0, tt, pp = self.traj
                    s = self.d.time - t0
                    k = min(max(int(np.searchsorted(tt, s, side="right")) - 1, 0), max(len(tt) - 2, 0))
                    a = 1.0 if s >= tt[-1] or len(tt) == 1 else (s - tt[k]) / (tt[k + 1] - tt[k])
                    self.target = pp[-1].copy() if a == 1.0 else pp[k] + a * (pp[k + 1] - pp[k])
                c = self.d.ctrl[self.act]
                self.d.ctrl[self.act] = c + np.clip(self.target - c, -self.rate * dt, self.rate * dt)
                if self.traj is not None and s >= tt[-1] and np.abs(self.target - self.d.ctrl[self.act]).max() < 1e-9:
                    self.traj, self.traj_end = None, self.d.time
            t = self.d.time
            mujoco.mj_step(self.m, self.d)
            if self.d.time <= t or not np.isfinite(self.d.qpos).all():
                raise RuntimeError("計算が発散した")

    def joint_state(self):
        return self.d.qpos[self.qadr].copy(), self.d.qvel[self.vadr].copy(), self.d.actuator_force[self.act].copy()

    def base_pose(self):
        """位置 xyz と四元数 xyzw（ROS の並び）"""
        q = self.d.xquat[self.base_id]
        return self.d.xpos[self.base_id].copy(), np.array([q[1], q[2], q[3], q[0]])

    def base_twist(self):
        """胴体の座標系での並進速度 [m/s] と角速度 [rad/s]"""
        if not self.floating:
            return np.zeros(3), np.zeros(3)
        R = self.d.xmat[self.base_id].reshape(3, 3)
        return R.T @ self.d.qvel[:3], self.d.qvel[3:6].copy()   # 自由関節の角速度は、もともと胴体の座標系

    def shapes(self):
        """表示用の基本形状 [(種類, 位置, 四元数 xyzw, 全長の寸法 xyz, rgba)]。カプセルは円柱＋球 2 つに分ける"""
        out = []
        G = mujoco.mjtGeom
        quat = np.zeros(4)
        for i in range(self.m.ngeom):
            p, R, s = self.d.geom_xpos[i].copy(), self.d.geom_xmat[i], self.m.geom_size[i]
            mujoco.mju_mat2Quat(quat, R)
            q = np.array([quat[1], quat[2], quat[3], quat[0]])
            c, t = self.m.geom_rgba[i].copy(), self.m.geom_type[i]
            if t == G.mjGEOM_PLANE:
                out.append(("box", p - [0, 0, 0.005], q, np.array([2 * s[0], 2 * s[1], 0.01]), c))
            elif t == G.mjGEOM_BOX:
                out.append(("box", p, q, 2 * s, c))
            elif t == G.mjGEOM_SPHERE:
                out.append(("sphere", p, q, np.full(3, 2 * s[0]), c))
            elif t in (G.mjGEOM_CYLINDER, G.mjGEOM_CAPSULE):
                out.append(("cylinder", p, q, np.array([2 * s[0], 2 * s[0], 2 * s[1]]), c))
                if t == G.mjGEOM_CAPSULE:
                    z = R.reshape(3, 3)[:, 2] * s[1]
                    out += [("sphere", p + e * z, q, np.full(3, 2 * s[0]), c) for e in (-1, 1)]
        return out
