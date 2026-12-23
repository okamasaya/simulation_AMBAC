"""動きの受け渡しファイル（ambac-motion、JSON）を書く。ROS には依存しない.

Maya などの、ROS も MuJoCo もない所で動きを再生するための形。中身は docs/49 の 49.2。
部品の木（parts）、関節角、胴体の位置と向きを、時刻ごとに持つ。長さ m、角度 rad、時刻 s、z が上、四元数は xyzw。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FORMAT, VERSION = "ambac-motion", 1
N_CHECK = 6        # 答え合わせ用に、MuJoCo が計算した形状の位置を残す時刻の数


def _r(a, n=7):
    return (np.round(np.asarray(a, float), n) + 0.0).tolist()


def _xyzw(q):
    return np.asarray(q, float)[[1, 2, 3, 0]]


def _bodies_of_shapes(sim):
    """sim.shapes() の 1 つずつが、どの部品に付いているか（カプセルは 3 つに分かれる）"""
    G = mujoco.mjtGeom; n = {G.mjGEOM_PLANE: 1, G.mjGEOM_BOX: 1, G.mjGEOM_SPHERE: 1, G.mjGEOM_CYLINDER: 1, G.mjGEOM_CAPSULE: 3}
    return [int(sim.m.geom_bodyid[g]) for g in range(sim.m.ngeom) for _ in range(n.get(sim.m.geom_type[g], 0))]


def describe(sim):
    """部品の木。関節角を外から受け取れない関節（受動の車輪など）は、最初の位置で固定し、名前を fixed に入れる"""
    m, d = sim.m, sim.d
    parts, fixed = [], []
    name = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}" for b in range(m.nbody)]
    q0 = d.qpos.copy(); d.qpos[:] = m.qpos0; mujoco.mj_kinematics(m, d)
    try:
        shapes, owner = sim.shapes(), _bodies_of_shapes(sim)
        for b in range(m.nbody):
            joint = None
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
                if b == sim.base_id and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    continue
                if n not in sim.joints:
                    fixed.append(n or f"joint{j}"); continue
                if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or joint or np.abs(m.jnt_pos[j]).max() > 1e-9:
                    raise ValueError(f"関節 {n} は書き出せない形（回転の関節が 1 部品に 1 つ、部品の原点にあること）")
                joint = {"name": n, "axis": _r(m.jnt_axis[j])}
            R = d.xmat[b].reshape(3, 3)
            sh = [{"type": k, "pos": _r(R.T @ (p - d.xpos[b])), "quat": _r((Rotation.from_matrix(R).inv() * Rotation.from_quat(q)).as_quat()),
                   "size": _r(s), "rgba": _r(c, 4)} for (k, p, q, s, c), o in zip(shapes, owner) if o == b]
            parts.append({"name": name[b], "parent": None if b == 0 else name[m.body_parentid[b]], "pos": _r(m.body_pos[b]),
                          "quat": _r(_xyzw(m.body_quat[b])), "joint": joint, "shapes": sh})
    finally:
        d.qpos[:] = q0; mujoco.mj_forward(m, d)
    return parts, fixed


class Recording:
    """add() で 1 時刻ずつ足し、save() で書く。sim は形と答え合わせの計算だけに使う（動かさない）"""

    def __init__(self, sim):
        self.sim, (self.parts, self.fixed) = sim, describe(sim)
        self.clear()

    def clear(self):
        self.t, self.q, self.p, self.o = [], [], [], []

    def add(self, t, q, pos, quat):
        row = np.r_[t, q, pos, quat]
        if len(row) != 8 + len(self.sim.joints) or not np.isfinite(row).all() or (self.t and t <= self.t[-1]):
            raise ValueError("動きの値が正しくない（数、有限の値、増えていく時刻）")
        self.t.append(float(t)); self.q.append(np.array(q, float)); self.p.append(np.array(pos, float)); self.o.append(np.array(quat, float))

    def max_gap(self):
        return float(np.diff(self.t).max()) if len(self.t) > 1 else 0.0

    def check(self):
        """始めから整数秒の時刻（どの fps でもコマに乗る）での、形状の中心の位置。別の計算（MuJoCo）で求めた正解"""
        t = np.array(self.t) - self.t[0]
        when = sorted({int(x) for x in np.linspace(0, int(t[-1] + 1e-9), N_CHECK)})
        s, out = self.sim, []
        q, p, o = np.array(self.q), np.array(self.p), Slerp(t, Rotation.from_quat(self.o))
        keep = s.d.qpos.copy(); s.d.qpos[:] = s.m.qpos0
        for w in when:
            s.d.qpos[s.qadr] = [np.interp(w, t, c) for c in q.T]
            if s.floating:
                s.d.qpos[:3] = [np.interp(w, t, c) for c in p.T]; s.d.qpos[3:7] = o(w).as_quat()[[3, 0, 1, 2]]
            mujoco.mj_kinematics(s.m, s.d)
            out.append({"time": w, "shape_pos": [_r(x[1]) for x in s.shapes()]})
        s.d.qpos[:] = keep; mujoco.mj_forward(s.m, s.d)
        return out

    def save(self, path, name, source=""):
        if len(self.t) < 2:
            raise ValueError("動きが 2 時刻分ない（シミュレーターは動いているか）")
        s, path = self.sim, Path(path)
        base = mujoco.mj_id2name(s.m, mujoco.mjtObj.mjOBJ_BODY, s.base_id) if s.floating else None
        data = {"format": FORMAT, "version": VERSION, "name": name, "source": source, "up": "z", "base": base, "fixed": self.fixed,
                "parts": self.parts, "joints": list(s.joints),
                "start_time": round(self.t[0], 6), "time": _r(np.array(self.t) - self.t[0], 6),
                "joint_pos": _r(self.q, 6), "base_pos": _r(self.p, 6), "base_quat": _r(self.o, 7), "check": self.check()}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)       # 途中で止まっても、壊れたファイルを残さない
        return path


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT or data.get("version") != VERSION:
        raise ValueError(f"{path} は {FORMAT} の版 {VERSION} ではない")
    return data


def shape_positions(data, k):
    """ファイルの中身だけから求めた、k 番目の時刻の形状の中心（確かめる用）"""
    pose, out = {}, []
    q = dict(zip(data["joints"], data["joint_pos"][k]))
    for pt in data["parts"]:
        p, R = (np.zeros(3), Rotation.identity()) if pt["parent"] is None else pose[pt["parent"]]
        if pt["name"] == data["base"]:
            p, R = np.array(data["base_pos"][k]), Rotation.from_quat(data["base_quat"][k])
        else:
            p, R = p + R.apply(pt["pos"]), R * Rotation.from_quat(pt["quat"])
            if pt["joint"]:
                R = R * Rotation.from_rotvec(np.array(pt["joint"]["axis"]) * q[pt["joint"]["name"]])
        pose[pt["name"]] = p, R
        out += [p + R.apply(s["pos"]) for s in pt["shapes"]]
    return np.array(out)
