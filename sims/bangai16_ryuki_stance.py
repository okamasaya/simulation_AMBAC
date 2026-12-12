"""番外編 16 の 4: 龍騎の構え（写真の通りの、大きく足を開いた深い腰の落とし方）を ambac-app のマネキンで作り直す（docs/39 39.9）.

ユーザーのダメ出し（2026-12-12）: 段階 35 の龍騎（足の開き ±0.20 m）は違う。演じた本人の写真（足を大きく開き、腰を膝の高さ近くまで落とし、
つま先を外へ向ける）に合わせる。腕は無視。腰を落とすときの足首などの動き方・負荷・重心を追う。

写真から読んだ数字（Claude の読み。遠近で足が大きく写るので控えめに）: 足首の間 1.1 m（身長 1.75 m の 0.63 倍）、
股関節の高さ 0.60 m、つま先を外へ 45°、胴を前へ 10°。左右は同じ形（写真の小さな左右差は今回は入れない）。

方法: 各キーの関節の角度を、足首の位置・足裏を床に平ら・つま先の向きに合わせて最小二乗で解く（左脚を解いて右は鏡）。
可動域は 2 通り: ふつう（ambac_py の既定）と、写真の構えに要るだけ広げた「演者」（股関節の開き 60°、足首の内外 40°）。
負荷: 左右同じ形なので、床の反力は左右の足に半分ずつ、前後の位置は重心の真下として、脚の関節トルク / 上限を出す。

出力: data/bangai16/ryuki_stance.json、apps/ambac-app/docs/kick_prep/R_*.json・R_actor_limits.json
実行: python bangai16_ryuki_stance.py
"""
import json
import math

import numpy as np
from ambac_py.rig.statics import contact_points, forward, joint_axes
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

import bangai16_kick_prep as K
from common import DATA

OUTD = DATA / "bangai16"
POSES = K.POSES
D = np.radians
NAMES = ["leftUpperLeg.x", "leftUpperLeg.y", "leftUpperLeg.z", "leftLowerLeg.x", "leftFoot.x", "leftFoot.y", "leftFoot.z"]
ACTOR = {"leftUpperLeg.z": ("hi", 60), "rightUpperLeg.z": ("lo", -60), "leftFoot.z": ("lo", -40), "rightFoot.z": ("hi", 40)}
KEYS = [  # 名前, 足首の間の半分 [m], 股関節の高さ [m], つま先の外向き [°], 胴の前傾 [°]
    ("足を開く", 0.55, 0.84, 45, 0),
    ("腰を半分落とす", 0.55, 0.72, 45, 5),
    ("腰を落とす", 0.55, 0.60, 45, 10),
]


def mirror(qL):
    q = dict(qL)
    for k, v in qL.items():
        q[k.replace("left", "right")] = v if k.endswith(".x") else -v
    return q


class Stance:
    def __init__(self, actor):
        self.st = K.Study()
        self.rig = self.st.rig
        self.J = {j.name: j for j in self.rig.joints}
        if actor:
            for nm, (side, deg) in ACTOR.items():
                setattr(self.J[nm], side, D(deg))
        self.Wf0 = forward(self.rig, {}).W["leftFoot"]
        c0 = contact_points(self.rig, forward(self.rig, {}))
        lf = [p[1] for p, _, nm in c0 if nm == "leftFoot"]
        self.tilt0 = max(lf) - min(lf)          # 休め姿勢でも、かかとの球とつま先のカプセルの低い点は高さが違う

    def solve(self, hw, hh, yaw, spine, x0=None):
        rig, J = self.rig, self.J
        lo = np.array([J[n].lo for n in NAMES]); hi = np.array([J[n].hi for n in NAMES])
        target = R.from_euler("y", D(yaw)).as_matrix()
        ankle_h = forward(rig, {}).P["leftFoot"][1] - 0.0     # 休め姿勢の足首の高さ（足裏が床のとき）

        def res(v):
            q = mirror(dict(zip(NAMES, v))); q["spine.x"] = D(spine)
            P = forward(rig, q)
            a, hp = P.P["leftFoot"], P.P["hips"]
            Rrel = P.W["leftFoot"] @ self.Wf0.T
            e = [3 * (a[0] - hp[0] - hw), 3 * (hp[1] - a[1] - (hh - ankle_h)), 1.0 * (a[2] - hp[2])]
            e += list(4 * (Rrel - target).ravel())
            return np.array(e)
        if x0 is None:
            x0 = D(np.array([-40, -5, 40, 60, 0, 0, -20]))
        x0 = np.clip(x0, lo + 1e-4, hi - 1e-4)
        s = least_squares(res, x0, bounds=(lo, hi))
        q = mirror(dict(zip(NAMES, s.x))); q["spine.x"] = D(spine)
        return q, s

    def torques(self, q):
        """左右に半分ずつの床の反力（前後は重心の真下、左右は各足首の真下）で、左脚の関節トルク / 上限."""
        rig = self.rig
        P = forward(rig, q); axes = joint_axes(rig, q, P)
        low = min(p[1] for p, _, _ in contact_points(rig, P))
        M = sum(s.mass for s in rig.segments.values())
        below = {nm: [nm] for nm in rig.sim}
        for nm in reversed(rig.sim):
            p = rig.bones[nm].sim_parent
            if p is not None:
                below[p] += below[nm]
        cop = np.array([P.P["leftFoot"][0], low, P.com_total[2]])
        out = {}
        for j in rig.joints:
            if j.bone not in ("leftUpperLeg", "leftLowerLeg", "leftFoot"):
                continue
            o = P.P[j.bone]
            mom = np.cross(cop - o, np.array([0.0, 0.5 * M * K.G, 0.0]))
            for k in below[j.bone]:
                s = rig.segments.get(k)
                if s is not None:
                    mom += np.cross(P.com[k] - o, np.array([0.0, -s.mass * K.G, 0.0]))
            t = float(-(mom @ axes[j.name]))
            out[j.name] = {"tau": t, "ratio": abs(t) / j.torque}
        return out

    def report(self, q):
        J = self.J
        r = self.st.stand(q)
        P = forward(self.rig, q)
        a, hp = P.P["leftFoot"], P.P["hips"]
        cps = contact_points(self.rig, P); low = min(p[1] for p, _, _ in cps)
        heel_up = (max(p[1] for p, _, nm in cps if nm == "leftFoot") - low) - self.tilt0   # 休め姿勢からの差
        at_lim = [n for n in NAMES if min(q[n] - J[n].lo, J[n].hi - q[n]) < D(1)]
        return dict(stand=r["standing"], margin=r["margin"], com_h=r["com"][1], stance=2 * (a[0] - hp[0]),
                    hip_h=float(hp[1] - low), foot_tilt_cm=100 * heel_up,
                    angles={n: math.degrees(q[n]) for n in NAMES}, at_limit=at_lim,
                    torque=self.torques(q))


def run(actor):
    s = Stance(actor)
    keys, rows, x0 = [("休め", {})], [], None
    for name, hw, hh, yaw, sp in KEYS:
        # いくつかの始めの値から解き、一番合うもの（膝を伸ばしたままの局所解を避ける）
        cands = [s.solve(hw, hh, yaw, sp, x) for x in (x0, D(np.array([-40, -5, 40, 60, 0, 0, -20])), D(np.array([-50, 0, 45, 80, -10, 5, -30])))]
        q, sol = min(cands, key=lambda c: c[1].cost)
        x0 = np.array([q[n] for n in NAMES])
        keys.append((name, q))
        rows.append({"key": name, "cost": float(sol.cost), **s.report(q)})
    # 間の歩も含めた余裕（キーの間を 10 歩）
    segs = []
    for (n0, a), (n1, b) in zip(keys, keys[1:]):
        ms = [s.st.stand(s.rig.clamp(K.lerp(a, b, i / 10)))["margin"] for i in range(11)]
        segs.append({"to": n1, "min_margin": min(ms)})
    return keys, rows, segs, s


def main():
    out = {}
    for tag, actor in (("R_normal", False), ("R_actor", True)):
        keys, rows, segs, s = run(actor)
        out[tag] = {"rows": rows, "segments": segs,
                    "keys": [[n, {k: float(v) for k, v in q.items() if abs(v) > 1e-12}] for n, q in keys]}
        print(f"== {tag}")
        for r, g in zip(rows, segs):
            tq = max(r["torque"].items(), key=lambda kv: kv[1]["ratio"])
            print(f"  {r['key']:8s} 足の開き {r['stance']:.2f} m 股関節の高さ {r['hip_h']:.2f} m 重心 {r['com_h']:.2f} m "
                  f"足裏の傾き {r['foot_tilt_cm']:.1f} cm 余裕 {100 * r['margin']:+.1f} (区間の最小 {100 * g['min_margin']:+.1f}) cm "
                  f"端 {r['at_limit']} 一番きつい {tq[0]} {tq[1]['ratio']:.2f}")
            print("      角度", {k.split('.')[0][4:] + '.' + k[-1]: round(v) for k, v in r["angles"].items()},
                  " トルク比", {k: round(v["ratio"], 2) for k, v in r["torque"].items()})
        for i, (n, q) in enumerate(keys):
            K.to_pose_file(n, q, POSES / f"{tag}_{i}.json")
    (POSES / "R_actor_limits.json").write_text(json.dumps({nm: {side: math.radians(deg)} for nm, (side, deg) in ACTOR.items()}, indent=2) + "\n")
    (OUTD / "ryuki_stance.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
