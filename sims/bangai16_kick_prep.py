"""番外編 16: キック前の溜めのポーズ（腰を落とす → 右足を後ろ・横・前上へ回して上げる）の重心の移動（docs/39）.

ユーザーの依頼（2026-12-12）: 龍騎・キバのキック前の、飛び上がる前のポーズの重心の移動を追う。腰を落とすのと、右足を逆回しして上げる。
体は ambac-app の自作の箱のマネキン（CC0）。動きの型だけを借りる（キャラクターの形は作らない）。
勢いのない止まった姿勢の連なり（準静的）。各歩を ambac_py の statics.stand（アプリの check.stand と同じ）で判定する。

A「そのまま」: 腰を落としたら、すぐ右足を回す。
B「先に左へ寄せる」: 右足を離す前に重心を左足の上へ寄せ、片足の間も各区間ごとに寄せ方を格子で探す。

出力: data/bangai16/summary.json、ambac-app で再生する姿勢ファイル apps/ambac-app/docs/kick_prep/*.json。
実行: python bangai16_kick_prep.py [run|sys]（ambac_py[server] が入った Python）
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from ambac_py.rig import statics
from ambac_py.rig.gltf import load_skeleton
from ambac_py.rig.mjcf import floor_height
from ambac_py.rig.model import build
from ambac_py.rig.statics import contact_points, forward, joint_axes

from common import DATA, ROOT

OUTD = DATA / "bangai16"
OUTD.mkdir(parents=True, exist_ok=True)
APP = ROOT / "apps" / "ambac-app"
MODEL = APP / "assets" / "models" / "mannequin.glb"
POSES = APP / "docs" / "kick_prep"
D = np.radians
G = 9.80665
N_SEG = 10          # 1 区間の歩数
STANCE = ("leftUpperLeg", "leftLowerLeg", "leftFoot")


def make_rig(mass=70.0):
    rig = build(load_skeleton(str(MODEL)), root="fixed", floor=True, facing="+z", total_mass=mass)
    return rig, floor_height(rig)


def lerp(a, b, t):
    return {k: (1 - t) * a.get(k, 0.0) + t * b.get(k, 0.0) for k in set(a) | set(b)}


def add(base, **kw):
    q = dict(base)
    q.update({k.replace("__", "."): D(v) for k, v in kw.items()})
    return q


CROUCH = add({}, leftUpperLeg__x=-40, rightUpperLeg__x=-40, leftLowerLeg__x=60, rightLowerLeg__x=60,
             leftFoot__x=-20, rightFoot__x=-20, spine__x=15)
LEG_KEYS = [
    ("右ひざを上げる", dict(rightUpperLeg__x=-35, rightLowerLeg__x=95, rightFoot__x=0)),
    ("後ろへ回す", dict(rightUpperLeg__x=25, rightLowerLeg__x=100, rightFoot__x=20)),
    ("横へ回す", dict(rightUpperLeg__x=-40, rightUpperLeg__z=-45, rightLowerLeg__x=70, rightFoot__x=0)),
    ("前に振り上げる", dict(rightUpperLeg__x=-110, rightUpperLeg__z=-5, rightLowerLeg__x=5, rightFoot__x=20)),
]
# キバ（39.6）: 軽く膝を曲げて立ち、右足を左側から円を描くように頭の高さへ（左下 → 左の中ほど → 左上 → 正面の一番上）
KIVA_START = add({}, leftUpperLeg__x=-10, rightUpperLeg__x=-10, leftLowerLeg__x=15, rightLowerLeg__x=15,
                 leftFoot__x=-5, rightFoot__x=-5)
def kiva_keys(top):
    return [
        ("左下へ", dict(rightUpperLeg__x=-30, rightUpperLeg__z=25, rightLowerLeg__x=25, rightFoot__x=10)),
        ("左の中ほどへ", dict(rightUpperLeg__x=-60, rightUpperLeg__z=30, rightLowerLeg__x=15, rightFoot__x=15)),
        ("左上へ", dict(rightUpperLeg__x=-90, rightUpperLeg__z=20, rightLowerLeg__x=5, rightFoot__x=20)),
        ("頭の高さへ", dict(rightUpperLeg__x=-top, rightUpperLeg__z=0, rightLowerLeg__x=0, rightFoot__x=20)),
    ]
GRID_SX_KIVA = (-25, -15, -5, 5, 15)
# キバ 2（39.10、ダメ出し 2）: 上半身はまったく動かさず（胴の傾き 0）、軸足はまっすぐ。釣り合いは軸足の傾き（股関節の内転＋足首）だけで取る
KIVA2_START = {}
def kiva2_keys(top):
    return [
        ("左下へ", dict(rightUpperLeg__x=-30, rightUpperLeg__z=25, rightLowerLeg__x=25, rightFoot__x=10)),
        ("左の中ほどへ", dict(rightUpperLeg__x=-70, rightUpperLeg__z=30, rightLowerLeg__x=15, rightFoot__x=15)),
        ("左上へ", dict(rightUpperLeg__x=-115, rightUpperLeg__z=20, rightLowerLeg__x=5, rightFoot__x=20)),
        ("頭の上へ", dict(rightUpperLeg__x=-top, rightUpperLeg__z=0, rightLowerLeg__x=0, rightFoot__x=20)),
    ]
# 寄せ方の格子（39.2）: 左の股関節の内転 L（足首は逆に L で足裏を床に平らに）、胴の左右の傾き sz、前後の傾き sx
GRID_L = range(0, 25, 2)
GRID_SZ = range(-25, 1, 5)
GRID_SX = (-10, 0, 10, 20)


def balance(q, L, sz, sx=None, both=True):
    kw = dict(leftUpperLeg__z=-L, leftFoot__z=L, spine__z=sz, chest__z=max(sz * 0.6, -15))
    if sx is not None:
        kw["spine__x"] = sx
    if both:
        kw.update(rightUpperLeg__z=-L, rightFoot__z=L)
    return add(q, **kw)


class Study:
    def __init__(self, mass=70.0, tol=0.01, hip_flex=None):
        self.rig, self.fl = make_rig(mass)
        self.tol = tol
        if hip_flex is not None:       # 柔らかい人: 右の股関節の前への曲げの範囲を広げる [°]
            for j in self.rig.joints:
                if j.name == "rightUpperLeg.x":
                    j.lo = -D(hip_flex)

    def stand(self, q):
        return statics.stand(self.rig, self.rig.clamp(q), floor=self.fl, tol=self.tol)

    def seg(self, a, b, n=N_SEG):
        return [self.stand(lerp(a, b, i / n)) for i in range(n + 1)]

    def min_margin(self, a, b, n=6):
        return min(r["margin"] for r in self.seg(a, b, n))

    def sequence(self, shift, start=CROUCH, start_name="腰を落とす", leg_keys=LEG_KEYS, grid_sx=GRID_SX, grid_sz=GRID_SZ):
        keys = [("休め", {}), (start_name, start)]
        prev, picks = start, []
        if shift:
            best = None
            for L, sz in itertools.product(GRID_L, grid_sz):
                k = balance(start, L, sz)
                # 両足のまま寄せる区間と、次に右足を上げた姿勢の、両方の余裕の小さい方を大きく
                s = min(self.min_margin(start, k), self.stand(add(k, **leg_keys[0][1]))["margin"])
                if best is None or s > best[0]:
                    best = (s, L, sz)
            prev = balance(start, best[1], best[2])
            keys.append(("左足へ寄せる", prev))
            picks.append({"key": "左足へ寄せる", "L": best[1], "sz": best[2]})
        for name, kw in leg_keys:
            k = add(prev, **kw)
            if shift:
                best = None
                for L, sz, sx in itertools.product(GRID_L, grid_sz, grid_sx):
                    kk = add(balance(prev, L, sz, sx, both=False), **kw)
                    s = self.min_margin(prev, kk)
                    if best is None or s > best[0] + 1e-9:
                        best = (s, kk, L, sz, sx)
                k = best[1]
                picks.append({"key": name, "L": best[2], "sz": best[3], "sx": best[4]})
            keys.append((name, k))
            prev = k
        return keys, picks

    def stance_torques(self, q):
        """片足立ち（左）で、床の反力が重心の真下に立つとしたときの、左脚の関節トルク / 上限."""
        rig = self.rig
        q = rig.clamp(q)
        P = forward(rig, q)
        axes = joint_axes(rig, q, P)
        low = min(p[1] for p, _, _ in contact_points(rig, P))
        M = sum(s.mass for s in rig.segments.values())
        cop = np.array([P.com_total[0], low, P.com_total[2]])
        below = {nm: [nm] for nm in rig.sim}
        for nm in reversed(rig.sim):
            p = rig.bones[nm].sim_parent
            if p is not None:
                below[p] += below[nm]
        out = {}
        for j in rig.joints:
            if j.bone not in STANCE:
                continue
            o = P.P[j.bone]
            mom = np.cross(cop - o, np.array([0.0, M * G, 0.0]))
            for k in below[j.bone]:
                s = rig.segments.get(k)
                if s is not None:
                    mom += np.cross(P.com[k] - o, np.array([0.0, -s.mass * G, 0.0]))
            tau = float(-(mom @ axes[j.name]))
            out[j.name] = {"tau": tau, "limit": j.torque, "ratio": abs(tau) / j.torque}
        return out

    def foot_head(self, q):
        """右足の一番高い点と、頭のてっぺんの、床からの高さ [m]."""
        q = self.rig.clamp(q)
        P = forward(self.rig, q)
        cps = contact_points(self.rig, P)
        low = min(p[1] for p, _, _ in cps)
        foot = max(p[1] + 2 * r for p, r, nm in cps if nm in ("rightFoot", "rightToes")) - low
        head = max(p[1] + 2 * r for p, r, nm in cps if nm == "head") - low
        return foot, head

    def run(self, shift, **kw):
        keys, picks = self.sequence(shift, **kw)
        start = kw.get("start", CROUCH)
        rows, segs = [], []
        for (n0, a), (n1, b) in zip(keys, keys[1:]):
            st = self.seg(a, b)
            ms = [r["margin"] for r in st]
            single = [i for i, r in enumerate(st) if len(r["contacts"]) == 1 and r["contacts"][0] == "leftFoot"]
            tq = {}
            for i in single:
                for nm, v in self.stance_torques(lerp(a, b, i / N_SEG)).items():
                    if v["ratio"] > tq.get(nm, {"ratio": -1})["ratio"]:
                        tq[nm] = v
            segs.append({"from": n0, "to": n1, "min_margin": min(ms), "end_margin": ms[-1],
                         "margins": ms, "contacts_end": st[-1]["contacts"],
                         "foot_head": self.foot_head(b),
                         "com": [r["com"] for r in st], "stance_worst": max(tq.items(), key=lambda kv: kv[1]["ratio"]) if tq else None})
            rows.append(st)
        first_out = next((s["to"] for s in segs if s["min_margin"] < 0), None)
        def to_left(q):   # 重心の、左の足首からの横の距離（右が負）
            q = self.rig.clamp(q)
            return self.stand(q)["com"][0] - forward(self.rig, q).P["leftFoot"][0]
        gap0 = to_left(start)
        gap1 = to_left(keys[2][1] if shift else keys[1][1])
        return {"keys": [[n, {k: float(v) for k, v in sorted(q.items()) if abs(v) > 1e-12}] for n, q in keys],
                "picks": picks, "segments": segs, "first_out": first_out,
                "min_margin": min(s["min_margin"] for s in segs),
                "shift_x_cm": 100 * (gap1 - gap0), "gap_crouch_cm": 100 * gap0, "gap_ready_cm": 100 * gap1,
                "mass": float(sum(s.mass for s in self.rig.segments.values()))}


def to_pose_file(name, q, path):
    """ambac-app の姿勢ファイル（ambac-pose v1）。マネキンの骨の名前は VRM の名前と同じ。angles だけを書く."""
    ang = {}
    for k, v in q.items():
        bone, ax = k.split(".")
        ang.setdefault(bone, {})[ax] = float(v)
    path.write_text(json.dumps({"format": "ambac-pose", "version": 1, "model": "mannequin", "label": name,
                                "angles": ang, "bones": {}}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def report(tag, r):
    print(f"== {tag}  mass {r['mass']:.1f} kg  first_out={r['first_out']}  min {100 * r['min_margin']:+.1f} cm  "
          f"shift_x {r['shift_x_cm']:+.1f} cm (CoM - left ankle: {r['gap_crouch_cm']:+.1f} -> {r['gap_ready_cm']:+.1f})")
    for s in r["segments"]:
        w = s["stance_worst"]
        ws = f"  左脚の最大 {w[0]} {w[1]['tau']:+.0f}/{w[1]['limit']:.0f} N·m ({w[1]['ratio']:.2f})" if w else ""
        print(f"  {s['to']:8s} min {100 * s['min_margin']:+5.1f} end {100 * s['end_margin']:+5.1f} cm  "
              f"contacts {','.join(s['contacts_end'])}{ws}")
    for p in r["picks"]:
        print("   pick", p)


def main(mode="run"):
    if mode == "run":
        st = Study()
        out = {}
        for tag, shift in (("A_none", False), ("B_shift", True)):
            out[tag] = st.run(shift)
            report(tag, out[tag])
        POSES.mkdir(parents=True, exist_ok=True)
        for tag in out:
            for i, (n, q) in enumerate(out[tag]["keys"]):
                to_pose_file(n, q, POSES / f"{tag}_{i}.json")
        (OUTD / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    elif mode == "kiva":
        out = {}
        for tag, hip, top in (("K_std", None, 118), ("K_soft", 150, 148)):
            st = Study(hip_flex=hip)
            out[tag] = st.run(True, start=KIVA_START, start_name="構え", leg_keys=kiva_keys(top), grid_sx=GRID_SX_KIVA)
            out[tag]["hip_flex_limit"] = hip or 120
            report(tag, out[tag])
            for sgm in out[tag]["segments"]:
                print(f"     {sgm['to']}: 右足の高さ {sgm['foot_head'][0]:.2f} m / 頭 {sgm['foot_head'][1]:.2f} m")
        POSES.mkdir(parents=True, exist_ok=True)
        for tag in out:
            for i, (n, q) in enumerate(out[tag]["keys"]):
                to_pose_file(n, q, POSES / f"{tag}_{i}.json")
        (OUTD / "kiva.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    elif mode == "kiva2":
        out = {}
        for tag, hip, top in (("K2_figure", 170, 165),):
            st = Study(hip_flex=hip)
            out[tag] = st.run(True, start=KIVA2_START, start_name="まっすぐ立つ", leg_keys=kiva2_keys(top), grid_sx=(0,), grid_sz=(0,))
            out[tag]["hip_flex_limit"] = hip
            report(tag, out[tag])
            for sgm in out[tag]["segments"]:
                print(f"     {sgm['to']}: 右足の高さ {sgm['foot_head'][0]:.2f} m / 頭 {sgm['foot_head'][1]:.2f} m")
            for i, (n, q) in enumerate(out[tag]["keys"]):
                to_pose_file(n, q, POSES / f"{tag}_{i}.json")
        (POSES / "K2_figure_limits.json").write_text(json.dumps({"rightUpperLeg.x": {"lo": float(D(-170))}}, indent=2) + "\n")
        (OUTD / "kiva2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    elif mode == "sys":
        res = {}
        for mass, tol in ((60.0, 0.01), (80.0, 0.01), (70.0, 0.005), (70.0, 0.02)):
            st = Study(mass, tol)
            for tag, shift in (("A_none", False), ("B_shift", True)):
                r = st.run(shift)
                res[f"{tag}_m{mass:.0f}_tol{tol}"] = {"first_out": r["first_out"], "min_margin": r["min_margin"],
                                                      "shift_x_cm": r["shift_x_cm"]}
                print(f"{tag} mass {mass} tol {tol}: first_out={r['first_out']} min {100 * r['min_margin']:+.1f} cm "
                      f"shift {r['shift_x_cm']:+.1f} cm")
        (OUTD / "sys.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["run"]))
