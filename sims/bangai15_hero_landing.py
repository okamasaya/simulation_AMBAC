"""番外編 15: ヒーロー着地（片膝＋片手の 3 点着地）の衝撃を、体のどこで受けるか（docs/35）.

ユーザーの依頼（2026-12-01）: 「アベンジャーズなんかのヒーロー着地について。アイアンマンやヒロアカのオールマイトなど、
デッドプールさんは余裕があればで」。案（承認済み）:
  (1) 人の基準: 3 点着地を、両足の着地・前転と並べて、落下の高さ 1〜10 m で比べる。膝・足首・手首・腰椎の負荷の最大。
  (2) アイアンマン: スーツの質量と、着地の直前のスラスターの減速。推力 × 点火の時刻の最適化（番外編 09 の遅れ・調整の時刻）。
  (3) オールマイト: 体格と筋力を大きくする（推力なし）。人の骨の比のままどこまで耐えるか、超えた負荷をどこへ逃がすか（段階 36 の延長）。
  (4) デッドプール: 壊れても治る前提で、壊れる順番＝犠牲にする部品（ヒューズ）の設計。

体: これまでのロボットの体（胴 56 kg・腿 16.5 kg）ではなく、人の負荷を人の許容値と比べるため、Winter の人体の比
    （身長 1.75 m・75 kg）で作った矢状面（2 次元）の 14 自由度のモデル。両脚は前の脚（L）と後ろの脚（T）、腕は着く腕（A）と
    振り上げる腕（B）。床に当たってよい所は着地の型ごとに決める。
骨の負荷: 関節の反力（mj_rnePostConstraint の cfrc_int を、下の体節の軸へ射影した圧縮）＋ 筋の力（|τ| / モーメントアーム）。
実行: python bangai15_hero_landing.py [check|human|errors|sys|ironman|allmight|deadpool|summary|figure]
"""
import json
import sys
import time

import mujoco
import numpy as np

from common import DATA, FIG

T0 = time.time()
OUTD = DATA / "bangai15"
OUTD.mkdir(parents=True, exist_ok=True)
Rd, D = np.radians, np.degrees
G = 9.80665

# ---- 人体の比（Winter 2009、身長 H・体重 M に対する割合） ----
H0, M0 = 1.75, 75.0
SEGM = dict(foot=0.0145, shank=0.0465, thigh=0.100, pelvis=0.142, trunk=0.436, uarm=0.028, farm=0.016, hand=0.006)
SEGL = dict(foot=0.152, ankh=0.039, shank=0.246, thigh=0.245, pelvis=0.06, trunk=0.23, uarm=0.186, farm=0.146, hand=0.05)
# 筋の力の上限（等尺、N·m、M0・H0 の人）と、止める側（伸張性）の倍率。モーメントアーム [m]
TAU0 = dict(hp=250.0, kn=230.0, ap=150.0, lb=250.0, sh=80.0, el=70.0, wr=25.0)
ECC = 1.4
RM = dict(hp=0.06, kn=0.045, ap=0.05, lb=0.06, sh=0.03, el=0.02, wr=0.015)
# 許容値 [kN]（文献の代表値。範囲は系統の振りに使う）
TOL = dict(ankle=8.0, knee=10.0, hip=10.0, lumbar=9.0, wrist=2.5, patella=6.0)
TOL_RANGE = dict(ankle=(4.0, 10.0), knee=(6.0, 14.0), hip=(7.0, 14.0), lumbar=(5.0, 11.0), wrist=(1.6, 3.6), patella=(4.0, 9.0))
PARTS = ("ankle", "knee", "hip", "lumbar", "wrist", "patella")
DRI_W, DRI_Z = 52.9, 0.224
HEIGHTS = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
STYLES = ("two", "three", "film", "roll")
CONTACT_REF = "0.004 1"      # 体（靴・皮膚・肉）と床の接触の時定数（系統で 2・10 ms に振る）

# 接触（皮膚・かかとのパッド・靴）の時定数 [s]（MuJoCo の solref、減衰比 1）。cmul で系統に振る
CONTACT = dict(foot=0.020, knee=0.015, hand=0.014, body=0.0175)
# 揺れる質量（Gruber 1998）: 体節の質量に対する割合、固有振動数 [Hz]、減衰比
WOB = dict(trunk=0.6, thigh=0.6, shank=0.5)
WOB_F, WOB_Z = 15.0, 0.5

# 関節の範囲 [°]（人の可動域）
RANGE = dict(hp=(-25, 130), kn=(0, 150), ap=(-45, 30), lb=(-25, 60), sh=(-60, 180), el=(0, 145), wr=(-70, 70))


def pose(style):
    """接地の瞬間の姿勢 q0 と、受け止めたあとに向かう姿勢 q1（関節名 → °）.  L: 前の脚、T: 後ろの脚、A: 着く腕、B: 振り上げる腕."""
    if style == "two":       # 両足（そろえて、膝を軽く曲げて着き、深くしゃがんで受ける）
        q0 = dict(pitch=5, lb=5, hpL=20, knL=25, apL=-15, hpT=20, knT=25, apT=-15, shA=40, elA=20, wrA=0, shB=40)
        q1 = dict(lb=35, hpL=110, knL=135, apL=25, hpT=110, knT=135, apT=25, shA=90, elA=0, wrA=0, shB=90)
    elif style == "three":   # 3 点（前の足・後ろの膝・前の拳）。上体を前へ倒し、拳を床へ伸ばす
        q0 = dict(pitch=25, lb=10, hpL=70, knL=75, apL=10, hpT=-10, knT=95, apT=-40, shA=60, elA=5, wrA=0, shB=-50)
        q1 = dict(lb=50, hpL=125, knL=100, apL=0, hpT=-5, knT=140, apT=-40, shA=57, elA=0, wrA=0, shB=-50)   # 映画の 3 点の形で終わる
    elif style == "film":    # 映画の 3 点着地: 前の足・後ろの膝・拳が同時に着く、低く構えた姿勢で接地（姿勢は 3 点が床に揃うよう最適化で決めた）
        q0 = dict(pitch=26, lb=50, hpL=125, knL=100, apL=0, hpT=-5, knT=140, apT=-40, shA=57, elA=0, wrA=0, shB=-50)
        q1 = dict(lb=60, hpL=128, knL=135, apL=30, hpT=5, knT=145, apT=-40, shA=57, elA=45, wrA=0, shB=-50)
    elif style == "roll":    # 前転（両足で着き、しゃがみながら上体を丸めて前へ転がる）
        q0 = dict(pitch=5, lb=5, hpL=20, knL=25, apL=-15, hpT=20, knT=25, apT=-15, shA=40, elA=20, wrA=0, shB=40)
        q1 = dict(lb=55, hpL=125, knL=145, apL=25, hpT=125, knT=145, apT=25, shA=90, elA=60, wrA=0, shB=90)
    else:
        raise ValueError(style)
    return q0, q1


ALLOWED = dict(two={"foot"}, three={"foot", "knee", "shin", "hand"}, film={"foot", "knee", "shin", "hand"}, roll={"foot", "hand", "pelvis", "back"})


def build(style, s=1.0, mass=M0, tau_mul=1.0, extra=None):
    """矢状面の人の体の MJCF. s: 身長の倍率、mass: 体重、extra: 系統・ヒューズ・床の設定."""
    extra = extra or {}
    H = H0 * s
    m = {k: v * mass for k, v in SEGM.items()}
    L = {k: v * H for k, v in SEGL.items()}
    cref = extra.get("contact", CONTACT_REF)
    crush = extra.get("crush")     # {"p": 床の降伏圧 [Pa], "depth": 最大の深さ [m]}
    fuse = extra.get("fuse")       # {"part": "shank"|"farm"|"kneepad"|"heel", "F": 降伏の力 [N], "stroke": [m]}

    def rod(mm, ll, r=0.04):
        return f"{mm * ll * ll / 12 + mm * r * r / 4:.6g} {mm * ll * ll / 12 + mm * r * r / 4:.6g} {mm * r * r / 2:.6g}"

    def jnt(name, ax="0 -1 0"):
        lo, hi = RANGE[name[:2]]
        return f'<joint name="{name}" axis="{ax}" range="{lo} {hi}" limited="true" armature="0.01" damping="0.5"/>'

    # 接触の振り分け: bit 1 = 胴・頭・骨盤（つねに固い床）、bit 2 = 足、bit 4 = 膝・すね、bit 8 = 手
    cmul = extra.get("cmul", 1.0)
    KB = {1: CONTACT["body"], 2: CONTACT["foot"], 4: CONTACT["knee"], 8: CONTACT["hand"]}

    def cg(bit):
        tc_ = KB[bit]
        return f'contype="{bit}" conaffinity="0" solref="{tc_ * cmul * np.sqrt(s):.5g} 1" solimp="0.95 0.99 0.001"'

    wf = extra.get("wob_f", WOB_F); wz = extra.get("wob_z", WOB_Z)

    def wob(name, mass_, zc, frac):
        """揺れる質量（肉・内臓）: 体節の質量の frac を、軸方向と横の 2 本のばね・ダンパでつなぐ（Gruber 1998 の考え方）."""
        if frac <= 0:
            return ""
        mw = mass_ * frac; w = 2 * np.pi * wf / np.sqrt(s)
        k = mw * w * w; c = 2 * wz * mw * w
        return (f'<body name="wob_{name}" pos="0 0 {zc:.4f}">'
                f'<joint name="wz_{name}" type="slide" axis="0 0 1" stiffness="{k:.6g}" damping="{c:.6g}" range="-0.05 0.05" limited="true"/>'
                f'<joint name="wx_{name}" type="slide" axis="1 0 0" stiffness="{k:.6g}" damping="{c:.6g}" range="-0.05 0.05" limited="true"/>'
                f'<inertial pos="0 0 0" mass="{mw:.4f}" diaginertia="{mw * 0.01:.4g} {mw * 0.01:.4g} {mw * 0.01:.4g}"/></body>')

    def fuse_slide(part, axis):
        if fuse and fuse["part"] == part:
            return (f'<joint name="fuse" type="slide" axis="{axis}" range="0 {fuse["stroke"]}" limited="true" '
                    f'frictionloss="{fuse["F"]}" armature="0.01" solreflimit="0.002 1"/>')
        return ""

    def leg(sd):
        sh_split = fuse and fuse["part"] == "shank" and sd == "L"
        kneepad = f'<geom name="knee{sd}" type="sphere" pos="0.04 0 0" size="0.045" {cg(4)} rgba="0.9 0.3 0.3 1"/>'
        if fuse and fuse["part"] == "kneepad" and sd == "T":
            kneepad = (f'<body name="kpad{sd}" pos="0 0 0">{fuse_slide("kneepad", "1 0 0")}'
                       f'<inertial pos="0.04 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>'
                       f'<geom name="knee{sd}" type="sphere" pos="0.04 0 0" size="0.045" {cg(4)} rgba="0.9 0.3 0.3 1"/></body>')
        foot_geom = (f'<geom name="sole{sd}" type="box" pos="{0.25 * L["foot"] / 1.0 - 0.0:.4f} 0 {-L["ankh"] + 0.015}" '
                     f'size="{L["foot"] / 2:.4f} 0.05 0.015" {cg(2)} friction="0.9 0.005 0.0001" rgba="0.3 0.3 0.35 1"/>')
        if fuse and fuse["part"] == "heel" and sd == "L":
            foot_geom = (f'<body name="heelpad" pos="0 0 0">{fuse_slide("heel", "0 0 1")}'
                         f'<inertial pos="0 0 {-L["ankh"]}" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>{foot_geom}</body>')
        if sh_split:
            shank = (f'<inertial pos="0 0 {-0.25 * L["shank"]:.4f}" mass="{m["shank"] / 2:.4f}" diaginertia="{rod(m["shank"] / 2, L["shank"] / 2)}"/>'
                     f'<geom type="capsule" fromto="0 0 0 0 0 {-L["shank"] / 2:.4f}" size="0.045" {cg(4)} rgba="0.3 0.5 0.9 1"/>'
                     f'<body name="shank2{sd}" pos="0 0 {-L["shank"] / 2:.4f}">{fuse_slide("shank", "0 0 1")}'
                     f'<inertial pos="0 0 {-0.25 * L["shank"]:.4f}" mass="{m["shank"] / 2:.4f}" diaginertia="{rod(m["shank"] / 2, L["shank"] / 2)}"/>'
                     f'<geom type="capsule" fromto="0 0 0 0 0 {-L["shank"] / 2:.4f}" size="0.045" contype="0" conaffinity="0" rgba="0.3 0.5 0.9 1"/>'
                     f'<body name="foot{sd}" pos="0 0 {-L["shank"] / 2:.4f}">{jnt("ap" + sd)}')
            close = "</body></body>"
        else:
            shank = (f'<inertial pos="0 0 {-0.433 * L["shank"]:.4f}" mass="{m["shank"] * (1 - WOB["shank"]):.4f}" diaginertia="{rod(m["shank"] * (1 - WOB["shank"]), L["shank"])}"/>'
                     + wob("shank" + sd, m["shank"], -0.433 * L["shank"], WOB["shank"]) +
                     f'<geom name="shin{sd}" type="capsule" fromto="0.02 0 -0.06 0.02 0 {-L["shank"] + 0.06:.4f}" size="0.04" {cg(4)} rgba="0.3 0.5 0.9 1"/>'
                     f'<body name="foot{sd}" pos="0 0 {-L["shank"]:.4f}">{jnt("ap" + sd)}')
            close = "</body>"
        return f'''
      <body name="thigh{sd}" pos="0 0 0">{jnt("hp" + sd)}
        <inertial pos="0 0 {-0.433 * L["thigh"]:.4f}" mass="{m["thigh"] * (1 - WOB["thigh"]):.4f}" diaginertia="{rod(m["thigh"] * (1 - WOB["thigh"]), L["thigh"], 0.07)}"/>
        {wob("thigh" + sd, m["thigh"], -0.433 * L["thigh"], WOB["thigh"])}
        <geom type="capsule" fromto="0 0 0 0 0 {-L["thigh"]:.4f}" size="0.06" contype="0" conaffinity="0" rgba="0.3 0.5 0.9 0.6"/>
        <body name="shank{sd}" pos="0 0 {-L["thigh"]:.4f}">{jnt("kn" + sd, "0 1 0")}{kneepad}
          {shank}
            <site name="ank{sd}" pos="0 0 0" size="0.01"/>
            <inertial pos="{0.2 * L["foot"]:.4f} 0 {-L["ankh"] / 2:.4f}" mass="{m["foot"]:.4f}" diaginertia="{rod(m["foot"], L["foot"])}"/>
            {foot_geom}
          {close}
        </body>
      </body>'''

    def arm(sd):
        if sd == "A":
            farm_in = ""
            hand = (f'<body name="hand{sd}" pos="0 0 {-L["farm"]:.4f}">{jnt("wr" + sd)}'
                    f'<inertial pos="0 0 {-L["hand"] / 2:.4f}" mass="{m["hand"]:.4f}" diaginertia="2e-4 2e-4 1e-4"/>'
                    f'<geom name="fist{sd}" type="sphere" pos="0 0 {-L["hand"]:.4f}" size="0.045" {cg(8)} rgba="0.95 0.75 0.3 1"/>'
                    '</body>')
            if fuse and fuse["part"] == "farm":   # 前腕の途中につぶれる区間（ヒューズ）。下半分と手はその先
                hand2 = hand.replace(f'pos="0 0 {-L["farm"]:.4f}"', f'pos="0 0 {-L["farm"] / 2:.4f}"', 1)
                farm_in = (f'<inertial pos="0 0 {-0.25 * L["farm"]:.4f}" mass="{m["farm"] / 2:.4f}" diaginertia="{rod(m["farm"] / 2, L["farm"] / 2, 0.03)}"/>'
                           f'<geom type="capsule" fromto="0 0 0 0 0 {-L["farm"] / 2:.4f}" size="0.03" contype="0" conaffinity="0" rgba="0.9 0.6 0.3 1"/>'
                           f'<body name="farm2{sd}" pos="0 0 {-L["farm"] / 2:.4f}">{fuse_slide("farm", "0 0 1")}'
                           f'<inertial pos="0 0 {-0.25 * L["farm"]:.4f}" mass="{m["farm"] / 2:.4f}" diaginertia="{rod(m["farm"] / 2, L["farm"] / 2, 0.03)}"/>'
                           f'<geom type="capsule" fromto="0 0 0 0 0 {-L["farm"] / 2:.4f}" size="0.03" contype="0" conaffinity="0" rgba="0.9 0.3 0.3 1"/>'
                           f'{hand2}</body>')
                hand = ""
            else:
                farm_in = (f'<inertial pos="0 0 {-0.43 * L["farm"]:.4f}" mass="{m["farm"]:.4f}" diaginertia="{rod(m["farm"], L["farm"], 0.03)}"/>'
                           f'<geom type="capsule" fromto="0 0 0 0 0 {-L["farm"]:.4f}" size="0.03" contype="0" conaffinity="0" rgba="0.9 0.6 0.3 1"/>')
            return f'''
        <body name="uarm{sd}" pos="0.0 0 {L["trunk"] * 1.75:.4f}">{jnt("sh" + sd)}
          <inertial pos="0 0 {-0.436 * L["uarm"]:.4f}" mass="{m["uarm"]:.4f}" diaginertia="{rod(m["uarm"], L["uarm"], 0.04)}"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-L["uarm"]:.4f}" size="0.04" contype="0" conaffinity="0" rgba="0.9 0.6 0.3 1"/>
          <body name="farm{sd}" pos="0 0 {-L["uarm"]:.4f}">{jnt("el" + sd)}
            {farm_in}{hand}
          </body>
        </body>'''
        mm = m["uarm"] + m["farm"] + m["hand"]; ll = L["uarm"] + L["farm"] + L["hand"]
        return f'''
        <body name="arm{sd}" pos="0.0 0 {L["trunk"] * 1.75:.4f}">{jnt("sh" + sd)}
          <inertial pos="0 0 {-0.45 * ll:.4f}" mass="{mm:.4f}" diaginertia="{rod(mm, ll, 0.04)}"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-ll:.4f}" size="0.04" contype="0" conaffinity="0" rgba="0.9 0.6 0.3 0.5"/>
        </body>'''

    # 胴: 骨盤（股関節の上）と、腰椎の関節から上の上体（胸・腹・頭）
    Ltr = L["trunk"]
    mtr = m["trunk"] * (1 - WOB["trunk"])
    floor_bits = "15" if not crush else "1"
    plates = ""
    if crush:      # 当たる所ごとの「つぶれる板」: 一定の力 F で沈み、深さ depth で止まる（床の降伏、または体の側のパッド＝ヒューズ）
        for nm, bit, part in (("pF", 2, "foot"), ("pK", 4, "knee"), ("pH", 8, "hand")):
            F = crush["F"].get(part, 1e7); dep = crush["depth"].get(part, 0.3)
            plates += (f'<body name="{nm}" pos="0 0 0"><joint name="{nm}" type="slide" axis="0 0 1" range="{-dep} 0" '
                       f'limited="true" frictionloss="{F:.1f}" armature="0.1" solreflimit="0.002 1" solreffriction="{FR_TC} 1"/>'
                       f'<inertial pos="0 0 -0.05" mass="1.0" diaginertia="0.1 0.1 0.1"/>'
                       f'<geom type="box" pos="0 0 -0.05" size="5 0.5 0.05" contype="0" conaffinity="{bit}" solmix="1e-6" rgba="0.6 0.55 0.5 0.5"/></body>')
    fz = -max(crush["depth"].values()) - 0.2 if crush else 0.0
    xml = f'''<mujoco model="hero">
  <compiler angle="degree"/>
  <option timestep="{extra.get("dt", 2e-4)}" integrator="implicitfast" gravity="0 0 {-G}"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 {fz}" size="20 2 0.1" contype="0" conaffinity="{floor_bits if not crush else 15}" solmix="1e-6" friction="0.9 0.005 0.0001" rgba="0.85 0.85 0.8 1"/>
    {plates}
    <body name="pelvis" pos="0 0 1">
      <joint name="rx" type="slide" axis="1 0 0"/><joint name="rz" type="slide" axis="0 0 1"/><joint name="pitch" axis="0 1 0"/>
      <inertial pos="0 0 {0.5 * L["pelvis"]:.4f}" mass="{m["pelvis"]:.4f}" diaginertia="0.08 0.06 0.06"/>
      <geom name="buttock" type="capsule" fromto="-0.06 0 0 -0.06 0 {L["pelvis"]:.4f}" size="0.09" {cg(1)} rgba="0.6 0.6 0.65 1"/>
      {leg("L")}{leg("T")}
      <body name="trunk" pos="0 0 {L["pelvis"]:.4f}">{jnt("lb", "0 1 0")}
        <inertial pos="0 0 {0.85 * Ltr:.4f}" mass="{mtr:.4f}" diaginertia="{mtr * (0.15 * s) ** 2 + mtr * (0.55 * Ltr) ** 2 / 3:.4g} {mtr * (0.15 * s) ** 2 + mtr * (0.55 * Ltr) ** 2 / 3:.4g} {mtr * (0.12 * s) ** 2:.4g}"/>
        {wob("trunk", m["trunk"], 0.6 * Ltr, WOB["trunk"])}
        <geom name="back" type="capsule" fromto="-0.04 0 0.05 -0.04 0 {1.75 * Ltr:.4f}" size="0.12" {cg(1)} rgba="0.65 0.65 0.7 1"/>
        <geom name="head" type="sphere" pos="0 0 {1.75 * Ltr + 0.20 * s:.4f}" size="{0.10 * s:.4f}" {cg(1)} rgba="0.8 0.7 0.6 1"/>
        {arm("A")}{arm("B")}
      </body>
    </body>
  </worldbody>
</mujoco>'''
    if _NO_SOLMIX:      # MuJoCo 4.1 は solmix を読まない（F224、番外編 16 で発見）。外して動かす。数値は 4.0.1 の記録と少し違う
        xml = xml.replace(' solmix="1e-6"', '')
    return xml


def _mj_ver():
    return tuple(int(x) for x in mujoco.__version__.split(".")[:2])


_NO_SOLMIX = _mj_ver() >= (4, 1)
if _NO_SOLMIX:
    print(f"注意: MuJoCo {mujoco.__version__} では solmix を外して動かします。記録（data/bangai15）は MuJoCo 4.0.1 の値です（F224）", file=sys.stderr)


JOINTS = ["lb", "hpL", "knL", "apL", "hpT", "knT", "apT", "shA", "elA", "wrA", "shB"]
BONE = dict(ankle=("footL", "shankL", "apL"), knee=("shankL", "thighL", "knL"), hip=("thighL", "pelvis", "hpL"),
            lumbar=("trunk", "pelvis", "lb"), wrist=("handA", "farmA", "wrA"))


class Hero:
    def __init__(self, style, s=1.0, mass=M0, tau_mul=1.0, extra=None):
        self.style, self.s, self.mass, self.extra = style, s, mass, extra or {}
        self.m = mujoco.MjModel.from_xml_string(build(style, s, mass, tau_mul, self.extra))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.jid = {j: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS + ["rx", "rz", "pitch"]}
        self.qa = {j: m.jnt_qposadr[i] for j, i in self.jid.items()}
        self.va = {j: m.jnt_dofadr[i] for j, i in self.jid.items()}
        self.bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        # 筋の力: 体格のスケール。力のモーメント ∝ 質量（断面積 × 腕の長さ ∝ (質量 / 長さ) × 長さ）
        sc = (mass / M0) * tau_mul
        self.tau0 = {j: TAU0[j[:2]] * sc for j in JOINTS}
        # 制御の硬さは「体の大きさ（質量）」に合わせ、筋力の倍率 tau_mul（スーツ・ワン・フォー・オール）では硬くしない。
        # 強さは上限の余裕として効く（硬さまで倍にすると、要らない力まで出して筋の項が骨を押す）
        self.tau_g = {j: TAU0[j[:2]] * (mass / M0) * self.extra.get("ind_tau", 1.0) for j in JOINTS}
        self.rm = {j: RM[j[:2]] * s for j in JOINTS}
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.part_of = {}
        for nm, part in (("soleL", "foot"), ("soleT", "foot"), ("kneeL", "knee"), ("kneeT", "knee"), ("shinL", "shin"),
                         ("shinT", "shin"), ("fistA", "hand"), ("buttock", "pelvis"), ("back", "back"), ("head", "head")):
            g = gid(nm)
            if g >= 0:
                self.part_of[g] = part
        self.floor_like = {gid("floor")} | {g for g in range(m.ngeom) if m.geom_bodyid[g] in
                                            [self.bid(n) for n in ("pF", "pK", "pH") if self.bid(n) >= 0]}
        self.fuse_j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "fuse")
        self.sid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in ("ankL", "ankT")}
        self.gid = {n: gid(n) for n in ("soleL", "soleT", "kneeL", "kneeT", "fistA")}
        self.mtot = float(np.sum(m.body_mass))
        self.pitch0 = 0.0

    def set_pose(self, q0, gap=0.005):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for j, v in q0.items():
            d.qpos[self.qa[j]] = Rd(v)
        d.qpos[self.qa["rz"]] = 2.0
        mujoco.mj_forward(m, d)
        zmin = min(d.geom_xpos[g][2] - self._rad(g) for g in self.part_of)
        d.qpos[self.qa["rz"]] += -zmin + gap
        mujoco.mj_forward(m, d)

    def _rad(self, g):
        m, d = self.m, self.d
        t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            return m.geom_size[g][0]
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            ax = d.geom_xmat[g].reshape(3, 3)[:, 2]
            return m.geom_size[g][0] + abs(ax[2]) * m.geom_size[g][1]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            R = d.geom_xmat[g].reshape(3, 3)
            return float(np.sum(np.abs(R[2, :]) * m.geom_size[g]))
        return 0.0


# 着地の制御の係数（型ごと）。soft: 膝の粘り（制動の強さ）の倍率＝人が選ぶ「やわらかさ」
CPAR = dict(two=dict(bal=True, ds=0.45, pel=20, tru=35), three=dict(bal=True, ds=0.30, pel=26, tru=76),
            roll=dict(bal=True, ds=0.55, vx_ref=1.0, pel=40, tru=90), film=dict(bal=True, ds=0.10, pel=30, tru=80))
FR_TC = 0.0005                 # つぶれる板の摩擦（降伏）の拘束の時定数 [s]。大きいと一定の力の前に流れてしまう（F173）
T_AFTER = 0.10                 # 判定の窓: 沈みが止まってからの時間 [s]
A_CAP = 3.0                    # 人が選ぶ減速の上限 [g]（これで止まるなら浅く沈む）
BAL_K, BAL_D = 15.0, 1.5      # 足首のつり合い（筋の上限に対する割合 [/m]、[s/m]）
ORI_KP, ORI_KD = 4.0, 0.4      # 世界の向きの PD（筋の上限に対する割合 [/rad]、[s/rad]）
KP_REL, KD_REL = 8.0, 0.3      # 関節の PD（筋の上限に対する割合 [/rad]、[s/rad]）: 7° のずれで上限
KP_J = dict(lb=0.3, wr=0.3)    # 腰椎・手首はやわらかく（腰椎は上体が前へ曲がって受ける。手首は拳の向きを保つだけ）
QD0 = dict()
SHARE3 = dict(foot=0.55, knee=0.25, hand=0.20)   # 3 点着地の縦の力の割り当て（前の足・後ろの膝・拳）
B_KNEE = 100.0       # 膝の粘り [N·m·s/rad]（soft = 1、M0 の人）。膝の角速度 3 rad/s で上限ほど
K_KNEE = 150.0       # 膝のばね [N·m/rad]（接地の角へ戻す）


def control(hero, d, tc, u, qs, qt, cp, pel, touching=None):
    """着地の制御. 関節の目標を、接地の姿勢 q0 から受け止めた姿勢 q1 へ、進み具合 σ(t) で動かして PD で追う.
    σ(t) = (v0 t − a t²/2) / d_s（a = v0² / (2 d_s)）: 重心を一定の減速で d_s 沈めて止める道筋。接地の瞬間の沈む速さ
    v0 から始めるので、接地で急に止めようとしない（σ の速さが 0 から始まる最小ジャークでは、接地で大きなとげが出た。F170）.
    関節の力の上限は筋（等尺 × 止める側 1.4）。上限に当たると決めた道筋より速く沈み、深くなる（底を打つ）.
    両足・前転は足首で重心を足の上に保つ."""
    qa, va = hero.qa, hero.va
    tau = {}
    if tc is None:
        sg, sgd = 0.0, 0.0
    else:
        t = d.time - tc
        # 使う沈み d = min(d_s, v0² / (2 a_cap))。低い所からは浅く、a_cap を超えるなら d_s を使い切る
        v0, ds = cp["v0"], cp["ds"]; dd = min(ds, max(v0 * v0 / (2 * cp.get("acap", A_CAP) * G), 0.02)); a = v0 * v0 / (2 * dd); ts = v0 / a
        tt_ = min(t, ts)
        sg = (v0 * tt_ - 0.5 * a * tt_ * tt_) / ds; sgd = (v0 - a * tt_) / ds if t < ts else 0.0
    for j in JOINTS:
        q = d.qpos[qa[j]]; qd = d.qvel[va[j]]
        qr = qs[j] + (qt[j] - qs[j]) * sg; vr = (qt[j] - qs[j]) * sgd
        kp = KP_REL * KP_J.get(j[:2], 1.0) * hero.tau_g[j]; kd = KD_REL * KP_J.get(j[:2], 1.0) * hero.tau_g[j]
        tau[j] = kp * (qr - q) + kd * (vr - qd)
    if tc is not None:
        # 向きは世界で保つ: 骨盤の傾き → 股関節（両脚）、胸の傾き → 腰椎
        th_p = d.qpos[qa["pitch"]]; om_p = d.qvel[va["pitch"]]
        th_t = th_p + d.qpos[qa["lb"]]; om_t = om_p + d.qvel[va["lb"]]
        p0, t0 = hero.pitch0, hero.pitch0 + qs["lb"]
        pr = p0 + (Rd(cp["pel"]) - p0) * sg; tr = t0 + (Rd(cp["tru"]) - t0) * sg
        k_ = ORI_KP * hero.tau_g["hpL"]; b_ = ORI_KD * hero.tau_g["hpL"]
        th_tau = k_ * (pr - th_p) - b_ * om_p
        for sd in "LT":
            tau["hp" + sd] = 0.5 * th_tau
        k_ = ORI_KP * hero.tau_g["lb"]; b_ = ORI_KD * hero.tau_g["lb"]
        tau["lb"] = k_ * (tr - th_t) - b_ * om_t
    if tc is not None and cp.get("bal"):
        xc = d.subtree_com[pel][0]; vc = d.subtree_linvel[pel][0]
        if hero.style in ("three", "film"):       # 前の足と後ろの膝の間に重心を置く（前の足首で）
            xf = 0.5 * (d.site_xpos[hero.sid["ankL"]][0] + 0.06 * hero.s + d.geom_xpos[hero.gid["kneeT"]][0])
            sides = "L"
        else:
            xf = 0.5 * (d.site_xpos[hero.sid["ankL"]][0] + d.site_xpos[hero.sid["ankT"]][0]) + 0.06 * hero.s
            sides = "LT"
        for sd in sides:
            tau["ap" + sd] += -hero.tau_g["apL"] * (BAL_K * (xc - xf) / hero.s + BAL_D * (vc - cp.get("vx_ref", 0.0)))
    return tau


def dri_of(t, a_spec):
    """Dynamic Response Index（脊椎の 1 自由度のばね・ダンパ）。a_spec は骨盤の上向きの比力 [m/s²]（静止で g）."""
    dt = np.diff(t, prepend=t[0]); x = 0.0; v = 0.0; xmax = 0.0
    for i in range(len(t)):
        acc = a_spec[i] - 2 * DRI_Z * DRI_W * v - DRI_W ** 2 * x
        v += acc * dt[i]; x += v * dt[i]
        xmax = max(xmax, x)
    return DRI_W ** 2 * xmax / G


def run(style, h, s=1.0, mass=M0, tau_mul=1.0, extra=None, pert=None, vx=0.0, t_end=1.0, trace=False):
    """落下の高さ h [m]（体の重心が h 落ちた速さで接地する）から着地する. 負荷の最大・接触・つり合いを返す."""
    extra = dict(extra or {}); pert = pert or {}
    extra["ind_tau"] = pert.get("tau", 1.0)     # 人の筋力のゆらぎは、硬さにも入れる（その人の体）
    hero = Hero(style, s, mass, tau_mul * pert.get("tau", 1.0), extra)
    m, d = hero.m, hero.d
    if "mass_seg" in pert:      # 体節の質量のゆらぎ
        for b in range(1, m.nbody):
            if m.body_mass[b] > 0.2:
                f = pert["mass_seg"][b % len(pert["mass_seg"])]
                m.body_mass[b] *= f; m.body_inertia[b] *= f
    q0, q1 = pose(style)
    for j, dv in pert.get("dq0", {}).items():
        q0 = dict(q0); q0[j] = q0[j] + dv
    hero.set_pose(q0, gap=pert.get("gap", 0.005))
    hero.pitch0 = Rd(q0.get("pitch", 0.0))
    v0 = np.sqrt(2 * G * h)
    d.qvel[hero.va["rz"]] = -v0
    d.qvel[hero.va["rx"]] = vx
    # 接地の瞬間に、膝・股関節はもう曲がり始めている（脚を引きつける速さ [°/s]。実際の着地で 200〜400 °/s）
    qd0 = dict(QD0.get(style, {})); qd0.update(extra.get("qd0", {}))
    for j, v in qd0.items():
        d.qvel[hero.va[j]] = Rd(v)
    if "crush" in extra:
        pass
    dt = m.opt.timestep
    n = int(t_end / dt)
    qt = {j: Rd(q1.get(j, q0.get(j, 0.0))) for j in JOINTS}
    qs = {j: Rd(q0.get(j, 0.0)) for j in JOINTS}
    T_ramp = extra.get("T_ramp", 0.15)    # 受け止めの姿勢へ移る時間（接地から）
    cpar = dict(CPAR[style]); cpar.update(extra.get("cpar", {}))
    if "ds" in extra:
        cpar["ds"] = extra["ds"] * s
    else:
        cpar["ds"] = cpar["ds"] * s
    cpar["acap"] = extra.get("acap", A_CAP)
    touching = set()
    tc = None; t_stop = None
    pk = {p: 0.0 for p in PARTS}; pk_t = {p: None for p in PARTS}
    first_over = {p: None for p in PARTS}
    pkR = {p: 0.0 for p in PARTS}; pkM = {p: 0.0 for p in PARTS}; grf_pk = 0.0
    contact_bad = set(); contact_any = set()
    allowed = ALLOWED[style]
    tol = extra.get("tol", TOL)
    rm_mul = extra.get("rm_mul", 1.0)
    ecc = extra.get("ecc", ECC)
    sat_t = 0.0; lim_pk = 0.0
    tt, apz, cz, tr_rows = [], [], [], []
    pel = hero.bid("pelvis")
    bodies = {k: (hero.bid(a), hero.bid(b), j) for k, (a, b, j) in BONE.items()}
    bodies["ankle"] = (hero.bid("footL"), hero.bid("shank2L") if hero.bid("shank2L") >= 0 else hero.bid("shankL"), "apL")
    if hero.bid("farm2A") >= 0:
        bodies["wrist"] = (hero.bid("handA"), hero.bid("farm2A"), "wrA")
    prev_v = None
    mass_tot = float(np.sum(m.body_mass))
    for i in range(n):
        t = d.time
        # 接地の判定（設計で当たってよい所が初めて床に触れた時刻）と、いま触れている所
        touching = set()
        for ci in range(d.ncon):
            c = d.contact[ci]
            g = c.geom1 if c.geom1 in hero.part_of else (c.geom2 if c.geom2 in hero.part_of else None)
            if g is not None:
                touching.add(hero.part_of[g])
        if tc is None and touching:
            tc = t
            mujoco.mj_subtreeVel(m, d)     # subtree_linvel は呼ばないと更新されない（はじめ 0 のまま使っていた。F171）
            v0_ = max(0.05, -float(d.subtree_linvel[pel][2]))
            cpar["v0"] = v0_; cpar["z0"] = float(d.subtree_com[pel][2])
            cpar["a_d"] = max(v0_ * v0_ / (2 * cpar["ds"]), 0.5)
            T_ramp = max(0.1, v0_ / cpar["a_d"])
        u = 0.0 if tc is None else min(1.0, (t - tc) / T_ramp)
        u = u * u * (3 - 2 * u)
        tau = control(hero, d, tc, u, qs, qt, cpar, pel, touching)
        for j in JOINTS:
            qd = d.qvel[hero.va[j]]
            lim = hero.tau0[j] * (ecc if tau[j] * qd < 0 else 1.0)
            if abs(tau[j]) >= lim:
                sat_t += dt / len(JOINTS)
            tau[j] = float(np.clip(tau[j], -lim, lim))
            d.qfrc_applied[hero.va[j]] = tau[j]
        mujoco.mj_step(m, d)
        mujoco.mj_subtreeVel(m, d)     # 重心の速さ（制御・判定で使う）。呼ばないと古い値のまま（F171）
        if tc is None:
            continue
        mujoco.mj_rnePostConstraint(m, d)
        vzc = float(d.subtree_linvel[pel][2])
        if t_stop is None and d.time - tc > 0.005 and vzc >= 0.0:
            t_stop = d.time - tc
        if t_stop is not None and d.time - tc > t_stop + T_AFTER:
            break                      # 判定の窓: 重心の沈みが止まってから T_AFTER まで（そのあとのつり合いは見ない）
        # 骨・関節の圧縮 = 反力の軸の成分 + 筋の力
        cur = {}                       # この時刻の圧縮 [kN]（trace="geom" の絵だけで使う。番外編 16）
        for p, (bc, bp, j) in bodies.items():
            if bc < 0:
                continue
            F = d.cfrc_int[bc][3:]
            R = d.xmat[bc].reshape(3, 3)
            u_ax = -R[:, 2] if p != "lumbar" else R[:, 2]     # 下の体節の遠い向き（胴は上向き）
            if p == "ankle":
                Rs = d.xmat[hero.bid("shankL")].reshape(3, 3); u_ax = -Rs[:, 2]
            if p == "wrist":
                Rs = d.xmat[hero.bid("farmA")].reshape(3, 3); u_ax = -Rs[:, 2]
            fr = float(F @ u_ax); fm = abs(tau[j]) / (hero.rm[j] * rm_mul)
            pkR[p] = max(pkR[p], fr / 1000); pkM[p] = max(pkM[p], fm / 1000)
            comp = fr + fm
            comp_kN = comp / 1000.0
            cur[p] = comp_kN
            if comp_kN > pk[p]:
                pk[p] = comp_kN; pk_t[p] = t - tc
            if first_over[p] is None and comp_kN > tol[p] * (hero.s ** 2 if extra.get("bone_scale", True) else 1.0):
                first_over[p] = t - tc
        # 膝（膝蓋骨）を床に打つ力、悪い接触
        fpat = 0.0; grf = 0.0
        for ci in range(d.ncon):
            c = d.contact[ci]
            g = c.geom1 if c.geom1 in hero.part_of else (c.geom2 if c.geom2 in hero.part_of else None)
            if g is None:
                continue
            part = hero.part_of[g]
            f6 = np.zeros(6); mujoco.mj_contactForce(m, d, ci, f6)
            grf += f6[0]
            if f6[0] > 1.0:
                contact_any.add(part)
                if part not in allowed and f6[0] > 0.2 * mass_tot * G:
                    contact_bad.add(part)
                if part == "knee":
                    fpat += f6[0]
        grf_pk = max(grf_pk, grf / 1000)
        if fpat / 1000 > pk["patella"]:
            pk["patella"] = fpat / 1000; pk_t["patella"] = t - tc
        if first_over["patella"] is None and fpat / 1000 > tol["patella"] * (hero.s ** 2 if extra.get("bone_scale", True) else 1.0):
            first_over["patella"] = t - tc
        for j in JOINTS:
            jj = hero.jid[j]
            if m.jnt_limited[jj]:
                pass
        for ci in range(d.nefc):
            if d.efc_type[ci] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT:
                lim_pk = max(lim_pk, abs(d.efc_force[ci]))
        # 骨盤の比力（DRI 用）、重心
        vz = d.cvel[pel][5] if False else d.qvel[hero.va["rz"]]
        tt.append(t - tc)
        cz.append(float(d.subtree_com[pel][2]))
        if trace and i % 10 == 0:
            tr_rows.append(dict(t=t - tc, grf=grf, tau={j: round(tau[j]) for j in JOINTS}, q={j: float(D(d.qpos[hero.qa[j]])) for j in JOINTS},
                                x=float(d.qpos[hero.qa["rx"]]), z=float(d.qpos[hero.qa["rz"]]), pitch=float(D(d.qpos[hero.qa["pitch"]]))))
            if trace == "geom":        # 絵のための形（番外編 16）。計算の結果は変えない
                cur["patella"] = fpat / 1000
                tr_rows[-1]["load"] = dict(cur)
                tr_rows[-1]["com"] = [float(d.subtree_com[pel][0]), float(d.subtree_com[pel][2])]
                tr_rows[-1]["geoms"] = [[int(m.geom_type[g]), float(m.geom_size[g][0]), float(m.geom_size[g][1]), float(m.geom_size[g][2]),
                                         [float(v) for v in d.geom_xpos[g]], [float(v) for v in d.geom_xmat[g]]]
                                        for g in range(m.ngeom) if m.geom_bodyid[g] > 0 and m.geom_rgba[g][3] > 0 and g not in hero.floor_like]
        apz.append(float(d.qvel[hero.va["rz"]]))
        if t - tc > t_end - 0.05:
            break
    tt = np.array(tt); vz = np.array(apz)
    # 骨盤の上向きの加速度（2 ms の平均）→ 比力
    if len(tt) > 20:
        k = max(1, int(0.002 / dt))
        a = np.gradient(vz, tt)
        a = np.convolve(a, np.ones(k) / k, mode="same")
        dri = dri_of(tt, a + G)
        gpk = float(np.max(a) / G)
    else:
        dri, gpk = np.nan, np.nan
    # 止まったか・崩れたか（最後の 0.1 s）
    pitch = float(D(d.qpos[hero.qa["pitch"]]))
    vcom = np.linalg.norm(d.subtree_linvel[pel])
    s2 = hero.s ** 2 if extra.get("bone_scale", True) else 1.0
    ratio = {p: pk[p] / (tol[p] * s2) for p in PARTS}
    stable = t_stop is not None      # 窓の中で重心の沈みが止まった
    over = [p for p in PARTS if ratio[p] >= 1.0]
    ok = (not over) and (not contact_bad) and stable
    out = dict(style=style, h=h, s=s, mass=mass, ok=bool(ok), over=over, bad=sorted(contact_bad), touched=sorted(contact_any),
               stable=stable, pk=pk, pkR=pkR, pkM=pkM, grf_pk=grf_pk, pk_t=pk_t, first_over=first_over, ratio=ratio, dri=float(dri), g_pelvis=gpk,
               sat=float(sat_t), t_stop=t_stop, lim_pk=float(lim_pk), pitch_end=pitch, v_end=float(vcom),
               z_min=float(np.min(cz)) if cz else np.nan, z0=float(cz[0]) if cz else np.nan)
    if trace:
        out["trace"] = tr_rows
    if hero.fuse_j >= 0:
        out["fuse_used"] = float(d.qpos[m.jnt_qposadr[hero.fuse_j]])
    for nm, part in (("pF", "foot"), ("pK", "knee"), ("pH", "hand")):
        jj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        if jj >= 0:
            out.setdefault("sink", {})[part] = -float(d.qpos[m.jnt_qposadr[jj]])
    return out


def fmt(r):
    return (f"{r['style']:5s} h={r['h']:5.1f} ok={int(r['ok'])} over={r['over']} bad={r['bad']} st={int(r['stable'])} "
            + " ".join(f"{p[:3]}={r['ratio'][p]:.2f}" for p in PARTS)
            + f" DRI={r['dri']:.1f} G={r['g_pelvis']:.1f} lim={r['lim_pk']:.0f} pitch={r['pitch_end']:.0f} v={r['v_end']:.2f} dz={r['z0'] - r['z_min']:.2f}")


def cmd_check():
    for st in STYLES:
        for h in (0.0, 0.5, 1.0, 3.0):
            r = run(st, h, vx=VX.get(st, 0.0))
            print(fmt(r), f"{time.time() - T0:.0f}s", flush=True)


# ================= 本計算 =================
VX = dict(roll=2.0)           # 前転は前へ 2 m/s で入る（前へ転がる勢い）
N_IND = 16
H_MAIN = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)


def individual(i):
    """i 番目の人のゆらぎ（i = 0 は名目）: 体節の質量 ±10 %、筋力 ×0.8〜1.2、接地の姿勢 ±3°."""
    if i == 0:
        return {}
    rng = np.random.default_rng(1000 + i)
    return dict(mass_seg=list(rng.uniform(0.9, 1.1, 24)), tau=float(rng.uniform(0.8, 1.2)),
                dq0={j: float(rng.uniform(-3, 3)) for j in JOINTS})


def _job(args):
    style, h, kw = args
    kw = dict(kw)
    ind = kw.pop("ind", 0)
    r = run(style, h, pert=individual(ind), vx=kw.pop("vx", VX.get(style, 0.0)), **kw)
    r["ind"] = ind
    r.pop("trace", None)
    return r


def pmap(jobs):
    from multiprocessing import Pool
    with Pool(4) as pool:
        return pool.map(_job, jobs, chunksize=4)


def save(name, rows):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    (OUTD / f"{name}.json").write_text(json.dumps(rows, default=conv, ensure_ascii=False, indent=0))
    print("saved", name, len(rows), f"{time.time() - T0:.0f}s", flush=True)


def load(name):
    return json.loads((OUTD / f"{name}.json").read_text())


def cmd_human():
    jobs = [(st, h, dict(ind=i)) for st in STYLES for h in H_MAIN for i in range(N_IND)]
    save("human", pmap(jobs))


def cmd_comp():
    jobs = []
    for dt in (2e-4, 1e-4):
        jobs += [(st, h, dict(extra=dict(dt=dt), ind=0)) for st in STYLES for h in H_MAIN]
    rows = pmap(jobs)
    for r, j in zip(rows, jobs):
        r["dt"] = j[2]["extra"]["dt"]
    save("comp", rows)


SYS = dict(cmul_lo=dict(cmul=0.5), cmul_hi=dict(cmul=2.0), wob_lo=dict(wob_f=10.0), wob_hi=dict(wob_f=25.0),
           rm_lo=dict(rm_mul=0.7), rm_hi=dict(rm_mul=1.3), ecc_lo=dict(ecc=1.2), ecc_hi=dict(ecc=1.8),
           acap_lo=dict(acap=2.0), acap_hi=dict(acap=5.0))


def cmd_sys():
    jobs = [(st, h, dict(extra=dict(ex), ind=0)) for st in STYLES for h in H_MAIN for ex in [{}] + list(SYS.values())]
    rows = pmap(jobs)
    names = [nm for st in STYLES for h in H_MAIN for nm in ["base"] + list(SYS)]
    for r, nm in zip(rows, names):
        r["var"] = nm
    save("sys", rows)


# ---- アイアンマン ----
IM_MS = (0.0, 100.0, 200.0)        # スーツの質量 [kg]
IM_KS = 3.0                        # スーツの関節の力: 人の筋 × 3 ×（全体の質量 / 75 kg）
IM_V = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 14.0)    # 接地の速さ [m/s]


def cmd_ironman():
    jobs = []
    for ms in IM_MS:
        for v in IM_V:
            h = v * v / (2 * G)
            for i in range(8):
                jobs.append(("film", h, dict(mass=M0 + ms, tau_mul=IM_KS, ind=i, extra=dict(suit=ms))))
    rows = pmap(jobs)
    for r, j in zip(rows, jobs):
        r["ms"] = j[2]["extra"]["suit"]; r["v_td"] = float(np.sqrt(2 * G * r["h"]))
    save("ironman", rows)


def pilot_ok(r):
    """中の人の判定: スーツが床の力を受け、中の人は骨盤から上を支えられて一緒に止まる、と読む.
    → 中の人の背骨は骨盤の加速度で決まる（DRI < 18、射出座席の基準で背骨の損傷 5 %）。手首・膝の皿はスーツの手甲・膝当てが受ける.
    スーツ自身の強さは判定に入れず、要る力（骨・関節の反力の最大 [kN]）を記録する."""
    return bool(r["dri"] < 18.0 and not r["bad"]), dict(dri=r["dri"], suit_kN={p: r["pk"][p] for p in PARTS})


def thrust_mc(a_th, td, sig_h, mode, v_in=40.0, v_t=2.0, n=2000, seed=0, tau_r=0.10, margin=2.0, sig_T=0.05, plan=0.8):
    """推力での減速（1 次元、n 回をまとめて計算）: 点火の高さで落ちる速さ v_in から、速さ v_t まで落として着く.
    推力の立ち上がりは時定数 τ_r の 1 次遅れ。正味の減速が (a_th − 1) g なので、遅れで失う距離は v_in τ_r a_th/(a_th − 1)（F174）.
    open  : 点火の高さ h_ig = (v_in² − v_t²)/(2 a_net) + v_in (t_d + τ_r a_th/(a_th − 1)) + margin·σ_h。推力 a_th のまま、
            測った速さが v_t まで落ちたら 1 g（ホバー）にして降りる
    closed: 計画は正味の減速の plan 倍（直しの余白。番外編 09 の「細かい直し」）。点火の高さもその減速で決め、
            測った高さから v_ref(h) = √(v_t² + 2 plan a_net h) を P で追う（推力は 0〜a_th）
    ばらつき: 高さの偏り σ_h（1 回ごと）と 2 cm のノイズ、測りの遅れ t_d、推力の大きさの誤差 σ_T（1 回ごと）."""
    rng = np.random.default_rng(seed)
    an = (a_th - 1.0) * G
    ap = an if mode == "open" else plan * an
    lag = v_in * tau_r * a_th / (a_th - 1.0)
    h_ig = (v_in ** 2 - v_t ** 2) / (2 * ap) + v_in * td + lag + margin * sig_h
    dt = 1e-3; nd = int(round(td / dt))
    bias = rng.normal(0, sig_h, n); kT = 1.0 + rng.normal(0, sig_T, n)
    h = np.full(n, h_ig + 0.5 + v_in * td); v = np.full(n, -v_in); a_act = np.zeros(n)   # 点火の少し上から（v_in は点火の高さでの速さ）
    ign = np.zeros(n, bool); done = np.zeros(n, bool); vt = np.full(n, np.nan); gmax = np.zeros(n)
    hist = []; amod = []; am = np.zeros(n)
    for k in range(int(30 / dt)):
        hist.append((h + bias + rng.normal(0, 0.02, n), v.copy()))
        hm, vm = hist[-1 - nd] if len(hist) > nd else hist[0]
        if mode == "closed" and nd > 0 and len(amod) >= nd:      # 遅れの分を、出した推力の模型で今まで進める（予測）
            acc = np.array(amod[-nd:]) - G
            vm = vm + acc.sum(0) * dt; hm = hm + (vm - 0.5 * acc.sum(0) * dt) * td
        ign |= hm <= h_ig
        hold = G + 5.0 * (-vm - v_t)                              # 速さ v_t を保って降りる
        if mode == "open":
            a_cmd = np.where(ign, np.where(-vm > v_t, a_th * G, hold), 0.0)
        else:
            vref = np.sqrt(v_t ** 2 + 2 * ap * np.maximum(hm, 0.0))
            a_cmd = np.where(ign, np.where(hm > 0.3, G + ap + 8.0 * (-vm - vref), hold), 0.0)
        a_cmd = np.clip(a_cmd, 0.0, a_th * G)
        am = am + (a_cmd - am) * dt / tau_r                       # 制御が知っている推力の模型（大きさの誤差は知らない）
        amod.append(am.copy())
        if len(amod) > nd + 2:
            amod.pop(0)
        a_act = a_act + (a_cmd * kT - a_act) * dt / tau_r
        live = ~done
        v = np.where(live, v + (a_act - G) * dt, v); h = np.where(live, h + v * dt, h)
        gmax = np.where(live, np.maximum(gmax, a_act / G), gmax)
        hit = live & (h <= 0)
        vt[hit] = -v[hit]; done |= hit
        if done.all():
            break
        if len(hist) > nd + 2:
            hist.pop(0)
    return vt, gmax, h_ig


def cmd_thrust():
    rows = []
    for a_th in (2.0, 3.0, 5.0, 8.0, 12.0):
        for td in (0.0, 0.05, 0.10):
            for sig in (0.1, 0.5):
                for mode in ("open", "closed"):
                    vt, gp, hig = thrust_mc(a_th, td, sig, mode, n=1000)
                    land = ~np.isnan(vt)       # 30 s で降りきれなかった回（ホバーが続いた）は別に数える
                    rows.append(dict(a_th=a_th, td=td, sig=sig, mode=mode, h_ig=hig, vt_mean=float(np.mean(vt[land])),
                                     vt_sd=float(np.std(vt[land])), vt_q95=float(np.quantile(vt[land], 0.95)), vt_q05=float(np.quantile(vt[land], 0.05)),
                                     g_mean=float(np.mean(gp)), g_q95=float(np.quantile(gp, 0.95)), not_landed=float(1 - land.mean()),
                                     p_le={str(v): float(np.mean(vt[land] <= v) * land.mean()) for v in (3.0, 4.0, 6.0, 8.0)}))
                    print(rows[-1], flush=True)
    save("thrust", rows)


# ---- オールマイト ----
AM_S, AM_M = 2.20 / H0, 255.0      # 身長 220 cm・体重 255 kg（マッスルフォーム）
AM_F = (1.0, 3.0, 10.0)            # 筋力の倍率（質量に比例した筋の上に、ワン・フォー・オールの分）
H_AM = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
GROUND = dict(asphalt=5e6, soil=1e6, soft=0.3e6)    # 床の降伏の圧力 [Pa]
AREA = dict(foot=0.027, knee=0.003, hand=0.004)     # 当たる面積 [m²]（身長 1.75 m。s² 倍）


def crush_cfg(p, s=1.0, depth=0.3):
    return dict(F={k: p * a * s * s for k, a in AREA.items()}, depth={k: depth * s for k in AREA})


def cmd_allmight():
    jobs = []
    for st in ("two", "film"):
        for h in H_AM:
            for f in AM_F:
                for bone in ("human", "mass"):
                    jobs.append((st, h, dict(s=AM_S, mass=AM_M, tau_mul=f, extra=dict(bone=bone, f=f, ground="rigid",
                                                                                         bone_scale=True))))
            for gnm, p in GROUND.items():
                jobs.append((st, h, dict(s=AM_S, mass=AM_M, tau_mul=3.0, extra=dict(bone="human", f=3.0, ground=gnm,
                                                                                       crush=crush_cfg(p, AM_S)))))
                jobs.append((st, h, dict(s=1.0, mass=M0, tau_mul=1.0, extra=dict(bone="human", f=1.0, ground=gnm, who="human",
                                                                                     crush=crush_cfg(p, 1.0)))))
    rows = pmap(jobs)
    for r, j in zip(rows, jobs):
        ex = j[2]["extra"]
        r.update(bone=ex["bone"], f=ex["f"], ground=ex["ground"], who=ex.get("who", "allmight"))
    save("allmight", rows)


def am_ratio(r):
    """骨の許容値の倍率: human = s²（人の骨の形のまま大きく）、mass = 質量の比（骨も質量に比例して太い）."""
    k = r["s"] ** 2 if r.get("bone", "human") == "human" else r["mass"] / M0
    return {p: r["pk"][p] / (TOL[p] * k) for p in PARTS}


# ---- デッドプール（壊れる順番と、犠牲にする部品） ----
FUSES = dict(kneepad3=dict(F=dict(knee=4800.0), depth=dict(knee=0.03)),
             kneepad10=dict(F=dict(knee=4800.0), depth=dict(knee=0.10)),
             glove5=dict(F=dict(hand=1500.0), depth=dict(hand=0.05)),
             glove10=dict(F=dict(hand=1500.0), depth=dict(hand=0.10)),
             sole3=dict(F=dict(foot=6400.0), depth=dict(foot=0.03)),
             all10=dict(F=dict(knee=4800.0, hand=1500.0, foot=6400.0), depth=dict(knee=0.10, hand=0.10, foot=0.10)))


def fuse_cfg(fz):
    F = {k: 1e7 for k in AREA}; dep = {k: 0.3 for k in AREA}
    F.update(fz["F"]); dep.update(fz["depth"])
    return dict(F=F, depth=dep)


def cmd_deadpool():
    jobs = []
    for nm, fz in [("plates", dict(F={}, depth={}))] + list(FUSES.items()):
        for h in H_MAIN:
            for i in range(8):
                jobs.append(("film", h, dict(ind=i, extra=dict(fuse_name=nm, crush=fuse_cfg(fz)))))
    rows = pmap(jobs)
    for r, j in zip(rows, jobs):
        r["fuse_name"] = j[2]["extra"]["fuse_name"]
    save("deadpool", rows)




# ================= まとめ =================
def succ(r, tol=None, ratio_fn=None):
    """成功の判定（許容値を割り直せる）."""
    if ratio_fn is not None:
        rat = ratio_fn(r)
    else:
        t = tol or TOL
        k = r["s"] ** 2
        rat = {p: r["pk"][p] / (t[p] * k) for p in PARTS}
    return (max(rat.values()) < 1.0) and (not r["bad"]) and r["stable"], rat


def h50_of(hs, frac):
    """成功の割合 frac(h) が 0.5 を下に切る高さ（log h で内挿）."""
    hs = np.asarray(hs, float); frac = np.asarray(frac, float)
    if frac[0] < 0.5:
        return float(hs[0]) / 2 ** 0.5 * 0 + 0.0          # 最初の高さで 50 % 未満
    for i in range(1, len(hs)):
        if frac[i] < 0.5:
            f0, f1 = frac[i - 1], frac[i]
            x = (0.5 - f0) / (f1 - f0) if f1 != f0 else 0.5
            return float(np.exp(np.log(hs[i - 1]) + x * (np.log(hs[i]) - np.log(hs[i - 1]))))
    return float("inf")


def h50_table(rows, styles, hs, nind, tol=None, ratio_fn=None, nboot=1000, seed=0):
    out = {}
    rng = np.random.default_rng(seed)
    for st in styles:
        M = np.zeros((len(hs), nind))
        for r in rows:
            if r["style"] != st or r["h"] not in hs:
                continue
            M[hs.index(r["h"]), r["ind"]] = succ(r, tol, ratio_fn)[0]
        h50 = h50_of(hs, M.mean(1))
        bs = []
        for _ in range(nboot):
            idx = rng.integers(0, nind, nind)
            bs.append(h50_of(hs, M[:, idx].mean(1)))
        bs = np.array(bs)
        out[st] = dict(h50=h50, lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)), frac=list(M.mean(1)))
    return out


def first_part(r, parts=PARTS):
    fo = {p: r["first_over"][p] for p in parts if r["first_over"][p] is not None}
    if not fo:
        return None, None
    p = min(fo, key=fo.get)
    return p, fo[p]


def max_ok_h(rows, key, hs, ratio_fn=None, nmin=0.5):
    """格子の下から続けて成功（人の割合 ≥ nmin）する最大の高さ."""
    best = 0.0
    for h in hs:
        rr = [r for r in rows if key(r) and r["h"] == h]
        if not rr:
            continue
        fr = np.mean([succ(r, None, ratio_fn)[0] for r in rr])
        if fr >= nmin:
            best = h
        else:
            break
    return best


def cmd_summary():
    S = {}
    hs = list(H_MAIN)
    hum = load("human")
    S["h50"] = h50_table(hum, list(STYLES), hs, N_IND)
    # 許容値の範囲（系統）
    lo = {p: TOL_RANGE[p][0] for p in PARTS}; hi = {p: TOL_RANGE[p][1] for p in PARTS}
    S["h50_tol_lo"] = {k: v["h50"] for k, v in h50_table(hum, list(STYLES), hs, N_IND, tol=lo, nboot=1).items()}
    S["h50_tol_hi"] = {k: v["h50"] for k, v in h50_table(hum, list(STYLES), hs, N_IND, tol=hi, nboot=1).items()}
    # 型 × 高さの平均
    tab = {}
    for st in STYLES:
        for h in hs:
            rr = [r for r in hum if r["style"] == st and r["h"] == h]
            ok = [succ(r)[0] for r in rr]
            tab[f"{st}@{h}"] = dict(ok=float(np.mean(ok)), **{p: float(np.mean([r["ratio"][p] for r in rr])) for p in PARTS},
                                   **{p + "_se": float(np.std([r["ratio"][p] for r in rr], ddof=1) / np.sqrt(len(rr))) for p in PARTS},
                                   dri=float(np.mean([r["dri"] for r in rr])), dri_se=float(np.std([r["dri"] for r in rr], ddof=1) / np.sqrt(len(rr))),
                                   grf_bw=float(np.mean([r["grf_pk"] for r in rr])) / (M0 * G / 1000),
                                   dz=float(np.mean([r["z0"] - r["z_min"] for r in rr])),
                                   bad=sorted({b for r in rr for b in r["bad"]}),
                                   pat_kN=float(np.mean([r["pk"]["patella"] for r in rr])))
    S["table"] = tab
    # H2: film の失敗（h ≥ 1）で、最初に超える部位
    fp = [first_part(r) for r in hum if r["style"] == "film" and r["h"] >= 1 and not succ(r)[0]]
    fp = [x for x in fp if x[0] is not None]
    S["H2"] = dict(n=len(fp), wrist_or_patella=float(np.mean([p in ("wrist", "patella") for p, _ in fp])),
                   within10ms=float(np.mean([t <= 0.010 for _, t in fp])),
                   counts={p: sum(1 for q, _ in fp if q == p) for p in PARTS})
    fp2 = [first_part(r, ("ankle", "knee", "hip", "lumbar")) for r in hum if r["style"] == "two" and r["h"] >= 5 and not succ(r)[0]]
    fp2 = [x for x in fp2 if x[0] is not None]
    S["H3"] = dict(n=len(fp2), ankle_or_knee=float(np.mean([p in ("ankle", "knee") for p, _ in fp2])) if fp2 else None,
                   counts={p: sum(1 for q, _ in fp2 if q == p) for p in ("ankle", "knee", "hip", "lumbar")})
    # 失敗の順番（film、全部の高さ）: 各部位が超えた時刻の順
    order = {}
    for st in STYLES:
        for h in hs:
            rr = [r for r in hum if r["style"] == st and r["h"] == h]
            ts = {p: [r["first_over"][p] for r in rr if r["first_over"][p] is not None] for p in PARTS}
            order[f"{st}@{h}"] = {p: (len(v), float(np.median(v)) if v else None) for p, v in ts.items()}
    S["order"] = order
    # 計算の誤差
    comp = load("comp")
    dd = []
    for st in STYLES:
        for h in hs:
            a = [r for r in comp if r["style"] == st and r["h"] == h]
            r1 = [r for r in a if r["dt"] == 2e-4][0]; r2 = [r for r in a if r["dt"] == 1e-4][0]
            for p in PARTS:
                m_ = max(r1["ratio"][p], r2["ratio"][p])
                if m_ > 0.2:
                    dd.append((st, h, p, abs(r1["ratio"][p] - r2["ratio"][p]) / m_))
            dd.append((st, h, "ok", float(succ(r1)[0] != succ(r2)[0])))
    rel = [x[3] for x in dd if x[2] != "ok"]
    S["comp"] = dict(med=float(np.median(rel)), p90=float(np.quantile(rel, 0.9)), max=float(np.max(rel)),
                     n_over10=int(sum(x > 0.10 for x in rel)), n=len(rel), ok_flips=int(sum(x[3] for x in dd if x[2] == "ok")),
                     worst=sorted([x for x in dd if x[2] != "ok"], key=lambda x: -x[3])[:6])
    # 系統
    sy = load("sys")
    sysd = {}
    for var in ["base"] + list(SYS):
        for st in STYLES:
            rr = [r for r in sy if r["var"] == var and r["style"] == st]
            sysd[f"{var}|{st}"] = dict(hmax=max_ok_h(rr, lambda r: True, hs),
                                       r1={p: float(np.mean([r["ratio"][p] for r in rr if r["h"] == 1.0])) for p in PARTS})
    S["sys"] = sysd
    # アイアンマン
    im = load("ironman")
    vok = {}
    for ms in IM_MS:
        best = 0.0
        for v in IM_V:
            rr = [r for r in im if r["ms"] == ms and abs(r["v_td"] - v) < 1e-6]
            fr = np.mean([pilot_ok(r)[0] for r in rr])
            if fr >= 0.5:
                best = v
            else:
                break
        vok[str(ms)] = dict(v_ok=best, dri={str(v): float(np.mean([r["dri"] for r in im if r["ms"] == ms and abs(r["v_td"] - v) < 1e-6])) for v in IM_V},
                            suit_kN={str(v): {p: float(np.mean([r["pk"][p] for r in im if r["ms"] == ms and abs(r["v_td"] - v) < 1e-6])) for p in PARTS} for v in IM_V})
    S["ironman"] = vok
    th = load("thrust")
    for r in th:
        an = (r["a_th"] - 1) * G
        r["formula_q95"] = float(np.sqrt(2.0 ** 2 + 2 * 0.8 * an * 1.645 * r["sig"])) if r["mode"] == "closed" else None
    S["thrust"] = th
    # オールマイト
    am = load("allmight")
    amd = {}
    for st in ("two", "film"):
        for f in AM_F:
            for bone in ("human", "mass"):
                key = lambda r, st=st, f=f, bone=bone: (r["style"] == st and r["f"] == f and r["ground"] == "rigid" and r["who"] == "allmight")
                fn = (lambda r, bone=bone: am_ratio(dict(r, bone=bone)))
                amd[f"{st}|f{f}|bone_{bone}|rigid"] = max_ok_h(am, key, list(H_AM), ratio_fn=fn, nmin=1.0)
        for g in GROUND:
            for who in ("allmight", "human"):
                key = lambda r, st=st, g=g, who=who: (r["style"] == st and r["ground"] == g and r["who"] == who)
                fn = (lambda r: am_ratio(dict(r, bone="human")))
                amd[f"{st}|{who}|{g}"] = max_ok_h(am, key, list(H_AM), ratio_fn=fn, nmin=1.0)
    S["allmight"] = amd
    S["allmight_rows"] = [dict(style=r["style"], h=r["h"], f=r["f"], ground=r["ground"], who=r["who"], bone=r["bone"],
                               ratio_human=am_ratio(dict(r, bone="human")), ratio_mass=am_ratio(dict(r, bone="mass")),
                               bad=r["bad"], sink=r.get("sink"), pkR=r["pkR"], pkM=r["pkM"]) for r in am]
    # デッドプール
    dp = load("deadpool")
    dpd = {}
    for nm in ["plates"] + list(FUSES):
        rr = [r for r in dp if r["fuse_name"] == nm]
        dpd[nm] = dict(hmax=max_ok_h(rr, lambda r: True, hs),
                       frac={str(h): float(np.mean([succ(r)[0] for r in rr if r["h"] == h])) for h in hs},
                       ratio={str(h): {p: float(np.mean([r["ratio"][p] for r in rr if r["h"] == h])) for p in PARTS} for h in hs},
                       sink={str(h): {k: float(np.mean([r["sink"][k] for r in rr if r["h"] == h])) for k in ("foot", "knee", "hand")} for h in hs})
    S["deadpool"] = dpd
    save("summary", S)
    print(json.dumps({k: S[k] for k in ("h50", "h50_tol_lo", "h50_tol_hi", "H2", "H3", "comp", "ironman")}, ensure_ascii=False, default=str)[:6000])


def cmd_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = load("summary")
    hs = list(H_MAIN)
    col = dict(two="#1f77b4", three="#ff7f0e", film="#d62728", roll="#2ca02c")
    lab = dict(two="two feet", three="3-point (foot first)", film="3-point (film: all at once)", roll="forward roll (2 m/s)")
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
    a = ax[0, 0]
    for st in STYLES:
        fr = S["h50"][st]["frac"]
        a.plot(hs, fr, "o-", color=col[st], label=f"{lab[st]}  h50={S['h50'][st]['h50']:.2g} m")
    a.set_xscale("log"); a.set_xlabel("drop height h [m]"); a.set_ylabel("success fraction (16 people)")
    a.axhline(0.5, color="#888", lw=0.8, ls=":"); a.legend(fontsize=7); a.set_title("(a) human: who survives the landing", fontsize=9)
    a = ax[0, 1]
    for st, ls in (("film", "-"), ("two", "--")):
        for p, c in (("patella", "#9467bd"), ("wrist", "#8c564b"), ("knee", "#1f77b4"), ("ankle", "#17becf"), ("lumbar", "#7f7f7f")):
            y = [S["table"][f"{st}@{h}"][p] for h in hs]
            a.plot(hs, y, ls, color=c, label=f"{st}: {p}" if st == "film" or p != "patella" else None)
    a.axhline(1, color="k", lw=0.8); a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("drop height h [m]")
    a.set_ylabel("peak load / tolerance (mean)"); a.legend(fontsize=6, ncol=2); a.set_title("(b) film 3-point (solid) vs two feet (dashed)", fontsize=9)
    a = ax[0, 2]
    for ms, c in zip(IM_MS, ("#d62728", "#ff7f0e", "#2ca02c")):
        y = [S["ironman"][str(ms)]["dri"][str(v)] for v in IM_V]
        a.plot(IM_V, y, "o-", color=c, label=f"suit {ms:.0f} kg (v_ok {S['ironman'][str(ms)]['v_ok']:.0f} m/s)")
    a.axhline(18, color="k", lw=0.8, ls="--"); a.text(1, 19, "DRI 18 (~5% spinal injury)", fontsize=7)
    a.set_xlabel("touchdown speed [m/s]"); a.set_ylabel("pilot DRI (pelvis)"); a.legend(fontsize=7)
    a.set_title("(c) Iron Man: suit mass does not protect the pilot", fontsize=9)
    a = ax[1, 0]
    th = S["thrust"]
    for mode, mk in (("open", "s--"), ("closed", "o-")):
        for td, c in ((0.0, "#1f77b4"), (0.1, "#d62728")):
            rr = sorted([r for r in th if r["mode"] == mode and r["td"] == td and r["sig"] == 0.5], key=lambda r: r["a_th"])
            a.plot([r["a_th"] for r in rr], [r["vt_q95"] for r in rr], mk, color=c, label=f"{mode}, delay {td * 1000:.0f} ms")
    rr = sorted([r for r in th if r["mode"] == "closed" and r["td"] == 0.0 and r["sig"] == 0.5], key=lambda r: r["a_th"])
    a.plot([r["a_th"] for r in rr], [r["formula_q95"] for r in rr], ":", color="k", label="sqrt(v_t^2 + 2*0.8*a_net*1.645*sigma_h)")
    vok = S["ironman"]["100.0"]["v_ok"]
    a.axhspan(0, vok, color="#2ca02c", alpha=0.1); a.text(2.1, vok * 0.6, f"pilot OK (<= {vok:.0f} m/s)", fontsize=7, color="#2ca02c")
    a.set_xlabel("thrust [g]"); a.set_ylabel("touchdown speed, 95th pct [m/s]"); a.legend(fontsize=6)
    a.set_title("(d) thrusters from 40 m/s, altimeter bias 0.5 m", fontsize=9)
    a = ax[1, 1]
    raw = load("allmight")
    def r1(who, st, f, bone, gr):
        rr = [r for r in raw if (r["who"], r["style"], r["f"], r["bone"], r["ground"], r["h"]) == (who, st, f, bone, gr, 1.0)]
        return am_ratio(rr[0]) if rr else None  # 保存した ratio は常に s² なので、骨の読み方はここで割り直す
    cfg = [("human two", "#1f77b4", S["table"]["two@1.0"]),
           ("AM two f1", "#ff7f0e", r1("allmight", "two", 1.0, "human", "rigid")),
           ("AM two f3", "#ff7f0e", r1("allmight", "two", 3.0, "human", "rigid")),
           ("AM two f10", "#ff7f0e", r1("allmight", "two", 10.0, "human", "rigid")),
           ("AM two f1 (bones~mass)", "#bcbd22", r1("allmight", "two", 1.0, "mass", "rigid")),
           ("human film", "#d62728", S["table"]["film@1.0"]),
           ("AM film f1", "#ff7f0e", r1("allmight", "film", 1.0, "human", "rigid")),
           ("human film, soft 0.3 MPa", "#2ca02c", r1("human", "film", 1.0, "human", "soft")),
           ("AM film f3, soft 0.3 MPa", "#2ca02c", r1("allmight", "film", 3.0, "human", "soft"))]
    parts = ("ankle", "knee", "lumbar", "wrist", "patella")
    for k, (nm, c, rt) in enumerate(cfg):
        worst = max(parts, key=lambda p: rt[p])
        a.barh(k, rt[worst], color=c); a.text(rt[worst] * 1.08, k, f"{worst} {rt[worst]:.2f}", va="center", fontsize=7)
    a.axvline(1, color="k", lw=0.8)
    a.set_yticks(range(len(cfg))); a.set_yticklabels([c[0] for c in cfg], fontsize=7); a.invert_yaxis()
    a.set_xlabel("worst peak load / tolerance at h = 1 m (nominal)"); a.set_xscale("log"); a.set_xlim(0.3, 40)
    a.set_title("(e) All Might (2.2 m, 255 kg): square-cube, strength, soft ground", fontsize=9)
    a = ax[1, 2]
    dp = S["deadpool"]
    nms = ["plates"] + list(FUSES)
    for nm, c in zip(nms, plt.cm.tab10(np.linspace(0, 1, len(nms)))):
        a.plot(hs, [dp[nm]["frac"][str(h)] for h in hs], "o-", color=c, label=f"{nm} (max {dp[nm]['hmax']:.2g} m)")
    a.set_xscale("log"); a.set_xlabel("drop height h [m]"); a.set_ylabel("success fraction (8 people), film 3-point")
    a.legend(fontsize=6); a.set_title("(f) Deadpool: sacrificial pads (fuses)", fontsize=9)
    fig.suptitle("Side story 15: superhero landing - where does the impact go?", fontsize=11)
    fig.tight_layout()
    out = FIG / "field" / "bangai15_hero_landing.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    globals()["cmd_" + cmd]()
