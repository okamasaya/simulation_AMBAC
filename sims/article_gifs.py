"""Zenn・dev.to の 05〜14 に入れる「動いているモックの動画」を作る（ラベルは英語。両方の記事で同じ GIF を使う）.

元の計算（sims/bangai*.py、field3*.py、src/ambac/tank_brake.py）は変えない。run() をそのまま呼び、
mujoco.mj_step（トリニティは mj_inverse）を横から包んで姿勢 qpos だけを記録し、あとで描く。元の data/ は書き換えない。

  python article_gifs.py [05 06a 06b 07a 07b 08 09 10a 10b 11 12 13a 13b 14a 14b ...] [--sheet フォルダ]
      → images/ambac/art*.gif（--sheet で、確かめるためのコマの一覧も出す）
12 は ambac_py（https://github.com/okamasaya/ambac-py の src）が PYTHONPATH に要る。
"""
import os
import sys

if os.name == "nt":
    os.environ["MUJOCO_GL"] = "glfw"
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import FIG, ROOT

OUT = ROOT / "images" / "ambac"          # Zenn はここの画像しか読めない。dev.to も同じ場所を指す
F, FS = ImageFont.load_default(15), ImageFont.load_default(13)
BG, INK, GREY, RED, GREEN = (238, 242, 247), (20, 20, 20), (80, 80, 80), (200, 30, 30), (0, 120, 40)
HEAD = 58
Rd = np.radians


# ---- 記録 ------------------------------------------------------------------------------------------
class Rec:
    """with の間、fn（mj_step か mj_inverse）が呼ばれるたびに every 秒ごとの qpos を残す。計算の中身には触らない"""

    def __init__(self, every=0.002, fn="mj_step"):
        self.every, self.fn, self.tr = every, fn, {}

    def __enter__(self):
        self.orig = getattr(mujoco, self.fn)

        def wrap(m, d, *a, **k):
            r = self.orig(m, d, *a, **k)
            e = self.tr.setdefault(id(d), dict(m=m, d=d, t=[], q=[]))
            if not e["t"] or d.time >= e["t"][-1] + self.every - 1e-9 or self.fn != "mj_step":
                e["t"].append(d.time); e["q"].append(d.qpos.copy())
            return r
        setattr(mujoco, self.fn, wrap)
        return self

    def __exit__(self, *a):
        setattr(mujoco, self.fn, self.orig)

    def get(self):
        e = max(self.tr.values(), key=lambda e: len(e["t"]))
        return e["m"], np.array(e["t"]), np.array(e["q"])


# ---- 1 枚の場面 --------------------------------------------------------------------------------------
class Panel:
    """MuJoCo の場面。note(t) は (文字, 色) を返す。end で止める。mark(m, d, scene, t) で印を足す"""

    def __init__(self, title, rec, cam, note, end=None, mark=None, paint=None, follow=None):
        self.title, (self.m, self.t, self.q), self.cam, self.note = title, rec, cam, note
        self.t = self.t - self.t[0]
        self.end = self.t[-1] if end is None else min(end, self.t[-1])
        self.mark, self.follow = mark, follow
        self.d = mujoco.MjData(self.m)
        self.m.vis.headlight.ambient[:] = 0.45; self.m.vis.headlight.diffuse[:] = 0.55; self.m.vis.headlight.specular[:] = 0.1
        if paint:
            paint(self.m)

    def draw(self, t, size):
        if not hasattr(self, "r"):
            self.r = mujoco.Renderer(self.m, size[1] - HEAD, size[0])
        t = min(t, self.end)
        self.d.qpos[:] = self.q[min(np.searchsorted(self.t, t), len(self.q) - 1)]
        mujoco.mj_forward(self.m, self.d)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation, cam.lookat[:] = self.cam
        if self.follow:
            cam.lookat[:] += self.follow(self.m, self.d)
        self.r.update_scene(self.d, camera=cam)
        if self.mark:
            self.mark(self.m, self.d, self.r.scene, t)
        im = self.r.render().copy()
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, camera=cam)
        if self.mark:
            self.mark(self.m, self.d, self.r.scene, t)
        im[self.r.render()[:, :, 1] < 0] = BG
        self.r.disable_segmentation_rendering()
        return Image.fromarray(im)


def ball(scene, p, r, rgba):
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, 0, 0]), np.asarray(p, float),
                        np.eye(3).ravel(), np.array(rgba, np.float32))
    scene.ngeom += 1


def rod(scene, a, b, r, rgba):
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, np.asarray(a, float), np.asarray(b, float)); scene.ngeom += 1


def arm_figure(sides, extra=None, body="up"):
    """番外編 10 のモデルには絵の形がない。関節の中心と武器の端を棒でつなぎ、胴体と頭を足して描く"""
    def mark(m, d, sc, t):
        sh = {}
        for s in sides:
            col = (0.30, 0.55, 0.95, 1) if s == "R" else (0.97, 0.65, 0.25, 1)
            P = [d.body(f"{b}{s}").xpos for b in ("ua", "fa", "hd")]; sh[s] = P[0]
            rod(sc, P[0], P[1], 0.042, col); rod(sc, P[1], P[2], 0.034, col); ball(sc, P[2], 0.045, col)
            rod(sc, d.site(f"tail{s}").xpos, d.site(f"tip{s}").xpos, 0.014, (0.85, 0.2, 0.2, 1) if s == "R" else (0.45, 0.25, 0.65, 1))
        b = d.body(body); X = b.xmat.reshape(3, 3); z = np.array([0, 0, 1.0])
        c = X.T @ (sh["R"] - b.xpos); half = abs(c[1]); mid = b.xpos + X @ np.array([c[0], 0, c[2]]); y = X @ np.array([0, half, 0]); g = (0.66, 0.69, 0.74, 1)
        rod(sc, mid - y, mid + y, 0.06, g)
        for u in (-0.45, 0.45):
            rod(sc, mid + u * y, mid + 0.4 * u * y - 0.45 * z, 0.10, g)
        rod(sc, mid, mid + 0.14 * z, 0.045, g); ball(sc, mid + 0.25 * z, 0.105, g); ball(sc, mid + 0.25 * z + X @ np.array([0.10, 0, 0]), 0.022, (0.9, 0.2, 0.2, 1))
        if extra:
            extra(m, d, sc, t)
    return mark


def compose(name, panels, speed, size=(300, 330), fps=12.5, hold=1.6, foot=None, colors=96):
    W = size[0] * len(panels) + 4 * (len(panels) - 1)
    end = max(p.end for p in panels)
    n = int(np.ceil(end / speed * fps)) + 1
    frames = []
    for i in range(n + int(hold * fps)):
        t = min(i * speed / fps, end)
        c = Image.new("RGB", (W, size[1] + 20), (255, 255, 255)); dr = ImageDraw.Draw(c)
        for j, p in enumerate(panels):
            x = j * (size[0] + 4)
            c.paste(p.draw(t, size), (x, HEAD))
            dr.text((x + 5, 3), p.title, fill=INK, font=F)
            s, col = p.note(min(t, p.end))
            dr.multiline_text((x + 5, 22), s, fill=col, font=FS, spacing=2)
        sp = f"{speed:g}x speed" if speed >= 1 else f"slow motion 1/{round(1 / speed)}"
        dr.text((5, size[1] + 3), f"t = {t:4.2f} s   ({sp})" + (f"   {foot}" if foot else ""), fill=GREY, font=FS)
        frames.append(c)
    OUT.mkdir(parents=True, exist_ok=True)
    pal = Image.new("RGB", (W, frames[0].height * 3))
    for k, u in enumerate((0, 0.5, 1)):
        pal.paste(frames[int(u * (len(frames) - 1))], (0, k * frames[0].height))
    pal = pal.quantize(colors)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    f = OUT / f"{name}.gif"
    q[0].save(f, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"  {f.name}: {W}x{size[1] + 20}, {len(frames)} frames, {f.stat().st_size / 1e6:.2f} MB", flush=True)
    if "--sheet" in sys.argv:
        s = Image.new("RGB", (W, frames[0].height * 4))
        for k, u in enumerate((0, 1 / 3, 0.66, 1)):
            s.paste(q[int(u * (n - 1))].convert("RGB"), (0, k * frames[0].height))
        s.save(Path(sys.argv[sys.argv.index("--sheet") + 1]) / f"{name}.png")


# ---- 色 --------------------------------------------------------------------------------------------
def paint_body(m, floor=True):
    """右の手足は青、左は橙、胴体は灰、床は薄い灰（形と動きは変えない）"""
    for g in range(m.ngeom):
        if m.geom_rgba[g][3] == 0:
            continue
        b = m.body(m.geom_bodyid[g]).name
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_rgba[g] = (0.80, 0.82, 0.85, 1 if floor else 0); m.geom_matid[g] = -1
        elif b.endswith(("R", "A")):
            m.geom_rgba[g] = (0.25, 0.48, 0.85, 1)
        elif b.endswith(("L", "F")):
            m.geom_rgba[g] = (0.93, 0.60, 0.22, 1)
        else:
            m.geom_rgba[g] = (0.62, 0.65, 0.70, 1)


# ---- 05: トリプルアクセルの腕 -------------------------------------------------------------------------
def s05():
    import bangai03_axel_arms as A
    B = A.load_body(A.REF["body"], A.REF["height"], A.REF["mass"], A.REF["boot"])
    out = []
    for title, sched in (("Arms folded on the chest", [("tuck", "tuck")] * 8), ("Both arms overhead at once", [("up", "up")] * 8),
                         ("Overhead, left arm first", [("up", "tuck")] + [("up", "up")] * 7)):
        sk = A.Skater(B)
        r = sk.fly(sched, A.L_NOM, A.T_AIR_NOM, t_tr=0.15, dt=2e-3, return_states=True)
        st = r["states"]; ia = np.r_[sk.jadr["L"], sk.jadr["R"]]
        q = np.zeros((len(st["t"]), sk.m.nq)); q[:, :7] = st["y"]
        for k, t in enumerate(st["t"]):
            q[k, ia] = st["plan"](t)[0]
        w, x, y, z = q[:, 3:7].T
        turn = np.unwrap(np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))) / (2 * np.pi)
        print(f"  05 {title}: {r['turns']:.2f} turns, shoulder {r['tau_sh_flight']:.0f} N m, tilt {r['tilt_land']:.1f} deg")

        def note(t, r=r, tt=st["t"], turn=turn):
            return f"{np.interp(t, tt, turn - turn[0]):.2f} turns\npeak shoulder torque {r['tau_sh_flight']:.0f} N m", INK

        def nose(m, d, sc, t):
            ball(sc, d.xpos[1] + d.xmat[1].reshape(3, 3) @ [0.10, 0, 0.66], 0.035, (0.9, 0.2, 0.2, 1))
        out.append(Panel(title, (sk.m, st["t"], q), (3.3, 90, -8, (0, 0, 0.0)), note, mark=nose, paint=paint_body,
                         follow=lambda m, d: d.xpos[1] * [1, 1, 1]))
    compose("art05_axel_arms", out, 0.1, foot="same angular momentum and air time; red dot = face")


# ---- 06a: 龍騎とクウガのポーズ -------------------------------------------------------------------------
def s06a():
    import field35_poses as P
    out = []
    for title, kind, knee, lig, z in (("Ryuki stance, human knee", "ryuki", "H", 1.0, 0.40), ("Ryuki stance, double knee", "ryuki", "D10", 1.0, 0.30),
                                      ("Kuuga stance, one leg", "kuuga", "H", 1.0, 0.69)):
        assert abs(P.deep_z(P.kind_lab(knee, lig), kind) - z) < 1e-6
        with Rec(0.01) as rc:
            r = P.run_item((("x",), kind, knee, lig, z, None, None, 5e-4, None))
        print(f"  06a {title}: ok {r['ok']} bottom {z} m")
        ok = r["ok"]
        out.append(Panel(title, rc.get(), (3.1, 140, -10, (0, 0, 0.72)),
                         lambda t, z=z, ok=ok: (f"lowest hip height {z:.2f} m\n" + ("keeps its balance" if ok else "FAILED"), GREEN if ok else RED), paint=paint_body))
    compose("art06_poses", out, 1.5, foot="hip height is measured from the ankle")


# ---- 06b: トリニティフォームの 2 本の武器 ----------------------------------------------------------------
def s06b():
    import bangai10_trinity as T
    p, out = T.nominal_params("prop"), []
    for title, motion, k in (("Both swung the same way", "A", 1.0), ("Swung opposite ways", "B", 1.0), ("Opposite, long one x0.6", "B", 0.6)):
        with Rec(fn="mj_inverse") as rc:
            r = T.trunk_sim(p, motion, 0.87, k=k)
        m, _, q = rc.get()
        q = q[2::2][:len(r["t"])]                 # 初めの 2 回は慣性を測る呼び出し、あとは 1 刻みに 2 回
        assert np.abs(q[:, 0] - r["theta"][:len(q)]).max() < 1e-9
        deg, tt = np.degrees(r["theta"]), r["t"] - r["t"][0]
        print(f"  06b {title}: trunk {np.abs(deg).max():.2f} deg, saber tip off {r['dev_R'] * 100:.1f} cm")
        out.append(Panel(title, (m, r["t"], q), (3.4, 215, -25, (0.25, 0, 1.15)),
                         lambda t, r=r, deg=deg, tt=tt: (f"trunk turned {np.interp(t, tt, deg):+.1f} deg\nsaber tip off by up to {r['dev_R'] * 100:.1f} cm", INK), mark=arm_figure("RL")))
    compose("art06_trinity", out, 0.25, foot="right hand: 0.91 m saber   left hand: 1.65 m halberd")


# ---- 07: 図形で描く場面（MuJoCo ではない計算） -------------------------------------------------------------
class Flat:
    def __init__(self, title, end, note, art):
        self.title, self.end, self.note, self.art = title, end, note, art

    def draw(self, t, size):
        im = Image.new("RGB", (size[0] * 2, (size[1] - HEAD) * 2), BG)
        self.art(ImageDraw.Draw(im), t, im.size)
        return im.resize((size[0], size[1] - HEAD), Image.LANCZOS)


def poly(c, ang, pts):
    ca, sa = np.cos(ang), np.sin(ang)
    return [(c[0] + ca * x - sa * y, c[1] + sa * x + ca * y) for x, y in pts]


def s07a():
    import bangai11_fiction as C
    p, v, ta, out = C.params(), 40.0, 0.5, []
    for title, b, mode in (("Turn 45 deg, fans stop the turn", 45, "bang"), ("Turn 90 deg, tyres must stop it", 90, "accel")):
        b = Rd(b)
        air = C.air_sim(p, v, b, ta, mode, "fanroll")["hist"]
        hist = []
        om = C.air_need(p, b, ta, mode)["Omega_land"] if mode == "accel" else 0.0
        r = C.land_sim(p, v, b, om, hist=hist)
        h = np.array(hist)
        T = np.r_[air[:, 0], ta + h[:, 0]]; X = np.r_[v * air[:, 0], v * ta + h[:, 1]]; Y = np.r_[0 * air[:, 0], h[:, 2]]; S = np.r_[air[:, 1], h[:, 3]]
        off = X * np.sin(b) - Y * np.cos(b); off = off - np.interp(ta, T, off)     # 着地した所から、出口の向きに直角に外へ流れた距離
        i_s = ta + r["t_slip"] if r["t_slip"] else T[-1]
        print(f"  07a {title}: spin past target {r['over_deg']:.0f} deg, slide out {np.interp(i_s, T, off):.1f} m, slip gone at {i_s:.2f} s")

        def art(dr, t, wh, T=T, X=X, Y=Y, S=S, b=b):
            k = wh[0] / 74.0; o = (3 * k, wh[1] * 0.80)
            P = lambda x, y: (o[0] + k * x, o[1] - k * y)
            for g in range(-10, 100, 10):
                dr.line([P(g, -20), P(g, 100)], fill=(215, 221, 229), width=2); dr.line([P(-10, g), P(100, g)], fill=(215, 221, 229), width=2)
            L = P(v * ta, 0)
            dr.line([L, P(v * ta + 90 * np.cos(b), 90 * np.sin(b))], fill=(60, 160, 80), width=5)
            sel = T <= t
            pts = [P(x, y) for x, y in zip(X[sel], Y[sel])]
            if len(pts) > 1:
                dr.line(pts, fill=(210, 60, 50), width=5)
            x, y, s = (np.interp(t, T, a) for a in (X, Y, S))
            c = P(x, y); hl, hw = 4.701 / 2 * k * 1.25, 2.493 / 2 * k * 1.25
            dr.polygon(poly(c, -s, [(-hl, -hw), (hl * 0.6, -hw), (hl, 0), (hl * 0.6, hw), (-hl, hw)]), fill=(50, 90, 190) if t >= ta else (120, 150, 230), outline=(20, 20, 40))

        def note(t, T=T, S=S, off=off, b=b, i_s=i_s, mode=mode):
            if t < ta:
                return f"in the air: heading {np.degrees(np.interp(t, T, S)):.0f} deg\nstill travelling straight on", INK
            if mode == "bang":
                return f"landed: slid {np.interp(min(t, i_s), T, off):.0f} m wide of the exit line\n" + ("sideways slip is gone" if t >= i_s else "still slipping sideways"), RED if t < i_s else INK
            return f"landed: spun {np.degrees(np.interp(t, T, np.maximum.accumulate(S)) - b):.0f} deg past the exit\n" + ("sideways slip is gone" if t >= i_s else "still slipping sideways"), RED
        out.append(Flat(title, T[-1], note, art))
    compose("art07_lifting_turn", out, 0.25, size=(400, 420), foot="144 km/h; green = exit line, red = path; car drawn 1.25x")


def s07b():
    import bangai11_dlive as V
    p, _, _ = V.canon_params()
    r = V.simulate(p, "S1"); h = np.vstack([[0, 0, p["v_p"], p["v_t"], 0], r["hist"]])
    Lt = V.TMR["L_train"]; Lp, span, dia = V.CRJ["L"], V.CRJ["span"], V.CRJ["d_fus"]
    print(f"  07b slide {r['slide']:.1f} m, match {r['t_match']:.1f} s, stop {r['dist']:.0f} m in {r['t_stop']:.1f} s, train {Lt:.1f} m")

    def art(dr, t, wh):
        k = wh[0] / 104.0; xp, vp, vt, sl = (np.interp(t, h[:, 0], h[:, j]) for j in (1, 2, 3, 4))
        xt = xp - sl; mid = wh[1] / 2; X = lambda x: (x + 4) * k          # 列車の後ろの端 = 0
        for g in np.arange(-(xt % 10), 104, 10):
            dr.line([(X(g), 0), (X(g), wh[1])], fill=(208, 215, 224), width=3)
        gap = (dia / 2 + V.TMR["width"] / 2 + 0.1)
        for s in (-1, 1):
            y = mid + s * gap * k
            for c in range(6):
                dr.rounded_rectangle([X(c * Lt / 6 + 0.3), y - 1.52 * k, X((c + 1) * Lt / 6 - 0.3), y + 1.52 * k], 8, fill=(90, 150, 120), outline=(30, 60, 50), width=2)
        c = X(20 + sl + Lp / 2)
        w = lambda pts, col: dr.polygon([(c + x * k, mid + y * k) for x, y in pts], fill=col, outline=(40, 40, 50))
        w([(3, 0), (-2, span / 2), (-4, span / 2), (-3.5, 0), (-4, -span / 2), (-2, -span / 2)], (205, 210, 220))
        w([(-10.5, 0), (-13, 3.1), (-14, 3.1), (-13, 0), (-14, -3.1), (-13, -3.1)], (205, 210, 220))
        dr.rounded_rectangle([c - Lp / 2 * k, mid - dia / 2 * k, c + Lp / 2 * k, mid + dia / 2 * k], dia / 2 * k, fill=(245, 245, 250), outline=(40, 40, 50), width=2)

    def note(t):
        xp, vp, vt, sl = (np.interp(t, h[:, 0], h[:, j]) for j in (1, 2, 3, 4))
        st = "sliding between the trains" if t < r["t_match"] else ("speeds matched, braking together" if t < h[-1, 0] - 0.05 else "stopped")
        return f"plane {vp * 3.6:3.0f} km/h   trains {vt * 3.6:3.0f} km/h   {st}\nslid {sl:4.1f} m along the trains   {xp:3.0f} m travelled since touchdown", INK
    compose("art07_dlive", [Flat("Airliner caught between two monorail trains (top view)", h[-1, 0], note, art)], 3, size=(720, 290),
            foot="grey lines = ground, every 10 m; first contact point is assumed")


# ---- 08・10a: 着地 -----------------------------------------------------------------------------------
def land(name, cases, speed, foot, cam=(3.6, 125, -8, (0, 0, 0.85))):
    import field36_beyond as B
    ind, out = B.b_items(), []
    for title, kind, knee, lig, h, i, ov in cases:
        with Rec(0.004) as rc:
            r = B.b_run((("x",), kind, knee, lig, h, ind[i], 5e-4, ov))
        ok = bool(r["ok"])
        print(f"  {name} {title} h {h} body {i}: ok {ok} fell {r.get('fell')} tilt {r.get('tilt_max', np.nan):.1f} com {r.get('com_err', np.nan) * 100:.1f} cm {r.get('err', '')}")
        why = "stays balanced" if ok else ("falls over" if r.get("fell") or r.get("tilt_max", 0) > 20 else "sways too far (counted as a failure)")

        def note(t, h=h, why=why, ok=ok, te=rc.get()[1][-1]):
            return f"dropped from {h:.2f} m\n" + (why if t > 0.75 * te else ""), GREEN if ok and t > 0.75 * te else (RED if t > 0.75 * te else INK)
        out.append(Panel(title, rc.get(), cam, note, paint=paint_body))
    compose(name, out, speed, foot=foot)


def s08():
    land("art08_landing", [("Two feet, low drop", "drop2", "H", None, 0.20, 0, None), ("Two feet, higher drop", "drop2", "H", None, 0.50, 0, None),
                           ("One foot, on the toes", "drop1", "H", None, 0.20, 0, None)], 1 / 3, "97 kg robot, joints rated like a trained adult")


def s10a():
    land("art10_transam", [("Normal", "drop2", "D10", 1.0, 0.2, 0, dict(tk=1.0, kp=1.0)), ("3x torque, 3x height", "drop2", "D10", 1.0, 0.6, 0, dict(tk=3.0, kp=1 / 3)),
                           ("9x torque, 9x height", "drop2", "D10", 1.0, 1.8, 0, dict(tk=9.0, kp=1 / 9))], 1 / 3, "same body; only the torque limit is raised", cam=(6.0, 125, -4, (0, 0, 1.55)))


# ---- 09: ハンマー投げ ---------------------------------------------------------------------------------
def s09():
    import bangai12_hammer as H
    p, out = H.indiv(H.SEED)[2], []
    for title, mode, td in (("Stiff, commanded counter-sway", "stiff_fb", 0.05), ("Soft hips, no sensing delay", "soft", 0.0), ("Soft hips, 50 ms delay", "soft", 0.05)):
        with Rec(0.004) as rc:
            r = H.run(p, mode=mode, td=td, stop_on_fail=True)
        tr = rc.get()[1]; end = tr[-1] - tr[0]
        print(f"  09 {title}: fail {r['fail']} at {r['t_fail']} v_lim {r['v_lim']}  dist {r.get('dist')} v {r.get('v')}  T {rc.get()[1][-1]:.2f}")

        def note(t, r=r, end=end):
            if t < end - 1e-3:
                return "speeding the hammer up", INK
            if r["fail"]:
                return f"the feet would tip over here\n(hammer at {r['v_lim']:.0f} m/s)", RED
            return f"released at {r['v']:.0f} m/s\n-> {r['dist']:.0f} m", GREEN

        def paint(m):
            for g in range(m.ngeom):
                n = m.geom(g).name
                m.geom_rgba[g] = {"floor": (.8, .82, .85, 1), "footL": (.93, .6, .22, 1), "footR": (.25, .48, .85, 1), "torso": (.62, .65, .7, 1), "legs": (.45, .47, .52, 1),
                                  "arm": (.25, .48, .85, 1), "wire": (.1, .1, .1, 1), "head": (.8, .15, .15, 1)}.get(n, (.5, .5, .5, 0))
                if n == "wire":
                    m.geom_size[g][0] = 0.012                                     # 見えるように太く描く（記録したあと）
        out.append(Panel(title, rc.get(), (4.6, 120, -22, (0, 0, 1.0)), note, end=end, paint=paint))
    compose("art09_hammer", out, 0.5, foot="feet are fixed; the floor force needed to stand is checked at every step")


# ---- 10b: V-MAX --------------------------------------------------------------------------------------
def s10b():
    import bangai14_vmax as X
    X.FB, out = "full", []
    for title, k, mode in (("Normal speed", 1.0, "strong"), ("V-MAX, 3x speed", 3.0, "strong"), ("3x speed, sudden stop order", 3.0, "estop")):
        with Rec(0.004) as rc:
            r = X.run(k, 0.05, mode)
        print(f"  10b {title}: over {r['over_max']:.1f} deg, pitch {r['pitch_hold']:.1f} deg, G {r['g_pk']:.1f}")
        m, t, q = rc.get()
        rot = np.degrees(2 * np.arctan2(q[:, 5], q[:, 3])); rot = rot - rot[0]
        T = X.T_MOVE / k

        def note(tn, t=t, rot=rot, r=r, mode=mode, T=T):
            s = f"body has pitched {abs(np.interp(tn, t - t[0], rot)):.0f} deg\n"
            if mode == "estop":
                return s + (f"overshoots the stop by up to {r['over_max']:.0f} deg" if tn > T / 2 else "tucking"), RED if tn > T / 2 else INK
            return s + ("tucking" if tn < T else "holding" if tn < T + X.T_HOLD else "stretching out" if tn < 2 * T + X.T_HOLD else "done"), INK
        com = lambda m, d: d.subtree_com[1]
        out.append(Panel(title, (m, t, q), (3.4, 90, -5, (0, 0, 0)), note, paint=lambda m: paint_body(m, False), follow=com))
    compose("art10_vmax", out, 0.25, foot="zero gravity, 50 ms delay")


# ---- 11: ヒーロー着地 ---------------------------------------------------------------------------------
def hero(name, cases, foot):
    import bangai15_hero_landing as B
    out = []
    for title, st, h, kw in cases:
        with Rec(0.002) as rc:
            r = B.run(st, h, pert=B.individual(0), vx=B.VX.get(st, 0.0), **kw)
        w = max(r["ratio"], key=r["ratio"].get)
        print(f"  {name} {title}: ok {r['ok']} over {r['over']} {({a: round(b, 2) for a, b in r['ratio'].items()})}")
        part = dict(patella="kneecap", lumbar="lower back").get(w, w)
        m, t, q = rc.get()
        z = m.joint("rz").qposadr[0]; v0 = np.sqrt(2 * B.G * h)
        tf = np.arange(-0.24, 0, 0.004)                                 # 接地の前: 同じ姿勢を放物運動で上へずらした絵（計算は接地から）
        qf = np.repeat(q[:1], len(tf), 0); qf[:, z] += -v0 * tf - 0.5 * B.G * tf ** 2
        rx = m.joint("rx").qposadr[0]; qf[:, rx] += B.VX.get(st, 0.0) * tf

        def note(tn, r=r, w=w, part=part, h=h):
            if tn < 0.24:
                return f"falling from {h:g} m", INK
            return f"worst part: {part}\n{r['ratio'][w]:.2f} x its tolerance", GREEN if r["ok"] else RED
        out.append(Panel(title, (m, np.r_[tf, t], np.vstack([qf, q])), (4.4, 90, -4, (0.25 if st != "roll" else 0.6, 0, 1.0)), note, paint=paint_body))
    compose(name, out, 0.2, foot=foot)


def s11():
    hero("art11_hero_landing", [("Two feet", "two", 1.0, {}), ("Three points, film pose", "film", 1.0, {}), ("Forward roll", "roll", 1.0, {})],
         "75 kg human model; the fall before contact is only drawn, not simulated")


def s14a():
    import bangai15_hero_landing as B
    am = dict(s=B.AM_S, mass=B.AM_M, tau_mul=1.0, extra=dict(bone="human", f=1.0, ground="rigid", bone_scale=True))
    hero("art14_landing", [("Human, two feet", "two", 1.0, {}), ("Human, three points", "film", 1.0, {}), ("All Might, three points", "film", 30.0, am)],
         "the fall before contact is only drawn, not simulated")


# ---- 14b: 番外編 16 の動画（日本語の文字入り）に、英語の文字をかぶせる。絵は変えない ----------------------------------
def s14b():
    txt = {"kick_prep": ("A: swing the right leg at once", "leaves the support area (worst margin -9.1 cm)", "B: shift onto the left foot first", "stays inside to the end (smallest margin +0.3 cm)"),
           "ryuki_stance": ("Ordinary joint ranges", "tips over once the hips go down (-3.1 cm)", "Performer's ranges (hips 60, ankles 40 deg)", "stands to the end (smallest margin +1.9 cm)"),
           "kiva2": ("Front (upper body kept still)", "stays inside to the end (smallest margin +1.8 cm)", "Side (hip 165 deg)", "")}
    big, small = ImageFont.load_default(20), ImageFont.load_default(16)
    for n, (a, a2, b, b2) in txt.items():
        g = Image.open(FIG / "field" / f"bangai16_{n}.gif"); fr, du = [], []
        for k in range(g.n_frames):
            g.seek(k); im = g.convert("RGB"); im.info.pop("transparency", None); dr = ImageDraw.Draw(im); w, h = im.size
            dr.rectangle([0, 0, w, 33], fill=(32, 35, 42)); dr.rectangle([0, h - 34, w, h], fill=(32, 35, 42))
            for x, t1, t2 in ((8, a, a2), (w // 2 + 8, b, b2)):
                dr.text((x, 5), t1, fill="white", font=big); dr.text((x, h - 27), t2, fill=(150, 230, 170) if "stays" in t2 or "stands" in t2 else (255, 150, 140), font=small)
            fr.append(im.quantize(128, dither=Image.Dither.NONE)); du.append(g.info.get("duration", 130))
        f = OUT / f"bangai16_{n}_en.gif"
        fr[0].save(f, save_all=True, append_images=fr[1:], duration=du, loop=0, optimize=True)
        print(f"  {f.name}: {fr[0].size}, {len(fr)} frames, {f.stat().st_size / 1e6:.2f} MB")
        if "--sheet" in sys.argv:
            s = Image.new("RGB", (w, h * 2)); s.paste(fr[len(fr) // 2].convert("RGB"), (0, 0)); s.paste(fr[-1].convert("RGB"), (0, h))
            s.save(Path(sys.argv[sys.argv.index("--sheet") + 1]) / f"{n}_en.png")


# ---- 12: 止める動作の割り振り ---------------------------------------------------------------------------
def s12():
    import field37_brake_alloc as K
    p, out = K.bodies()[0], []
    f, td, phi = 1.5, 0.05, 0.5
    ts = phi * K.T0 / f + 0.05
    for title, st in (("Each joint brakes on its own", "A"), ("Braking shared out by the maths", "C")):
        arm = K.Arm(p)
        with Rec(0.001) as rc:
            r = K.run(p, f, td, phi, st, arm=arm)
        m, t, q = rc.get()
        pen = np.degrees(np.maximum(q[:, arm.qa["R"]] - arm.hi, arm.lo - q[:, arm.qa["R"]]))
        print(f"  12 {title}: {dict(zip(K.JN, r['pen_deg']))}")
        el, wr = K.JN.index("el"), K.JN.index("wd")

        def note(tn, t=t, pen=pen):
            if tn < ts:
                return "swinging the saber", INK
            i = min(np.searchsorted(t - t[0], tn), len(t) - 1)
            a, b = (max(0.0, pen[(t - t[0] >= ts) & (np.arange(len(t)) <= i), j].max(initial=0)) for j in (el, wr))
            bad = max(a, b) > 1
            return f"STOP ordered   past the joint limit so far:\nelbow {a:.1f} deg   wrist {b:.1f} deg", RED if bad else GREEN

        def mark(m, d, sc, tn, t=t, pen=pen):
            i = min(np.searchsorted(t - t[0], tn), len(t) - 1)
            for b, j in (("faR", el), ("hdR", wr)):
                if pen[i, j] > 1:
                    ball(sc, d.body(b).xpos, 0.065, (0.95, 0.15, 0.1, 1))
        out.append(Panel(title, (m, t, q), (3.0, 215, -15, (0.25, -0.1, 1.15)), note, end=ts + 0.45, mark=arm_figure("R", mark)))
    compose("art12_brake_alloc", out, 0.1, size=(400, 380), foot="red ball = that joint is past its limit")


# ---- 13: 戦車型の急ブレーキ ------------------------------------------------------------------------------
def tank(name, cases, foot):
    from ambac.tank_brake import make_params, simulate
    p, out = make_params(1), []
    a, hb, wz = 0.40, 0.30, 0.25
    for title, st in cases:
        o = simulate(p, st, T=4.0)
        t, x, th, ph = o["t"], o["x"][:, 0], o["th"][:, 0], o["ph"][:, 0]
        tip = bool(o["tipped"][0]); v = np.gradient(x, t)
        end = t[int(np.argmax(np.abs(th) > Rd(35)))] if tip else 2.4
        print(f"  {name} {title}: tipped {tip} stop {o['stop_x'][0]:.2f} m, sway {o['sway'][0]:.2f} deg")

        def art(dr, tn, wh, t=t, x=x, th=th, ph=ph, end=end):
            tn = min(tn, end); X, TH, PH = (np.interp(tn, t, s) for s in (x, th, ph))
            k = wh[0] / 3.6; g = wh[1] * 0.88; P = lambda u, z: ((u + 0.75) * k, g - z * k)
            dr.rectangle([0, g, wh[0], wh[1]], fill=(196, 201, 209))
            for s in np.arange(0, 3, 0.5):
                dr.line([P(s, 0), P(s, -0.10)], fill=(90, 90, 100), width=4); dr.text((P(s, 0)[0] + 6, g + 8), f"{s:g} m", fill=(70, 70, 80), font=ImageFont.load_default(22))
            piv = a if TH < -Rd(3) else 0.0                       # 大きく前へ倒れるときは、履帯の前の端を中心に回して描く
            def B(u, w):
                c, s = np.cos(TH), np.sin(TH)
                return P(X + piv + c * (u - piv) - s * (w + hb), s * (u - piv) + c * (w + hb))
            dr.polygon([B(-a - .1, -hb + .1), B(-a, -hb), B(a, -hb), B(a + .1, -hb + .1), B(a, -hb + .24), B(-a, -hb + .24)], fill=(70, 75, 85))
            dr.polygon([B(-.40, -.06), B(.40, -.06), B(.34, .17), B(-.40, .17)], fill=(110, 140, 120), outline=(40, 50, 45))
            A = TH + PH
            def U(u, w):
                w0 = B(0, wz - 0.06); c, s = np.cos(A), np.sin(A)
                return (w0[0] + k * (c * u - s * w), w0[1] - k * (s * u + c * w))
            dr.polygon([U(-.10, 0), U(.10, 0), U(.15, .50), U(-.15, .50)], fill=(75, 120, 210), outline=(20, 40, 90))
            c = U(0, .66); rr = .11 * k
            dr.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], fill=(225, 185, 150), outline=(90, 70, 50))
            dr.line([U(0, .42), U(.30, .30)], fill=(40, 80, 160), width=int(.07 * k))

        def note(tn, t=t, x=x, ph=ph, v=v, o=o, tip=tip, end=end):
            if tip and tn >= end - 1e-6:
                return "tips over forward", RED
            stop = o["stop_t"][0]
            s = f"{max(np.interp(tn, t, v), 0):.1f} m/s   body leans {round(float(np.degrees(np.interp(tn, t, ph)))):+d} deg\n"
            return (s + f"stopped in {o['stop_x'][0]:.2f} m, then sways {o['sway'][0]:.1f} deg", INK) if not tip and tn >= stop else (s, INK)
        out.append(Flat(title, end, note, art))
    compose(name, out, 0.25, size=(320, 290), foot=foot)


def s13a():
    import json
    from common import DATA
    from ambac.tank_brake import G, Strategy
    d = json.load(open(DATA / "field38" / "main.json"))["D_opt"] or json.load(open(DATA / "field38" / "select2.json"))["D_opt"]
    tank("art13_tank_brake", [("Slam the brakes on", Strategy("brake")), ("Constant 0.5 g", Strategy("brake", level=0.5 * G)),
                              ("Best: 0.35 g, eased off", Strategy("profile", a_p=d["a_p"] * G, T_on=d["T_on"], T_off=d["T_off"]))], "from 3 m/s; lean: minus = forward")


def s13b():
    import json
    from common import DATA
    from ambac.tank_brake import G, Strategy
    from field39_tank_waist import wobj
    m = json.load(open(DATA / "field39" / "main.json"))
    cs = []
    for w, title in (("W0", "Passive waist (spring)"), ("W1", "Stiffened waist"), ("W2L", "Lean back early")):
        b = m[w]["best"]
        cs.append((title, Strategy("profile", a_p=b["a_p"] * G, T_on=b["T_on"], T_off=b["T_off"], waist=wobj(w))))
    tank("art13_tank_waist", cs, "from 3 m/s, each with its own best braking; lean: minus = forward")


ALL = {k[1:]: f for k, f in list(globals().items()) if k[0] == "s" and k[1:3].isdigit()}
if __name__ == "__main__":
    for k in ([a for a in sys.argv[1:] if a in ALL] or ALL):
        print(k, flush=True); ALL[k]()
