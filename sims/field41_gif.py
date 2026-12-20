"""段階 40〜42 の姿勢制御の記録を 2×2 に並べた GIF にする（計算し直さず、記録した姿勢を描くだけ）.

  python field41_gif.py [yaw90|roll90|pitch90 ...]   → figures/field/gifs/field41_*.gif（ラベルは英語）
記録は ros2_ws/tools/record_attitude.py で作る。半透明の緑の箱 = 目標の姿勢。残りの角度も数字で出す。
「道筋からの外れ」= 始めから目標へまっすぐ回る道筋の上の、一番近い姿勢との角度（周の途中の振れとは別の量）
"""
import json
import os
import sys

if os.name == "nt":
    os.environ["MUJOCO_GL"] = "glfw"
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from common import FIG, ROOT
from ambac.field.assembly import build, load
from ambac.field.attitude import Body

AXIS = {"roll90": "x", "pitch90": "y", "yaw90": "z"}
KINDS = [("", "Stage 40: one arm at a time"), ("_both", "Both arms together"), ("_both_swing5", "Both arms, swing <= 5 deg/cycle"),
         ("_both_path5", "Stage 42: off the direct path <= 5 deg")]
SIZE, FPS, SPEED = (320, 270), 10, 2.0
F, FS = ImageFont.load_default(14), ImageFont.load_default(12)


def ghost(scene, p, rot, half):
    """目標の姿勢を、半透明の緑の箱で描く"""
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, half * 1.02, p, rot.as_matrix().ravel(),
                        np.array((0.2, 0.9, 0.3, 0.35), np.float32))
    scene.ngeom += 1


def main(name):
    target = Rotation.from_euler(AXIS[name], 90, degrees=True)
    body, panels = Body("space_arm2"), []
    for tag, title in KINDS:
        with np.load(ROOT / f"ros2_ws/recordings/attitude_space_arm2_{name}{tag}.npz") as z:
            q, dt, stage = z["qpos"].astype(float), float(z["dt"]), json.loads(str(z["stage"]))
        rot = Rotation.from_quat(q[:, 3:7], scalar_first=True)
        err = np.degrees((rot.inv() * target).magnitude())
        gap = min(body.clearance(x[7:]) for x in q[::3])
        k = "xyz".index(AXIS[name])
        off = np.degrees(2 * np.arccos(np.clip(np.hypot(q[:, 3], q[:, 4 + k]) / np.linalg.norm(q[:, 3:7], axis=1), 0, 1))).max()
        print(f"{name}{tag}: {(len(q) - 1) * dt:.1f} s  final {err[-1]:.2f} deg  off the direct path max {off:.1f} deg  clearance min {gap * 100:.1f} cm", flush=True)
        m = mujoco.MjModel.from_xml_string(build(load("robots", "space_arm2"), stage)[0])
        panels.append((title, q, dt, err, m, mujoco.MjData(m), mujoco.Renderer(m, SIZE[1], SIZE[0])))
    cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 3.0, 120, -35
    end = max((len(p[1]) - 1) * p[2] for p in panels)
    frames = []
    for f in range(int((end / SPEED + 1.5) * FPS)):
        t = f * SPEED / FPS
        canvas = Image.new("RGB", (SIZE[0] * 2 + 4, SIZE[1] * 2 + 4), (200, 200, 200))
        for i, (title, q, dt, err, m, d, r) in enumerate(panels):
            k = min(int(t / dt), len(q) - 1); done = k == len(q) - 1
            d.qpos[:] = q[k]; mujoco.mj_forward(m, d)
            cam.lookat[:] = q[0, :3]
            r.update_scene(d, camera=cam)
            ghost(r.scene, q[k, :3], target, m.geom_size[body.base_geom])
            im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, SIZE[0], 38], fill=(255, 255, 255))
            dr.text((6, 3), title, fill=(0, 0, 0), font=F)
            dr.text((6, 21), f"t = {k * dt:4.1f} s   error {err[k]:4.1f} deg" + ("   DONE" if done else ""), fill=(0, 120, 0) if done else (60, 60, 60), font=FS)
            canvas.paste(im, ((i % 2) * (SIZE[0] + 4), (i // 2) * (SIZE[1] + 4)))
        frames.append(canvas.quantize(96))
    for p in panels:
        p[-1].close()
    out = FIG / "field" / "gifs" / f"field41_{name}.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0, optimize=True)
    sheet = Image.new("RGB", (frames[0].width * 2, frames[0].height * 2))
    for j, u in enumerate((0, 0.2, 0.5, 1)):
        sheet.paste(frames[int(u * (len(frames) - 1))].convert("RGB"), ((j % 2) * frames[0].width, (j // 2) * frames[0].height))
    if "--sheet" in sys.argv:
        sheet.save(out.with_suffix(".png"))
    print(out, len(frames), f"{out.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    for n in [a for a in sys.argv[1:] if not a.startswith("--")] or list(AXIS):
        main(n)
