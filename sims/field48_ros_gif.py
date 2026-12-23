"""ROS 2 で動かして記録した動き（ambac-motion の JSON）を描いて GIF にする（計算し直さず、記録した姿勢を描くだけ）.

  python field48_ros_gif.py    → figures/field/gifs/field48_ros_yaw90.gif（文字は英語）
記録は docs/49 の 49.1 の手順（姿勢制御を起動 → record_motion → ヨー 90° を送る）。半透明の緑の箱 = 目標の姿勢。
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
from field41_gif import ghost
from ambac.field.assembly import build, load
from ambac.field.attitude import Body

W, H, FPS, SPEED, HOLD = 560, 420, 12, 2.0, 3.0      # HOLD: 届いた後に見せる時間 [s]
F, FS = ImageFont.load_default(17), ImageFont.load_default(15)


def main(path):
    z = json.loads(open(path, encoding="utf-8").read())
    t, q = np.array(z["time"]), np.array(z["joint_pos"]); p, o = np.array(z["base_pos"]), np.array(z["base_quat"])
    target = Rotation.from_euler("z", 90, degrees=True); err = np.degrees((Rotation.from_quat(o).inv() * target).magnitude())
    a = max(int(np.argmax(np.abs(err - err[0]) > 0.5)) - 60, 0); b = int(np.argmax(err < 0.5)); end = t[b] + HOLD
    print(f"動き始め {t[a]:.1f} s  0.5° を切る {t[b]:.1f} s  その後の最大 {err[b:][t[b:] < end].max():.2f}°")
    m = mujoco.MjModel.from_xml_string(build(load("robots", "space_arm2"), load("stages", "space"))[0]); d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in z["joints"]]
    r = mujoco.Renderer(m, H, W); half = m.geom_size[Body("space_arm2").base_geom]
    cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 2.6, 120, -30; cam.lookat[:] = p[a]
    frames = []
    for s in np.arange(t[a], end, SPEED / FPS):
        k = int(np.searchsorted(t, s)); d.qpos[adr] = q[k]; d.qpos[:3] = p[k]; d.qpos[3:7] = o[k][[3, 0, 1, 2]]; mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam); ghost(r.scene, p[k], target, half)
        im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im); dr.rectangle([0, 0, W, 50], fill="white")
        dr.text((8, 4), "Recorded over ROS 2: yaw 90 deg (2x speed)", fill=(0, 0, 0), font=F)
        dr.text((8, 27), f"t = {s - t[a]:4.1f} s   {err[k]:4.1f} deg to go" + ("   DONE" if k >= b else ""), fill=(0, 120, 0) if k >= b else (60, 60, 60), font=FS)
        frames.append(im)
    r.close(); out = FIG / "field" / "gifs" / "field48_ros_yaw90.gif"
    pal = [f.quantize(96) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=[int(1000 / FPS)] * (len(pal) - 1) + [1500], loop=0, optimize=True)
    print(out, len(pal), f"{out.stat().st_size / 1e6:.2f} MB")
    return frames


if __name__ == "__main__":
    fr = main(next((x for x in sys.argv[1:] if x.endswith(".json")), str(ROOT / "ros2_ws" / "recordings" / "maya_yaw90.json")))
    if "--sheet" in sys.argv:
        m = Image.new("RGB", (W * 3, H * 2)); [m.paste(fr[int(i / 5 * (len(fr) - 1))], (i % 3 * W, i // 3 * H)) for i in range(6)]; m.save(sys.argv[-1])
