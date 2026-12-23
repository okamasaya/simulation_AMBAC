"""姿勢制御の記録から、途中の 6 コマを並べた連続写真を作る（計算し直さず、記録した姿勢を描くだけ。PDF と記事用）.

  python field41_strip.py    → figures/field/field42_yaw90_strip.png（文字は時刻と残りの角度だけ）
記録は ros2_ws/tools/record_attitude.py で作る（道筋 5° の計画、ヨー 90°）。半透明の緑の箱 = 目標の姿勢。背景は白に置き換える。
"""
import json
import os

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

W, H, N, AA = 440, 380, 6, 2      # 1 コマの大きさ、コマの数、縮める前の倍率
RW, RH, X0, Y0 = 640, 460, 170, 40   # 描く大きさと、切り出す左上
AT = (0, 0.14, 0.36, 0.54, 0.75, 1)          # 撮る時刻（始めから終わりまでの割合。腕が輪の途中にある所も入れる）
F = ImageFont.load_default(30)


def main():
    target = Rotation.from_euler("z", 90, degrees=True)
    with np.load(ROOT / "ros2_ws/recordings/attitude_space_arm2_yaw90_both_path5.npz") as z:
        q, dt, stage = z["qpos"].astype(float), float(z["dt"]), json.loads(str(z["stage"]))
    err = np.degrees((Rotation.from_quat(q[:, 3:7], scalar_first=True).inv() * target).magnitude())
    m = mujoco.MjModel.from_xml_string(build(load("robots", "space_arm2"), stage)[0]); d = mujoco.MjData(m)
    m.vis.global_.offwidth, m.vis.global_.offheight = RW * AA, RH * AA
    half = m.geom_size[Body("space_arm2").base_geom]
    r, rs = mujoco.Renderer(m, RH * AA, RW * AA), mujoco.Renderer(m, RH * AA, RW * AA); rs.enable_segmentation_rendering()
    cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 2.5, 120, -35; cam.lookat[:] = q[0, :3]
    sheet = Image.new("RGB", (W * N, H + 44), "white"); dr = ImageDraw.Draw(sheet)
    for j, k in enumerate((np.array(AT) * (len(q) - 1)).astype(int)):
        d.qpos[:] = q[k]; mujoco.mj_forward(m, d)
        for x in (r, rs):
            x.update_scene(d, camera=cam); ghost(x.scene, q[k, :3], target, half)
        im = r.render().copy(); im[rs.render()[..., 0] < 0] = 255
        sheet.paste(Image.fromarray(im).resize((RW, RH), Image.LANCZOS).crop((X0, Y0, X0 + W, Y0 + H)), (j * W, 44))
        s = f"{k * dt:.1f} s   {err[k]:.1f}°"
        dr.text((j * W + (W - dr.textlength(s, font=F)) / 2, 6), s, fill=(30, 30, 30), font=F)
    r.close(); rs.close()
    out = FIG / "field" / "field42_yaw90_strip.png"; sheet.save(out, optimize=True); print(out, sheet.size, out.stat().st_size)


if __name__ == "__main__":
    main()
