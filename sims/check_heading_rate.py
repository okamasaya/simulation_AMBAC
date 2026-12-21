"""段階 12・13 の向きのフィードバックで、yaw_rate（胴体の z 軸まわりの角速度）を、向き yaw の本当の変化率 heading_rate に替えると結果がどれだけ変わるか（2026-12-22）.

向きを保つ 6 本（段階 12 Part B の 4 本、段階 13 の 13-4 の 2 本）を、替える前と後で回す。最後の数は、走行中の |yaw_rate − heading_rate| の最大 [°/s]。
実行: python check_heading_rate.py
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
from multiprocessing import Pool

import numpy as np

import field12_heading as f12
import field13_reaction as f13
from ambac.field import drive



def job(a):
    mod, args, fix = a
    diffs = []
    orig_rd = drive.run_drive
    def rd(*p, speed_fun=None, **k):
        sf = None
        if speed_fun:
            def sf(t, st):
                diffs.append(abs(st["yaw_rate"] - st["heading_rate"]))
                return speed_fun(t, dict(st, yaw_rate=st["heading_rate"]) if fix else st)
        return orig_rd(*p, speed_fun=sf, **k)
    M = f12 if mod == 12 else f13
    M.run_drive = rd
    if mod == 12:
        _, s, _ = f12.swing_once(args); key = (s["final_yaw"], s["max_abs_yaw"], s["max_roll"])
    else:
        _, s, _ = f13.trial(args); key = (s["base_yaw"], s["base_yaw_max"], s["max_roll"])
    return mod, str(args[:2] if mod == 13 else (args[0], args[4])), fix, [round(float(x), 3) for x in key], round(float(np.degrees(max(diffs))), 3)

if __name__ == "__main__":
    J = [(12, (1.0, True, 0.8, None, g), fx) for g in [(2.0, 0.2), (5.0, 0.5), (10.0, 1.0)] for fx in (0, 1)]
    J += [(12, (0.6, True, 0.8, None, (10.0, 1.0)), fx) for fx in (0, 1)]
    J += [(13, ("13-4", T, "minjerk", (1.5, 0.7), 0.5, True), fx) for T in (1.0, 0.6) for fx in (0, 1)]
    with Pool(6) as p:
        for r in p.imap(job, J): print(r, flush=True)
