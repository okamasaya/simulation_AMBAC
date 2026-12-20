"""段階 40・41（宇宙の姿勢制御）の走行を、RViz2 で再生できる形で記録する（ROS は使わない）.

  .venv の python で: python ros2_ws/tools/record_attitude.py [_both_path5 ...]   （名前の末尾を並べると、その計画だけ作り直す）
  pixi run ros2 run ambac_sim replay recordings/attitude_space_arm1_yaw90.npz
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "")
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ambac.field import attitude as A  # noqa: E402
from ambac.field.attitude_plan import Planner  # noqa: E402
from ambac.field.attitude_corridor import Corridor  # noqa: E402
from ambac.field.assembly import load  # noqa: E402

REC = ROOT / "ros2_ws" / "recordings"; FRAME = 1 / 30
TARGET = {"roll90": ("x", 90), "pitch90": ("y", 90), "yaw90": ("z", 90)}

REC.mkdir(exist_ok=True)
CACHE = ROOT / "data" / "field41" / "cache"
PLANS = [("space_arm1", "", lambda b: A.Cyclic(b)), ("space_arm2", "", lambda b: A.Cyclic(b)),
         ("space_arm2", "_both", lambda b: Planner(b, cache=CACHE)), ("space_arm2", "_both_swing5", lambda b: Planner(b, swing=np.radians(5), cache=CACHE)),
         ("space_arm2", "_both_path5", lambda b: Corridor(b, np.radians(5), cache=CACHE))]      # 段階 42: 道筋からの外れ 5° まで
ONLY = sys.argv[1:]
for robot, tag, make in PLANS:
    if ONLY and tag not in ONLY:
        continue
    plan = make(A.Body(robot))
    for name, (ax, deg) in TARGET.items():
        pl = A.Plant(robot, plan.home); pl.rec_dt = FRAME
        s = A.slew(plan, pl, Rotation.from_euler(ax, deg, degrees=True))
        stage = dict(load("stages", "space"), name=f"space_{name}")
        np.savez_compressed(REC / f"attitude_{robot}_{name}{tag}.npz", qpos=np.array(pl.rec, np.float32), dt=FRAME, robot=robot,
                            stage=json.dumps(stage), strat=name + tag, result="OK" if s["result"] == "OK" else "時間切れ")
        print(robot, name + tag, s["result"], s["cycles"], "周", f"{s['time']:.0f} s", f"残り {s['error'][-1]:.2f}°", flush=True)
