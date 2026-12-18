"""Qiita 02: photo -> pose fit shown without a photo (synthetic MediaPipe-style 33 landmarks).

Makes the 33 landmarks from the mannequin in the Ryuki actor stance (番外編16, R_actor_3.json),
then fits them with the normal ROM and with the actor ROM, and writes ambac-pose files.
Usage: python docs/Qiita/tools/02_photo_fit_demo.py <out_dir>   (needs ambac_py)"""
import json
import os
import sys

import numpy as np
from ambac_py import rig
from ambac_py.rig import photo, statics

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = os.path.join(HERE, "..", "..", "..", "apps", "ambac-app", "docs", "kick_prep")
out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)


def mannequin(lim=None):
    m = rig.build(rig.t_pose_skeleton(), root="fixed", floor=True)
    for j in m.joints:
        for k, v in (lim or {}).get(j.name, {}).items():
            setattr(j, k, v)
    return m


pose = json.load(open(os.path.join(KEYS, "R_actor_3.json"), encoding="utf-8"))
q = {f"{b}.{ax}": v for b, d in pose["angles"].items() for ax, v in d.items()}
lim = json.load(open(os.path.join(KEYS, "R_actor_limits.json"), encoding="utf-8"))
W = photo.landmarks_from_rig(mannequin(lim), q)
np.save(os.path.join(out, "ryuki_lm.npy"), W)
for name, m in (("normal", mannequin()), ("actor", mannequin(lim))):
    qf, rep = photo.fit(m, W)
    st = statics.stand(m, qf)
    print(name, {k: rep[k] for k in ("rms_deg", "worst", "at_limit", "planted")},
          "standing", st["standing"], "margin_cm", round(100 * st["margin"], 1))
    ang = {}
    for k, v in qf.items():
        b, a = k.rsplit(".", 1)
        ang.setdefault(b, {})[a] = v
    with open(os.path.join(out, f"fit_{name}.json"), "w", encoding="utf-8") as f:
        json.dump({"format": "ambac-pose", "version": 1, "model": "mannequin", "label": f"ryuki_{name}",
                   "angles": ang}, f, ensure_ascii=False, indent=1)
