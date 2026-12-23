"""記録の間引き方と、オイラー角の順番の選び方の見本。使い方: python 03_motion_tips.py space_arm2_pitch90.json"""
import json
import sys
from itertools import permutations

import numpy as np
from scipy.spatial.transform import Rotation


def thin_bad(t, dt):
    """前から dt たっていなければ捨てる（周期が揺れると、残したいものまで捨てる）"""
    keep = [0]
    for i in range(1, len(t)):
        if t[i] - t[keep[-1]] >= dt:
            keep.append(i)
    return keep


def thin_grid(t, dt):
    """決まった時刻の区切りをまたいだら残す"""
    k = np.floor((t - t[0]) / dt + 0.5)
    return [0] + [i for i in range(1, len(t)) if k[i] > k[i - 1]]


rng = np.random.default_rng(0)
t = np.arange(4000) * 0.01 + rng.uniform(-0.001, 0.001, 4000)      # 100 Hz、±1 ms の揺れ
print("間引き  元", len(t), " 差で判断", len(thin_bad(t, 0.01)), " 区切りで判断", len(thin_grid(t, 0.01)))

motion = json.load(open(sys.argv[1], encoding="utf-8"))
R = Rotation.from_quat(motion["base_quat"])                         # 並びは x, y, z, w
for order in permutations("XYZ"):
    middle = np.degrees(R.as_euler("".join(order))[:, 1])           # 真ん中の角が ±90° に近いと危ない
    print("".join(order), f"±90° までの余裕 {90 - np.abs(middle).max():5.1f}°")
