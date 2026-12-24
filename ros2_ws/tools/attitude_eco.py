"""F267 の試験：Windows の省電力（EcoQoS）と低い優先度を 2 つのノードに掛けて、ヨー 90° を前の送り方（stream）で回す.

  pixi run python tools/attitude_eco.py <出力フォルダ> <名前> <none|eco|eco_idle>      （ROS_DOMAIN_ID を分ければ 3 本まで並べてよい）
基準は attitude_lag.py と同じ（8 周以上で「再現」）。測り方もそのまま使い、起動したプロセスに省電力の印を付けるだけ。
"""
import ctypes as C
import subprocess
import sys

import attitude_lag as L

K = C.windll.kernel32


class Throttle(C.Structure):
    _fields_ = [("Version", C.c_ulong), ("ControlMask", C.c_ulong), ("StateMask", C.c_ulong)]


mode = sys.argv[3]; Base = subprocess.Popen


def popen(*a, **k):
    p = Base(*a, **k); h = C.c_void_p(int(p._handle))
    if mode != "none":
        s = Throttle(1, 1 | 4, 1 | 4)      # 1 = 実行速度を下げる、4 = タイマーの細かさの指定を無視する
        assert K.SetProcessInformation(h, 4, C.byref(s), C.sizeof(s)), C.GetLastError()
    if mode == "eco_idle":
        assert K.SetPriorityClass(h, 0x40)
    return p


subprocess.Popen = popen
L.run(sys.argv[1], sys.argv[2], -1, 0, "both", "stream", "none")
