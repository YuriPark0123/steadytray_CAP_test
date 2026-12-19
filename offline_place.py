import sys, json, types, numpy as np
sys.path.insert(0, "/home/unitree/workspace/shy/SteadyTray/tools/bottle_tray")
import bottle_to_tray as B
from kin import Kin
# usage: offline_place.py <log dir name> <place_left cm> <imu roll deg> <imu pitch deg>   (run from this folder)
run, place_left = sys.argv[1], float(sys.argv[2])
S = json.load(open(f"logs/{run}/scene_01.json"))
for k in ("bottle_axis", "tray_centre"): S[k] = np.array(S[k])
for h in S["handles"].values(): h["axis"] = np.array(h["axis"])
u = S["handles"]["left"]["axis"] - S["handles"]["right"]["axis"]
S["place_target"] = S["tray_centre"] + place_left / 100 * u / np.linalg.norm(u)
T = B.Task.__new__(B.Task)
T.kin = Kin(); r_, p_ = [float(v) for v in sys.argv[3:5]]; import numpy as _n; rr, pp_ = _n.radians(r_), _n.radians(p_); T.kin.set_up([-_n.sin(pp_), _n.cos(pp_)*_n.sin(rr), _n.cos(pp_)*_n.cos(rr)]); T.a = types.SimpleNamespace(place_left=place_left)
q = np.load(f"logs/{run}/raw_02.npz")["q"]
T.home = q.copy(); T.rest = {}; T.place_yaw = B.PLACE_YAW; T.place_out = None
T.bias = {"left": B.default_bias("left", 0, B.HANDLE_PITCH), "right": B.default_bias("right", B.BOTTLE_YAW, B.BOTTLE_PITCH)}
T.rb = types.SimpleNamespace(q_des=q.copy())
# old behaviour for reference: given yaw, withdraw 3.5 cm along -n
ready, _, _ = T.kin.ik("right", [B.READY["x"], -B.READY["y"], S["zt"] + B.READY["h"]], B.wrist_R("right", 0, B.READY["pitch"]), T.home, iters=300)
for yaw in (10.0, 20.0, 30.0):
    _, n2, _, _ = T.bottle_palm(S["place_target"], S["zt"], yaw, B.BOTTLE_HC, S["bottle_half"])
    try:
        print(f"old rule yaw {yaw:+.0f}: gap", [round(x*100, 1) if isinstance(x, float) else x for x in T.place_path_gap(yaw, -0.035 * n2, S, ready)])
    except B.Abort as e:
        print(f"old rule yaw {yaw:+.0f}: unreachable", e)
T.precheck(S, True)
