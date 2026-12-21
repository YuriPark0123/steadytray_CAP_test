import sys, json, types, numpy as np
sys.path.insert(0, "/home/unitree/workspace/shy/SteadyTray/tools/bottle_tray")
import bottle_to_tray as B
from kin import Kin
# usage: offline_place.py <log dir name> <place_left cm> <imu roll deg> <imu pitch deg>   (run from this folder)
run, place_left = sys.argv[1], float(sys.argv[2])
S = json.load(open(f"logs/{run}/scene_01.json"))
for k in ("bottle_axis", "tray_centre"): S[k] = np.array(S[k])
for h in S["handles"].values(): h["axis"] = np.array(h["axis"]); h["cap"] = np.array(h["cap"])
u = S["handles"]["left"]["axis"] - S["handles"]["right"]["axis"]
S["place_target"] = S["tray_centre"] + place_left / 100 * u / np.linalg.norm(u)
T = B.Task.__new__(B.Task)
T.kin = Kin(); r_, p_ = [float(v) for v in sys.argv[3:5]]; import numpy as _n; rr, pp_ = _n.radians(r_), _n.radians(p_); T.kin.set_up([-_n.sin(pp_), _n.cos(pp_)*_n.sin(rr), _n.cos(pp_)*_n.cos(rr)]); T.a = types.SimpleNamespace(place_left=place_left)
import os; q = np.load(f"logs/{run}/raw_02.npz" if os.path.exists(f"logs/{run}/raw_02.npz") else "logs/1220_004006/raw_02.npz")["q"]
T.home = q.copy(); T.rest = {}; T.place_yaw = B.PLACE_YAW; T.place_out = None
T.bias = {"left": B.default_bias("left", 0, B.HANDLE_PITCH), "right": B.default_bias("right", B.BOTTLE_YAW, B.BOTTLE_PITCH)}
T.bias_h = {s: np.array(B.HAND_BIAS0, float) for s in ("left", "right")}
T.rb = types.SimpleNamespace(q_des=q.copy())
T.precheck(S, True)
