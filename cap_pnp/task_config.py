"""Single source of truth for the physical task setup (simulation scene AND real-world build sheet).

Frames: world = robot frame at the pelvis projected on the floor; x forward, y left, z up (metres, radians).
Real robot: measure these on the actual desk with a tape measure; only OBJECT/TRAY/TAG numbers must match exactly,
the desk/object/tray placement is re-detected by the head camera every run.
"""
import os
import numpy as np

TAG_FAMILY = "tag16h5"
TAG_OBJECT_ID, TAG_TRAY_ID = 0, 1
# black-square edge length (print size; the white quiet zone of 1 cell is extra)
TAG_SIZES = {TAG_OBJECT_ID: 0.040, TAG_TRAY_ID: 0.050}

# Object to pick: upright cylinder, tag centred on its top face. Chosen by the hand-lab sweep (see README):
# filled in from results/grasp_sweep.json
OBJECT = dict(radius=0.032, half_h=0.06, mass=0.15)

# Tray. Two variants (select with the environment variable CAP_TRAY, default "handle"):
#   flat   : SteadyTray plate 254 x 352 x 16 mm, 0.5 kg (phase A results in results/final_*.json were made with this)
#   handle : purchased tray 350 (x, depth) x 470 (y, width) mm, 640 g, flat face 290 x 410, 30 mm rim rising at 45 deg,
#            with the two printed post handles of handle/README.md on the robot-side corners (phase B)
# half = half extents of the flat top face (x, y) + half thickness of the floor plate; the top face is at body + half[2].
TRAY_VARIANT = os.environ.get("CAP_TRAY", "handle")
if TRAY_VARIANT == "flat":
    TRAY = dict(half=(0.127, 0.176, 0.008), mass=0.5)
    TRAY_TAG_OFFSET = (0.085, 0.125)   # tag centre in the tray frame (tray centre stays free for the object)
    PLACE_ZONE = None                  # object centre anywhere >= 3 cm + radius inside the edges
else:
    TRAY = dict(half=(0.145, 0.205, 0.0025), mass=0.64, outer=(0.175, 0.235), rim_h=0.030)
    TRAY_TAG_OFFSET = (0.105, 0.160)   # front-left corner of the flat face, outside the object zone and the handles
    # object centre must stay inside this box (tray frame): the object zone of handle/README.md minus radius + margin
    # (plan_place also rejects spots where the right hand would come near a post: _handle_clearance_penalty)
    PLACE_ZONE = ((-0.030, 0.090), (-0.065, 0.065))
TRAY_TAG_UP_YAW = 0.0                  # direction of the printed tag 'up' in the tray frame

# Post handles (handle/README.md, make_post_stl.py; metres). Part frame: origin = post axis on the tray top face,
# x forward (away from the robot), y outward, z up. Mounted at tray-frame (HANDLE_X, +-HANDLE_Y), cap pointing forward.
HANDLE = dict(post_r=0.014, plinth=0.040, slot_half=0.0385, base_r=0.040, base_c=(-0.024, 0.014), ramp_deg=10.0,
              cap_r=0.026, cap_c=(0.022, 0.0), cap_t=0.008, cap_tilt_deg=12.0, boss_r=0.018, boss_c=(0.008, 0.0),
              boss_t=0.005, chamfer=0.005, mass=0.13)
HANDLE_X, HANDLE_Y = -0.075, 0.1482
HANDLE_AXIS_H = HANDLE["plinth"] + HANDLE["slot_half"]      # hand centre line above the tray top (0.0785)

# Desk in front of the robot (top height, front edge x, back edge x, half width)
DESK = dict(x0=0.24, x1=0.84, y=0.55, h=0.70)

# Nominal layout used by the simulation (randomised around this in evaluation)
if TRAY_VARIANT == "flat":
    OBJECT_XY = (0.40, -0.22)
    TRAY_XY, TRAY_YAW = (0.45, 0.10), 0.0
else:   # tray 8 cm left of centre so the can beside it stays in the right hand's reach (y <= -0.28 is not);
        # after lifting, the tray is brought to the walking policy's carry pose (centred)
    OBJECT_XY = (0.40, -0.22)
    TRAY_XY, TRAY_YAW = (0.41, 0.08), 0.0

# IK use of the waist (inverse weight: 0.1 = 10x the cost of an arm joint) and its yaw limit (rad).
# Phase A (flat tray) used 0.1 / 0.5. With the handle tray the can has to go to the tray centre, beyond the right
# arm's reach with a nearly fixed torso, so the torso may turn more.
IK_WAIST_W, WAIST_YAW_LIM = (0.1, 0.5) if TRAY_VARIANT == "flat" else (0.5, 0.6)
# Forward lean (waist pitch, rad). Handle tray: putting the object down at the tray centre (left of the body) with the
# right hand needs ~0.5 rad; with 0.35 the place pose was 2-3 cm out of reach and the object was dropped from 1.5-4.5 cm.
# G1 joint limit ~0.52. REAL ROBOT: a 29 deg lean while standing in loco mode; lower it if the balance suffers.
WAIST_PITCH_MAX = 0.35 if TRAY_VARIANT == "flat" else 0.5

# Standing posture held while manipulating (MuJoCo joint names); arms lowered beside the body
STAND = {"left_hip_pitch_joint": -0.1, "right_hip_pitch_joint": -0.1, "left_knee_joint": 0.3, "right_knee_joint": 0.3,
         "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2,
         "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.25, "left_elbow_joint": 0.9,
         "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.25, "right_elbow_joint": 0.9}
