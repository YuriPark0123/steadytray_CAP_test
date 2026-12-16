"""Single source of truth for the physical task setup (simulation scene AND real-world build sheet).

Frames: world = robot frame at the pelvis projected on the floor; x forward, y left, z up (metres, radians).
Real robot: measure these on the actual desk with a tape measure; only OBJECT/TRAY/TAG numbers must match exactly,
the desk/object/tray placement is re-detected by the head camera every run.
"""
import numpy as np

TAG_FAMILY = "tag16h5"
TAG_OBJECT_ID, TAG_TRAY_ID = 0, 1
# black-square edge length (print size; the white quiet zone of 1 cell is extra)
TAG_SIZES = {TAG_OBJECT_ID: 0.040, TAG_TRAY_ID: 0.050}

# Object to pick: upright cylinder, tag centred on its top face. Chosen by the hand-lab sweep (see README):
# filled in from results/grasp_sweep.json
OBJECT = dict(radius=0.032, half_h=0.06, mass=0.15)

# Tray: SteadyTray plate size (half extents), tag glued flat near the far-left corner, printed 'up' along tray +x
TRAY = dict(half=(0.127, 0.176, 0.008), mass=0.5)
TRAY_TAG_OFFSET = (0.085, 0.125)       # tag centre in the tray frame (tray centre stays free for the object)
TRAY_TAG_UP_YAW = 0.0                  # direction of the printed tag 'up' in the tray frame

# Desk in front of the robot (top height, front edge x, back edge x, half width)
DESK = dict(x0=0.24, x1=0.84, y=0.55, h=0.70)

# Nominal layout used by the simulation (randomised around this in evaluation)
OBJECT_XY = (0.40, -0.22)
TRAY_XY, TRAY_YAW = (0.45, 0.10), 0.0

# Standing posture held while manipulating (MuJoCo joint names); arms lowered beside the body
STAND = {"left_hip_pitch_joint": -0.1, "right_hip_pitch_joint": -0.1, "left_knee_joint": 0.3, "right_knee_joint": 0.3,
         "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2,
         "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.25, "left_elbow_joint": 0.9,
         "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.25, "right_elbow_joint": 0.9}
