"""Setup for the full chain: CaP pick-and-place -> two-hand handle grasp -> SteadyTray policy walking.

Import this module BEFORE build_scene / api: it switches task_config to the post-handle tray (handle/README.md).
Units: metres, radians. Tray frame: x forward (away from the robot), y left, origin = centre of the tray body.
"""
import numpy as np
import task_config as C

# ---- handle tray (470 x 350 mm, sloped rim, two post handles in the near corners)
TRAY_THICK = 0.012
RIM, RIM_T = 0.030, 0.005                       # rim: 3 cm out and 3 cm up (45 deg assumed)
TRAY_MASS, HANDLE_MASS = 0.64, 0.13
POST_XY = (-0.075, 0.1482)                      # post axis in the tray frame (left handle; right = mirrored in y)
POST_R, SLOT_H, PLINTH = 0.014, 0.0385, 0.040
PC = PLINTH + SLOT_H                            # hand axis above the tray top (78.5 mm)
BASE_R, BASE_C = 0.040, (-0.024, 0.014)         # base drum radius, centre relative to the post (x, outward)
RAMP = np.radians(10.0)                         # base top rises towards the wrist
CAP_R, CAP_C, CAP_T, CAP_TILT = 0.026, (0.022, 0.0), 0.008, np.radians(12.0)

C.TRAY = dict(half=(0.175, 0.235, TRAY_THICK / 2), mass=TRAY_MASS)
# tag: inside the head camera's view from both the placing and the carrying stance (the far 10 cm of this deeper tray
# are at the image border), outside the strip hidden behind the left handle cap, clear of the object spots
C.TRAY_TAG_OFFSET = (0.075, 0.115)
# desk height: with level hands the wrists reach down to ~0.80 m at most (IK error 1.8 cm at a 0.70 m desk), so the
# tray top must be >= ~0.73 m. 0.73 m desk = tray 4 cm below the carry height, as in the contact study.
C.DESK["h"] = 0.73
C.STAND["left_shoulder_pitch_joint"] = 0.32
# near edge overhangs the desk front edge by 2.5 cm: the handles are reachable without leaning over the desk
C.TRAY_XY, C.TRAY_YAW = (C.DESK["x0"] - 0.025 + 0.175, 0.10), 0.0


# ---- hands: palms face each other, thumbs up, fingers forward at wrist roll 0 (as mounted on the real robot)
HAND_X = 0.05                                   # hand base ahead of wrist_yaw_link (flange + ~1 cm adapter, assumed)
MOUNT_XYAXES = {"right": "0 1 0 0 0 1", "left": "0 -1 0 0 0 -1"}
POST_IN_WRIST = (0.118, 0.0215)                 # post axis in the wrist_yaw_link frame: ahead, towards the palm

# ---- carry stance and grasp sequence (validated in the contact study, see handle/README.md)
CARRY_TRAY_X = 0.39277                          # tray centre ahead of the pelvis while carrying
ARM_CARRY = {"shoulder_pitch": -0.0024776, "shoulder_roll": 0.0524050, "shoulder_yaw": 0.0546845, "elbow": 0.0108955,
             "wrist_roll": -0.0522592, "wrist_pitch": -0.0056912, "wrist_yaw": -0.0543044}      # left arm
MIRROR = {"shoulder_pitch": 1, "shoulder_roll": -1, "shoulder_yaw": -1, "elbow": 1, "wrist_roll": -1, "wrist_pitch": 1,
          "wrist_yaw": -1}
WAIT_OUT = 0.070                                # hands wait this far outside the handles
APPROACH_BACK, APPROACH_UP = 0.010, 0.003       # final hand position: this far towards the robot / above nominal
HANDLE_PRE = [0.0, 0.0, 0.42, 0.42, 0.42, 0.42]     # fingers 30 % pre-curled, thumb open
HANDLE_CLOSE = [1.57, 0.4, 1.41, 1.41, 1.41, 1.41]  # handle/results/post_sweep.json (10/10)
T_LIFT = 2.0
LIFT_VX = -0.20       # counter forward drift during weight transfer near the desk
ELBOW_BIAS = 0.14     # rad of flexion to compensate for sag under the loaded tray (policy_9999)
TAG_THICKNESS = 0.0006  # tag_mesh in build_scene.py
POLICY = "exported/policy_9999.pt"              # replace by the post-handle fine-tune (exported/policy_post.pt)


def keepout_points(tray_pos, yaw):
    """World xy points covering both handle bases and the hands around them (no object may be placed there)."""
    c, s = np.cos(yaw), np.sin(yaw); Rt = np.array([[c, -s], [s, c]])
    pts = []
    for sg in (1.0, -1.0):
        cx, cy = POST_XY[0] + BASE_C[0], sg * (POST_XY[1] + BASE_C[1])
        for dx in np.arange(-0.06, 0.081, 0.02):
            for dy in np.arange(-0.04, 0.041, 0.02):
                pts.append(Rt @ np.array([cx + dx, cy + dy]) + np.asarray(tray_pos)[:2])
    return np.array(pts)
