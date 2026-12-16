"""Side power grasp for the Revo2 right hand, selected by sweep_grasp.py (results/grasp_sweep_can.json).

Hand frame of the `right_palm` site (palm surface at the finger roots):
  x = palm normal (towards the object), y = thumb side (world up for this grasp), z = finger direction.
The object centre is placed at OFFSET in that frame. The palm approaches along +x (horizontal, from the side),
fingers horizontal, thumb up: no contact on the object's top face (checked in the sweep).

Sequence (Revo2 DoF order: thumb_metacarpal, thumb_proximal, index, middle, ring, pinky; radians):
  1. PRE    - thumb swung into opposition (acts as a wall on the near side), fingers open
  2. approach along the palm normal to OFFSET; the palm presses PRESS metres into the nominal surface so that a
     1 cm perception error away from the robot still ends with palm contact (the object slides, never tips)
  3. WRAP   - four fingers close (position target past contact; force limited by the hand)
  4. SQUEEZE - thumb flexes onto the near side
Release (api.release_object, hand lab strategy H):
  set the can down 3 mm into the surface, thumb flexion open, fingers open, palm 1.5 cm back, slide 4 cm towards
  the wrist (the opposed thumb leaves the can), thumb opposition open, back off 7 cm.
Robustness (hand lab, with the thumb proximal phalanx colliding): grasp + lift + set down + release (strategy H)
21/21 over can mass 0.08 / 0.20 / 0.30 kg x 7 perception errors (+-1 cm along palm normal and finger direction,
+-5 mm height). Stable band along the finger direction: OFFSET z 0.015-0.025 m. In-hand tilt ~15 deg (handled by
the tilt-aware place height). Rolls of +10 deg or more about the palm normal fail; -20 deg is out of the arm's reach.
"""
import numpy as np

PRESS = 0.014
OFFSET_YZ = (0.0, 0.02)          # object centre at palm-centre height, 2 cm towards the fingertips
ROLL_DEG = 0.0
PRE = [1.5, 0.0, 0.0, 0.0, 0.0, 0.0]
WRAP = [1.5, 0.0, 1.1, 1.1, 1.1, 1.1]
SQUEEZE = [1.5, 0.6, 1.1, 1.1, 1.1, 1.1]
OPEN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
PREGRASP_BACKOFF = 0.10          # metres behind the grasp pose along -palm normal
T_WRAP, T_SQUEEZE = 0.7, 0.7


def offset(radius):
    return np.array([radius - PRESS, OFFSET_YZ[0], OFFSET_YZ[1]])


def side_grasp_frame(approach_xy, roll_deg=ROLL_DEG):
    """Palm rotation for a horizontal side grasp approaching along approach_xy (world, unit or not)."""
    from scipy.spatial.transform import Rotation as Rot
    a = np.array([approach_xy[0], approach_xy[1], 0.0]); a /= np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0])
    R = np.column_stack([a, z, np.cross(a, z)])
    return Rot.from_rotvec(a * np.radians(roll_deg)).as_matrix() @ R


def palm_target(obj_centre, approach_xy, radius, roll_deg=ROLL_DEG):
    R = side_grasp_frame(approach_xy, roll_deg)
    return obj_centre - R @ offset(radius), R


# ---------------------------------------------------------------- tray post handles (both hands), handle/README.md
# Hand pose at the post: palms face each other (palm normal points to the tray centre line), thumb up, fingers forward
# (wrist roll 0). In the hand-base frame the post axis sits at (x, z) = (21.5, 68) mm (README section 3); our palm
# site is the palm surface at (14, 65) mm, so the nominal post axis is HANDLE_PRESS-adjusted below.
# README: approach target 10 mm back (towards the robot) and 3 mm up from nominal, wait 45 mm outside with the fingers
# ~30 % flexed, thumb first, then the four fingers.
HANDLE_PRESS = 0.004          # post surface this far into the palm surface (compliant arm keeps it in contact)
HANDLE_BACK = 0.010
HANDLE_UP = 0.003
HANDLE_ALONG = 0.003          # nominal post axis along the fingers from the palm site (68 - 65 mm)
HANDLE_PRE_OUT = 0.045        # waiting distance outside the post (along -palm normal)
HANDLE_CLEAR_OUT = 0.07       # descend this far outside (fingers open), clear of the cap (2.6 cm); 10 cm is out of reach
HANDLE_CLEAR_UP = 0.06
HANDLE_OPEN = [0.0, 0.0, 0.42, 0.42, 0.42, 0.42]    # fingers ~30 % flexed, thumb straight up (passes behind the cap)
HANDLE_THUMB = [1.0, 0.8, 0.42, 0.42, 0.42, 0.42]   # thumb wraps the post first
HANDLE_GRIP = [1.0, 0.8, 1.2, 1.2, 1.2, 1.2]        # then the four fingers (target past contact, force-limited)
T_HANDLE_THUMB, T_HANDLE_GRIP = 1.0, 1.6
# carry pose of the SteadyTray walking policy (handle/README.md): tray centre in the pelvis frame
CARRY_TRAY_IN_PELVIS = (0.3928, 0.0, 0.0107)


def handle_frame(tray_R, side):
    """Palm rotation at the post handle for side 'left'/'right'. tray_R = tray rotation (x forward, z up)."""
    s = 1 if side == "left" else -1
    n = tray_R @ np.array([0.0, -s, 0.0]); f = tray_R[:, 0]
    return np.column_stack([n, np.cross(f, n), f])


def handle_palm_target(post_axis, tray_R, side, back=HANDLE_BACK, up=HANDLE_UP, press=HANDLE_PRESS):
    """Palm-site target for gripping the post whose axis point (at hand-centre height) is post_axis."""
    R = handle_frame(tray_R, side)
    n, f, z = R[:, 0], R[:, 2], tray_R[:, 2]
    from task_config import HANDLE
    return post_axis - n * (HANDLE["post_r"] - press) - f * (HANDLE_ALONG + back) + z * up, R
