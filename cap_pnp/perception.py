"""AprilTag perception shared by simulation and the real robot.

Input is always a `CameraFrame`: an RGB image, pinhole intrinsics, and the camera pose in the robot/world frame
(simulation: MuJoCo camera; real robot: RealSense colour stream + forward kinematics torso->d435 mount).
Output: object / tray poses in the same world frame, using the physical tag layout in task_config.py.
"""
from dataclasses import dataclass
import numpy as np
import cv2
import apriltag

import task_config as C

# OpenCV optical frame (x right, y down, z forward) -> MuJoCo camera frame (x right, y up, -z forward)
CV2MJ = np.diag([1.0, -1.0, -1.0])


@dataclass
class CameraFrame:
    rgb: np.ndarray            # HxWx3 uint8
    K: np.ndarray              # 3x3 intrinsics
    cam_pos: np.ndarray        # camera origin in world
    cam_R: np.ndarray          # world <- camera rotation, camera axes in MuJoCo convention (x right, y up, -z optical)
    depth: np.ndarray = None   # HxW metres along the optical axis, aligned to rgb (0 = no data); None if not captured


def intrinsics_from_fovy(w, h, fovy_deg):
    f = 0.5 * h / np.tan(np.radians(fovy_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


@dataclass
class TagObs:
    tag_id: int
    pos: np.ndarray            # tag centre, world
    R: np.ndarray              # tag frame in world (x right of the printed tag, y up of the printed tag, z out of the face)
    margin: float
    reproj_err: float


class TagDetector:
    def __init__(self):
        self.det = apriltag.Detector(apriltag.DetectorOptions(families=C.TAG_FAMILY))

    def detect(self, frame: CameraFrame):
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        K = frame.K
        out = {}
        for d in self.det.detect(gray):
            if d.tag_id not in C.TAG_SIZES or d.hamming > 0 or d.decision_margin < 30:
                continue
            size = C.TAG_SIZES[d.tag_id]
            pose, e0, e1 = self.det.detection_pose(d, (K[0, 0], K[1, 1], K[0, 2], K[1, 2]), size)
            # apriltag pose: tag frame with z INTO the tag (away from the camera) and y down the printed image
            Rt = pose[:3, :3] @ np.diag([1.0, -1.0, -1.0])     # -> x right, y up, z out of the tag face
            p_cam = CV2MJ @ pose[:3, 3]
            R_cam = CV2MJ @ Rt
            out[d.tag_id] = TagObs(d.tag_id, frame.cam_pos + frame.cam_R @ p_cam, frame.cam_R @ R_cam,
                                   float(d.decision_margin), float(e1))
        return out


def _yaw_of(R):
    """Yaw of the printed tag's 'up' (y) axis projected on the ground plane."""
    v = R[:, 1]
    return float(np.arctan2(v[1], v[0]))


def object_from_tag(t: TagObs):
    """Tag sits centred on the object's top face, so the tag normal is the cylinder axis. The centre is found along
    that axis, which stays correct when the object is tilted (e.g. held in the hand)."""
    n = t.R[:, 2]
    upright = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
    centre = t.pos - n * C.OBJECT["half_h"]
    return dict(pos=centre, top=t.pos.copy(), axis=n.copy(), yaw=_yaw_of(t.R), tilt_deg=upright,
                radius=C.OBJECT["radius"], height=2 * C.OBJECT["half_h"])


def tray_from_tag(t: TagObs):
    """Tag is glued flat on the tray with its printed 'up' pointing along tray +x (away from the robot).
    Returns the full tray pose (also valid while the tray is lifted and tilted) and, for the handle tray,
    the post-handle axis points at hand-centre height."""
    yaw = _yaw_of(t.R) - C.TRAY_TAG_UP_YAW
    zt = t.R[:, 2]
    cu, su = np.cos(-C.TRAY_TAG_UP_YAW), np.sin(-C.TRAY_TAG_UP_YAW)
    xt = cu * t.R[:, 1] + su * np.cross(zt, t.R[:, 1])     # printed 'up' rotated into tray +x
    Rt = np.column_stack([xt, np.cross(zt, xt), zt])
    off = np.array([C.TRAY_TAG_OFFSET[0], C.TRAY_TAG_OFFSET[1], 0.0])
    centre = t.pos - Rt @ off
    tilt = float(np.degrees(np.arccos(np.clip(zt[2], -1, 1))))
    out = dict(pos=centre, yaw=float(yaw), R=Rt, tilt_deg=tilt, normal=zt.copy(),
               half_size=np.array(C.TRAY["half"][:2]), surface_z=float(centre[2]))
    if C.TRAY_VARIANT != "flat":
        out["handles"] = {sd: centre + Rt @ np.array([C.HANDLE_X, s * C.HANDLE_Y, C.HANDLE_AXIS_H])
                          for sd, s in (("left", 1), ("right", -1))}
    return out


# ---------------------------------------------------------------- obstacles from the depth image
def depth_points(frame: CameraFrame, stride=2):
    """World points from the depth image (every `stride` pixels)."""
    d = frame.depth[::stride, ::stride]
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    u = u * stride; v = v * stride
    ok = (d > 0.1) & (d < 3.0)
    K = frame.K
    x = (u[ok] - K[0, 2]) / K[0, 0] * d[ok]
    y = -(v[ok] - K[1, 2]) / K[1, 1] * d[ok]
    pc = np.stack([x, y, -d[ok]], 1)                      # MuJoCo camera frame
    return frame.cam_pos + pc @ frame.cam_R.T


# Margins of the tray model in the depth image. Depth noise (2 mm + 0.5 %, D435-like) and the ~1 % along-ray bias of
# the tag pose spread rim points up to ~3 cm outside the outer rim and ~2 cm above it; with 15 / 12 mm they were left
# as low "obstacles" between the can and the tray (blocked the side grasp in clutter eval s100 ep 0, 11).
# 30 / 25 mm: 0 such boxes and 102/102 visible real objects still found on 24 clutter layouts (s100 + s200).
TRAY_MASK_OUT = 0.03       # outward margin of the tray footprint (m)
TRAY_MASK_RIM_Z = 0.025    # margin above the rim top (m)


def tray_mask(pts, tray, out=None, rim_z=None):
    """Points that belong to the (known) tray model: floor, rim, post handles."""
    out = TRAY_MASK_OUT if out is None else out
    rim_z = TRAY_MASK_RIM_Z if rim_z is None else rim_z
    loc = (pts - tray["pos"]) @ tray["R"]
    hx, hy = tray["half_size"]
    ox, oy = C.TRAY.get("outer", (hx, hy))
    inside = (np.abs(loc[:, 0]) < ox + out) & (np.abs(loc[:, 1]) < oy + out)
    flat = (np.abs(loc[:, 0]) < hx - 0.005) & (np.abs(loc[:, 1]) < hy - 0.005)
    m = inside & (loc[:, 2] < 0.02)          # floor (+ tag pose error of a few mm)
    m |= inside & ~flat & (loc[:, 2] < C.TRAY.get("rim_h", 0.0) + rim_z)
    if C.TRAY_VARIANT != "flat":
        H = C.HANDLE
        for s in (1, -1):
            a = np.array([C.HANDLE_X, s * C.HANDLE_Y])
            for c, r in ((a, H["post_r"] + 0.015), (a + [H["cap_c"][0], 0], H["cap_r"] + 0.015),
                         (a + [H["base_c"][0], s * H["base_c"][1]], H["base_r"] + 0.015)):
                m |= (np.linalg.norm(loc[:, :2] - c, axis=1) < r) & (loc[:, 2] < 0.145)
    return m


def cylinder_mask(pts, centre, axis, radius, half_h, pad=0.015):
    rel = pts - centre
    t = rel @ axis
    rad = np.linalg.norm(rel - np.outer(t, axis), axis=1)
    return (rad < radius + pad) & (np.abs(t) < half_h + pad)


def capsule_mask(pts, a, b, r):
    ab = b - a; t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(pts - (a + np.outer(t, ab)), axis=1) < r


def obstacles_from_depth(frame, tray=None, can=None, robot_capsules=(), desk=None, cell=0.01, min_pts=4, min_h=0.012):
    """Everything on the desk that is not the desk, the tray model, the can or the robot, as a list of world-axis
    boxes {centre, half, on}. Points -> 1 cm height grid -> 8-connected components."""
    from scipy import ndimage
    desk = desk or C.DESK
    pts = depth_points(frame)
    keep = (pts[:, 0] > desk["x0"] + 0.005) & (pts[:, 0] < desk["x1"]) & (np.abs(pts[:, 1]) < desk["y"]) & \
           (pts[:, 2] > desk["h"] + min_h) & (pts[:, 2] < desk["h"] + 0.40)
    pts = pts[keep]
    drop = np.zeros(len(pts), bool)
    if tray is not None:
        drop |= tray_mask(pts, tray)
    if can is not None:
        drop |= cylinder_mask(pts, can["pos"], can["axis"], C.OBJECT["radius"], C.OBJECT["half_h"])
    for a, b, r in robot_capsules:
        drop |= capsule_mask(pts, a, b, r)
    pts = pts[~drop]
    if len(pts) == 0:
        return []
    x0, y0 = desk["x0"], -desk["y"]
    ix = ((pts[:, 0] - x0) / cell).astype(int); iy = ((pts[:, 1] - y0) / cell).astype(int)
    W, H = int((desk["x1"] - x0) / cell) + 1, int(2 * desk["y"] / cell) + 1
    cnt = np.zeros((W, H), int); np.add.at(cnt, (ix, iy), 1)
    occ = cnt >= min_pts
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    out = []
    for k in range(1, n + 1):
        cx, cy = np.nonzero(lab == k)
        if len(cx) < 2:
            continue
        sel = (lab[ix, iy] == k)
        z = pts[sel, 2]
        xa, xb = x0 + cx.min() * cell, x0 + (cx.max() + 1) * cell
        ya, yb = y0 + cy.min() * cell, y0 + (cy.max() + 1) * cell
        top = float(np.percentile(z, 98))
        c2 = np.array([(xa + xb) / 2, (ya + yb) / 2])
        on = "desk"; bottom = desk["h"]
        if tray is not None:
            loc = tray["R"][:2, :2].T @ (c2 - tray["pos"][:2])
            if abs(loc[0]) < tray["half_size"][0] and abs(loc[1]) < tray["half_size"][1]:
                on = "tray"; bottom = tray["surface_z"]
        if top - bottom < 0.015 or sel.sum() < 15:
            continue                                         # depth noise speckle
        pad = 0.005
        out.append(dict(centre=np.array([c2[0], c2[1], (top + bottom) / 2]),
                        half=np.array([(xb - xa) / 2 + pad, (yb - ya) / 2 + pad, max(0.005, (top - bottom) / 2)]),
                        on=on, n_points=int(sel.sum())))
    return out
