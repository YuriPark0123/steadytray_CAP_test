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
    """Tag is glued flat on the tray with its printed 'up' pointing along tray +x (away from the robot)."""
    yaw = _yaw_of(t.R) - C.TRAY_TAG_UP_YAW
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s], [s, c]])
    off = np.array(C.TRAY_TAG_OFFSET)
    centre_xy = t.pos[:2] - Rz @ off
    return dict(pos=np.array([centre_xy[0], centre_xy[1], t.pos[2]]), yaw=float(yaw),
                half_size=np.array(C.TRAY["half"][:2]), surface_z=float(t.pos[2]))
