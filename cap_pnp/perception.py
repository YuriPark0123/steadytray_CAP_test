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
    depth: np.ndarray = None   # HxW metres aligned to rgb (real RealSense only; None in simulation)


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
        self.size_ratio = {}       # depth distance / size-based distance (~ true tag size / configured size)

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
            if frame.depth is not None:
                # position from depth over the tag face: independent of the printed tag size
                # Work in a tag-sized crop. Avoid mixing the cylinder edge or background
                # into the plane when colour and depth do not register perfectly.
                corners = np.rint(d.center + .86 * (d.corners - d.center)).astype(np.int32)
                x, y, w, h = cv2.boundingRect(corners)
                if x < 0 or y < 0 or y+h > gray.shape[0] or x+w > gray.shape[1]:
                    continue
                mask = np.zeros((h, w), np.uint8)
                cv2.fillConvexPoly(mask, corners - np.array([x, y], np.int32), 1)
                z = frame.depth[y:y+h, x:x+w]
                vs, us = np.nonzero((mask > 0) & (z > .15) & (z < 2.5))
                if len(us) >= 20:
                    z = z[vs, us]
                    pts = np.stack([((us+x) - K[0, 2]) * z / K[0, 0],
                                    ((vs+y) - K[1, 2]) * z / K[1, 1], z], 1)
                    ray = np.array([(d.center[0]-K[0, 2])/K[0, 0],
                                    (d.center[1]-K[1, 2])/K[1, 1], 1.])
                    c = ray * np.median(z)
                    # Reject depth spikes before fitting; keep perspective variation
                    # across the expected physical tag. No N x N singular vectors.
                    pts = pts[np.abs(z-c[2]) < .8*size]
                    if len(pts) >= 50:
                        q0 = pts.mean(0)
                        nn = np.linalg.svd(pts-q0, full_matrices=False)[2][-1]
                        if abs(nn @ ray) > .25:
                            hit = ray * ((nn @ q0) / (nn @ ray))
                            if abs(hit[2]-c[2]) < .01:
                                c = hit
                                # A small oblique tag can yield the alternate planar
                                # PnP solution. Only disambiguate on a well-supported
                                # flat depth patch. Do not assume an upright object.
                                normal = CV2MJ @ (nn if nn @ ray < 0 else -nn)
                                if (normal @ R_cam[:, 2] < .85 and abs(nn @ ray) > .45
                                        and len(pts) >= .7*len(z)
                                        and np.std((pts-q0) @ nn) < .0025):
                                    right = np.cross(R_cam[:, 1], normal)
                                    if np.linalg.norm(right) > .4:
                                        right /= np.linalg.norm(right)
                                        R_cam = np.column_stack([right, np.cross(normal, right), normal])
                    self.size_ratio[d.tag_id] = float(np.linalg.norm(c) / np.linalg.norm(pose[:3, 3]))
                    p_cam = CV2MJ @ c
            out[d.tag_id] = TagObs(d.tag_id, frame.cam_pos + frame.cam_R @ p_cam, frame.cam_R @ R_cam,
                                   float(d.decision_margin), float(e1))
        return out


def _yaw_of(R):
    """Yaw of the printed tag's 'up' (y) axis projected on the ground plane."""
    v = R[:, 1]
    return float(np.arctan2(v[1], v[0]))


# ---------------------------------------------------------------------------------------------- depth measurement
def cloud(frame: CameraFrame, step=2):
    """World-frame point cloud from the aligned depth image (None without depth)."""
    if frame.depth is None:
        return None
    if getattr(frame, "_cloud", None) is not None:
        return frame._cloud
    z = frame.depth[::step, ::step]
    vs, us = np.mgrid[0:frame.depth.shape[0]:step, 0:frame.depth.shape[1]:step]
    ok = (z > 0.15) & (z < 2.5)
    K = frame.K
    p = np.stack([(us[ok] - K[0, 2]) * z[ok] / K[0, 0], (vs[ok] - K[1, 2]) * z[ok] / K[1, 1], z[ok]], 1)
    frame._cloud = frame.cam_pos + (p * [1.0, -1.0, -1.0]) @ frame.cam_R.T     # optical -> MuJoCo cam -> world
    return frame._cloud


def _mode(x, bin=0.005):
    h, e = np.histogram(x, bins=max(1, int(np.ptp(x) / bin) + 1))
    c = 0.5 * (e[h.argmax()] + e[h.argmax() + 1])
    return float(np.median(x[np.abs(x - c) < 1.5 * bin]))


def measure_object(frame, t: TagObs):
    """Height and radius of the upright cylinder under the top tag, from depth. None if not measurable."""
    P = cloud(frame)
    if P is None:
        return None
    n = t.R[:, 2]
    d = P - t.pos; a = d @ n; r = np.linalg.norm(d - np.outer(a, n), axis=1)
    ring = (r > 0.07) & (r < 0.14) & (a < -0.02) & (a > -0.40)          # support surface around the object
    if ring.sum() < 80:
        return None
    h = -_mode(a[ring])
    side = (r < 0.08) & (a < -0.015) & (a > -(h - 0.015))
    if not (0.03 < h < 0.35) or side.sum() < 40:
        return None
    rad = float(np.median(r[side]))
    if not (0.012 < rad < 0.07):
        return None
    out = dict(height=float(h), radius=rad, n_side=int(side.sum()))
    out.update(measure_support_edge(frame, t.pos - n * h, n))
    return out


def measure_support_edge(frame, p0, n, tol=0.008):
    """Front edge (smallest x, towards the robot) of the surface the object stands on, e.g. the desk edge.
    edge_visible=False if that surface runs out of the bottom of the image (the edge may be even closer)."""
    # Only the distance to the plane and the lateral band are needed before
    # morphology. Project those scalars directly instead of a full H x W x 3 cloud.
    z = frame.depth
    H, W = z.shape
    u = (np.arange(W)-frame.K[0, 2])/frame.K[0, 0]
    v = (frame.K[1, 2]-np.arange(H)[:, None])/frame.K[1, 1]
    def component(axis):
        return z * (axis[0]*u + axis[1]*v - axis[2])
    dist = component(n @ frame.cam_R) + (frame.cam_pos - p0) @ n
    lateral = component(frame.cam_R[1]) + frame.cam_pos[1] - p0[1]
    on = (z >= .15) & (z <= 2.5) & (np.abs(dist) < tol) & (np.abs(lateral) < .5)
    on = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    if on.sum() < 500:
        return dict(edge_x=None, edge_visible=False)
    x = component(frame.cam_R[0])[on] + frame.cam_pos[0]
    return dict(edge_x=float(np.percentile(x, 1.0)), edge_visible=bool(on[H - 6:].sum() < 20))


def _cloud_img(frame):
    """HxWx3 world points per pixel (nan where depth is invalid)."""
    z = frame.depth.astype(float); H, W = z.shape
    vs, us = np.mgrid[0:H, 0:W]
    K = frame.K
    p = np.stack([(us - K[0, 2]) * z / K[0, 0], -(vs - K[1, 2]) * z / K[1, 1], -z], -1)   # MuJoCo cam axes
    P = frame.cam_pos + p @ frame.cam_R.T
    P[(z < 0.15) | (z > 2.5)] = np.nan
    return P


def measure_tray(frame, t: TagObs, exclude=None, tol=0.004):
    """Tray surface footprint from depth: pixels on the plane through the tag, image-space connected component that
    contains the tag, min-area rectangle in the plane. Returns centre / yaw / half_size / surface_z and the xy of
    obstacles standing on the tray (to keep the place spot clear)."""
    if frame.depth is None:
        return None
    P = _cloud_img(frame); H, W = P.shape[:2]
    valid = ~np.isnan(P[..., 0])
    if exclude is not None:                                              # hand / held object
        valid &= ~(np.linalg.norm(np.nan_to_num(P) - exclude[0], axis=-1) < exclude[1])
    n = t.R[:, 2]; c0 = t.pos
    Q = P[valid]; Q = Q[np.linalg.norm((Q - t.pos)[:, :2], axis=1) < 0.12]   # plane from the tag neighbourhood only
    for band in (0.008, 0.005, 0.005):                                   # refine the plane on its inliers
        inl = Q[np.abs((Q - c0) @ n) < band]
        if len(inl) < 300:
            return None
        c0 = inl.mean(0); n = np.linalg.svd(inl[::4] - c0, full_matrices=False)[2][2]; n = n if n[2] > 0 else -n
    pc = frame.cam_R.T @ (t.pos - frame.cam_pos)                       # tag centre pixel
    tu = int(frame.K[0, 0] * pc[0] / -pc[2] + frame.K[0, 2]); tv = int(-frame.K[1, 1] * pc[1] / -pc[2] + frame.K[1, 2])
    comp = None
    valid_points = P[valid]
    for it in range(4):                       # segment -> refit the plane on the whole segment -> segment again
        dist = np.full((H, W), np.nan); dist[valid] = valid_points @ n - c0 @ n
        on = (np.abs(np.nan_to_num(dist, nan=1.0)) < tol).astype(np.uint8)
        on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # fill depth holes on dark surfaces
        on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))    # cut thin bridges to other surfaces
        _, lab = cv2.connectedComponents(on)
        win = lab[max(0, tv - 25):tv + 26, max(0, tu - 25):tu + 26]
        ids = win[win > 0]
        if ids.size == 0:
            return None
        comp = (lab == np.bincount(ids).argmax()) & valid
        if comp.sum() < 2000:
            return None
        S = P[comp][::7]
        S = S[np.abs((S - c0) @ n) < tol]
        if len(S) < 3:
            return None
        c0 = S.mean(0); n = np.linalg.svd(S - c0, full_matrices=False)[2][2]; n = n if n[2] > 0 else -n
    dist = np.full((H, W), np.nan); dist[valid] = valid_points @ n - c0 @ n
    # colour stage: the tray surface has one colour. Separates it from a nearby surface at almost the same height
    # (thin tray on a desk) and fills depth holes (dark / glossy trays). 3D of every pixel = its ray hits the plane.
    lab_img = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ys, xs = np.nonzero(comp)
    ref = lab_img[ys, xs][::5]
    med = np.median(ref, 0); thr = np.maximum(4 * 1.48 * np.median(np.abs(ref - med), 0), [14.0, 8.0, 8.0])
    col = np.all(np.abs(lab_img - med) < thr, -1)
    off_plane = valid & (np.abs(np.nan_to_num(dist, nan=0.0)) > 2 * tol)
    on = (col & ~off_plane).astype(np.uint8)
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, lab = cv2.connectedComponents(on)
    ids = lab[comp][lab[comp] > 0]
    if ids.size:
        comp2 = lab == np.bincount(ids).argmax()
        if comp2.sum() > 0.5 * comp.sum():
            comp = comp2
    vs, us = np.nonzero(comp)
    K = frame.K
    rays = np.stack([(us - K[0, 2]) / K[0, 0], -(vs - K[1, 2]) / K[1, 1], -np.ones(len(us))], 1) @ frame.cam_R.T
    sc = (n @ (c0 - frame.cam_pos)) / (rays @ n)
    Pc = frame.cam_pos + rays * sc[:, None]
    e1 = np.cross([0, 1.0, 0], n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    R3 = Pc - c0; uv = np.stack([R3 @ e1, R3 @ e2], 1).astype(np.float32)
    (cu, cv_), (w, h), ang = cv2.minAreaRect(uv)
    centre = c0 + e1 * cu + e2 * cv_
    ax = np.cos(np.radians(ang)) * e1 + np.sin(np.radians(ang)) * e2        # rectangle 'width' axis in world
    yaw = float(np.arctan2(ax[1], ax[0])); hx, hy = w / 2, h / 2
    while yaw > np.pi / 4:                                               # report the axis closest to world x as x
        yaw -= np.pi / 2; hx, hy = hy, hx
    while yaw <= -np.pi / 4:
        yaw += np.pi / 2; hx, hy = hy, hx
    ys, xs = np.nonzero(comp)
    edge = bool(xs.min() < 3 or ys.min() < 3 or xs.max() > W - 4 or ys.max() > H - 4)
    c, s = np.cos(yaw), np.sin(yaw)
    Pv = valid_points; dv = dist[valid]
    loc = (Pv[:, :2] - centre[:2]) @ np.array([[c, -s], [s, c]])
    above = (dv > 0.015) & (dv < 0.40) & (np.abs(loc[:, 0]) < hx) & (np.abs(loc[:, 1]) < hy)
    blocked = Pv[above][:, :2]
    if len(blocked) > 600:
        blocked = blocked[np.random.default_rng(0).choice(len(blocked), 600, replace=False)]
    return dict(pos=centre, yaw=yaw, half_size=np.array([hx, hy]), surface_z=float(centre[2]), blocked=blocked,
                cut_by_image_edge=edge, mask=comp)


def object_from_tag(t: TagObs):
    """Tag sits centred on the object's top face, so the tag normal is the cylinder axis. The centre is found along
    that axis, which stays correct when the object is tilted (e.g. held in the hand)."""
    n = t.R[:, 2]
    upright = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
    centre = t.pos - n * C.OBJECT["half_h"]
    return dict(pos=centre, top=t.pos.copy(), axis=n.copy(), yaw=_yaw_of(t.R), tilt_deg=upright,
                radius=C.OBJECT["radius"], height=2 * C.OBJECT["half_h"])


def tray_from_tag(t: TagObs, frame=None, exclude=None):
    """With depth: footprint measured (tag can be anywhere on the tray, any orientation).
    Without depth (simulation): tag glued flat with its printed 'up' along tray +x at TRAY_TAG_OFFSET."""
    if frame is not None:
        m = measure_tray(frame, t, exclude=exclude)
        if m is not None:
            m.update(tag_xy=t.pos[:2].copy(), measured=True)
            return m
    yaw = _yaw_of(t.R) - C.TRAY_TAG_UP_YAW
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s], [s, c]])
    off = np.array(C.TRAY_TAG_OFFSET)
    centre_xy = t.pos[:2] - Rz @ off
    return dict(pos=np.array([centre_xy[0], centre_xy[1], t.pos[2]]), yaw=float(yaw),
                half_size=np.array(C.TRAY["half"][:2]), surface_z=float(t.pos[2]), tag_xy=t.pos[:2].copy())


def support_normal(frame, tag, height):
    """Estimate tilt in the ring around a resting can, independently of the marker normal.
    A sloping desk, bad joint pose or mount calibration can all cause non-zero tilt.
    """
    points = cloud(frame)
    if points is None:
        return None
    delta = points - tag.pos
    radius = np.linalg.norm(delta[:, :2], axis=1)
    patch = delta[(radius > .07) & (radius < .14) & (np.abs(delta[:, 2] + height) < .012)]
    if len(patch) < 100:
        return None
    for _ in range(2):
        centred = patch - patch.mean(axis=0)
        _, spread, basis = np.linalg.svd(centred, full_matrices=False)
        if spread[1] < .02 * np.sqrt(len(patch)):
            return None
        normal = basis[-1]
        patch = patch[np.abs(centred @ normal) < .005]
        if len(patch) < 100:
            return None
    if np.std((patch-patch.mean(axis=0)) @ normal) > .0025:
        return None
    return normal if normal[2] >= 0 else -normal


def pitch_correction(frame, tag, height):
    """One-axis mount correction. Use only on an independently level, stationary bench."""
    n = support_normal(frame, tag, height)
    if n is None:
        return None
    axis = frame.cam_R[:, 0]
    up = np.array([0., 0., 1.])
    if abs(axis @ (n-up)) > .009:
        return None
    return float(np.arctan2(axis @ np.cross(n, up), n @ up - (n @ axis)*(up @ axis)))


def apply_pitch(frame, radians):
    from scipy.spatial.transform import Rotation
    from dataclasses import replace
    return replace(frame, cam_R=frame.cam_R @ Rotation.from_rotvec([radians, 0., 0.]).as_matrix())
