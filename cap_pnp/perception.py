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
                mask = np.zeros(frame.depth.shape, np.uint8)
                cv2.fillConvexPoly(mask, np.round(d.corners).astype(np.int32), 1)
                vs, us = np.nonzero(mask & (frame.depth > 0.15))
                if len(vs) >= 20:
                    z = frame.depth[vs, us]
                    pts = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
                    zc = np.median(z)
                    c = np.array([(d.center[0] - K[0, 2]) * zc / K[0, 0], (d.center[1] - K[1, 2]) * zc / K[1, 1], zc])
                    if len(pts) >= 50:                          # plane through the tag face: centre on the ray
                        q0 = pts.mean(0); nn = np.linalg.svd(pts - q0)[2][2]
                        ray = c / np.linalg.norm(c); c = ray * (nn @ q0) / (nn @ ray)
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
    P = _cloud_img(frame); H = P.shape[0]
    dist = np.abs(np.nan_to_num((P - p0) @ n, nan=1.0))
    on = dist < tol
    on &= np.abs(np.nan_to_num(P[..., 1], nan=9.0) - p0[1]) < 0.5           # within 0.5 m sideways of the object
    on = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    if on.sum() < 500:
        return dict(edge_x=None, edge_visible=False)
    x = P[on][:, 0]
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
        c0 = inl.mean(0); n = np.linalg.svd(inl[::4] - c0)[2][2]; n = n if n[2] > 0 else -n
    pc = frame.cam_R.T @ (t.pos - frame.cam_pos)                       # tag centre pixel
    tu = int(frame.K[0, 0] * pc[0] / -pc[2] + frame.K[0, 2]); tv = int(-frame.K[1, 1] * pc[1] / -pc[2] + frame.K[1, 2])
    comp = None
    for it in range(4):                       # segment -> refit the plane on the whole segment -> segment again
        dist = np.full((H, W), np.nan); dist[valid] = (P[valid] - c0) @ n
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
        c0 = S.mean(0); n = np.linalg.svd(S - c0)[2][2]; n = n if n[2] > 0 else -n
    dist = np.full((H, W), np.nan); dist[valid] = (P[valid] - c0) @ n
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
    Pv = P[valid]; dv = dist[valid]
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
    """Flat tray with depth: footprint measured (tag can be anywhere on the tray, any orientation).
    Otherwise (handle tray always; flat tray in simulation): tag glued flat with its printed 'up' along tray +x at
    TRAY_TAG_OFFSET. Returns the full tray pose (also valid while the tray is lifted and tilted) and, for the
    handle tray, the post-handle axis points at hand-centre height (CAD), which the footprint measurement lacks."""
    if frame is not None and frame.depth is not None and C.TRAY_VARIANT == "flat":
        m = measure_tray(frame, t, exclude=exclude)
        if m is not None:
            m.update(tag_xy=t.pos[:2].copy(), measured=True)
            return m
    yaw = _yaw_of(t.R) - C.TRAY_TAG_UP_YAW
    zt = t.R[:, 2]
    cu, su = np.cos(-C.TRAY_TAG_UP_YAW), np.sin(-C.TRAY_TAG_UP_YAW)
    xt = cu * t.R[:, 1] + su * np.cross(zt, t.R[:, 1])     # printed 'up' rotated into tray +x
    Rt = np.column_stack([xt, np.cross(zt, xt), zt])
    off = np.array([C.TRAY_TAG_OFFSET[0], C.TRAY_TAG_OFFSET[1], 0.0])
    centre = t.pos - Rt @ off
    tilt = float(np.degrees(np.arccos(np.clip(zt[2], -1, 1))))
    out = dict(pos=centre, yaw=float(yaw), R=Rt, tilt_deg=tilt, normal=zt.copy(),
               half_size=np.array(C.TRAY["half"][:2]), surface_z=float(centre[2]), tag_xy=t.pos[:2].copy())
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
