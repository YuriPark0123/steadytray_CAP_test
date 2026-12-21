"""G1 + Revo2 kinematics helpers (MuJoCo model, pelvis fixed). Used by bottle_to_tray.py.

Frames
  W : model world (pelvis fixed, z along the pelvis z axis)
  L : W rotated so that gravity-up (pelvis IMU) is +z.  x forward, y left, z up.  All planning is done in L.
Hand frame (both hands, real mounting measured 2026-12-17): fingers = +x of wrist_yaw_link, thumb = +z,
palm normal = +y (right hand) / -y (left hand).  Palm centre = wrist + PALM_F * f + PALM_N * n.
"""
import os
import threading
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "g1_revo2_real.xml")

PALM_F = 0.1665          # wrist_yaw origin -> palm centre along the fingers (real-robot corrected value)
PALM_N = 0.014           # palm surface in front of the wrist axis
TIP_F = 0.095            # palm centre -> middle fingertip, fingers straight
INDEX_TOP = 0.043        # palm centre -> upper edge of the index finger (thumb direction)
HALF_SPAN = 0.042        # palm centre -> lower edge of the little finger
LEFT_HAND_MASS = 0.45    # the model has no left Revo2: add it as a point mass for gravity compensation

ARM = {"left": np.arange(15, 22), "right": np.arange(22, 29)}
SIGN = {"left": -1.0, "right": 1.0}
UPPER = np.arange(12, 29)


def rot_between(a, b):
    """Smallest rotation taking unit vector a to unit vector b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(a @ b)
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def hand_axes(side, yaw_deg, pitch_deg):
    """Finger dir f (pitched down by pitch_deg, turned by yaw_deg about z), palm normal n (horizontal), thumb t,
    all in L.  Right hand yaw 0: fingers forward, palm to the left, thumb up.  Left hand: palm to the right."""
    a, b = np.radians(yaw_deg), np.radians(pitch_deg)
    f = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), -np.sin(b)])
    y = np.array([-np.sin(a), np.cos(a), 0.0])           # wrist +y
    t = np.cross(f, y)
    return f, SIGN[side] * y, t


def wrist_R(side, yaw_deg, pitch_deg):
    f, n, t = hand_axes(side, yaw_deg, pitch_deg)
    return np.column_stack([f, SIGN[side] * n, t])


class Kin:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(XML)
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        m = self.m
        self.wrist = {s: m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}
        b = self.wrist["left"]                              # add the left hand mass at its palm
        m0 = m.body_mass[b]
        m.body_ipos[b] = (m.body_ipos[b] * m0 + np.array([PALM_F - 0.02, 0, 0]) * LEFT_HAND_MASS) / (m0 + LEFT_HAND_MASS)
        m.body_mass[b] = m0 + LEFT_HAND_MASS
        mujoco.mj_setConst(m, mujoco.MjData(m))
        self.d = mujoco.MjData(m)                           # planning thread
        self._gravity_data = threading.local()              # arm_sdk and handoff can overlap
        self.cam = m.site("d435_camera_frame").id
        self.elbow = {s: m.body(f"{s}_elbow_link").id for s in ("left", "right")}
        lo, hi = m.jnt_range[:29].T
        self.lo, self.hi = lo + 0.03, hi - 0.03
        self.RLW = np.eye(3)
        self._jp = np.zeros((3, m.nv)); self._jr = np.zeros((3, m.nv))

    # ------------------------------------------------------------------ frames
    def set_up(self, up_W):
        self.RLW = rot_between(np.asarray(up_W, float), np.array([0, 0, 1.0]))

    def _fk(self, q):
        self.d.qpos[:29] = q
        mujoco.mj_kinematics(self.m, self.d)

    def palm(self, side, q):
        """Palm centre and wrist rotation in L."""
        self._fk(q)
        b = self.wrist[side]
        R = self.d.xmat[b].reshape(3, 3)
        p = self.d.xpos[b] + R @ np.array([PALM_F, SIGN[side] * PALM_N, 0.0])
        return self.RLW @ p, self.RLW @ R

    def elbow_z(self, side, q):
        """Height of the elbow joint in the same gravity-aligned frame as palm()."""
        self._fk(q)
        return float(self.RLW[2] @ self.d.xpos[self.elbow[side]])

    def hand_points(self, side, q, thumb=True):
        """Points on the hand/forearm used for table-clearance checks (L)."""
        self._fk(q)
        b = self.wrist[side]; s = SIGN[side]
        R = self.d.xmat[b].reshape(3, 3); o = self.d.xpos[b]
        loc = [[PALM_F, s * PALM_N, 0], [PALM_F + TIP_F, s * PALM_N, INDEX_TOP - 0.01], [PALM_F + TIP_F, s * PALM_N, -HALF_SPAN],
               [PALM_F, s * PALM_N, -HALF_SPAN], [PALM_F - 0.07, 0, -HALF_SPAN], [0, 0, -0.035], [0, 0, 0.035]]
        if thumb:
            loc.append([PALM_F - 0.03, s * (PALM_N + 0.09), 0.02])
        pts = [o + R @ np.array(v) for v in loc] + [self.d.xpos[self.elbow[side]].copy()]
        return np.array(pts) @ self.RLW.T

    def camera(self, q):
        """Depth optical frame (x right, y down, z forward) pose in W."""
        self._fk(q)
        Rs = self.d.site_xmat[self.cam].reshape(3, 3)
        return self.d.site_xpos[self.cam].copy(), Rs @ np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])

    # ------------------------------------------------------------------ IK
    def ik(self, side, p_L, R_L, q0, rest=None, iters=120, rot_w=0.3, *, lock_wrist_roll=False):
        """Damped least squares for one arm (7 joints, waist fixed). Returns q(29), pos err [m], rot err [rad]."""
        m, d = self.m, self.d
        idx = ARM[side]
        q = np.array(q0, float)
        pW = self.RLW.T @ np.asarray(p_L, float); RW = self.RLW.T @ R_L
        rest = q[idx].copy() if rest is None else np.asarray(rest, float)
        if lock_wrist_roll:
            # The G1's fourth arm joint is the elbow, the fifth is wrist roll.
            # Remove the latter from both the task and posture corrections.
            idx, rest = np.delete(idx, 4), np.delete(rest, 4)
        b = self.wrist[side]; off = np.array([PALM_F, SIGN[side] * PALM_N, 0.0])

        def err():
            d.qpos[:29] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            R = d.xmat[b].reshape(3, 3); p = d.xpos[b] + R @ off
            ep = pW - p
            M = RW @ R.T                                        # sum_i r_i x d_i = vee(M - M^T)  (3 np.cross were half the IK time)
            er = 0.5 * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
            c = (M[0, 0] + M[1, 1] + M[2, 2] - 1) / 2          # exact angle for large errors
            ang = float(np.arccos(np.clip(c, -1, 1)))
            n = np.linalg.norm(er)
            if n > 1e-9:
                er = er / n * ang
            return p, ep, er, ang

        e_ref = None
        for it in range(iters):
            p, ep, er, ang = err()
            if np.linalg.norm(ep) < 3e-4 and ang < 3e-3:
                break
            if it % 40 == 0:                                    # stuck out of reach: stop instead of grinding through all iterations
                e_now = float(np.linalg.norm(ep)) + 0.1 * ang
                if e_ref is not None and e_ref - e_now < max(0.05 * e_ref, 2e-4):
                    break
                e_ref = e_now
            mujoco.mj_jac(m, d, self._jp, self._jr, p, b)
            J = np.vstack([self._jp[:, idx], rot_w * self._jr[:, idx]])
            e = np.r_[np.clip(ep, -0.05, 0.05), rot_w * np.clip(er, -0.3, 0.3)]
            lam = 1e-4 + 0.02 * float(e @ e)
            A = J @ J.T + lam * np.eye(6)
            dq = J.T @ np.linalg.solve(A, e)
            N = np.eye(len(idx)) - J.T @ np.linalg.solve(A, J)
            dq += N @ (0.08 * (rest - q[idx]))
            q[idx] = np.clip(q[idx] + np.clip(dq, -0.15, 0.15), self.lo[idx], self.hi[idx])
        p, ep, er, ang = err()
        return q, float(np.linalg.norm(ep)), ang

    # ------------------------------------------------------------------ gravity (control thread)
    def gravity(self, q):
        gd = getattr(self._gravity_data, "data", None)
        if gd is None:
            gd = self._gravity_data.data = mujoco.MjData(self.m)
        gd.qpos[:29] = q; gd.qvel[:] = 0.0
        mujoco.mj_forward(self.m, gd)
        return gd.qfrc_bias[:29].copy()
