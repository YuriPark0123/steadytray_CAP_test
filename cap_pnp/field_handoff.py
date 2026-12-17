"""Stationary post-grip and SteadyTray input checks. No base mode switch or motor publisher."""
import time
import numpy as np
from scipy.spatial.transform import Rotation
import carry_config as K
import task_config as C
from perception import object_from_tag, tray_from_tag
from api import TaskFailure


def object_observation(tag, frame):
    # MuJoCo camera (+right,+up,-forward) -> policy site (+forward,+left,+up).
    # The can tag follows the body frame in build_scene (the tray has a different yaw).
    site = frame.cam_R @ np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
    pos = site.T @ (tag.pos-frame.cam_pos)
    R = site.T @ tag.R
    if not np.isfinite(np.r_[pos, R.ravel()]).all() or pos[0] <= 0 or not np.isclose(np.linalg.det(R), 1, atol=.01):
        raise TaskFailure("invalid tag pose")
    return np.r_[pos, np.roll(Rotation.from_matrix(R).as_quat(), 1)].astype(np.float32)


def check_scene(tags, frame):
    if not {C.TAG_TRAY_ID, C.TAG_OBJECT_ID}.issubset(tags):
        raise TaskFailure("handoff requires both visible tags")
    tray_tag = tags[C.TAG_TRAY_ID]
    tray = tray_from_tag(tray_tag)
    can = object_from_tag(tags[C.TAG_OBJECT_ID])
    if not np.isfinite(np.r_[tray["pos"], tray["yaw"], can["pos"]]).all():
        raise TaskFailure("nonfinite tray or can")
    if np.linalg.norm(tray["pos"][:2]-[K.CARRY_TRAY_X, 0]) > .025 or abs(tray["yaw"]) > np.deg2rad(5):
        raise TaskFailure("tray not aligned")
    if not (tray_tag.R[2,2] >= np.cos(np.deg2rad(5)) and can["tilt_deg"] < 10 and
            np.linalg.norm(can["pos"][:2]-tray["pos"][:2]) <= .075 and
            abs(can["pos"][2]-C.OBJECT["half_h"]-tray["surface_z"]) < .012):
        raise TaskFailure("can or tray not stable")
    return tray, object_observation(tags[C.TAG_OBJECT_ID], frame)


def bilateral(hands):
    counts = []
    for hand in hands:
        t = hand.touch()
        counts.append(sum(bool(t[f]) for f in ("thumb","index","middle","ring","pinky")) if t["thumb"] else 0)
    if len(counts) != 2 or min(counts) < 2:
        raise TaskFailure(f"insufficient left/right thumb and finger support {counts}")
    return counts


def grip_test(hands, verify, pause=time.sleep):
    """Bench only: wrists already aligned by operator, tray fully supported throughout."""
    if len(hands) != 2 or any(any(h.touch().values()) for h in hands):
        raise TaskFailure("expected two clear hands")
    if any(not np.allclose(h.get_positions(), K.HANDLE_PRE, atol=.13) for h in hands):
        raise TaskFailure("hands must already be in the post waiting pose")
    verify()
    def ramp(target, indices, steps):
        initial = [h.get_positions() for h in hands]
        for i in range(1, steps+1):
            if i % 10 == 1:
                verify()
            for h,q in zip(hands,initial):
                cmd = q.copy()
                cmd[indices] += (np.asarray(target)[indices]-q[indices]) * (i/steps)
                h.set_positions(cmd)
            pause(.02)
    try:
        ramp(K.HANDLE_CLOSE, slice(0,2), 50)
        ramp(K.HANDLE_CLOSE, slice(2,None), 65)
        pause(.22)
        counts = []
        for _ in range(3):
            verify()
            counts.append(bilateral(hands))
            pause(.04)
        return counts
    finally:
        # A stationary bench never lifts the tray. Restore the waiting pose
        # even when the tag disappears. Attempt both hands on a bus error.
        errors = []
        for h in hands:
            try:
                h.set_positions(np.asarray(K.HANDLE_PRE))
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError(f"check hand release: {errors}")


class Shadow:
    """Sensor input to the actual JIT policy. Output is diagnostic only."""
    def __init__(self, twin):
        twin.prepare_policy()
        self.twin = twin
        self.frames, self.encoder = twin._history()
        self.action = np.zeros(twin.cfg.num_actions, np.float32)

    def check(self, state, tags, frame, stamp):
        stamp_s, q, dq, quat, omega = state
        _, obs = check_scene(tags, frame)
        now = time.monotonic()
        if stamp.age_at_receive is None:
            raise TaskFailure("unknown camera clock")
        age = stamp.age_at_receive + 1000*(now-stamp.received)
        if not (0 <= age <= 75 and 0 <= now-stamp_s <= .10):
            raise TaskFailure("stale pose or joint state")
        if any(np.shape(v) != (n,) or not np.isfinite(v).all()
               for v,n in ((q,29),(dq,29),(quat,4),(omega,3))) or not .98 <= np.linalg.norm(quat) <= 1.02:
            raise TaskFailure("invalid joint or IMU state")
        twin = self.twin
        action, target = twin.P["pr"].compute_policy_action(
            policy=twin.P["policy"], frame_stack=self.frames, qj=q.astype(np.float32),
            dqj=dq.astype(np.float32), quat=quat.astype(np.float32), omega=omega.astype(np.float32),
            cmd=np.zeros(3,np.float32), previous_action=self.action, config=twin.cfg,
            object_obs=obs, policy_type="distillation", encoder_frame_stack=self.encoder)
        target = np.array(target, dtype=float)
        if target.shape != (29,) or not np.isfinite(np.r_[action, target]).all():
            raise TaskFailure("invalid policy output")
        self.action = action
        target[twin.elbows] -= twin.elbow_bias
        lo, hi = twin.m.jnt_range[twin.robot_j].T
        def violations(lower, upper):
            return [twin.names[j] for j in np.where((target < lower) | (target > upper))[0]]
        return dict(age_ms=round(age,2), inference_ms=round((time.monotonic()-now)*1000,2),
                    max_delta_rad=round(float(max(abs(target-q))),4),
                    outside_model_limits=violations(lo, hi),
                    outside_ik_limits=violations(twin.q_lo, twin.q_hi),
                    waist_pitch_rad=round(float(target[twin.names.index("waist_pitch_joint")]), 4),
                    object_obs=obs.tolist(), command_sent=False)
