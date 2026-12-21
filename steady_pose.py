"""Capture a stable, measured SteadyTray posture and retarget its arms to a new grasp."""
from collections import deque
import hashlib
import json
import os
import tempfile
import threading
import time

import numpy as np

from kin import ARM, XML

POSE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "steady_carry_pose.json")
STABLE_S = 2.
MAX_STEP = np.radians(6)


def identity(policy, config, pitch):
    def digest(path):
        with open(path, "rb") as stream:
            return hashlib.sha256(stream.read()).hexdigest()
    return dict(version=1, policy=digest(policy), config=digest(config), robot=digest(XML),
                tray_pitch_deg=float(pitch))


def valid_joints(q, kin):
    return (q.shape == (29,) and np.isfinite(q).all() and np.all(q[15:] >= kin.lo[15:])
            and np.all(q[15:] <= kin.hi[15:]))


def load_pose(path, key, kin):
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("identity") != key:
        raise ValueError("정책, 로봇 모델 또는 들기 설정 불일치")
    q = np.asarray(data.get("measured_rad"), dtype=float)
    if not valid_joints(q, kin):
        raise ValueError("저장 자세 관절값 이상")
    return q[15:].copy()  # legs and waist are never replayed


def save_pose(path, key, measured):
    folder = os.path.dirname(os.path.abspath(path))
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, encoding="utf-8", delete=False) as tmp:
        name = tmp.name
        try:
            json.dump(dict(identity=key, recorded_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                           measured_rad=measured.tolist()), tmp, indent=2, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)


class Recorder:
    """Called only after full policy takeover and a successful publication."""
    def __init__(self, path, key, verify_grip, log, *, kin=None):
        self.kin = kin
        self.path, self.key, self.verify_grip, self.log = path, key, verify_grip, log
        self.window = deque(maxlen=130)
        self.worker = None
        self.last_stamp = -np.inf
        self.saved = False

    def observe(self, now, stamp, q, dq, gyro, tilt, obj, age, neutral):
        if self.worker is not None:
            return
        if (not neutral or obj is None or age > .15 or now - stamp > .05 or stamp <= self.last_stamp
                or not np.isfinite(np.r_[q, dq, gyro, tilt, obj, age, stamp]).all()
                or np.max(np.abs(dq)) > .35 or np.linalg.norm(gyro) > .15 or tilt > 8.):
            self.window.clear()
            return
        self.last_stamp = stamp
        if self.window and now - self.window[-1][0] > .08:
            self.window.clear()
        self.window.append((now, q.copy(), obj[:3].copy()))
        while len(self.window) > 1 and now - self.window[1][0] >= STABLE_S:
            self.window.popleft()
        if now - self.window[0][0] < STABLE_S or len(self.window) < 80:
            return
        joints = np.stack([item[1] for item in self.window])
        positions = np.stack([item[2] for item in self.window])
        if np.max(np.ptp(joints, axis=0)) > np.radians(2.) or np.max(np.ptp(positions, axis=0)) > .015:
            return
        # Pick an actual synchronized measurement nearest the temporal median.
        median = np.median(joints, axis=0)
        measured = joints[np.argmin(np.linalg.norm(joints - median, axis=1))]
        if self.kin is not None and not valid_joints(measured, self.kin):
            self.window.clear()
            return
        self.worker = threading.Thread(target=self._commit, args=(measured,), daemon=True, name="steady-pose")
        self.worker.start()

    def _commit(self, measured):
        try:
            self.verify_grip()  # serial port reads and file I/O stay off the publisher
            save_pose(self.path, self.key, measured)
            self.saved = True
            self.log(f"  SteadyTray 안정 자세 저장 완료 · {self.path}")
        except Exception as exc:
            self.log(f"  안정 자세 저장 안 함 ({exc})")

    def finish(self):
        if self.worker is not None:
            self.worker.join(timeout=1.)
        elif not self.saved:
            self.log("  안정 자세 미기록 · 정책 단독 제어 중 2초 연속 안정 조건 미충족")


def retarget(kin, start, arms, body_gap, min_gap, above_elbow, min_above):
    """Fit one rigid transform to the measured arms without changing the current grasp."""
    from scipy.spatial.transform import Rotation
    ref = start.copy()
    ref[15:] = arms
    current = {s: kin.palm(s, start) for s in ARM}
    goal = {s: kin.palm(s, ref) for s in ARM}
    centre = np.mean([current[s][0] for s in ARM], axis=0)
    shift = np.mean([goal[s][0] for s in ARM], axis=0) - centre
    rotation = Rotation.from_matrix(np.stack([goal[s][1] @ current[s][1].T for s in ARM])).mean().as_rotvec()
    if np.linalg.norm(rotation) > np.radians(2.):
        raise ValueError("저장 자세로 가려면 트레이 회전 2° 초과")

    def palm_at(side, fraction):
        rot = Rotation.from_rotvec(rotation * fraction).as_matrix()
        p, r = current[side]
        return centre + fraction * shift + rot @ (p - centre), rot @ r

    if np.linalg.norm(shift) > .030 or np.max(np.abs(start[15:] - arms)) > np.radians(12):
        raise ValueError("저장 자세와 현재 파지 차이 과대")
    for s in ARM:
        if np.linalg.norm(goal[s][0] - palm_at(s, 1.)[0]) > .008:
            raise ValueError("손잡이 간격 또는 방향 불일치")
    way, q = [], start.copy()
    # Bias the redundant arm joints towards the recorded pose. Solve again for both
    # palms at every waypoint; do not send the recorded angles directly.
    for f in np.linspace(.1, 1., 10):
        prev = q.copy()
        for s, idx in ARM.items():
            p, r = palm_at(s, f)
            seed = q.copy()
            seed[idx] = start[idx] + f * (ref[idx] - start[idx])
            q, ep, er = kin.ik(s, p, r, seed, rest=ref[idx], iters=80)
            if not np.isfinite([ep, er, *q]).all() or ep > .001 or er > .005:
                raise ValueError(f"{s} 손 위치·방향 보존 불가")
        if np.max(np.abs(q - prev)) > np.radians(2.) or np.max(np.abs(q - start)) > MAX_STEP:
            raise ValueError("저장 자세 접근 관절 변화 과대")
        for u in (.5, 1.):
            sample = prev + u*(q - prev)
            if (np.any(sample[15:] < kin.lo[15:]) or np.any(sample[15:] > kin.hi[15:])
                    or np.min(above_elbow(sample)) < min_above):
                raise ValueError("관절 범위 또는 팔꿈치 높이 부적합")
            for s in ARM:
                gap = body_gap(sample, s)
                p, r = kin.palm(s, sample)
                p0, r0 = palm_at(s, f - .1*(1-u))
                if (not np.isfinite(gap) or gap < min_gap or np.linalg.norm(r - r0) > .008
                        or np.linalg.norm(p - p0) > .001):
                    raise ValueError("몸통 여유 또는 양손 경로 부적합")
        way.append(q.copy())
    if np.linalg.norm(q[15:] - arms) > np.linalg.norm(start[15:] - arms) + 1e-6:
        raise ValueError("저장 자세에 더 가까워지는 경로 없음")
    return way, float(np.linalg.norm(shift))
