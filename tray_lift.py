"""Offline geometry for the two-handed SteadyTray start pose. Distances in metres."""
from dataclasses import dataclass
import cv2
import numpy as np

from kin import ARM, INDEX_TOP, SIGN, UPPER, rot_between

# handle/README.md and cap_pnp/grasp_config.py. Like carry_tray_target in api.py,
# use level axes at the pelvis origin, not the tilted camera or the model floor.
CARRY = np.array([0.3928, 0., 0.0107])
TEST_RISE = 0.025
LEVEL_TARGET_DEG = 1.0  # maximum measured tilt before centering and while holding
# Handle tray dimensions from cap_pnp/carry_config.py. The outer 30 mm is sloped.
FLAT_HALF = np.array([.175, .235]) - .030
BOTTLE_RADIUS = .032  # cap_pnp/task_config.py, use the larger of model and observation
PAYLOAD_SLIP = .012
TAG_TRACKING = .020
PROBES = (0., .0025, .005, .010, .014, .018, TEST_RISE)
FRONT_UP_DEG = 1.5  # ease the index fingers up under the caps during initial take-up
SEAT_RISE = .004  # arm motion before asking the tray to rise
OUTWARD = .002  # per hand, shared by the first two rises after seating
INDEX_GAP = .005  # includes about 1 mm from pitching the curled finger up


class LiftError(RuntimeError):
    pass


def payload_clearance(local, half_width, post_spacing):
    """Distance from a seated bottle to the flat floor boundary and handle bases."""
    if (not np.isfinite([*local, half_width, post_spacing]).all()
            or not 0 < half_width or not .275 <= post_spacing <= .350):
        raise LiftError("병 크기 또는 손잡이 간격 확인 실패")
    radius = max(BOTTLE_RADIUS, half_width)
    rim = float(np.min(FLAT_HALF - np.abs(local))) - radius
    # Include the cap and the offset base in a circle about each measured post.
    post = np.hypot(local[0] + .085, abs(local[1]) - post_spacing/2)
    base = post - (.040 + np.hypot(.024, .014)) - radius
    gap = min(rim, base)
    if gap <= PAYLOAD_SLIP + TAG_TRACKING:
        raise LiftError(f"물체 태그 기준 병과 {'경사 테두리' if rim <= base else '손잡이 받침'} "
                        f"여유 {gap*1000:.1f} mm · 이동 및 추적 여유 {(PAYLOAD_SLIP+TAG_TRACKING)*1000:g} mm 필요")
    return gap


def turn(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def interpolate(start, end, u):
    """Shared tray centre for the IK path and camera checks along that path."""
    delta = end - start
    point = start + u * delta
    if delta[0] < 0:
        # Centre first, then pull in. A straight diagonal can graze the torso.
        point[0] = start[0] + u*u * delta[0]
    return point


def index_edge(side, palm, R):
    return palm + R @ [.030, SIGN[side] * .012, INDEX_TOP - .003]


def check_index_overlap(side, edge, handle):
    offset = edge[:2] - handle["axis"]
    if not (np.linalg.norm(offset) >= .017 and np.linalg.norm(edge[:2] - handle["cap"]) <= .022):
        raise LiftError(f"{side} 검지 옆면이 기둥 위쪽 판 아래에 들어가지 않음")
    return offset


def index_gap(side, palm, R, handle, table_z, tray_yaw):
    """Estimated vertical clearance over the thumb-side edge of the curled index.

    The proximal link is 32 mm long. Approximate its upper side near the
    knuckle bend in the calibrated hand frame, away from the fingertip pad.
    """
    edge = index_edge(side, palm, R)
    offset = check_index_overlap(side, edge, handle)
    # handle/make_post_stl.py: 26 mm cap radius, underside 117 mm at
    # the axis vs. 130 mm top, with a 12 degree outward incline.
    out = -SIGN[side] * turn(tray_yaw)[:2, 1]
    underside = table_z + handle["h_top"] - .013 + (offset @ out) * np.tan(np.radians(12.))
    gap = underside - edge[2]
    if not np.isfinite(gap):
        raise LiftError(f"{side} 검지와 판 사이 간격을 계산할 수 없음")
    return gap


def seat_step(rise, tracking_z, low, tray_rise):
    """Equalize actual index travel, without driving into a stalled wrist.

    Motion since closure is a proxy for take-up, not a contact sensor.
    """
    if not np.isfinite([*rise, *tracking_z, *low, tray_rise]).all():
        raise LiftError("검지 상승량 또는 트레이 상태 확인 실패")
    if (np.max(np.abs(tracking_z)) > .0025 or np.linalg.norm(low) >= 2.5
            or abs(tray_rise) > .004 or min(rise) < -.001):
        return None
    i = int(np.argmin(rise))
    short = min(INDEX_GAP, max(rise)) - rise[i]
    # Never raise the already-high side of a visibly rolling tray.
    if short < .001 or (1 if i == 0 else -1) * low[1] < -.5:
        return None
    return tuple(ARM)[i], min(.002, short)


def tray_pose(handles, ahead, surface_z):
    left, right = (np.asarray(handles[s]["axis"], float) for s in ARM)
    dx, dy = left - right
    yaw = np.arctan2(-dx, dy)
    if not (0.275 <= np.hypot(dx, dy) <= 0.35 and abs(yaw) <= np.radians(15)):
        raise LiftError("들기 전 양쪽 기둥 간격 또는 방향 확인 필요")
    return np.r_[(left + right) / 2, surface_z] + ahead * turn(yaw)[:, 0], yaw


def surface(points, centre, up=(0., 0., 1.)):
    """Height in L and a vector pointing downhill, with magnitude = tilt in degrees."""
    if not 0.95 <= np.linalg.norm(up) <= 1.05 or up[2] <= 0:
        raise LiftError("IMU 중력 방향 측정값이 유효하지 않음")
    d = points.reshape(-1, 3) - centre
    d = d[(np.abs(d) < [0.105, 0.100, 0.045]).all(axis=1)]
    if len(d) < 300:
        raise LiftError("트레이 바닥 깊이점 부족")
    # Robust initial height, then trim residuals. Require support in both axes.
    keep = np.abs(d[:, 2] - np.median(d[:, 2])) < 0.016
    for _ in range(3):
        p = d[keep]
        if len(p) < 300 or np.linalg.eigvalsh(np.cov(p[:, :2].T))[0] < 0.025**2:
            raise LiftError("트레이 바닥이 충분히 보이지 않음")
        x, y, z = np.linalg.lstsq(np.c_[p[:, :2], np.ones(len(p))], p[:, 2], rcond=None)[0]
        keep = np.abs(d[:, 2] - x*d[:, 0] - y*d[:, 1] - z) < 0.006
    if keep.sum() < max(300, 0.55 * len(d)):
        raise LiftError("트레이 바닥 평면 측정 불확실")
    normal = np.array([-x, -y, 1.])
    level = rot_between(np.asarray(up), np.array([0., 0., 1.])) @ normal
    horizontal = np.linalg.norm(level[:2])
    tilt = np.degrees(np.arctan2(horizontal, level[2]))
    return float(centre[2] + z), level[:2] * (tilt / max(horizontal, 1e-12))


def support_step(low, applied_pitch):
    """Use part of the existing 2 degree correction while the hands take the load."""
    # The cap underside slopes up towards the outside. As the hands move apart
    # a forward-low tray can lose support at the index before the next stop.
    if low[0] < 1. or np.linalg.norm(low) >= 2.5 or applied_pitch < 0.:
        return 0.
    return float(np.clip(min(1.5, low[0]) - applied_pitch, 0., .75))


def stalled_front(rise, measured, low, baseline):
    """Early take-up: the centre is rising but the far edge is still on the table."""
    front = measured - .175*np.tan(np.radians(low[0]-baseline[0]))
    # The index fingers move up before the commanded tray height changes.
    return (0. <= rise <= .014 and 2.4 <= np.linalg.norm(low) <= 3.
            and low[0] >= 2. and low[0]-baseline[0] >= .4 and front <= .0005)


def rise_rate(tracking_z, tray_lag, low):
    """Fraction of planned speed. Slow the shared trajectory before lag builds up."""
    if not np.isfinite([*tracking_z, tray_lag, *low]).all():
        raise LiftError("상승 속도 조절에 필요한 높이 또는 기울기 측정 실패")
    # Preserve the exact path and relative hand spacing. The slower wrist
    # sets the pace; never accelerate beyond the collision-checked profile.
    hand_lag = max(0., -min(tracking_z))
    ratio = max((hand_lag - .002) / .004, (tray_lag - .004) / .005,
                (np.linalg.norm(low) - 1.8) / .8)
    return float(np.clip(1. - .75 * ratio, .25, 1.))


def level_step(low, baseline, applied):
    """Signed front/left lift (degrees). Ignore stationary bias and noise."""
    tilt = np.linalg.norm(low)
    if tilt < .7:
        return np.zeros(2)
    # Remove the resting bias per axis. A constant lateral offset must not
    # command roll when only the front drops. Never correct past level.
    sag = np.clip(low - baseline, np.minimum(low, 0.), np.maximum(low, 0.))
    magnitude = np.linalg.norm(sag)
    if magnitude < (.25 if tilt >= 2.4 else .4):
        return np.zeros(2)
    step = min(.75, 1. / magnitude) * sag
    # Limit cumulative pitch and roll. One degree of roll already produces
    # about 6 mm of height difference across the hands.
    return np.clip(applied + step, [-2., -1.], [2., 1.]) - applied


@dataclass
class Leg:
    centre: np.ndarray
    yaw: float
    way: list
    seconds: float
    speed: float
    outward: float = 0.  # incremental travel per hand, never repeat on a correction


def seat_pitch(baseline, previous_sag):
    """Spend part of the original 1.5 degrees before the palms have risen 2 mm."""
    if not np.isfinite(baseline).all():
        raise LiftError("파지 기준 기울기 미확인")
    if baseline[0] < 1.:
        return FRONT_UP_DEG / 2
    return 1.25 if previous_sag else 1.


def remaining_seat(measured, predicted, wrist, low, dz):
    """Shorten travel on a leading index only. These are FK estimates, not force readings."""
    if not np.isfinite([*measured, *predicted, *wrist, *low, dz]).all():
        raise LiftError("검지 받침 중간 측정값 미확인")
    if (np.max(np.abs(wrist)) > .0025 or abs(dz) > .004
            or np.linalg.norm(low) >= 2.4 or min(measured) < -.001):
        raise LiftError("검지 받침 중간 상태 불안정")
    error = np.subtract(measured, predicted)
    if np.max(np.abs(error)) > .0025:
        raise LiftError("검지 받침 중간 높이 추종 오차 초과")
    travel = np.full(2, SEAT_RISE / 2)
    i = int(np.argmax(error))
    # A positive left-low angle means the left side needs support.
    if np.ptp(error) >= .0005 and (1 if i == 0 else -1) * low[1] < .5:
        travel[i] -= min(.00075, np.ptp(error), max(0., error[i]))
    return travel


def seat_half(kin, start, centre, yaw, body_gap, min_gap, pitch):
    if not FRONT_UP_DEG/2 <= pitch <= FRONT_UP_DEG:
        raise LiftError("초기 손목 보정 범위 초과")
    axis = turn(yaw) @ np.radians([0., -pitch, 0.])
    legs, _ = _path(kin, start, centre, yaw, body_gap, min_gap,
                    [(centre, yaw, .012, 0.)], axis, dict.fromkeys(ARM, SEAT_RISE/2))
    return legs[0]


def plan(kin, start, centre, yaw, body_gap, min_gap, *, seated_pitch=0., remaining=None):
    """Ease the palms apart during early take-up, then carry at fixed spacing."""
    goal = kin.RLW @ kin.m.body("pelvis").pos + CARRY
    rise = goal[2] - centre[2]
    if not (0.045 <= rise <= 0.12 and np.linalg.norm(goal[:2] - centre[:2]) <= 0.20):
        raise LiftError(f"들기 범위 밖. 목표까지 {np.round((goal-centre)*1000).tolist()} mm")
    stops = [(centre + [0, 0, h], yaw, .012, OUTWARD / 2 if i in (1, 2) else 0.)
             for i, h in enumerate(PROBES)]
    stops.extend([(centre + [0, 0, rise], yaw, .018, 0.), (goal, 0., .035, 0.)])
    if remaining is None:
        if seated_pitch != 0.:
            raise LiftError("판 받침 잔여 이동량 미확인")
        extra = dict.fromkeys(ARM, SEAT_RISE)
    else:
        if (not FRONT_UP_DEG/2 <= seated_pitch <= FRONT_UP_DEG
                or np.shape(remaining) != (2,)
                or not np.all((np.asarray(remaining) >= SEAT_RISE/2 - .00075)
                              & (np.asarray(remaining) <= SEAT_RISE/2))):
            raise LiftError("판 받침 잔여 보정 범위 초과")
        extra = dict(zip(ARM, remaining))
    axis = turn(yaw) @ np.radians([0., -(FRONT_UP_DEG - seated_pitch), 0.])
    # First close the index-to-cap gap without expecting tray motion. Carry
    # this hand offset through the lift and unwind it last on the way down.
    return _path(kin, start, centre, yaw, body_gap, min_gap, stops, axis, extra)


def seat_one(kin, start, leg, remaining, body_gap, min_gap, side, dz):
    """Keep the other arm fixed during take-up, then carry both grasps together."""
    if side not in ARM or not 0 < dz <= .002:
        raise LiftError("한쪽 검지 상승 범위 초과")
    stops = [(leg.centre, leg.yaw, .004, 0.)]
    stops.extend((l.centre, l.yaw, l.speed, l.outward) for l in remaining)
    return _path(kin, start, leg.centre, leg.yaw, body_gap, min_gap, stops, extra_z={side: dz})


def relevel(kin, start, leg, remaining, body_gap, min_gap, lift_deg):
    """Check a correction and the entire remaining path before moving either arm."""
    stops = [(leg.centre, leg.yaw, .008, 0.)]
    stops.extend((l.centre, l.yaw, l.speed, l.outward) for l in remaining)
    # Positive front lift is negative rotation about the tray's left axis.
    axis = turn(leg.yaw) @ np.radians([lift_deg[1], -lift_deg[0], 0.])
    return _path(kin, start, leg.centre, leg.yaw, body_gap, min_gap, stops, axis)


def rise_step(low, baseline, applied, outward):
    """Correct mild sag as both hands rise. Keep the lower hand moving faster."""
    step = level_step(low, baseline, applied)
    # A sign change from -0.3 to +0.4 degrees would otherwise create
    # about 2 mm of differential lift during a 2.5 mm rise.
    if abs(low[1]) < .5:
        step[1] = 0.
    if outward and step[0] >= 0:
        step[0] = max(step[0], support_step(low, applied[0]))
    # At 350 mm spacing, 0.35 degrees adds about 1.1 mm at one hand.
    # Even on the shortest 2.5 mm rise, both hands still go up.
    return np.clip(step, [-.75, -.35], [.75, .35])


def support_rise(kin, start, previous, remaining, body_gap, min_gap, lift_deg):
    """Apply pitch and roll during the next upward segment, once."""
    if (not remaining or remaining[0].centre[2] <= previous.centre[2]
            or not np.all(np.abs(lift_deg) <= [.75, .35])):
        raise LiftError("상승 중 수평 보정 범위 초과")
    stops = [(l.centre, l.yaw, l.speed, l.outward) for l in remaining]
    axis = turn(previous.yaw) @ np.radians([lift_deg[1], -lift_deg[0], 0.])
    return _path(kin, start, previous.centre, previous.yaw, body_gap, min_gap, stops, axis)


def _path(kin, start, centre, yaw, body_gap, min_gap, stops, axis=None, extra_z=None):
    q = start.copy()
    extra_z = extra_z or {}
    palms = {s: kin.palm(s, q) for s in ARM}
    pivot = np.mean([p for p, _ in palms.values()], axis=0)
    gap = np.inf
    legs = []
    prev, angle = centre, yaw
    spread = 0.
    for end, a, speed, outward in stops:
        # Upper bound on either hand's travel, including rotation.
        delta = end - prev
        length = np.linalg.norm(delta) + 0.25 * abs(a - angle) + outward
        if not legs:
            length += max(extra_z.values(), default=0.)
            if axis is not None:
                length += .25 * np.linalg.norm(axis)
        count = max(2, int(np.ceil((length + abs(delta[0])) / 0.006)))
        way = []
        for j in range(1, count + 1):
            before = q
            u = j / count
            heading = angle + u*(a - angle)
            rot = turn(heading - yaw)
            lateral = turn(heading)[:, 1]
            point = interpolate(prev, end, u)
            # Rotate about the grasp midpoint without pulling the tray toward
            # the robot. Keep the correction in the tray frame through yaw.
            adjust = np.eye(3)
            t = 1. if legs else u
            if axis is not None:
                adjust = cv2.Rodrigues(t * axis)[0]
            for s, (p, R) in palms.items():
                target = point + rot @ (pivot - centre + adjust @ (p - pivot))
                target -= SIGN[s] * (spread + u*outward) * lateral
                target[2] += t * extra_z.get(s, 0.)
                q, ep, er = kin.ik(s, target, rot @ adjust @ R, q)
                if not np.isfinite(q).all() or ep > 0.0015 or er > 0.012:
                    raise LiftError(f"{s} 들기 IK 오차 {ep*1000:.1f} mm, {np.degrees(er):.1f} deg")
            if np.max(np.abs(q[UPPER] - before[UPPER])) > 0.10:
                raise LiftError("들기 중 관절 경유점 간격 과대")
            for sample in (before, (before + q) / 2, q):
                gap = min(gap, *(body_gap(sample, s) for s in ARM))
            if gap < min_gap:
                raise LiftError(f"들기 중 손목과 몸통 여유 부족 ({gap*100:.1f} cm)")
            way.append(q)
        legs.append(Leg(end, a, way, max(1., length / speed), speed, outward))
        spread += outward
        prev, angle = end, a
    return legs, gap
