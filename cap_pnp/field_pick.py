"""Guarded single-arm CaP operations shared with the offline RGB-D replay."""
import time
import numpy as np

from api import MIN_DESK_CLEAR, Pose, GraspPlan
from grasp_feedback import FINGERS, adjustment, stable_touch, MAX_ADJUSTMENTS
from perception import measure_support_edge
import task_config as C


class EarlyContact(Exception):
    pass


def recover_view(api):
    """Use two consistent RGB-D observations of the tray and desk, never dead reckoning."""
    r = api.robot
    for attempt in range(3):
        if api.holding or api.held or any(r.tactile().values()):
            api.fail("search requires an empty hand")
        landmarks = []
        for _ in range(2):
            tray = api.detect("tray")
            if tray is None or not np.isfinite(tray["pos"]).all():
                api.fail("search needs a visible tray")
            frame = r.camera_frame()
            if hasattr(api, "_pitch"):
                from perception import apply_pitch
                frame = apply_pitch(frame, api._pitch)
            if frame.depth is None:
                api.fail("no depth for search")
            z = float(tray["surface_z"]) - 2*C.TRAY["half"][2]
            edge = measure_support_edge(frame, np.array([0., 0., z]), np.array([0., 0., 1.]))
            x = edge["edge_x"]
            if not edge["edge_visible"] or x is None or not np.isfinite([x, z]).all():
                api.fail("desk edge not visible for search")
            landmarks.append([*tray["pos"][:2], x, z])
        if np.max(np.ptp(landmarks, axis=0)) > .015:
            api.fail("inconsistent search observations")
        x, y, edge, z = np.mean(landmarks, axis=0)
        api.desk_edge, api.desk_z = edge-.015, z
        if api.desk_edge < MIN_DESK_CLEAR:
            api.fail("too close to desk for search")
        dy = y-C.TRAY_XY[1]
        if abs(dy) >= .035:
            dx, dy = 0., float(np.clip(dy, -.08, .08))
        elif x-C.TRAY_XY[0] > .12 and api.desk_edge > MIN_DESK_CLEAR+.10:
            dx, dy = .08, 0.
        else:
            api.fail("no reliable search direction")
        if any(r.tactile().values()):
            api.fail("contact before search")
        api._log("view_search", attempt, dict(dx=dx, dy=dy))
        api.walk(dx, dy)
        if any(r.tactile().values()):
            api.fail("contact after search")
        first = api.detect("can")
        if first is None:
            continue
        r.step(.08)
        second = api.detect("can")
        if second is None or not np.linalg.norm(first["pos"]-second["pos"]) <= .01:
            api.fail("inconsistent can after search")
        api._log("view_recovered", attempt, dict(epoch=api.epoch))
        return second
    api.fail("can still missing after bounded search")


def approach_open(api, plan):
    """Interrupt before issuing another waypoint. Reverse only the segment actually entered."""
    r = api.robot
    api.thumb_blocked = False
    for phase, target, duration in (("pregrasp", plan.pregrasp, 1.5), ("reach", plan.grasp, 1.2)):
        start = Pose(*r.palm_pose(r.q_des))

        def guard():
            t = time.monotonic()
            touch = r.tactile()
            if time.monotonic()-t > .10:
                api.fail("touch response older than 100 ms")
            if touch["thumb"] or (phase == "pregrasp" and any(touch.values())):
                api.thumb_blocked = phase == "reach" and bool(touch["thumb"])
                api._log("early_contact", phase, sorted(f for f in touch if touch[f]))
                raise EarlyContact

        try:
            if not api.move_palm(target, duration, guard=guard):
                api.fail("missed guarded approach pose")
        except EarlyContact:
            if not api.move_palm(start, duration) or any(r.tactile().values()):
                api.fail("could not clear early contact")
            return False
    return True


def close_supported(api, attempt):
    """Only close unsupported fingers; an optional position monitor can veto support."""
    r = api.robot
    api.set_hand("wrap")
    api.set_hand("squeeze")
    for step in range(MAX_ADJUSTMENTS+1):
        touched = stable_touch(api, .2 if not step else .12)
        supported = set(touched)
        if getattr(api, "check_position", False):
            measured = r.hand.get_positions()
            supported = {f for i, f in enumerate(FINGERS, 1)
                         if f in touched and r.hand_des[i]-measured[i] >= .02}
        ok = "thumb" in supported and len(supported) >= 3
        api._log("grip_check", attempt, dict(step=step, touch=sorted(touched),
                                            supported=sorted(supported), accepted=ok))
        if ok or not touched or step == MAX_ADJUSTMENTS:
            return ok
        limits = r.hand.SIM_MAX if hasattr(r, "hand") else r.m.actuator_ctrlrange[r.act_hand, 1]
        q = adjustment(r.hand_des, limits, touched, set())
        if np.array_equal(q, r.hand_des):
            return False
        api._log("adjust_grasp", attempt, dict(delta_rad=(q-r.hand_des).round(3).tolist()))
        r.set_hand(q, duration=.12)
    return False


def verify_lift(api, can, attempt):
    r = api.robot
    touched = stable_touch(api, .30)
    if "thumb" not in touched or len(touched) < 3:
        api.fail("lost grasp after lift")
    for attempt_view in range(3):
        if attempt_view:
            # The cap is often clipped by the right image edge. Move towards
            # optical centre at lift height only, preserving wrist orientation.
            p, R = r.palm_pose(r.q_des)
            dy = min(.055, -.10-p[1])
            if dy < .01 or not api.is_grasped():
                api.fail("cannot recover held can view")
            api._log("held_view", attempt_view, dict(dy=dy))
            if not api.move_palm(Pose(p+[0, dy, 0], R), .8):
                api.fail("cannot reach held can view")
        seen = api.detect("can")
        if seen is not None:
            break
        r.step(.06)
    if seen is None:
        api.fail("cannot verify held can pose")
    rise = float(seen["pos"][2]-can["pos"][2])
    offset = np.linalg.norm(seen["pos"]-r.palm_pose()[0])
    ok = (.05 <= rise <= .16 and offset < .09 and 0 <= seen["tilt_deg"] < 40
          and np.isfinite(seen["axis"]).all() and api.is_grasped())
    api._log("verify_lift", attempt, dict(rise_m=rise, accepted=bool(ok)))
    if not ok:
        api.fail("unverified lift or pose")
    api._register_from_detection("can", seen)


def retry_target(api, plan):
    """A thumb block indicates that the can is near the wrist end of the grasp."""
    delta = -.010 * plan.grasp.R[:, 2]
    poses = [Pose(p.pos+delta, p.R) for p in (plan.pregrasp, plan.grasp, plan.lift)]
    q = api.robot.q_des
    for target in poses:
        q, ep, er = api.robot.ik(target.pos, target.R, q0=q, iters=300)
        if not ep + .05*er < .01:
            api.fail("retry target unreachable")
    api._log("thumb_clearance", None, dict(delta_mm=(delta*1000).round(2).tolist()))
    return GraspPlan(*poses, plan.approach_deg, plan.ik_err)


def guarded_pick(api):
    if api.holding or api.held:
        api.fail("cannot pick while holding")
    r = api.robot
    for attempt in (1, 2):
        api.go_ready()
        can, plan = api.approach("can", with_plan=True)
        api.set_hand("open")
        if hasattr(r, "hand") and r.hand.sdk is not None:
            current = r.hand.get_positions()
            if not np.isfinite(current).all() or np.max(np.abs(current[:2])) > .12:
                api.fail("thumb did not open before approach")
        plan = api.refresh_grasp(can, plan)
        if attempt == 2 and api.thumb_blocked:
            plan = retry_target(api, plan)
        if approach_open(api, plan):
            api.set_hand("pre_grasp")
            if close_supported(api, attempt):
                if not api.move_palm(plan.lift, 1.2):
                    api.fail("lift target not reached")
                verify_lift(api, can, attempt)
                return True
            q = r.hand_des.copy()
            q[1] = 0.
            r.set_hand(q, .4)
            api.set_hand("pre_grasp")
            if not api.move_palm(plan.pregrasp, 1.0):
                api.fail("failed to retreat after missed grasp")
            api.set_hand("open")
        if any(r.tactile().values()):
            api.fail("contact persists after retreat")
        if attempt == 1:
            api._log("retry_grasp", attempt, "redetect")
    api.fail("could not grasp after two attempts")
