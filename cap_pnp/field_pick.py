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


def _astra_loop(api, plan, can, stage, rounds, lo, hi, near_backoff):
    """Closed loop: aim the head (hand held still) -> photo -> Astra -> bounded move -> repeat.
    Returns True on proceed, False on abort or when the rounds run out. The palm never goes below the desk floor;
    cumulative offsets stay within [lo, hi] (metres, robot frame)."""
    import os
    import astra_vision
    out = os.environ.get("CAP_SNAP") or os.path.join(os.path.dirname(__file__), "results", "astra_vision")
    total = np.zeros(3); floor = _desk_floor(can)
    k0 = getattr(api, "_astra_round", 0)
    for k in range(1, rounds + 1):
        api._astra_round = k0 + k
        astra_vision.aim(api, can)
        decision, d, reply = astra_vision.review(api, plan, can, k0 + k, out, stage=stage)
        if decision == "proceed":
            return True
        if decision == "abort":
            return False
        if decision == "look":
            astra_vision.look(api, float(reply.get("look_yaw_deg") or 0))
            continue
        d = np.clip(total + d, lo, hi) - total
        d[2] = max(d[2], floor - plan.grasp.pos[2])
        if not np.any(np.abs(d) > 1e-4):
            api._log("astra_limit", stage, dict(total_mm=np.round(total * 1000, 1).tolist(), floor=round(floor, 3)))
            continue
        total += d
        plan.grasp.pos = plan.grasp.pos + d
        plan.lift.pos = plan.lift.pos + d
        target = Pose(plan.grasp.pos - plan.grasp.R[:, 0] * near_backoff, plan.grasp.R)
        if not api.move_palm(target, 1.0):
            err = float(getattr(api.robot, "last_palm_err", None) is not None and np.linalg.norm(api.robot.last_palm_err))
            api._log("astra_move_missed", stage, dict(err_mm=round(1000 * err, 1)))
            if err > 0.03:                              # far off: back off and re-detect instead of pressing on
                return False                            # small misses: the next photo shows the real hand
    api._log("astra_rounds_exhausted", stage, rounds)
    return False


def _astra_vision_check(api, plan, can):
    """CAP_ASTRA_VISION: 4 cm before contact. CAP_ASTRA_ROUNDS (default 6) looks, cumulative +-80 mm."""
    import os
    return _astra_loop(api, plan, can, "near", int(os.environ.get("CAP_ASTRA_ROUNDS", "6")),
                       [-0.08] * 3, [0.08] * 3, 0.04)


def _desk_floor(can):
    """Lowest allowed MODEL palm height: can bottom (desk) + CAP_DESK_CLEAR (default 3 cm)."""
    import os
    return float(can["pos"][2]) - float(can.get("height", 0.155)) / 2 + float(os.environ.get("CAP_DESK_CLEAR", "0.03"))


def _astra_preclose_check(api, plan, can):
    """CAP_ASTRA_VISION: hand open around the can, before closing (run 6 closed on the tag paper).
    Up to 4 looks; cumulative z -50..+10 mm, x/y +-15 mm; never below the desk floor."""
    return _astra_loop(api, plan, can, "preclose", 4, [-0.015, -0.015, -0.05], [0.015, 0.015, 0.01], 0.0)


def approach_open(api, plan, can=None):
    """Interrupt before issuing another waypoint. Reverse only the segment actually entered."""
    import os
    r = api.robot
    api.thumb_blocked = False
    phases = [("pregrasp", plan.pregrasp, 1.5)]
    vision = bool(os.environ.get("CAP_ASTRA_VISION")) and can is not None
    if vision:
        phases.append(("near", Pose(plan.grasp.pos - plan.grasp.R[:, 0] * 0.04, plan.grasp.R), 1.0))
    phases.append(("reach", plan.grasp, 1.2))
    for phase, target, duration in phases:
        if phase == "reach":
            if vision and not _astra_vision_check(api, plan, can):
                api._log("astra_back_off", None, None)       # back to the pregrasp pose; the caller re-detects
                api.move_palm(plan.pregrasp, 1.0)
                return False
            target = plan.grasp
        start = Pose(*r.palm_pose(r.q_des))

        def guard():
            t = time.monotonic()
            touch = r.tactile()
            if time.monotonic()-t > .10:
                api.fail("touch response older than 100 ms")
            if touch["thumb"] or (phase in ("pregrasp", "near") and any(touch.values())):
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
    attempts = max(2, int(__import__("os").environ.get("CAP_PICK_ATTEMPTS", "2")))
    for attempt in range(1, attempts + 1):
        if hasattr(r, "kin") and hasattr(r, "home_q"):
            r.kin.home_q = r.home_q.copy()          # undo Astra gaze turns: each attempt starts from the look posture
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
        reached = approach_open(api, plan, can)
        if reached and (__import__("os").environ.get("CAP_ASTRA_VISION") and can is not None
                        and not _astra_preclose_check(api, plan, can)):
            api._log("astra_back_off", "preclose", None)
            api.move_palm(Pose(plan.grasp.pos - plan.grasp.R[:, 0] * 0.05, plan.grasp.R), 1.0)
            api.move_palm(plan.pregrasp, 1.0)
            reached = False
        if reached:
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
        if attempt < attempts:
            api._log("retry_grasp", attempt, "redetect")
    api.fail(f"could not grasp after {attempts} attempts")
