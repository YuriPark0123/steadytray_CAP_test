"""Feedback for the simulated right-hand can grasp. No commands to physical hardware."""
import numpy as np

import grasp_config as G
from grasp_monitor import GraspMonitor

# Actuator zero is thumb opposition. Only the remaining five joints flex.
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MAX_ADJUSTMENTS = 4
FLEX_STEP = 0.07  # rad per correction


def stable_touch(api, settle):
    """Require the same contacts in three samples over the last 80 ms."""
    api.wait(settle - 0.08)
    stable = set(FINGERS)
    for i in range(3):
        if i:
            api.wait(0.04)
        tactile = api.robot.tactile()
        stable.intersection_update(f for f in FINGERS if tactile[f])
    return stable


def adjustment(current, limits, touching, newly_touched):
    """Return a bounded target, keeping thumb opposition and established contacts fixed."""
    target = current.copy()
    for i, finger in enumerate(FINGERS, 1):
        if finger not in touching or finger in newly_touched:
            # Apply a small preload once on first contact, then hold that finger.
            step = 0.04 if finger in newly_touched else FLEX_STEP
            cap = min(limits[i], G.SQUEEZE[i] + 0.12)
            target[i] = max(current[i], min(cap, current[i] + step))
    return target


def close_and_check(api, attempt):
    r = api.robot
    monitor = GraspMonitor(r.m.actuator_ctrlrange[r.act_hand, 1])
    r.grasp_monitor = monitor
    try:
        api.set_hand("wrap")
        api.set_hand("squeeze")
        seen = set()
        for step in range(MAX_ADJUSTMENTS + 1):
            touched = stable_touch(api, 0.2 if not step else 0.12)
            evidence = monitor.report()
            # The detector latches past stalls. Check current contact and tracking
            # error as well so a transient stall cannot authorize the lift.
            lag = r.hand_des - r.d.actuator_length[r.act_hand]
            supported = [f for i, f in enumerate(FINGERS, 1) if f in touched and lag[i] >= 0.02]
            ok = evidence["verdict"] == "FORMED" and "thumb" in supported and len(supported) >= 3
            api._log("grasp_support", dict(attempt=attempt, step=step),
                     dict(**evidence, touch=sorted(touched), supported=supported, accepted=ok))
            if ok:
                return True
            if not touched or step == MAX_ADJUSTMENTS:
                return False
            new_contacts = touched - seen if step else set()
            seen.update(touched)
            target = adjustment(r.hand_des, monitor.limit, touched, new_contacts)
            if np.array_equal(target, r.hand_des):
                return False
            delta = {f: round(float(target[i] - r.hand_des[i]), 4)
                     for i, f in enumerate(FINGERS, 1) if target[i] > r.hand_des[i]}
            api._log("adjust_grasp", dict(attempt=attempt, step=step + 1), dict(delta_rad=delta))
            r.set_hand(target, duration=0.12)
    finally:
        r.grasp_monitor = None


def pick_can(api):
    """Retry from a fresh observation only while the can is still on the table."""
    if api.robot.mode != "cap" or api.holding:
        api.fail("pick_can requires an empty hand before walking")
    for attempt in (1, 2):
        api.go_ready()
        can = api.approach("can")
        if can["tilt_deg"] > 15:
            api.fail("can tilted")
        grip = api.plan_side_grasp(can)
        from field_pick import approach_open, retry_target
        api.set_hand("open")
        if attempt == 2 and api.thumb_blocked:
            grip = retry_target(api, grip)
        if not approach_open(api, grip):
            if attempt == 2:
                api.fail("early contact twice")
            api._log("retry_grasp", attempt, "early contact")
            continue
        api.set_hand("pre_grasp")
        if close_and_check(api, attempt):
            break
        # Unhook the thumb before retracting the other fingers and the palm.
        target = api.robot.hand_des.copy()
        target[1] = 0.
        api.robot.set_hand(target, duration=0.4)
        api.set_hand("pre_grasp")
        if not api.move_palm(grip.pregrasp, duration=1.0):
            api.fail("could not retreat after failed grasp")
        api.set_hand("open")
        if attempt == 2:
            api.fail("no stable can grasp after two attempts")
        api._log("retry_grasp", attempt, "redetect can")

    if not api.move_palm(grip.lift, duration=1.2):
        api.fail("could not lift can")
    touched = stable_touch(api, 0.3)
    seen = api.detect("can")
    rise = None if seen is None else float(seen["pos"][2] - can["pos"][2])
    ok = "thumb" in touched and len(touched) >= 3 and (rise is None or rise >= 0.05)
    api._log("verify_lift", attempt, dict(touch=sorted(touched), rise_m=rise, accepted=ok))
    if not ok:
        api.fail("can did not follow the lift or contact was lost")
    api._register_from_detection("can", seen)
    return True
