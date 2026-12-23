"""Read only projected signals. Do not import legacy controllers or evaluator data."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from contract_profiles import (CENTER_ERROR_MM, FINGER_WARN_DEG, FRESH_MS, STOP_MM,
                               TILT_DEG, VIEW_WARN_MM, WINDOW_MS, check_outcome)
from registry_design import registry
from resilience import inspect
from robobridge_x.harness.orchestrator import Orchestrator

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
# Design parameters for retrospective comparisons, not calibrated sensor limits.
SETTLE_SAMPLES = 25
ENTRY_MS = 8350


def score_fingers(rows):
    """Largest median opening of middle/ring/pinky on one side, degrees/100 ms."""
    if len(rows) < 6 or rows[-1]['t'] - rows[-6]['t'] != WINDOW_MS:
        return None, None
    start, end = (np.array(r["fingers_deg"]).reshape(2, 6)[:, 3:] for r in (rows[-6], rows[-1]))
    opening = np.median(start-end, axis=1)
    thumb = np.array(rows[-1]["fingers_deg"])[::6]-np.array(rows[-6]["fingers_deg"])[::6]
    # Exploratory second cue: the same hand closes its thumb as the fingers open.
    paired = np.minimum(opening, thumb)
    return round(float(opening.max()), 4), round(float(paired.max()), 4)


def settle(rows):
    if len(rows) < SETTLE_SAMPLES or rows[-1]["t"]-rows[-SETTLE_SAMPLES]["t"] != 480:
        return {}
    w = rows[-SETTLE_SAMPLES:]
    spread = float(np.ptp([r["feet_diff_mm"] for r in w], axis=0).max())
    width = float(np.ptp([r["base_rel_feet_mm"] for r in w], axis=0).max())
    return dict(foot_change=round(spread, 3), sway=round(width, 3),
                settling="unknown" if spread > 2 else ("review" if width > STOP_MM else "quiet"))


def gate(engine, now, signals, measures, active=()):
    ev = inspect(engine, now, signals, active)
    hints = []
    for name, axis, threshold, unit, source in (
        ("opening", "temporal", FINGER_WARN_DEG, "deg/100ms", "finger joint projection"),
        ("paired", "temporal", FINGER_WARN_DEG, "deg/100ms", "finger and thumb projection"),
        ("motion", "spatial", VIEW_WARN_MM, "mm", "reconstructed RGB-D and wrist FK"),
        ("sway", "temporal", STOP_MM, "mm", "ankle midpoint and orientation projection"),
    ):
        if name not in measures:
            continue
        status = "degraded" if measures[name] > threshold else "observed"
        if name == "sway" and measures["settling"] == "unknown":
            status = "unknown"
        ev.add("steadytray", axis, name, measures[name], unit, status, source, required=False)
        hints.append(ev.rows[-1])
    outcome = {}
    for key in engine.registry.items:
        rows = ev.blocked(key)
        outcome[key] = {state: [x["predicate"] for x in rows if x["status"] == state]
                        for state in ("fail", "unknown")}
    return outcome, hints


def decisions(engine, now, reason, target, signals, measures, running=False):
    entry, hints = gate(engine, now, signals, measures)
    allowed = [key for key, blocked in entry.items() if not any(blocked.values())]
    if allowed == ["observe"]:
        decision = "observe"
    elif not allowed:
        decision = "abstain"
    else:
        decision = "needs_selection"
    result = dict(ms=now, reason=reason, target=target, signals=signals, measurements=measures,
                  eligible=allowed, choice=decision, blocked=entry, advisory=hints)
    # A scheduled boundary asks for evidence. It never creates a completion signal.
    producer = {"before_load": "seat_hands", "transfer": "take_load",
                "check_stop": "steadytray"}.get(reason)
    if producer:
        review = check_outcome(engine.registry.items[producer], signals, now)
        result["outcome_review"] = dict(candidate=producer, **review)
    if running:
        result["continuation"] = gate(engine, now, signals, measures, ("steadytray",))[0]["steadytray"]
    return result


def replay(source, views, *, augmented, registry_factory=registry):
    """Causal shadow evaluation. Schedules supply review times, never evidence of success."""
    engine = Orchestrator(SimpleNamespace(steps=0), None, registry=registry_factory(),
                          description="Offline inspection only")
    start = source["start_entry"]
    zero = start + ENTRY_MS if start is not None else None
    reviews = {}  # ms -> (event label, candidate to audit)
    if zero is not None:
        reviews[start] = ("after_alignment", "seat_hands")
        for offset, label, key in [(0, "before_load", "take_load"), (2650, "transfer", "steadytray"),
                                   (4000, "before_walk", "steadytray"), (7000, "stop_request", "steadytray"),
                                   (10000, "check_stop", "steadytray")]:
            reviews[zero+offset] = (label, key)
    by_time = {}
    for item in source["events"]:
        by_time.setdefault(item["at"], []).append(item)
    by_time.setdefault(0, [])
    samples = {item["t"]: item for item in source["samples"]}
    # A projection stops at the last available sample, even if later rendering is possible.
    end = max(samples)
    camera = {r["available"]: r for r in views} if augmented else {}
    timeline = sorted(set(by_time) | set(samples) | set(camera) | set(reviews))
    observations, checks, series = [], [], []
    latest, anchor = None, []
    last_ik = last_frame = last_seen = tray_seen = None
    first_warn = first_slip = first_pair = False
    max_delta = max_motion = None
    for now in timeline:
        if now > end:
            break
        phase = None if zero is None else now-zero
        reason, target = reviews.get(now, ("initial", "pick_bottle") if now == 0 else (None, None))
        if now in by_time:
            for e in by_time[now]:
                if e["event"] == "detect":
                    last_frame = e["captured"]
                    if e['target'] == "can":
                        last_ik = None
                        if e["detected"] and last_seen is None:
                            reason, target = "first_bottle", "pick_bottle"
                        last_seen = e
                    else:
                        tray_seen = e
                        reason, target = "tray_view", "place_bottle"
                    if not e["detected"]:
                        reason, target = "not_visible", "observe"
                elif e["event"] == "plan_side_grasp":
                    last_ik = e["ik_m"]
                elif e["event"] == "view_search":
                    reason, target = "search_request", "align_empty"
                elif e["event"] == "set_hand" and e["posture"] == "squeeze":
                    reason, target = "grasp_command", "place_bottle"
                elif e["event"] == "release_object":
                    reason, target = "release_command", "seat_hands"
        if now in camera:
            frame = camera[now]
            if frame["captured"] > now or frame["available"] != frame["captured"]+source["lag_ms"]:
                raise ValueError("bad camera clock")
            if latest is None or frame["captured"] > latest["captured"]:
                latest = frame
                last_frame = max(frame["captured"], last_frame if last_frame is not None else -1)
                if zero is not None and frame["captured"] >= zero+2400 and frame["tray"]:
                    hands = np.asarray(frame["hands_mm"])
                    if len(anchor) < 3:
                        anchor.append(hands)
                    if len(anchor) == 3:
                        motion = round(float(np.linalg.norm(hands-np.median(anchor, axis=0), axis=1).max()), 3)
                        latest = dict(frame, motion=motion)
                        max_motion = motion if max_motion is None else max(motion, max_motion)
                        if motion > VIEW_WARN_MM and not first_slip:
                            reason, target = "relative_warning", "steadytray"
                            first_slip = True
        if now in samples:
            observations.append(samples[now])
            observations = observations[-SETTLE_SAMPLES:]
        measures = {}
        if phase is not None and phase >= 4000 and now in samples:
            delta, paired = score_fingers(observations)
            if delta is not None:
                measures["opening"] = delta
                measures["paired"] = paired
                max_delta = delta if max_delta is None else max(max_delta, delta)
                if delta > FINGER_WARN_DEG and not first_warn:
                    first_warn = True
                    reason, target = "finger_warning", "steadytray"
                if paired > FINGER_WARN_DEG and not first_pair:
                    first_pair = True
                    if not reason:
                        reason, target = "paired_warning", "steadytray"
            if phase >= 7500:
                measures.update(settle(observations))
        if not reason and (phase is None or phase < 2400):
            continue
        signals = {}
        if last_frame is not None and 0 <= now-last_frame <= FRESH_MS:
            signals["sensor_online"] = True
        if last_seen is not None and 0 <= now-last_seen["captured"] <= FRESH_MS:
            signals["bottle_localized"] = last_seen["detected"]
            if last_ik is not None:
                measures["ik_mm"] = round(last_ik * 1000, 2)
        if tray_seen is not None and 0 <= now-tray_seen["captured"] <= FRESH_MS:
            signals["tray_localized"] = tray_seen["detected"]
        if latest is not None and now-latest["captured"] <= FRESH_MS:
            # Paired image measurements only. Never mix detections from different frames.
            f = latest
            measures["image_age_ms"] = now-f["captured"]
            if tray_seen is None or tray_seen["captured"] < f["captured"]:
                signals["tray_localized"] = f["tray"]
            if last_seen is None or last_seen["captured"] < f["captured"]:
                signals["bottle_localized"] = f["can"]
            if f["can"] and f["tray"] and signals["tray_localized"] and signals["bottle_localized"]:
                measures.update(center=round(f["center_mm"], 2), height=round(f["height_mm"], 2),
                                tray_deg=round(f["tray_deg"], 2), bottle_deg=round(f["bottle_deg"], 2))
                signals["center_error"] = dict(value=f["center_mm"], error=CENTER_ERROR_MM,
                                               unit="mm", step=f["captured"], valid_until=f["captured"]+FRESH_MS)
                # Tilt and centered projection alone do not establish support.
                if abs(f["height_mm"]-75) < 10:
                    signals["bottle_upright"] = f["bottle_deg"] <= TILT_DEG
                if f["tray_deg"] > TILT_DEG:
                    signals["tray_stable"] = False
            if "motion" in f:
                measures["motion"] = f["motion"]
        if signals.get("tray_localized") or signals.get("bottle_localized"):
            signals["target_localized"] = True
        if now in samples or now in camera:
            if phase is not None and phase >= 2400:
                series.append(dict(ms=now, **measures))
        if reason:
            checks.append(decisions(engine, now, reason, target, signals, measures,
                                    running=phase is not None and phase >= 3650))
    return dict(checks=checks, series=series, zero=zero, max_opening=max_delta, max_motion=max_motion)


def load(key):
    return (json.loads((DATA / "sensors" / (key+".json")).read_text()),
            json.loads((DATA / (key+".json")).read_text()))
