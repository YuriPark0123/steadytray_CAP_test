"""Inject faults into synthetic evidence, never into a robot. One independent episode per row."""
import csv
from pathlib import Path

from resilience import Supervisor

HERE = Path(__file__).resolve().parent
# Faults are expressed as observations, not private labels from physics.
CASES = {
    "lost_target": ("pick_bottle", False, {"bottle_localized": False}, "reselect"),
    "blocked_thumb": ("pick_bottle", True, {"thumb_clear": False}, "reselect"),
    "knee_path": ("align_empty", True, {"swept_path_clear": False}, "reselect"),
    "failed_grasp": ("place_bottle", False, {"grasp_verified": False}, "reselect"),
    "tray_occluded": ("place_bottle", False, {"tray_localized": None}, "reselect"),
    "loose_pedestal": ("seat_hands", True, {"pedestal_support": False}, "reselect"),
    "off_center": ("seat_hands", False, {"center_error": 18}, "reselect"),
    "margin_missing": ("steadytray", False, {"transfer_margin_ok": None}, "reselect"),
    "route_closed": ("steadytray", True, {"route_valid": False}, "reselect"),
    "stale_frame": ("steadytray", True, {"state_fresh": None}, "reselect"),
    "uncertain_center": ("steadytray", True, {"center_error": 15}, "reselect"),
    "support_lost": ("steadytray", True, {"both_supported": False}, "review_required"),
    "left_conflict": ("steadytray", True, {"left_supported": False}, "review_required"),
    "right_conflict": ("steadytray", True, {"right_supported": False}, "review_required"),
    "both_claimed": ("steadytray", True, {"pedestal_support": True}, "review_required"),
    "slip": ("steadytray", True, {"relative_motion_ok": False}, "review_required"),
    "wrong_way": ("steadytray", True, {"direction_ok": False}, "review_required"),
    "bottle_displaced": ("steadytray", True, {"center_error": 19}, "review_required"),
    "release_conflict": ("steadytray", True, {"hands_free": True}, "review_required"),
    "combined": ("steadytray", True, {"route_valid": False, "balance_ok": False}, "review_required"),
    "lift_support": ("take_load", True, {"support_envelope_ok": False}, "review_required"),
}


def sample(guard, now, candidate="steadytray", active=True, patch=None, capture=None, **identity):
    item = guard.engine.registry.items[candidate].contract
    state = {r if isinstance(r, str) else r["signal"]: True for r in (*item.entry, *item.maintain)}
    state["sensor_online"] = True
    if "center_error" in state:
        state["center_error"] = 8
    state.update(patch or {})
    if type(state.get("center_error")) in (int, float):
        state["center_error"] = dict(value=state["center_error"], error=2, unit="mm",
                                     step=now, valid_until=now+100)
    return guard.update(now, now if capture is None else capture, state,
                        candidate=candidate, active=active, **identity)


def sweep():
    for name, (key, active, fault, expected) in CASES.items():
        guard = Supervisor()
        def frame(now, patch=None):
            return sample(guard, now, key, active, patch)
        first = frame(0)
        pending = guard.propose()
        bad = frame(20, fault)
        after = [frame(t) for t in (40, 60, 80)]
        rejected = not guard.accept(pending)
        new = guard.propose()
        frame(100)
        fresh = guard.accept(new)
        passed = (first.status == "eligible" and pending is not None and rejected and
                  all(set(v.options) <= {"observe"} for v in [bad, *after[:2]]) and
                  after[-1].status == expected and fresh == (expected == "reselect"))
        yield dict(fault=name, candidate=key, veto=bad.status, reasons=" ".join(bad.reasons),
                   after_three=after[-1].status, old_rejected=rejected, new_accepted=fresh, passed=passed)


if __name__ == "__main__":
    rows = list(sweep())
    dest = HERE/'report'/'faults.csv'
    dest.parent.mkdir(exist_ok=True)
    with dest.open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "synthetic episodes", sum(r["new_accepted"] for r in rows), "new proposals accepted")
    if any(not r['passed'] for r in rows):
        raise SystemExit([r for r in rows if not r['passed']])
