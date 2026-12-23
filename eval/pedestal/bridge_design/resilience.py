"""Read-only, stateful candidate review. Never dispatch or release the active controller."""
from dataclasses import dataclass
from types import SimpleNamespace
from math import isfinite

from robobridge_x.harness.orchestrator import Orchestrator

from contract_profiles import FRESH_MS
from registry_design import registry

# Development scope for the combined simulation configuration. No interpolation
# between tested delays, and no implication of hardware readiness.
TESTED_DELAYS_MS = (4, 8, 12, 14)



def valid_signal(value, now):
    """Fail closed on malformed, future or expired readings before upstream inspection."""
    if isinstance(value, bool):
        return value
    if not isinstance(value, dict):
        return None
    start, end = value.get("step"), value.get("valid_until")
    if type(start) is not int or type(end) is not int or not (0 <= start <= now <= end):
        return None
    if now-start > FRESH_MS:
        return None
    number = value.get("value")
    if isinstance(number, bool):
        return number
    error = value.get("error")
    if value.get("unit") != "mm" or any(type(v) not in (int, float) or not isfinite(v) or v < 0
                                       for v in (number, error)):
        return None
    return value


def inspect(engine, now, signals, active=()):
    engine.ep.steps = now
    engine.active = list(active)
    state = {k: valid_signal(v, now) for k, v in signals.items()}
    ev = engine.inspect({"signals": state})
    # An optional negative observation vetoes contradictory aggregate claims.
    for key in engine.registry.items:
        if key == "observe":
            continue
        if state.get("hands_free") is True and any(state.get(k) is True for k in
                ("grasp_verified", "both_supported", "arm_support_live")):
            ev.add(key, "spatial", "ownership_conflict", False, "bool", "fail", "cross-check", True)
        if key in ("take_load", "steadytray"):
            if state.get("pedestal_clear") is True and state.get("pedestal_support") is True:
                ev.add(key, "spatial", "support_conflict", False, "bool", "fail", "cross-check", True)
            for k in ("left_supported", "right_supported", "direction_ok"):
                if k in signals and state[k] is not True:
                    ev.add(key, "spatial", k, state[k], "bool", "fail" if state[k] is False
                           else "unknown", "independent observation", True)
        if engine.registry.items[key].contract.limits.get("implemented") is False:
            ev.add(key, "temporal", "adapter_available", False, "bool", "fail", "registry", True)
    return ev


@dataclass(frozen=True)
class Review:
    at: int
    epoch: int
    candidate: str
    status: str
    reasons: tuple
    options: tuple


class Supervisor:
    """One episode, one outstanding proposal. All times and leases in simulation ms."""
    def __init__(self, *, fresh_frames=3, retry_limit=2, lease_ms=200, combined=False):
        if min(fresh_frames, retry_limit, lease_ms) < 1:
            raise ValueError("nonpositive review limit")
        self.engine = Orchestrator(SimpleNamespace(steps=0), None, registry=registry(),
                                   description="offline stress test")
        self.combined = combined
        self.frames, self.limit, self.lease = fresh_frames, retry_limit, lease_ms
        self.epoch = self.strikes = self.clean = 0
        self.last_capture = self.now = -1
        self.identity = self.latest = self.pending = None
        self.paused = self.locked = False

    def update(self, now, captured, signals, *, candidate, active=False, goal=0, owner=0):
        if type(now) is not int or now <= self.now:
            raise ValueError("review time must advance")
        if candidate not in self.engine.registry.items:
            raise ValueError("unknown policy")
        if self.now >= 0 and now-self.now > FRESH_MS:
            self.epoch += 1
            self.paused = True
            self.clean = 0
        self.now = now
        identity = (candidate, active, goal, owner)
        if identity != self.identity:
            self.identity = identity
            self.epoch += 1
            self.clean = 0
        valid = (type(captured) is int and 0 <= captured <= now and
                 now-captured <= FRESH_MS and captured > self.last_capture)
        if valid:
            self.last_capture = captured
        # A bad frame can never clear an earlier veto or refresh an old proposal.
        ev = inspect(self.engine, now, signals if valid else {}, (candidate,) if active else ())
        if self.combined:
            delay = signals.get("policy_delay_ms")
            supported = (valid and type(delay) in (int, float) and delay in TESTED_DELAYS_MS
                         and signals.get("combined_support_verified") is True)
            if not supported:
                for k in ("steadytray", "take_load"):
                    ev.add(k, "temporal", "combined_test_scope", None, "bool", "unknown",
                           "matched simulation settings required", True)
        if candidate == "direct" and self.pending is not None:
            if any(ev.blocked(k) for k in self.engine.registry.items["direct"].contract.controls
                   if k in self.pending.options):
                self.pending = None
        blocked = ev.blocked(candidate)
        # A fresh envelope cannot recycle a single target measurement for recovery.
        center = signals.get("center_error")
        if valid and self.paused and candidate in ("take_load", "seat_hands", "steadytray"):
            if not isinstance(center, dict) or center.get("step") != captured:
                ev.add(candidate,"temporal","fresh_center",None,"bool","unknown","recheck",True)
                blocked = ev.blocked(candidate)
        reasons = tuple(r["predicate"] for r in blocked) if valid else ("capture_time",)
        loaded = active and candidate in ("take_load", "steadytray")
        severe = {"both_supported", "arm_support_live", "balance_ok", "pedestal_clear",
                  "relative_motion_ok", "left_supported", "right_supported", "bottle_on_tray",
                  "bottle_upright", "tray_stable", "support_envelope_ok", "center_error",
                  "support_conflict", "ownership_conflict", "direction_ok"}
        if loaded and any(r["status"] == "fail" and severe.intersection(r["predicate"].split("."))
                          for r in blocked):
            self.locked = True
        if reasons:
            if not self.paused:
                self.epoch += 1
                self.strikes += 1
            self.clean = 0
            self.paused = True
            if self.strikes > self.limit:
                self.locked = True
        else:
            self.clean += 1
        if self.locked:
            status = "review_required"
        elif reasons:
            status = "preserve_support" if loaded else "reobserve"
        elif self.paused and self.clean < self.frames:
            status = "confirming"
        elif self.paused:
            self.paused = False
            status = "reselect"
        else:
            status = "eligible"
        # Never infer permission to release or switch loaded controllers.
        options = tuple(k for k in self.engine.registry.items if not ev.blocked(k)
                        and (k == "observe" or (status in ("eligible", "reselect")
                             and (not active or k == candidate))))
        self.latest = Review(now, self.epoch, candidate, status, reasons, options)
        return self.latest

    def propose(self):
        """Bind a pending selection to current goal, ownership and candidate evidence."""
        if self.latest is None or self.latest.status not in ("eligible", "reselect"):
            return None
        self.pending = self.latest
        return self.pending

    def accept(self, proposal, *, subcall=None):
        """One-shot read-only validation after inference. No command is produced."""
        current = self.latest
        if proposal is None or proposal is not self.pending:
            return False
        self.pending = None
        if (proposal.epoch != current.epoch or not 0 < current.at-proposal.at <= self.lease
                or current.status != "eligible" or proposal.candidate not in current.options):
            return False
        if current.candidate == "direct":
            controls = self.engine.registry.items["direct"].contract.controls
            return subcall in controls and subcall in current.options and subcall in proposal.options
        return subcall is None
