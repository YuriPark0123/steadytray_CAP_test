"""Design fixtures only. No commands, simulator, model calls or hardware interfaces.

From the SteadyTray root:
PYTHONPATH=../RoboBRIDGE-X/src python3 -B eval/pedestal/bridge_design/registry_design.py
"""
from contract_profiles import CARRY_MM, PLACE_MM, center, enrich
from robobridge_x.harness.policy_supervision import PolicyContract
from robobridge_x.harness.selection import Candidate, Evaluation, Registry
from robobridge_x.harness.orchestrator import validate_decision


def spatial(name):
    return {"signal": name, "axis": "spatial"}


def registry(*, with_notes=True):
    hand = ("arms", "hands")
    body = hand + ("legs", "waist")
    clear = spatial("swept_path_clear")
    load = ("bottle_upright", spatial("bottle_on_tray"), center(CARRY_MM), spatial("tray_stable"))
    carrying = load + ("arm_support_live", spatial("both_supported"), "pedestal_clear",
                       spatial("relative_motion_ok"), "balance_ok", "state_fresh")
    entries = []

    def add(name, description, resources, entry, maintain, exit_signal,
            kind="controller", controls=None, hz=None, parameters=None):
        # A single aggregate exit avoids the core's any-passed-exit trigger.
        rules = entry + maintain + (exit_signal,)
        observed = tuple(dict.fromkeys(r if isinstance(r, str) else r["signal"] for r in rules))
        contract = PolicyContract(
            id=name, capability=description, embodiment="g1_revo2",
            controls=controls or (name,), resources=resources, control_hz=hz,
            observations=observed, entry=entry, maintain=maintain, exit=(exit_signal,),
            action_space={"calls": controls} if controls else {"api": name},
            adjustable_inputs={name: parameters} if parameters else {},
        )
        # This offline registry describes existing controllers. The unloaded
        # feedback controller starts with observe. It has no raw actuator API.
        initial = controls[0] if controls else name
        entries.append(Candidate(enrich(contract, with_notes), kind, initial, chunk=None))

    add("observe", "Acquire a fresh passive observation", ("camera",),
        ("sensor_online",), (), "observation_updated")
    add("align_empty", "Reposition before grasp using a checked path", body,
        ("hands_free", "target_localized"), (clear, "balance_ok", "hands_free"), "stance_verified")
    add("pick_bottle", "Grasp the bottle without autonomous walking", hand,
        ("hands_free", "bottle_reachable", "bottle_localized"),
        (clear, "base_held", spatial("thumb_clear")), "grasp_verified")
    add("place_bottle", "Place upright and verify after release", hand,
        ("grasp_verified", "tray_localized"), (clear, "base_held", "pedestal_support"), "placement_verified")
    add("recenter", "Regrasp and place closer to center on a supported tray", hand,
        ("hands_free", "tray_localized", "bottle_localized", "correction_needed",
         "recenter_available"), (clear, "base_held", "pedestal_support"), "center_verified")
    add("seat_hands", "Enter below the tray while the pedestal still supports it", hand,
        ("hands_free", "stance_verified", "tray_localized"),
        (clear, "base_held", "pedestal_support", *load), "entry_verified")
    add("take_load", "Acquire bilateral support, lift and preserve support at rest", body,
        ("entry_verified", "pedestal_support", "receiver_prepared"),
        (clear, "balance_ok", "support_envelope_ok", *load), "handoff_observed", "controller")
    add("steadytray", "Frozen SteadyTray legs and waist with continuous arm and hand support",
        body, ("stable_window", "history_ready", "transfer_margin_ok", "handoff_observed"),
        (*carrying, clear, "route_valid"), "destination_and_stop_verified", "neural", hz=50,
        parameters={"segment": "adapter-validated bounded velocity profile ID"})
    add("direct", "Bounded feedback using unloaded public skills", body,
        ("hands_free", "base_held"), ("hands_free",), "program_effect_observed",
        "controller", controls=("observe", "align_empty"))
    # The composite carry adapter is the sole output writer. No generic composition.
    reg = Registry(entries)
    if with_notes:
        # Prevent mixing this preview with reviewed profiles via bind_registry.
        from robobridge_x.policies.notes import digest
        reg.note_versions = {i.id: "offline-review:" + digest(i.contract.notes) for i in entries}
    return reg


def evaluate(reg, step, signals, active=()):
    ev = Evaluation(step)
    for item in reg.items.values():
        ev.conditions(item, signals, item.id in active)
    ev.complete(reg.items)
    return ev


def check():
    reg = registry()
    key = "steadytray"
    assert not reg.compatible([key, "direct"])
    assert not reg.compatible([key, "take_load"])
    assert not reg.compatible([key, "seat_hands"])
    c = reg.items[key].contract
    inputs = {r if isinstance(r, str) else r["signal"]: True for r in c.entry + c.maintain}
    inputs["center_error"] = dict(value=12, error=1, unit="mm", step=10, valid_until=11)
    ev = evaluate(reg, 10, inputs)
    assert not ev.blocked(key)
    assert all(row["status"] == "na" for row in ev.rows if row["axis"] == "cross-robot")
    refs = [r["id"] for r in ev.rows if r["candidate"] == key and r["status"] == "pass"]
    sample = dict(subgoal="Move within the observed corridor", candidate_ids=[key],
                  parameters={key: {"segment": "retreat_short"}}, evidence_ids=refs,
                  reason="Bilateral support and transfer conditions observed",
                  expected_change="Destination error decreases while support persists",
                  recheck_event="End of segment or earlier change in support")
    allowed = [i for i in reg.items if not ev.blocked(i)]
    assert validate_decision(sample, reg, allowed, ev.rows) == [key]

    def rejected(step, state, status, active=()):
        rows = evaluate(reg, step, state, active).blocked(key)
        assert any(r["status"] == status for r in rows), rows

    rejected(12, inputs, "unknown")  # stale while the model was deciding
    rejected(10, dict(inputs, center_error=dict(value=15, error=2, unit="mm")), "unknown")
    rejected(10, dict(inputs, center_error=dict(value=12, error=1, unit="cm")), "unknown")
    rejected(10, dict(inputs, both_supported=None), "unknown")
    rejected(10, dict(inputs, both_supported=False), "fail", active=(key,))
    rejected(10, dict(inputs, relative_motion_ok=False), "fail", active=(key,))
    rejected(10, dict(inputs, transfer_margin_ok=False), "fail")
    # A producer's exit does not grant permission to the consumer.
    placed = dict(center_error=dict(value=18, error=1, unit="mm"), bottle_upright=True,
                  bottle_on_tray=True, tray_stable=True,
                  hands_free=True, stance_verified=True, pedestal_support=True, base_held=True,
                  bottle_localized=True, tray_localized=True, correction_needed=True,
                  swept_path_clear=True, sensor_online=True)
    placed["placement_verified"] = placed["center_error"]["value"] + placed["center_error"]["error"] <= PLACE_MM
    ev = evaluate(reg, 10, placed, active=("place_bottle",))
    assert any(r["predicate"] == "exit.placement_verified" and r["status"] == "pass"
               for r in ev.rows)
    assert all(ev.blocked(i) for i in ("seat_hands", "take_load", key))
    assert ev.blocked("recenter") and not ev.blocked("observe")
    assert not evaluate(reg, 10, dict(placed, recenter_available=True)).blocked("recenter")
    assert ev.blocked("align_empty")
    assert evaluate(reg, 10, dict(placed, target_localized=True,
                                  swept_path_clear=False)).blocked("align_empty")
    print("Design checks passed. No policy, simulator or robot was run.")


if __name__ == "__main__":
    check()
