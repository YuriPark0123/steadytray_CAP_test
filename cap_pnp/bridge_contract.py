"""Receiver-owned entry conditions. Model decisions are data, never executable Python."""
import hashlib
import math
import json
import time
import numpy as np

from api import TaskFailure
import astra_llm


def validate(rules, contract, effects, satisfied=(), measured=False):
    """Check the dependency graph before any motion, including conditional no-ops."""
    known = set(satisfied)
    written = set()
    if len(rules) > 4:
        raise ValueError("too many preparation actions")
    for pred, action, *params in rules:
        if action == "adjust_stance":
            if (not measured or len(params)!=2 or
                    not all(type(x) in (float,int) and -100 <= x <= 100 for x in params) or
                    math.hypot(*params)>100):
                raise ValueError("expected a measured stance correction within 100 mm")
        elif params:
            raise ValueError("unexpected action parameters")
        spec = effects.get(action)
        if not spec or spec["establishes"] != pred or pred in written or pred not in contract["requires"]:
            raise ValueError("unknown or repeated preparation effect")
        if not set(spec["requires"]) <= known:
            raise ValueError("unsafe preparation order")
        written.add(pred)
        known.add(pred)
    if not set(contract["requires"]) <= known:
        raise ValueError("missing receiver requirements")
    return rules


def preparation_effects(catalog, source, measured):
    effects = catalog[source]["effects"]
    if measured:
        return dict(effects, adjust_stance=dict(requires=[], establishes="aligned",
                    method="one bounded relative step while empty handed"))
    return effects


def parse_block(block, source, receiver, catalog, satisfied=(), measured=False):
    contract = catalog[receiver]["entry_contract"]
    if not block or block[-1] != ("handoff_to", [receiver, contract["transition"]]):
        raise ValueError("invalid consumer or transition")
    rules = []
    for name, args in block[:-1]:
        if name != "ensure" or len(args) < 2 or not all(isinstance(v, str) for v in args[:2]):
            raise ValueError("expected ensure(predicate, effect)")
        rules.append(args)
    return validate(rules, contract, preparation_effects(catalog, source, measured), satisfied, measured)


def decide(meta, evidence, contract, effects, wait, parse):
    """One bounded synthesis call after placement while the load is still on the desk."""
    from policy_orchestrator import calls
    ctx = dict(producer="cap", receiver="steadytray", entry_contract=contract,
               available_effects=effects, measured=evidence, budget=4)
    prompt = """Write only the missing part of a robot handoff. The producer is still in
control. Work backwards from the receiver contract and the measured physical state.
If any invariant fails or the state cannot be prepared, output reject().
For each unmet requirement choose one producer effect and write
ensure("predicate","effect_name") in prerequisite order. Omit satisfied predicates.
During measured preparation only, for small translation errors (norm <= 100 mm)
prefer a single ensure("aligned","adjust_stance", dx_mm, dy_mm) using signed
numbers in the robot frame. xy_error_mm is observed tray minus receiver target.
Use align_to_tray for larger errors. Reject yaw outside limits.
Finish with handoff_to("receiver key","transition"). No other calls or parameters, no goal or policy selection. The executor remeasures after each effect.
""" + json.dumps(ctx, ensure_ascii=False, allow_nan=False)
    start = time.monotonic()
    def ask():
        return astra_llm.generate(prompt, meta["instruction"], meta["model"])
    response = wait(ask) if wait else ask()
    code = response["text"].strip()
    record = dict(source="measured_contract", model=meta["model"], model_call=True, accepted=False,
                  observation=evidence, code=code, latency_s=round(time.monotonic()-start,3),
                  prompt_hash=hashlib.sha256(response["prompt"].encode()).hexdigest())
    meta["orchestration"]["decisions"].append(record)
    rules = parse(calls(code), [k for k,v in evidence["predicates"].items() if v])
    record["accepted"] = True
    return rules


def observe(api, bridge):
    """Public evidence for planning. Simulator truth stays in the independent interlock."""
    import carry_config as K
    import task_config as C
    from perception import object_from_tag, tray_from_tag

    r = api.robot
    tags, _ = api._observe()
    if not {C.TAG_TRAY_ID, C.TAG_OBJECT_ID} <= tags.keys():
        raise TaskFailure("need both tags to certify the receiver state")
    tray_tag = tags[C.TAG_TRAY_ID]
    tray = tray_from_tag(tray_tag)
    can = object_from_tag(tags[C.TAG_OBJECT_ID])
    xy = (tray["pos"][:2] - [K.CARRY_TRAY_X, 0]) * 1000
    yaw = float(np.degrees(np.arctan2(np.sin(tray["yaw"]), np.cos(tray["yaw"]))))
    radial = float(np.linalg.norm(can["pos"][:2] - tray["pos"][:2])*1000)
    height_error = float(abs(can["pos"][2]-C.OBJECT["half_h"]-tray["surface_z"])*1000)
    tilt = float(np.degrees(np.arccos(np.clip(tray_tag.R[2,2], -1., 1.))))
    speed = float(np.max(np.abs(r.d.qvel[r.vadr])))
    if not np.isfinite([*xy, yaw, radial, height_error, tilt, speed, can["tilt_deg"]]).all():
        raise TaskFailure("nonfinite transfer evidence")
    lim = bridge["contract"]["limits"]
    counts = list(map(int, r.post_contacts()))
    aligned = bool(np.max(abs(xy)) < lim["xy_mm"] and abs(yaw) <= lim["yaw_deg"])
    bilateral = bool(getattr(api, "_handle_grip", None) and len(counts)==2
                     and min(counts) >= lim["contacts_per_side"])
    settled = bool(bilateral and speed <= lim["max_joint_speed_rad_s"]
                   and getattr(api, "_stationary_until", -1) >= r.d.time)
    can_ok = (radial <= lim["can_radius_mm"] and can["tilt_deg"] < lim["can_tilt_deg"]
              and height_error < lim["height_error_mm"] and tilt < lim["tray_tilt_deg"])
    from carry_api import base_supported
    inv = dict(base_supported=base_supported(r), desk_clear=not r.desk_contacts,
               can_on_tray=bool(can_ok), cap_control=r.mode=="cap")
    return dict(invariants=inv, predicates=dict(aligned=aligned,bilateral=bilateral,settled=settled),
                xy_error_mm=np.round(xy,2).tolist(), yaw_deg=round(yaw,2), contacts=counts,
                can_offset_mm=round(radial,2), height_error_mm=round(height_error,2),
                can_tilt_deg=round(can["tilt_deg"],2), tray_tilt_deg=round(tilt,2),
                joint_speed_rad_s=round(speed,4))


def record(api, bridge, event, **data):
    entry = dict(event=event, sim_s=round(float(api.robot.d.time),3), **data)
    bridge["events"].append(entry)
    api._log("bridge_contract", bridge["contract"]["id"], entry)
    print("[contract]", event, data.get("action",""), data.get("missing",""), flush=True)


def measure(api, bridge, event):
    try:
        state = observe(api, bridge)
    except TaskFailure as exc:
        record(api, bridge, "refused", reason=str(exc))
        raise
    required = bridge["contract"]
    bad = [k for k in required["invariants"] if not state["invariants"].get(k)]
    missing = [k for k in required["requires"] if not state["predicates"].get(k)]
    record(api, bridge, event, evidence=state, missing=missing, violations=bad)
    if bad:
        raise TaskFailure(f"receiver invariant failed: {bad}")
    if abs(state["yaw_deg"]) > required["limits"]["yaw_deg"]:
        raise TaskFailure("tray orientation outside the available translation correction")
    return state


def stationary_window(api, bridge):
    """A proof over time, not a sleep followed by a single reading."""
    r = api.robot
    lim = bridge["contract"]["limits"]
    n = int(round(lim["window_ms"]/20))
    streak = 0
    for i in range(n*3):
        r.step(.02)
        api.check_handoff()
        speed = float(np.max(np.abs(r.d.qvel[r.vadr])))
        streak = streak+1 if speed <= lim["max_joint_speed_rad_s"] else 0
        if streak >= n:
            api._stationary_until = float(r.d.time) + .02
            return
    raise TaskFailure("no stable joint window")


def verify_delta(state, params, limits):
    error = np.asarray(state["xy_error_mm"])
    residual = error - np.asarray(params)
    if (not np.isfinite(residual).all() or abs(state["yaw_deg"]) > limits["yaw_deg"]
            or np.linalg.norm(params) > 100 or np.max(abs(residual)) >= limits["xy_mm"]
            or np.linalg.norm(residual) >= np.linalg.norm(error)):
        raise TaskFailure("stale or ineffective model correction")
    return np.asarray(params) / 1000


def prepare(api, meta, catalog, mode, wait):
    bridge = meta["orchestration"]["bridge"]
    c = bridge["contract"]
    effects = preparation_effects(catalog,bridge["source"],mode=="contract")
    state = measure(api, bridge, "requested")
    rules = bridge["rules"]
    if mode == "contract":
        def parse(block, satisfied):
            return parse_block(block, bridge["source"], bridge["receiver"], catalog, satisfied, measured=True)
        rules = decide(meta, state, c, effects, wait, parse)
        state = measure(api, bridge, "after_inference")
    record(api, bridge, "selected", rules=rules, source="measured" if mode=="contract" else meta["backend"])
    for pred, action, *params in rules:
        checks = state["predicates"]
        if checks[pred]:
            record(api, bridge, "already_satisfied", action=action, predicate=pred)
            continue
        if not all(checks[k] for k in effects[action]["requires"]):
            raise TaskFailure(f"prerequisite changed for {action}")
        if action in ("align_to_tray","adjust_stance","grasp_handles") and (
                any(state["contacts"]) or api.held or api.holding or getattr(api,"_handle_grip",None)):
            raise TaskFailure("cannot reposition an occupied hand")
        record(api, bridge, "attempt", action=action, predicate=pred, params=params)
        if action == "adjust_stance":
            # Revalidate the model's delta against the observation made AFTER inference.
            dx, dy = verify_delta(state, params, c["limits"])
            api.adjust_stance(dx,dy)
        elif action == "align_to_tray":
            api.align_to_tray(tol=c["limits"]["xy_mm"]/1000)
        elif action == "grasp_handles":
            api.grasp_handles()
        elif action == "hold_still":
            stationary_window(api, bridge)
        else:
            raise TaskFailure("unbound preparation action")
        state = measure(api, bridge, "effect")
        if not state["predicates"][pred]:
            record(api, bridge, "refused", action=action, reason="no verified effect")
            raise TaskFailure(f"{action} failed to establish {pred}")


def verify(api, bridge):
    import carry_config as K
    c = bridge["contract"]
    if c["transition"] != "blend_arms" or K.T_LIFT != c["limits"]["arm_blend_s"]:
        raise TaskFailure("controller does not implement receiver transition")
    if getattr(api, "_stationary_until", -1) < api.robot.d.time:
        # A blocking live selection invalidates the earlier hold certificate.
        stationary_window(api, bridge)
    state = measure(api, bridge, "recheck")
    if not all(state["predicates"].get(k) for k in c["requires"]):
        raise TaskFailure("receiver not ready at transfer")
    api.check_handoff()
    record(api, bridge, "accepted", transition=c["transition"], receiver=bridge["receiver"])
