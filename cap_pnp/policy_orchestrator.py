"""Policy contracts, restricted program validation and live handoff for one MuJoCo scene."""
import ast
import hashlib
import json
from pathlib import Path
import time

import astra_llm
from api import TaskFailure

HERE = Path(__file__).resolve().parent
CATALOG = json.loads((HERE / "policy_catalog.json").read_text())
RULES = (HERE / "prompts/orchestrator.md").read_text()
GOALS = ("placed", "handles", "lifted", "carried")


def context(observation=None, remaining=None):
    state = dict(mode="planning", state="table") if observation is None else dict(
        mode="handoff", state="handles", measurements=observation, remaining=remaining)
    return (RULES + "\nPolicy catalog\n" + json.dumps(CATALOG, ensure_ascii=False)
            + "\nCurrent request\n" + json.dumps(state, ensure_ascii=False))


def calls(code):
    if len(code) > 4096:
        raise ValueError("policy program too large")
    result = []
    for stmt in ast.parse(code).body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            raise ValueError("expected standalone policy calls")
        call = stmt.value
        if not isinstance(call.func, ast.Name) or call.keywords or any(
                not isinstance(a, ast.Constant) for a in call.args):
            raise ValueError("only named calls with positional literals are allowed")
        result.append((call.func.id, [a.value for a in call.args]))
    return result


def selection(call):
    name, args = call
    if name != "use_policy" or len(args) != 1 or args[0] not in CATALOG:
        raise ValueError("expected an explicit selection from the policy catalog")
    return args[0]


def valid_args(kind, args):
    if kind == "none":
        return not args
    if len(args) != 1:
        return False
    if kind == "spot":
        return args[0] in ("left", "center", "right")
    low, high = {"degrees": (10, 180), "meters": (0.25, 5)}[kind]
    return type(args[0]) in (int, float) and low <= args[0] <= high


def compile_plan(code):
    """Validate the model's selections and every transition before starting the scene."""
    program = calls(code)
    if not program or program[0][0] != "goal" or len(program[0][1]) != 1 or program[0][1][0] not in GOALS:
        raise ValueError("missing or unsupported goal")
    goal = program[0][1][0]
    stages = []
    state = "table"
    moves = 0
    for name, args in program[1:]:
        if name == "use_policy":
            policy = selection((name, args))
            if stages and (not stages[-1]["commands"] or policy == stages[-1]["policy"]):
                raise ValueError("empty or repeated policy selection")
            stages.append(dict(policy=policy, commands=[]))
            continue
        if not stages:
            raise ValueError("no policy selected")
        stage = stages[-1]
        spec = CATALOG[stage["policy"]]["commands"].get(name)
        if not spec or spec["from"] != state or not valid_args(spec["args"], args):
            raise ValueError(f"{stage['policy']} cannot run {name}{tuple(args)} in state {state}")
        if spec["args"] in ("degrees", "meters"):
            moves += 1
        stage["commands"].append(dict(name=name, args=args))
        state = spec["to"]
    if state != goal or not stages or not stages[-1]["commands"] or moves > 8:
        raise ValueError("incomplete plan, wrong goal or excessive route")
    return dict(goal=goal, stages=stages, decisions=[])


def confirm(meta, stage, observation, wait_for=None):
    """Ask again without revealing the original policy choice or a suggested answer."""
    start = time.monotonic()
    system = context(observation, stage["commands"])
    def request():
        return astra_llm.generate(system, meta["instruction"], meta["model"])
    response = wait_for(request) if wait_for else request()
    code = response["text"].strip()
    record = dict(source="live_selection", model_call=True, observation=observation, code=code,
                  latency_s=round(time.monotonic() - start, 2),
                  prompt_hash=hashlib.sha256(response["prompt"].encode()).hexdigest(),
                  model=meta["model"], accepted=False)
    meta["orchestration"]["decisions"].append(record)
    if code == "reject()":
        raise ValueError("orchestrator declined handoff")
    result = calls(code)
    if len(result) != 1:
        raise ValueError("expected one live policy decision")
    policy = selection(result[0])
    record["policy"] = policy
    if policy != stage["policy"]:
        raise ValueError("live selection conflicts with the validated plan")
    record["accepted"] = True
    return policy


def execute(api, skills, meta, *, handoff="preplanned", wait_for=None):
    """By default the LLM finishes before motion. The runner supplies a physics clock for live requests."""
    if handoff not in ("preplanned", "live"):
        raise ValueError("unknown handoff mode")
    plan = meta["orchestration"]
    adapters = {
        "cap": dict(pick_can=api.pick_can, place_can=skills.place_can,
                    align_to_tray=api.align_to_tray, grasp_handles=api.grasp_handles),
        "steadytray": dict(lift_tray=api.lift_tray, back_away=skills.back_away, stop=skills.stop,
                           turn_left=lambda deg: skills.motion("turn_left", deg),
                           turn_right=lambda deg: skills.motion("turn_right", deg),
                           walk_forward=lambda meters: skills.motion("walk_forward", meters)),
    }
    r = api.robot
    astra = meta["backend"] == "astra"
    try:
        for index, stage in enumerate(plan["stages"]):
            policy = stage["policy"]
            source = "initial_plan" if astra else "replay"
            if index:
                t0 = time.monotonic()
                observation = api.check_handoff()
                if astra and handoff == "live":
                    source = "live_selection"
                    policy = confirm(meta, stage, observation, wait_for)
                else:
                    if astra:
                        source = "preplanned"
                    plan["decisions"].append(dict(source=source, policy=policy, observation=observation,
                                                  accepted=True, model_call=False,
                                                  check_ms=round(1000 * (time.monotonic()-t0), 4)))
            start = float(r.d.time)
            print(f"[orchestrator t={start:.2f}] {source} -> {policy}", flush=True)
            api._log("select_policy", dict(source=source, policy=policy),
                     dict(sim_time=round(start, 3), controller=r.mode))
            for command in stage["commands"]:
                handler = adapters[policy].get(command["name"])
                if handler is None:
                    api.fail(f"missing {policy} command adapter")
                handler(*command["args"])
                if r.desk_contacts:
                    api.fail("robot contacted desk")
            if policy == "cap" and plan["goal"] == "handles":
                api.check_handoff()
            state = r.state()
            if not state["can_on_tray"]:
                api.fail("lost upright can")
            if policy == "steadytray" and (r.mode != "policy" or not r.log or
                                           not all(row.stable() for row in r.log)):
                api.fail("unstable tray or lost handle")
            api._log("policy_complete", policy, dict(sim_time=round(float(r.d.time), 3), **state))
        return True, None
    except (TaskFailure, ValueError, SyntaxError, RuntimeError, OSError) as exc:
        api._log("orchestration_failed", policy, str(exc))
        return False, f"{type(exc).__name__}: {exc}"
