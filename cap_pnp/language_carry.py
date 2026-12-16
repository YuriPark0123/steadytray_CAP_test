"""Code-as-Policies: validate a small Python call language, then dispatch without exec."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import astra_llm
from api import TaskFailure
from cap import extract_code
from grasp_monitor import GraspMonitor

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
PREFIX = ["pick_can", "place_can", "align_to_tray", "grasp_tray", "back_away"]
TURN = ("turn_left", "turn_right")
SPOTS = {"center": (0., 0.), "left": (0.03, 0.03), "right": (0.03, -0.03)}


def parse_program(code):
    """Reject the whole program before moving if any step is invalid."""
    calls = []
    for stmt in ast.parse(code).body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            raise ValueError("only standalone calls are allowed")
        call = stmt.value
        if not isinstance(call.func, ast.Name) or call.keywords or any(
                not isinstance(a, ast.Constant) for a in call.args):
            raise ValueError("use named functions and positional literals only")
        name = call.func.id
        args = [a.value for a in call.args]
        if name == "place_can":
            if len(args) != 1 or args[0] not in SPOTS:
                raise ValueError("expected a known placement")
        elif name in (*TURN, "walk_forward"):
            lo, hi = (10, 180) if name in TURN else (0.25, 5)
            if len(args) != 1 or type(args[0]) not in (int, float) or not lo <= args[0] <= hi:
                raise ValueError(f"{name} expects a number in [{lo}, {hi}]")
        elif name not in (*PREFIX, "stop") or args:
            raise ValueError(f"unsupported instruction or call: {name}")
        calls.append((name, args))
    names = [name for name, _ in calls]
    route = names[len(PREFIX):-1]
    if names[:len(PREFIX)] != PREFIX or names[-1] != "stop" or len(route) > 8 or any(
            name not in (*TURN, "walk_forward") for name in route):
        raise ValueError("expected pick, place, align, grasp, back away, route, stop")
    return calls


def generate(instruction, model, save_dir, backend="astra"):
    if not instruction.strip() or len(instruction) > 1000:
        raise ValueError("supply an instruction of 1 to 1000 characters")
    system = (HERE / "prompts/local_carry.md").read_text()
    start = time.monotonic()
    if backend == "astra":
        model = model or astra_llm.DEFAULT_ASTRA
        result = astra_llm.generate(system, instruction, model)
        prompt = result.pop("prompt")
    elif backend == "local":
        request = dict(model=model or DEFAULT_MODEL, system=system, instruction=instruction)
        python = os.environ.get("CAP_LLM_PYTHON", sys.executable)
        proc = subprocess.run([python, str(HERE / "local_llm.py")], input=json.dumps(request),
                              text=True, capture_output=True, timeout=240,
                              env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_VERBOSITY="error"))
        if proc.returncode:
            raise RuntimeError("Local generation failed. Check CAP_LLM_PYTHON and the model cache.\n" + proc.stderr[-1600:])
        result = json.loads(proc.stdout)
        model = request["model"]
        prompt = system + "\n" + instruction
    else:
        raise ValueError(f"unsupported language backend: {backend}")
    code = "\n".join(line.rstrip() for line in extract_code(result.pop("text")).splitlines()) + "\n"
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    meta = dict(backend=backend, model=model, instruction=instruction, **result,
                prompt_hash=prompt_hash, latency_s=round(time.monotonic() - start, 2),
                code=code, code_hash=hashlib.sha256(code.encode()).hexdigest())
    if code.strip() == "reject()":
        raise ValueError("the model declined this request as outside the supported tray task")
    parse_program(code)
    save_dir.mkdir(exist_ok=True, parents=True)
    path = save_dir / f"carry_{prompt_hash[:12]}_{meta['code_hash'][:12]}.py"
    path.write_text(code)
    meta["saved"] = str(path)
    return code, meta


class CarrySkills:
    """Sim-only high-level API. A model chooses the program and literal arguments."""

    def __init__(self, api):
        self.api = api
        self.last_walk = None

    def pick_can(self):
        a = self.api
        a.go_ready()
        can = a.approach("can")
        if can["tilt_deg"] > 15:
            a.fail("can tilted")
        grip = a.plan_side_grasp(can)
        a.set_hand("pre_grasp")
        if not a.move_palm(grip.pregrasp, duration=1.5) or not a.move_palm(grip.grasp, duration=1.2):
            a.fail("could not reach can")
        r = a.robot
        monitor = GraspMonitor(r.m.actuator_ctrlrange[r.act_hand, 1])
        r.grasp_monitor = monitor
        try:
            a.set_hand("wrap")
            a.set_hand("squeeze")
            a.wait(0.2)
        finally:
            r.grasp_monitor = None
        evidence = monitor.report()
        a._log("grasp_support", "position", evidence)
        if evidence["verdict"] != "FORMED":
            a.fail("insufficient finger support before lift")
        if not a.is_grasped() or not a.move_palm(grip.lift, duration=1.2):
            a.fail("could not lift can")
        a.wait(0.3)
        if not a.is_grasped():
            a.fail("lost can")
        a.register_held()

    def place_can(self, region):
        a = self.api
        tray = a.approach("tray")
        c, s = np.cos(tray["yaw"]), np.sin(tray["yaw"])
        spot = tray["pos"][:2] + np.array([[c, -s], [s, c]]) @ SPOTS[region]
        for i, duration in enumerate((1.8, 1.2)):
            if i:
                a.register_held()
            place = a.plan_place(tray, spot=spot)
            if not a.move_palm(place.above, duration=duration):
                a.fail("could not reach place spot")
        if not a.lower_until_contact():
            a.fail("no tray contact")
        a.release_object()
        a.go_home()
        if not a.on_tray("can", tray):
            a.fail("can not upright on tray")
        xy = a.robot.state()["obj_in_tray"][:2]
        a._log("place_can", region, dict(measured_xy=xy))
        if np.linalg.norm(np.array(xy) - SPOTS[region]) > 0.02:
            a.fail("missed placement by more than 2 cm")

    def back_away(self):
        if not self.api.carry_walk(vx=-0.3, seconds=3):
            self.api.fail("lost tray backing away")

    def stop(self):
        if not self.api.carry_walk(seconds=2):
            self.api.fail("lost tray stopping")
        if self.last_walk is not None:
            xy0, forward, target = self.last_walk
            xy = self.api.robot.state()["pelvis_xy"]
            measured = float((xy - xy0) @ forward)
            error = abs(measured - target)
            self.api._log("stopped_distance", target, dict(measured=round(measured, 3),
                                                           error=round(error, 3), unit="m"))
            if error > 0.15:
                self.api.fail("stopped outside walking tolerance")

    def motion(self, name, target):
        """Closed-loop turn or advance, using simulated pelvis odometry at 10 Hz."""
        a, r = self.api, self.api.robot
        turning = name in TURN
        sign = -1 if name == "turn_right" else 1
        initial = r.state()
        xy0 = np.array(initial["pelvis_xy"])
        last = np.radians(initial["yaw_deg"])
        forward = np.array([np.cos(last), np.sin(last)])
        self.last_walk = None if turning else (xy0, forward, target)
        yaw = 0.
        progress = 0.
        start = len(r.log)
        r.caption = f"{name} {target:g}"
        limit = 5 + target / (15 if turning else 0.18)
        try:
            for _ in range(int(limit * 10)):
                remaining = target - progress
                if remaining < (2 if turning else 0.005):
                    break
                if turning:
                    r.cmd[2] = sign * np.clip(np.radians(remaining) * 1.6, 0.16, 0.5)
                else:
                    r.cmd[0] = np.clip(remaining * 1.4, 0.32, 0.5)
                    # Compensate for clockwise drift of the nominal carry policy.
                    r.cmd[2] = np.clip(0.06 - 1.5 * yaw, -0.4, 0.4)
                r.step(0.1)
                st = r.state()
                angle = np.radians(st["yaw_deg"])
                yaw += np.arctan2(np.sin(angle - last), np.cos(angle - last))
                last = angle
                progress = sign * np.degrees(yaw) if turning else (st["pelvis_xy"] - xy0) @ forward
                if not all(row.stable() for row in r.log[-5:]) or r.desk_contacts:
                    a.fail("lost balance, tray, can or desk clearance")
        finally:
            r.cmd[:] = 0
        r.step(0.5)
        st = r.state()
        delta = np.radians(st["yaw_deg"]) - last
        yaw += np.arctan2(np.sin(delta), np.cos(delta))
        measured = np.degrees(yaw) if turning else (st["pelvis_xy"] - xy0) @ forward
        error = abs(measured - sign * target)
        a._log(name, target, dict(measured=round(float(measured), 3), error=round(float(error), 3),
                                  unit="deg" if turning else "m", **st))
        if not all(row.stable() for row in r.log[start:]) or error > (10 if turning else 0.15):
            a.fail(f"{name} missed goal or lost tray")


def execute(code, api):
    calls = parse_program(code)
    skills = CarrySkills(api)
    dispatch = dict(pick_can=skills.pick_can, place_can=skills.place_can, align_to_tray=api.align_to_tray,
                    grasp_tray=api.grasp_tray, back_away=skills.back_away, stop=skills.stop)
    try:
        for name, args in calls:
            if name in dispatch:
                dispatch[name](*args)
            else:
                skills.motion(name, *args)
            if api.robot.desk_contacts:
                api.fail("robot contacted desk")
        return True, None
    except TaskFailure as exc:
        return False, f"TaskFailure: {exc}"
