"""Run a CaP program on the real G1 + Revo2 (same program file and API as run_cap.py).

    # 1) dry run on the robot PC: no motor commands, prints the plan, uses the real camera
    python cap_pnp/run_real.py --iface eth0 --dry-run --program cap_pnp/programs/pick_can_place_tray.py
    # 2) live (robot standing in loco mode, zero velocity, e-stop in hand)
    python cap_pnp/run_real.py --iface eth0 --program cap_pnp/programs/pick_can_place_tray.py

The trace (every API call with its result) is written to results/real_<time>.json.
"""
import os, sys, json, time
import argparse
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cap
from api import RobotAPI
from real_robot import G1Revo2Real


class TimingAPI(RobotAPI):
    """Observe the age of evidence when it is used. No extra sensor requests."""

    _can_frame = None

    def detect(self, name):
        timing = self.robot.timing
        if timing is None:
            return super().detect(name)
        start = time.monotonic()
        info = super().detect(name)
        timing.record("detect_" + name, start)
        if name == "can":
            self._can_frame = self.robot.last_frame_timing if info is not None else None
            if self._can_frame is not None:
                self._can_frame.record_age(timing, "can_pose")
        return info

    def set_hand(self, posture, duration=0.7):
        if self._can_frame is not None and posture in ("pre_grasp", "wrap"):
            self._can_frame.record_age(self.robot.timing, posture)
        super().set_hand(posture, duration)


class MonitoredAPI(TimingAPI):
    """Log the position monitor and require measured support in guarded_pick."""
    check_position = True

    def set_hand(self, posture, duration=0.7):
        from grasp_monitor import GraspMonitor
        r = self.robot
        if posture == "wrap":
            r.grasp_monitor = GraspMonitor(r.hand.SIM_MAX) if r.hand.sdk is not None else None
        elif posture != "squeeze":
            r.grasp_monitor = None
        super().set_hand(posture, duration)
        if posture == "squeeze":
            report = r.grasp_monitor.report() if r.grasp_monitor is not None else None
            self._log("grasp_support", "position", report)
            r.grasp_monitor = None


def plan_field(backend, instruction, model, path):
    """Parse a restricted plan before any hardware is opened. Never exec model text."""
    from language_carry import generate
    from policy_orchestrator import compile_plan
    if backend == "astra":
        code, meta = generate(instruction, model, Path(HERE)/"programs/generated", backend)
    else:
        code = Path(path).read_text()
        meta = dict(backend="plan", source=str(path), code=code)
    meta["orchestration"] = compile_plan(code)
    return meta


def field_program(meta):
    # This entry point uses the small, flat tray. It chooses a reachable inner
    # place spot. Precise regional placement belongs to the post-tray program.
    plan = meta["orchestration"]
    if plan["goal"] != "placed" or plan["stages"][0]["commands"][-1]["args"] != ["center"]:
        raise ValueError("flat tray supports pick and place only (center). No partial plan will run.")
    path = Path(HERE)/"programs/pick_can_place_tray.py"
    code = path.read_text()
    cap.check_program(code)
    return code


def retreat(api, robot):
    """After a failure: open the hand if nothing is held, back off 5 cm along -palm normal, lift 6 cm, pull 8 cm towards the body, then
    go home, so that disengaging does not drag the arm over the desk or the can."""
    try:
        if not getattr(api, "held", None):
            robot.set_hand([0, 0, 0, 0, 0, 0], 0.6)
        p, R = robot.palm_pose(robot.q_des)
        p = p - R[:, 0] * 0.05                       # first away from the object along -palm normal
        if getattr(robot, "balance_lost", None):
            return
        robot.move_palm(p, R, 1.0)
        robot.move_palm(p + [0, 0, 0.06], R, 1.0)
        robot.move_palm(p + [-0.08, 0, 0.06], R, 1.2)
        api.go_home()
        print("[retreat] done", flush=True)
    except Exception as e:  # noqa: BLE001
        print("[retreat] failed:", e, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", help="network interface connected to the robot (e.g. eth0)")
    ap.add_argument("--program", default=os.path.join(HERE, "programs", "pick_can_place_tray.py"))
    ap.add_argument("--backend", default="file", choices=["file", "anthropic", "astra", "plan"])
    ap.add_argument("--model", default=None, help="model id for --backend anthropic (or $CAP_MODEL)")
    ap.add_argument("--instruction", default="Pick up the can from the desk with a side grasp and put it upright on the tray.")
    ap.add_argument("--plan-only", action="store_true", help="compile an Astra plan or replay without opening hardware")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timing", action="store_true",
                    help="record wall-clock sensor and control timings without additional I/O")
    ap.add_argument("--allow-walk", action="store_true", help="permit stock locomotion after workcell checks")
    ap.add_argument("--search-walk", action="store_true", help="allow landmark-guided search with --allow-walk")
    ap.add_argument("--level-desk", action="store_true", help="estimate small camera pitch bias on a known horizontal desk with a 120 mm can")
    ap.add_argument("--touch-threshold", type=int, help="calibrated raw Revo2 contact threshold")
    ap.add_argument("--monitor-grasp", action="store_true",
                    help="log extra Revo2 position reads during closure (adds serial latency)")
    args = ap.parse_args()

    if args.search_walk and not args.allow_walk:
        ap.error("--search-walk needs --allow-walk")
    if args.touch_threshold is not None and args.touch_threshold <= 0:
        ap.error("--touch-threshold must be positive")
    started = time.monotonic()
    if not args.plan_only and not args.iface:
        ap.error("--iface required for the camera or robot")
    if args.backend in ("plan", "astra"):
        meta = plan_field(args.backend, args.instruction, args.model, args.program)
        if args.plan_only:
            print(json.dumps(meta["orchestration"], indent=2))
            sys.exit(0)
        try:
            code = field_program(meta)
        except ValueError as exc:
            ap.error(str(exc))
    else:
        code, meta = cap.generate(args.instruction, args.backend, args.model, args.program,
                                  save_dir=os.path.join(HERE, "programs", "generated"))
        if args.plan_only:
            print(code)
            sys.exit(0)
    if args.timing:
        meta["program_prepare_ms"] = round((time.monotonic()-started)*1000, 3)
    print("program:", meta); print(code)
    robot = G1Revo2Real(args.iface, dry_run=args.dry_run, timing=args.timing)
    robot.allow_walk = args.allow_walk
    if args.touch_threshold is not None:
        robot.hand.TOUCH_THRESHOLD = args.touch_threshold
    api = MonitoredAPI(robot) if args.monitor_grasp else TimingAPI(robot)
    api.search_walk = args.search_walk
    api.level_desk = args.level_desk
    try:
        # Start the RGB-D pipeline and warm the detector before taking the arm.
        # The warm-up observation is never used for planning.
        if args.level_desk:
            robot.camera_frame()
        else:
            api._observe()
        if not args.dry_run:
            input("Robot standing, desk clear except can + tray, e-stop ready. Press Enter to engage the arm ...")
        try:
            if not args.dry_run:
                robot.engage()
            if os.environ.get("CAP_LOOK"):
                api._log("look_for_tags", None, dict(waist_offset_deg=robot.look_for_tags()))
            tries = 1 + max(0, int(os.environ.get("CAP_TASK_RETRIES", "0")))
            for k in range(1, tries + 1):
                ok, err = cap.execute(code, api)
                if ok or args.dry_run:
                    break
                lost = getattr(robot, "balance_lost", None)
                if lost:
                    # the base tilted / the legs stepped: no more arm motion towards the desk. Hold, let the stock
                    # controller settle, then bring the arm home slowly without the guard and stop.
                    print(f"[balance] {lost}: holding the arm, no retry", flush=True)
                    api._log("balance_lost", k, lost)
                    time.sleep(2.0)
                    robot._no_balance_check = True
                    try:
                        robot.move_joints(robot.home_q, 2.5)
                    finally:
                        robot._no_balance_check = False
                    break
                retreat(api, robot)
                if k == tries or getattr(api, "held", None) or getattr(api, "holding", False):
                    break
                print(f"[retry] task attempt {k} failed ({err}); re-looking and trying again", flush=True)
                api._log("task_retry", k, str(err)[:200])
                time.sleep(1.0)
                if os.environ.get("CAP_LOOK"):
                    try:
                        api._log("look_for_tags", k, dict(waist_offset_deg=robot.look_for_tags()))
                    except RuntimeError as e:
                        api._log("look_for_tags", k, str(e)[:200])
        finally:
            if not args.dry_run:
                robot.disengage()
    finally:
        robot.close()
    out = os.path.join(HERE, "results", f"real_{int(time.time())}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    result = dict(meta=meta, ok=ok, error=err, dry_run=args.dry_run, trace=api.trace)
    if args.timing:
        result["timing"] = robot.timing.report()
        print("timing:", result["timing"])
    with open(out, "w") as f:
        json.dump(result, f, indent=1, default=str)
    print("result:", ok, err, "->", out)
    sys.exit(0 if ok else 1)
