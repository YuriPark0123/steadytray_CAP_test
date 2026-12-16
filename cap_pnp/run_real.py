"""Run a CaP program on the real G1 + Revo2 (same program file and API as run_cap.py).

    # 1) dry run on the robot PC: no motor commands, prints the plan, uses the real camera
    python cap_pnp/run_real.py --iface eth0 --dry-run --program cap_pnp/programs/pick_can_place_tray.py
    # 2) live (robot standing in loco mode, zero velocity, e-stop in hand)
    python cap_pnp/run_real.py --iface eth0 --program cap_pnp/programs/pick_can_place_tray.py

The trace (every API call with its result) is written to results/real_<time>.json.
"""
import os, sys, json, time, argparse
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
    """Optional diagnostic. The existing tactile decision remains authoritative."""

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", required=True, help="network interface connected to the robot (e.g. eth0)")
    ap.add_argument("--program", default=os.path.join(HERE, "programs", "pick_can_place_tray.py"))
    ap.add_argument("--backend", default="file", choices=["file", "anthropic"])
    ap.add_argument("--model", default=None, help="model id for --backend anthropic (or $CAP_MODEL)")
    ap.add_argument("--instruction", default="Pick up the can from the desk with a side grasp and put it upright on the tray.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timing", action="store_true",
                    help="record wall-clock sensor and control timings without additional I/O")
    ap.add_argument("--monitor-grasp", action="store_true",
                    help="log extra Revo2 position reads during closure (adds serial latency)")
    args = ap.parse_args()

    started = time.monotonic()
    code, meta = cap.generate(args.instruction, args.backend, args.model, args.program,
                              save_dir=os.path.join(HERE, "programs", "generated"))
    if args.timing:
        meta["program_prepare_ms"] = round((time.monotonic()-started)*1000, 3)
    print("program:", meta); print(code)
    robot = G1Revo2Real(args.iface, dry_run=args.dry_run, timing=args.timing)
    api = MonitoredAPI(robot) if args.monitor_grasp else TimingAPI(robot)
    try:
        # Start the RGB-D pipeline and warm the detector before taking the arm.
        # The warm-up observation is never used for planning.
        api._observe()
        if not args.dry_run:
            input("Robot standing, desk clear except can + tray, e-stop ready. Press Enter to engage the arm ...")
        try:
            if not args.dry_run:
                robot.engage()
            ok, err = cap.execute(code, api)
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
