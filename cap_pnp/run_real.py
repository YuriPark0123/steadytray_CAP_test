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


class MonitoredAPI(RobotAPI):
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
    ap.add_argument("--monitor-grasp", action="store_true",
                    help="log extra Revo2 position reads during closure (adds serial latency)")
    args = ap.parse_args()

    code, meta = cap.generate(args.instruction, args.backend, args.model, args.program,
                              save_dir=os.path.join(HERE, "programs", "generated"))
    print("program:", meta); print(code)
    robot = G1Revo2Real(args.iface, dry_run=args.dry_run)
    api = MonitoredAPI(robot) if args.monitor_grasp else RobotAPI(robot)
    if not args.dry_run:
        input("Robot standing, desk clear except can + tray, e-stop ready. Press Enter to engage the arm ...")
        robot.engage()
    try:
        ok, err = cap.execute(code, api)
    finally:
        if not args.dry_run:
            robot.disengage()
        robot.close()
    out = os.path.join(HERE, "results", f"real_{int(time.time())}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(meta=meta, ok=ok, error=err, dry_run=args.dry_run, trace=api.trace), open(out, "w"), indent=1, default=str)
    print("result:", ok, err, "->", out)
