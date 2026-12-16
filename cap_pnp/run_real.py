"""Run a CaP program on the real G1 + Revo2 (same program file and API as run_cap.py).

    # 1) dry run on the robot PC: no motor commands, prints the plan, uses the real camera
    python cap_pnp/run_real.py --iface eth0 --dry-run --program cap_pnp/programs/pick_can_place_tray.py
    # 2) live (robot standing in loco mode, zero velocity, e-stop in hand)
    python cap_pnp/run_real.py --iface eth0 --program cap_pnp/programs/pick_can_place_tray.py
    # handle tray: can stage only (no posts needed) / full program (needs both hands: --left-hand)
    python cap_pnp/run_real.py --iface eth0 --program cap_pnp/programs/pick_can_place_handle_tray.py
    python cap_pnp/run_real.py --iface eth0 --left-hand --program cap_pnp/programs/pick_can_place_tray_lift.py

The trace (every API call with its result) is written to results/real_<time>.json.
"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cap
from api import RobotAPI
from real_robot import G1Revo2Real

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", required=True, help="network interface connected to the robot (e.g. eth0)")
    ap.add_argument("--program", default=os.path.join(HERE, "programs", "pick_can_place_tray.py"))
    ap.add_argument("--backend", default="file", choices=["file", "anthropic"])
    ap.add_argument("--model", default=None, help="model id for --backend anthropic (or $CAP_MODEL)")
    ap.add_argument("--instruction", default="Pick up the can from the desk with a side grasp and put it upright on the tray.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--left-hand", action="store_true",
                    help="also open the LEFT Revo2 (port / id VERIFY, see Revo2Adapter); needed for the handle stage")
    args = ap.parse_args()

    code, meta = cap.generate(args.instruction, args.backend, args.model, args.program,
                              save_dir=os.path.join(HERE, "programs", "generated"))
    print("program:", meta); print(code)
    robot = G1Revo2Real(args.iface, dry_run=args.dry_run, left_hand=args.left_hand)
    if not args.left_hand:
        print("left hand NOT connected (commands stored only): two-hand stages will fail at handles_grasped()")
    api = RobotAPI(robot)
    if not args.dry_run:
        input("Robot standing, desk clear except can + tray, e-stop ready. Press Enter to engage the arm ...")
        robot.engage()
    try:
        ok, err = cap.execute(code, api)
    finally:
        if not args.dry_run:
            # handing the arms back to the locomotion controller swings them to its default pose: never do that
            # with the hands next to the tray (or holding it)
            if api.holding_tray:
                input("TRAY IN THE HANDS: take / support the tray, then press Enter to release the arms ...")
            else:
                try:
                    api.safe_retract()
                except Exception as e:  # noqa: BLE001
                    print("safe_retract failed:", e)
                    input("Arms NOT retracted: clear the area around the hands, then press Enter to release them ...")
            robot.disengage()
        robot.close()
    out = os.path.join(HERE, "results", f"real_{int(time.time())}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(meta=meta, ok=ok, error=err, dry_run=args.dry_run, trace=api.trace), open(out, "w"), indent=1, default=str)
    print("result:", ok, err, "->", out)
