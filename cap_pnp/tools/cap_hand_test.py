"""CaP stage 2: hand-only grasp test on a real Revo2 (no arm / leg commands).

MOVES THE FINGERS of the chosen hand (--side right|left). Hold the can in the hand (or keep the hand free) before each step.
Runs the CaP grasp postures from grasp_config.py through the same Revo2Adapter that run_real.py uses, and
prints the commanded vs measured finger angles and the fingertip touch flags after every step.

Steps (Enter = next, q = abort and open):
  open -> pre_grasp (thumb opposed) -> wrap (4 fingers close) -> squeeze (thumb flex) -> release
release order = thumb flex open -> fingers open -> thumb opposition open (same as api.release_object)

--handle: the tray post-handle grip instead (grasp_config HANDLE_*): open -> fingers 30 % -> thumb wraps -> fingers
close -> release. Put the post handle (or a ~25 mm rod) in the palm before "thumb wraps".

Usage: python cap_pnp/tools/cap_hand_test.py [--side left] [--handle] [--port /dev/...] [--id 0x7E] [--auto 1.5]
  (--auto: no Enter, wait N s per step; left-hand port / id default to Revo2Adapter's VERIFY values)
"""
import argparse, os, sys, time
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import grasp_config as G  # noqa: E402
from real_robot import Revo2Adapter  # noqa: E402

NAMES = ["thumb_opp", "thumb_flex", "index", "middle", "ring", "pinky"]


def show(hand, label, target):
    q = np.array(hand.get_positions()); t = hand.touch()
    tq = " ".join(f"{n}={a:.2f}/{b:.2f}" for n, a, b in zip(NAMES, target, q))
    touched = [k for k, v in t.items() if v]
    print(f"[{label:9s}] cmd/meas rad: {tq}\n            touch: {touched or 'none'}")
    if hasattr(hand, "raw_touch"):
        print(f"            raw: {hand.raw_touch()}")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", type=float, default=0.0)
    ap.add_argument("--side", choices=["right", "left"], default="right")
    ap.add_argument("--handle", action="store_true", help="post-handle grip postures instead of the can grasp")
    ap.add_argument("--port", default=None)
    ap.add_argument("--id", default=None, help="slave id, e.g. 0x7E")
    args = ap.parse_args()

    def wait(msg):
        if args.auto > 0:
            print(f"--> {msg}"); time.sleep(args.auto); return True
        return input(f"--> {msg} [Enter / q] ").strip().lower() != "q"

    rel1 = [G.SQUEEZE[0], 0.0] + list(G.SQUEEZE[2:])   # thumb flex open
    rel2 = [G.SQUEEZE[0], 0.0, 0, 0, 0, 0]              # fingers open
    steps = [("open", G.OPEN, "open the hand"),
             ("pre_grasp", G.PRE, "thumb into opposition (put the can against the palm)"),
             ("wrap", G.WRAP, "close the 4 fingers"),
             ("squeeze", G.SQUEEZE, "flex the thumb onto the can"),
             ("rel_thumb", rel1, "release: thumb flex open"),
             ("rel_fing", rel2, "release: fingers open"),
             ("open", G.OPEN, "release: thumb opposition open")]
    if args.handle:
        steps = [("open", G.OPEN, "open the hand"),
                 ("h_open", G.HANDLE_OPEN, "fingers ~30 % flexed, thumb straight (put the post in the palm)"),
                 ("h_thumb", G.HANDLE_THUMB, "thumb wraps the post"),
                 ("h_grip", G.HANDLE_GRIP, "four fingers close on the post"),
                 ("h_open", G.HANDLE_OPEN, "release: fingers back to 30 %"),
                 ("open", G.OPEN, "release: open")]

    hand = Revo2Adapter(dry_run=False, side=args.side, port=args.port,
                        slave_id=None if args.id is None else int(args.id, 0))
    try:
        show(hand, "start", [0] * 6)
        for label, q, msg in steps:
            if not wait(msg):
                break
            hand.set_positions(q); time.sleep(1.2)
            t = show(hand, label, q)
            if label in ("squeeze", "h_grip"):
                ok = t["thumb"] and sum(t[f] for f in ("index", "middle", "ring", "pinky")) >= 2
                print(f"            is_grasped() would return {ok}")
    except KeyboardInterrupt:
        pass
    finally:
        print("opening hand"); hand.set_positions(G.OPEN); time.sleep(1.0)
        hand.close()


if __name__ == "__main__":
    main()
