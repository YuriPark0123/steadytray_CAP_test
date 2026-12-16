"""Re-run one evaluation episode (same layout / randomisation) with video.

    python cap_pnp/record_episode.py results/final_ref_dr_seed2.json 0 videos/dr_ep0.mp4 [program.py]
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_cap as RC, cap
src, idx, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
prog = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, "programs", "pick_can_place_tray.py")
e = json.load(open(src if os.path.isabs(src) else os.path.join(HERE, src)))["episodes"][idx]
code, _ = cap.generate("x", "file", program_file=prog)
r = RC.episode(code, e["layout"], video=out if os.path.isabs(out) else os.path.join(HERE, out), dr=e.get("dr"))
print("success", r["success"], "error", r["error"], "tilt", r["tilt"], "same as eval:", r["success"] == e["success"])
