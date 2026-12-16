"""Two-stage side-grasp search in the hand lab (hand_lab.py).

Stage 1: nominal trial for every (object size, hand roll, object offset in palm frame, closing posture).
Stage 2: the best stage-1 candidates per object size are re-run under perception errors
         (+-1 cm along palm normal / finger direction, +-0.5 cm height). Success also requires a SIDE grasp
         (no hand contact on the object's top face) and an undisturbed approach.

    python cap_pnp/sweep_grasp.py          # -> cap_pnp/results/grasp_sweep.json
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, json, itertools
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hand_lab as H

OBJS = {"can_r32_h12": dict(radius=0.032, half_h=0.06, mass=0.15),
        "bottle_r30_h16": dict(radius=0.030, half_h=0.08, mass=0.20),
        "bottle_r30_h20": dict(radius=0.030, half_h=0.10, mass=0.22)}
# perception error grid: +-1 cm along palm normal (x) and finger direction (z), +-5 mm height (y)
PERT = [(0, 0, 0)] + [(dx, 0, dz) for dx in (-0.01, 0, 0.01) for dz in (-0.01, 0, 0.01) if (dx, dz) != (0, 0)] + \
       [(0, 0.005, 0), (0, -0.005, 0)]
STAGE = os.environ.get("SWEEP_STAGE", "can")


def cands(obj_name):
    """Thumb-first power grasp: approach with the thumb already in opposition (a wall on the near side),
    wrap the four fingers, then flex the thumb. off = object centre in the palm-site frame
    (x: along palm normal, measured from the palm surface; y: up/thumb side; z: along the fingers)."""
    o = OBJS[obj_name]
    out = []
    for roll, press, gy, gz, f1, th in itertools.product(
            [0, 10, 20], [0.010, 0.014, 0.018], [-0.01, 0.0], [0.01, 0.02, 0.03], [1.1, 1.3],
            [(1.5, 0.6), (1.3, 0.8), (1.2, 1.0)]):
        out.append(dict(obj_name=obj_name, obj=o, roll=roll, off=[o["radius"] - press, gy, gz], pre=[th[0], 0, 0, 0, 0, 0],
                        st1=[th[0], 0, f1, f1, f1, f1], st2=[th[0], th[1], f1, f1, f1, f1], tilt_max=12))
    return out


def run(p):
    try:
        return H.trial(p)
    except Exception as e:  # unstable contact etc.
        return dict(ok=False, lift=-1, tilt=180, on_top=True, err=str(e))


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    names = ["can_r32_h12"] if STAGE == "can" else list(OBJS)
    allc = [c for n in names for c in cands(n)]
    with Pool(26) as pool:
        r1 = pool.map(run, allc, chunksize=4)
    stage1 = [dict(c, res=r) for c, r in zip(allc, r1)]
    print("stage1 ok per object:", {n: sum(s["res"]["ok"] for s in stage1 if s["obj_name"] == n) for n in names}, flush=True)
    top = []
    for n in names:
        good = sorted([s for s in stage1 if s["obj_name"] == n and s["res"]["ok"]],
                      key=lambda s: (-s["res"]["lift"], s["res"]["tilt"]))
        top += good
    jobs = [(i, dict({k: v for k, v in c.items() if k != "res"}, off=list(np.add(c["off"], p))))
            for i, c in enumerate(top) for p in PERT]
    with Pool(26) as pool:
        r2 = pool.map(run, [j[1] for j in jobs], chunksize=2)
    agg = {}
    for (i, _), r in zip(jobs, r2):
        agg.setdefault(i, []).append(r)
    table = []
    for i, rs in agg.items():
        c = {k: v for k, v in top[i].items() if k != "res"}
        table.append(dict(params=c, n_ok=sum(r["ok"] for r in rs), n=len(rs),
                          min_lift=min(r["lift"] for r in rs), max_tilt=max(r["tilt"] for r in rs),
                          any_top=any(r.get("on_top") for r in rs)))
    table.sort(key=lambda t: (-t["n_ok"], -t["min_lift"], t["max_tilt"]))
    json.dump(dict(stage1=[dict(params={k: v for k, v in s.items() if k != "res"}, res=s["res"]) for s in stage1],
                   stage2=table), open(os.path.join(HERE, "results", f"grasp_sweep_{STAGE}.json"), "w"))
    for n in names:
        rows = [t for t in table if t["params"]["obj_name"] == n][:3]
        for t in rows:
            p = t["params"]
            print(n, f'{t["n_ok"]}/{t["n"]}', "minlift", round(t["min_lift"], 3), "maxtilt", round(t["max_tilt"], 1),
                  "roll", p["roll"], "off", np.round(p["off"], 3).tolist(), "st2", p["st2"][:3])


if __name__ == "__main__":
    main()
