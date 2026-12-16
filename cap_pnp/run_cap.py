"""Run the Code-as-Policy pick-and-place in MuJoCo.

    # replay the saved program (deterministic; same code that runs on the real robot)
    python cap_pnp/run_cap.py --backend file --program cap_pnp/programs/pick_can_place_tray.py --video out.mp4
    # let an LLM write the program (needs ANTHROPIC_API_KEY)
    python cap_pnp/run_cap.py --backend anthropic --model <model-id>
    # evaluation over randomised layouts (seeded)
    python cap_pnp/run_cap.py --backend file --program ... --episodes 30 --seed 0

Layout randomisation (seeded): can xy +-4 cm, tray xy +-4 cm, tray yaw +-15 deg around task_config's nominal layout.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, json, argparse, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_scene as B
import task_config as C
import cap
from robot import G1Revo2Sim
from api import RobotAPI


def ground_truth_success(sim):
    """Independent of perception: can upright, resting on the tray surface, inside the tray footprint, hand off."""
    op, Ro = sim.body_pose("object"); tp, Rt = sim.body_pose("tray")
    loc = Rt.T @ (op - tp)
    tilt = float(np.degrees(np.arccos(np.clip(Ro[2, 2], -1, 1))))
    inside = abs(loc[0]) < C.TRAY["half"][0] and abs(loc[1]) < C.TRAY["half"][1]
    on = abs(loc[2] - (C.TRAY["half"][2] + C.OBJECT["half_h"])) < 0.01
    touching = len(sim.contacts("object")) > 0
    desk_touch = any(sim.tactile().values())
    out = dict(success=bool(inside and on and tilt < 10 and not touching), tilt=round(tilt, 1),
               obj_in_tray=np.round(loc, 3).tolist(), hand_touching=bool(touching), hand_touching_anything=bool(desk_touch))
    if C.TRAY_VARIANT != "flat":
        # phase B (tray lifted by its handles): can upright relative to the tray and inside it, tray off the desk,
        # held by both hands, near the carry pose, small tilt
        tilt_rel = float(np.degrees(np.arccos(np.clip((Rt.T @ Ro)[2, 2], -1, 1))))
        tray_tilt = float(np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1))))
        surf = tp + Rt[:, 2] * C.TRAY["half"][2]
        carry = np.array([0.3928, 0.0, sim.body_pose("pelvis")[0][2] + 0.0107])
        grip = {sd: sorted(sim.contacts(f"handle_{sd}", sd)) for sd in ("left", "right")}
        lifted = bool(surf[2] > C.DESK["h"] + C.TRAY["half"][2] * 2 + 0.05)
        can_ok = bool(inside and on and tilt_rel < 10)
        out.update(tray_surface=np.round(surf, 3).tolist(), carry_target=np.round(carry, 3).tolist(), can_on_tray=can_ok, tray_lifted=lifted, tray_tilt=round(tray_tilt, 2), can_tilt_rel=round(tilt_rel, 1),
                   carry_err=round(float(np.linalg.norm(surf - carry)), 4), grip=grip,
                   success_lift=bool(can_ok and lifted and tray_tilt < 5 and all(len(g) >= 3 for g in grip.values())))
    return out


def episode(code, layout, video=None, record=False, dr=None):
    xml = B.build(out=os.path.join(HERE, "assets", f"scene_ep_{os.getpid()}.xml"), obj_pos=layout["obj"],
                  tray_pos=layout["tray"], tray_yaw=layout["tray_yaw"], clutter=layout.get("clutter", ()))
    sim = G1Revo2Sim(xml, stand=C.STAND, record=bool(video) or record)
    api = RobotAPI(sim)
    if dr:   # domain randomisation for robustness tests
        b = sim.m.body("object").id; g = sim.m.geom("object_geom").id
        sim.m.body_mass[b] = dr["mass"]; sim.m.body_inertia[b] *= dr["mass"] / C.OBJECT["mass"]
        sim.m.geom_friction[g, 0] = dr["friction"]
        for gg in sim.hand_geoms:
            sim.m.geom_friction[gg, 0] = min(sim.m.geom_friction[gg, 0], dr["friction"] * 1.2)
        api.det_noise = dr["noise"]; api.rng = np.random.default_rng(dr["seed"])
    sim.step(0.5)
    ncl = len(layout.get("clutter", ()))
    cl0 = [sim.body_pose(f"clutter_{k}")[0] for k in range(ncl)]
    t0 = time.time()
    ok, err = cap.execute(code, api)
    sim.step(1.0)
    gt = ground_truth_success(sim)
    if ncl:
        # objects that ride on the tray move with it: compare them in the tray frame
        tp, Rt = sim.body_pose("tray"); moved = []
        for k, cl in enumerate(layout["clutter"]):
            p1 = sim.body_pose(f"clutter_{k}")[0]
            if cl.get("on") == "tray":
                d = 0.0   # judged by staying on the tray (it is carried along)
                loc = Rt.T @ (p1 - tp)
                if abs(loc[0]) > C.TRAY["half"][0] or abs(loc[1]) > C.TRAY["half"][1] or loc[2] < 0:
                    moved.append(k)
            elif np.linalg.norm(p1 - cl0[k]) > 0.015:
                moved.append(k)
        gt["clutter_moved"] = moved
        gt["success_clean"] = bool(gt.get("success_lift", gt["success"]) and not moved)
    if video:
        sim.save_video(video)
    os.remove(xml)
    return dict(layout=layout, dr=dr, program_ok=ok, error=err, sim_time=round(sim.d.time, 1), wall=round(time.time() - t0, 1),
                **gt, trace=api.trace)


def _tray_dist(p, tray_xy, yaw):
    """Distance from a point to the tray's outer rectangle (0 inside)."""
    c, s_ = np.cos(-yaw), np.sin(-yaw)
    loc = np.array([[c, -s_], [s_, c]]) @ (np.asarray(p) - tray_xy)
    ox, oy = C.TRAY.get("outer", C.TRAY["half"][:2])
    return float(np.linalg.norm(np.maximum(np.abs(loc) - [ox, oy], 0)))


def sample_clutter_layout(rng):
    """Randomised tray / can pose plus 3-6 objects on the desk and 0-2 on the tray (some carry other tag ids)."""
    for _ in range(200):
        tray = np.array([C.TRAY_XY[0] + rng.uniform(-0.03, 0.03), C.TRAY_XY[1] + rng.uniform(-0.03, 0.03)])
        yaw = C.TRAY_YAW + np.radians(rng.uniform(-10, 10))
        obj = np.array([C.OBJECT_XY[0] + rng.uniform(-0.03, 0.03), C.OBJECT_XY[1] + rng.uniform(-0.025, 0.025)])
        if _tray_dist(obj, tray, yaw) > C.OBJECT["radius"] + 0.02:
            break
    clutter = []
    placed = [(obj, C.OBJECT["radius"] + 0.06)]
    for _ in range(int(rng.integers(3, 7))):
        for _ in range(100):
            kind = "box" if rng.random() < 0.5 else "cyl"
            size = (rng.uniform(0.02, 0.045), rng.uniform(0.02, 0.045), rng.uniform(0.03, 0.09)) if kind == "box" else \
                   (rng.uniform(0.02, 0.04), rng.uniform(0.03, 0.09))
            rad = np.hypot(size[0], size[1]) if kind == "box" else size[0]
            p = np.array([rng.uniform(0.28, 0.80), rng.uniform(-0.50, 0.50)])
            if _tray_dist(p, tray, yaw) < rad + 0.03 or any(np.linalg.norm(p - q) < rad + r for q, r in placed):
                continue
            clutter.append(dict(type=kind, pos=tuple(p), yaw=float(rng.uniform(-np.pi, np.pi)), size=size,
                                tag=int(rng.choice([2, 3, 4, 5])) if rng.random() < 0.4 else None))
            placed.append((p, rad + 0.01)); break
    on_tray = []
    for _ in range(int(rng.integers(0, 3))):
        for _ in range(100):
            r = rng.uniform(0.02, 0.03); hh = rng.uniform(0.02, 0.05)
            uv = np.array([rng.uniform(-0.02, 0.11), rng.uniform(-0.17, 0.17)])
            if np.linalg.norm(uv - C.TRAY_TAG_OFFSET) < 0.07 or any(np.linalg.norm(uv - q) < r + 0.03 + rr for q, rr in on_tray):
                continue
            clutter.append(dict(type="cyl", pos=tuple(uv), size=(r, hh), on="tray", mass=0.05,
                                tag=int(rng.choice([2, 3, 4, 5])) if rng.random() < 0.4 else None))
            on_tray.append((uv, r)); break
    return dict(obj=tuple(obj), tray=tuple(tray), tray_yaw=float(yaw), clutter=clutter)


def sample_layout(rng):
    return dict(obj=(C.OBJECT_XY[0] + rng.uniform(-0.04, 0.04), C.OBJECT_XY[1] + rng.uniform(-0.04, 0.04)),
                tray=(C.TRAY_XY[0] + rng.uniform(-0.04, 0.04), C.TRAY_XY[1] + rng.uniform(-0.04, 0.04)),
                tray_yaw=C.TRAY_YAW + np.radians(rng.uniform(-15, 15)))


def _job(a):
    code, layout, dr = a
    try:
        return episode(code, layout, dr=dr)
    except Exception as e:
        return dict(layout=layout, program_ok=False, error=f"crash {type(e).__name__}: {e}", success=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="file", choices=["file", "anthropic"])
    ap.add_argument("--program", default=os.path.join(HERE, "programs", "pick_can_place_tray.py"))
    ap.add_argument("--model", default=None, help="model id for --backend anthropic (or $CAP_MODEL)")
    ap.add_argument("--instruction", default="Pick up the can from the desk with a side grasp and put it upright on the tray.")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "cap_eval.json"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--clutter", action="store_true", help="randomised layout with 3-6 objects on the desk, 0-2 on the tray")
    ap.add_argument("--dr", action="store_true", help="randomise can mass, friction 0.6-1.0, +5 mm detection noise")
    ap.add_argument("--mass_lo", type=float, default=0.08)
    ap.add_argument("--mass_hi", type=float, default=0.20)
    args = ap.parse_args()

    code, meta = cap.generate(args.instruction, args.backend, args.model, args.program,
                              save_dir=os.path.join(HERE, "programs", "generated"))
    print("program:", meta)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.episodes == 1:
        layout = dict(obj=C.OBJECT_XY, tray=C.TRAY_XY, tray_yaw=C.TRAY_YAW)
        if args.clutter:
            layout = sample_clutter_layout(np.random.default_rng(args.seed))
        r = episode(code, layout, video=args.video)
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}, indent=1))
        for t in r["trace"]:
            if t["fn"] in ("log", "fail", "plan_side_grasp", "plan_place", "register_held", "on_tray", "is_grasped", "plan_tray_grasp", "grip_handles", "handles_grasped", "lift_tray", "level_tray", "move_tray_to", "detect_obstacles", "refine_grasp"):
                print("  ", t["fn"], t["args"], t["out"])
        json.dump(dict(meta=meta, episodes=[r]), open(args.out, "w"), indent=1, default=str)
    else:
        from multiprocessing import Pool
        rng = np.random.default_rng(args.seed)
        layouts = [sample_clutter_layout(rng) if args.clutter else sample_layout(rng) for _ in range(args.episodes)]
        drs = [dict(mass=float(rng.uniform(args.mass_lo, args.mass_hi)), friction=float(rng.uniform(0.6, 1.0)), noise=0.005, seed=int(rng.integers(1 << 30)))
               if args.dr else None for _ in layouts]
        with Pool(args.workers) as pool:
            res = pool.map(_job, [(code, l, d) for l, d in zip(layouts, drs)])
        n = sum(r["success"] for r in res)
        print(f"success {n}/{len(res)} ({100 * n / len(res):.0f}%)  program_ok {sum(r['program_ok'] for r in res)}")
        if C.TRAY_VARIANT != "flat":
            nl = sum(bool(r.get("success_lift")) for r in res); nc = sum(bool(r.get("success_clean", r.get("success_lift"))) for r in res)
            print(f"success_lift {nl}/{len(res)}  success_clean (no other object moved) {nc}/{len(res)}")
        for i, r in enumerate(res):
            if not r.get("success_clean", r.get("success_lift", r["success"])):
                print(" fail ep", i, r.get("error"), {k: r.get(k) for k in ("tilt", "tray_tilt", "can_on_tray", "tray_lifted", "clutter_moved", "dr")})
        json.dump(dict(meta=meta, seed=args.seed, n=len(res), success=n, episodes=res), open(args.out, "w"), indent=1, default=str)
