"""One continuous MuJoCo simulation from CaP pick-and-place to SteadyTray walking.

    python cap_pnp/run_chain.py --video chain.mp4
    python cap_pnp/run_chain.py --policy exported/policy_post.pt --seed 4
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

import carry_config as K  # load the carry layout before build_scene
import carry_scene
import task_config as C
import cap
import language_carry
from inference_clock import during_inference
import policy_orchestrator as orchestrator
from carry_robot import G1CarrySim
from carry_api import CarryAPI

HERE = Path(__file__).resolve().parent
INSTRUCTION = ("Place the can upright near the tray centre. Pick up the tray by both handles, "
               "back away, turn around to the left, walk forward for 5 s and stop.")


def layout(args):
    offset = np.array([args.start_back, args.start_side])
    tray = np.array(C.TRAY_XY)
    yaw = C.TRAY_YAW
    if args.seed is not None:
        rng = np.random.default_rng(args.seed)
        offset += rng.uniform([0, -0.02], [0.04, 0.02])
        tray += rng.uniform([-0.005, -0.02], [0.005, 0.02])
        yaw += np.radians(rng.uniform(-3, 3))
        C.DESK["h"] = rng.uniform(0.725, 0.735)
        C.OBJECT.update(radius=rng.uniform(0.030, 0.034), half_h=rng.uniform(0.055, 0.065),
                        mass=rng.uniform(0.12, 0.20))
    return dict(seed=args.seed, offset=offset.tolist(), tray_pos=(tray + offset).tolist(),
                tray_yaw=float(yaw), desk_h=C.DESK["h"], obj_pos=(C.OBJECT_XY + offset).tolist(),
                obj=C.OBJECT.copy())


def summarize(sim, api, ok, err, goal="carried"):
    final = sim.state()
    walk = sim.log[getattr(api, "walk_start", len(sim.log)):]
    metrics = None
    dist = 0.0
    if walk:
        xy = np.array([r.pelvis_xy for r in walk])
        dist = float(np.max(np.linalg.norm(xy - xy[0], axis=1)))
        tilt = np.array([r.tray_tilt for r in walk])
        metrics = dict(tray_tilt_mean=round(float(tilt.mean()), 2), tray_tilt_max=float(tilt.max()),
                       obj_tilt_max=max(r.can_tilt for r in walk), min_contacts=min(min(r.contacts) for r in walk),
                       max_displacement_m=round(dist, 3), samples=len(walk))
    errors = np.asarray(sim.pose_errors)
    vision = None
    if len(errors):
        vision = dict(samples=len(errors), max_abs_xyz_mm=(np.max(abs(errors[:, :3]), axis=0)*1000).round(2).tolist(),
                      max_yaw_deg=round(float(np.degrees(abs(errors[:, 3]).max())), 2))
    # Independent of program termination. A no-op or an empty-handed walk cannot pass.
    success = bool(ok and walk and dist > 0.20 and final["can_on_tray"] and min(final["post_contacts"])
                   and all(r.stable() for r in walk))
    if goal in ("placed", "handles", "lifted"):
        success = bool(ok and final["can_on_tray"] and not sim.desk_contacts)
        if goal == "handles":
            success = success and sim.mode == "cap" and min(final["post_contacts"]) >= 2
        elif goal == "lifted":
            success = success and sim.mode == "policy" and hasattr(api, "walk_start") and min(final["post_contacts"]) > 0
    return dict(success=success, goal=goal, program_ok=ok, error=err, sim_time=round(float(sim.d.time), 2),
                final=final, carry=metrics, tray_vision=vision, desk_contacts=sorted(sim.desk_contacts),
                timeline=[r._asdict() for r in sim.log[::25]], trace=api.trace)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--program", help="replay a trusted file or a restricted local plan")
    ap.add_argument("--backend", choices=["file", "anthropic", "astra", "local", "plan"],
                    help="default: astra via Codex for --instruction, otherwise file")
    ap.add_argument("--model")
    ap.add_argument("--handoff", choices=["preplanned", "live", "contract"], default="preplanned",
                    help="preplanned uses local conditions, contract asks Astra to prepare the receiver state after placement, live reselects after grip")
    ap.add_argument("--instruction", help="Astra selects policies from policy_catalog.json by default")
    ap.add_argument("--generate-only", action="store_true", help="print and save the program without moving")
    ap.add_argument("--policy", help="JIT policy (default: carry_config.POLICY)")
    ap.add_argument("--elbow-bias", type=float, default=K.ELBOW_BIAS, help="flexion correction in radians")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--states", type=Path, help="save 20 Hz MuJoCo poses for deferred rendering (.npz)")
    ap.add_argument("--out", type=Path, default=HERE / "results/chain.json")
    ap.add_argument("--start_back", type=float, default=0.0, help="metres behind the nominal stance")
    ap.add_argument("--start_side", type=float, default=0.0, help="metres to the right")
    ap.add_argument("--seed", type=int, help="randomize layout, desk height, can size and mass")
    ap.add_argument("--gt_servo", action="store_true", help="diagnostic: use simulator tray pose for final approach")
    args = ap.parse_args()
    backend = args.backend or ("astra" if args.instruction is not None else "file")
    if args.handoff in ("live", "contract") and backend != "astra":
        ap.error("online handoff requires Astra")
    if args.program and backend not in ("file", "plan"):
        ap.error("choose either a program to replay or an instruction to generate")
    if args.instruction is not None and backend in ("file", "plan"):
        ap.error("replay does not use instructions")
    if backend in ("astra", "local") and args.instruction is None:
        ap.error(f"--backend {backend} needs --instruction")
    if backend == "plan" and not args.program:
        ap.error("--backend plan needs --program")
    def generate():
        return language_carry.generate(args.instruction, args.model, args.out.parent / "generated", backend)

    streaming = backend in ("astra", "local") and not args.generate_only
    try:
        if streaming:
            code, meta = None, {}
        elif backend in ("astra", "local"):
            code, meta = generate()
        elif backend == "plan":
            code = Path(args.program).read_text()
            meta = dict(backend="plan", source=args.program, code=code)
            calls = orchestrator.calls(code)
            if calls and calls[0][0] == "goal":
                meta["orchestration"] = orchestrator.compile_plan(code)
            else:
                language_carry.parse_program(code)
        else:
            code, meta = cap.generate(args.instruction or INSTRUCTION, backend, args.model,
                                      args.program or str(HERE / "programs/pick_place_carry.py"),
                                      save_dir=HERE / "programs/generated", carry=True)
    except (ValueError, SyntaxError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        ap.error(str(exc))
    if "orchestration" in meta:
        meta["handoff"] = args.handoff if backend == "astra" else "replay"
    execute = language_carry.execute if backend in ("astra", "local", "plan") else cap.execute
    if not streaming and (backend in ("astra", "local", "plan") or args.generate_only):
        print("Program:", meta.get("saved", args.program or backend), "\n" + code, flush=True)
    if args.generate_only:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(dict(program=meta), ensure_ascii=False, indent=2) + "\n")
        return 0
    scene = layout(args)
    with tempfile.TemporaryDirectory() as tmp:
        xml = carry_scene.build(out=os.path.join(tmp, "scene.xml"), obj_pos=scene["obj_pos"],
                                tray_pos=scene["tray_pos"], tray_yaw=scene["tray_yaw"], offset=scene["offset"])
        sim = G1CarrySim(xml, stand=C.STAND, record=bool(args.video or args.states), policy_path=args.policy)
        sim.elbow_bias = args.elbow_bias
        try:
            if args.states:
                args.states.parent.mkdir(exist_ok=True, parents=True)
                sim.states_path = args.states
            if args.video:
                args.video.parent.mkdir(exist_ok=True, parents=True)
                sim.start_video(str(args.video))
            api = CarryAPI(sim)
            api.vision_servo = not args.gt_servo
            t0 = time.monotonic()
            if streaming:
                try:
                    code, meta = during_inference(api, "planning", generate)
                except (ValueError, SyntaxError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                    ap.error(str(exc))
                if "orchestration" in meta:
                    meta["handoff"] = args.handoff
                print("Program:", meta["saved"], "\n" + code, flush=True)
            if any(stage["policy"] == "steadytray" for stage in meta.get("orchestration", {}).get("stages", [])):
                sim.prepare_policy()
            sim.step(0.5)
            if "orchestration" in meta:
                ok, err = orchestrator.execute(api, language_carry.CarrySkills(api), meta, handoff=args.handoff,
                                               wait_for=lambda call: during_inference(api, "handoff", call),
                                               wait_prepare=lambda call: during_inference(api, "preparation", call))
            else:
                ok, err = execute(code, api)
            res = summarize(sim, api, ok, err, meta.get("orchestration", {}).get("goal", "carried"))
            res.update(noslip_iterations=sim.noslip, elbow_bias=sim.elbow_bias, layout=scene, program=meta,
                       policy=(args.policy or K.POLICY) if sim.mode == "policy" else None,
                       vision_servo=api.vision_servo, timing=sim.timing_report(),
                       wall=round(time.monotonic() - t0, 1))
        finally:
            sim.close()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("trace", "timeline")}, indent=1))
    for t in api.trace:
        if t["fn"] in ("bridge_contract", "inference_clock", "view_search", "view_recovered", "approach_walk", "select_policy", "policy_complete", "policy_handoff", "orchestration_failed",
                       "grasp_handles", "lift_tray", "align_to_tray", "grasp_tray", "carry_walk", "turn_left", "turn_right",
                       "walk_forward", "stopped_distance", "place_can", "grasp_support",
                       "adjust_grasp", "retry_grasp", "verify_lift", "handle_support", "adjust_handle", "fail"):
            print(t["fn"], t["args"], t["out"])
    return 0 if res["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
