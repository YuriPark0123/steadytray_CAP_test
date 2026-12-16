"""Headless sim2sim evaluation of SteadyTray policy in MuJoCo.

Same control loop as deploy/deploy_mujoco/deploy_mujoco.py, but without viewer,
with velocity-command scenarios, metrics, and optional offscreen video.
Run: python sim2sim_eval/eval_mujoco.py  (--repo defaults to the repo containing this file)
"""
import argparse, os, sys, json, time
from collections import deque
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p.add_argument("--policy", default="exported/policy_9999.pt")
p.add_argument("--config", default="deploy/configs/g1_29dof_walk.yaml")
p.add_argument("--out", required=True)
p.add_argument("--duration", type=float, default=20.0)
p.add_argument("--video", nargs="*", default=[])
p.add_argument("--scenarios", nargs="*", default=None)
p.add_argument("--zero_object_obs", action="store_true", help="ablation: feed zeros as object obs")
p.add_argument("--obs_hz", type=float, default=0, help="object obs update rate (0 = every control step)")
p.add_argument("--obs_delay", type=float, default=0.0, help="object obs latency [s]")
p.add_argument("--pos_noise", type=float, default=0.0, help="gaussian std on object pos [m]")
p.add_argument("--rot_noise_deg", type=float, default=0.0, help="gaussian std on object rotation [deg]")
p.add_argument("--obj_mass", type=float, default=None, help="override cup mass [kg] (inertia scaled)")
p.add_argument("--tag", default="")
p.add_argument("--warm_start", action="store_true", help="before first delayed obs is available, use current true obs (tag already tracked before policy start)")
args = p.parse_args()
rng = np.random.default_rng(0)

os.chdir(args.repo)
sys.path.insert(0, os.path.join(args.repo, "deploy"))
sys.path.insert(0, os.path.join(args.repo, "deploy", "deploy_mujoco"))
import torch, mujoco
torch.set_num_threads(1)
from scripts.policy_runner import compute_policy_action, detect_policy_type, detect_encoder_obs_size
from scripts.config import Config
from deploy_mujoco import pd_control, get_object_pose

# scenario: list of (t_start, cmd[vx, vy, wz])
SCEN = {
    "stand":     [(0, [0.0, 0.0, 0.0])],
    "fwd_0.5":   [(0, [0.5, 0.0, 0.0])],
    "back_0.3":  [(0, [-0.3, 0.0, 0.0])],
    "side_0.3":  [(0, [0.0, 0.3, 0.0])],
    "yaw_0.4":   [(0, [0.0, 0.0, 0.4])],
    "mixed":     [(0, [0.0, 0.0, 0.0]), (2, [0.5, 0.0, 0.0]), (6, [0.0, 0.0, 0.0]),
                  (8, [0.3, 0.0, 0.4]), (12, [-0.3, 0.0, 0.0]), (15, [0.0, -0.3, -0.4]), (18, [0.0, 0.0, 0.0])],
}
names = args.scenarios or list(SCEN)
os.makedirs(args.out, exist_ok=True)

config = Config(args.config)
policy = torch.jit.load(args.policy)
ptype = detect_policy_type(policy)
enc_dim = detect_encoder_obs_size(policy) if ptype == "distillation" else None
print("policy type", ptype, "encoder dim", enc_dim)


def cmd_at(sc, t):
    c = sc[0][1]
    for ts, cc in sc:
        if t >= ts:
            c = cc
    return np.array(c, dtype=np.float32)


def tilt_deg(xmat):
    return float(np.degrees(np.arccos(np.clip(xmat.reshape(3, 3)[2, 2], -1, 1))))


def run(name):
    sc = SCEN[name]
    m = mujoco.MjModel.from_xml_path(config.xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = config.simulation_dt
    action = np.zeros(config.num_actions, dtype=np.float32)
    target = config.default_angles[config.policy_to_robot].copy()
    fs = deque(maxlen=5)
    for _ in range(5):
        fs.append(np.zeros(config.num_obs, dtype=np.float32)); mujoco.mj_step(m, d)
    efs = deque(maxlen=32)
    if enc_dim is not None:
        for _ in range(32):
            efs.append(np.zeros(enc_dim, dtype=np.float32))

    pelvis = m.body("pelvis").id; plate = m.body("plate").id; obj = m.body("object").id
    if args.obj_mass is not None:
        s = args.obj_mass / m.body_mass[obj]
        m.body_mass[obj] *= s; m.body_inertia[obj] *= s
    obs_hist = []  # (time, obs) for delay
    held = None; last_upd = -1e9
    renderer = None; frames = []
    if name in args.video:
        renderer = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = pelvis; cam.distance = 2.2; cam.elevation = -20; cam.azimuth = 135

    log = dict(t=[], pelvis_z=[], obj_tilt=[], plate_tilt=[], obj_rel_xy=[], obj_rel_z=[], cmd=[], base_xy=[])
    n_steps = int(args.duration / m.opt.timestep)
    counter = 0; fail = None; t_compute = []
    for i in range(n_steps):
        tau = pd_control(target, d.qpos[7:7 + config.num_actions], config.kps, 0, d.qvel[6:6 + config.num_actions], config.kds)
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)
        counter += 1
        t = d.time
        if counter % config.control_decimation == 0:
            cmd = cmd_at(sc, t)
            qj = d.qpos[7:7 + config.num_actions].astype(np.float32)
            dqj = d.qvel[6:6 + config.num_actions].astype(np.float32)
            quat = d.qpos[3:7].astype(np.float32); omega = d.qvel[3:6].astype(np.float32)
            oo = None
            if enc_dim is not None:
                oo = get_object_pose(d, m)
                if args.pos_noise or args.rot_noise_deg:
                    from scipy.spatial.transform import Rotation as R
                    oo = oo.copy(); oo[:3] += rng.normal(0, args.pos_noise, 3)
                    q = R.from_quat([oo[4], oo[5], oo[6], oo[3]])
                    q = R.from_rotvec(np.radians(rng.normal(0, args.rot_noise_deg, 3))) * q
                    xyzw = q.as_quat(); oo[3:] = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]
                obs_hist.append((t, oo))
                avail = [o for (tt, o) in obs_hist if tt <= t - args.obs_delay]
                obs_hist = [(tt, o) for (tt, o) in obs_hist if tt > t - args.obs_delay - 0.1]
                if args.obs_hz <= 0 or t - last_upd >= 1.0 / args.obs_hz - 1e-9:
                    if avail:
                        held = avail[-1]; last_upd = t
                oo = held if held is not None else (obs_hist[0][1] if args.warm_start else np.zeros_like(oo))
                if args.zero_object_obs:
                    oo = np.zeros_like(oo)
            t0 = time.perf_counter()
            action, target = compute_policy_action(policy=policy, frame_stack=fs, qj=qj, dqj=dqj, quat=quat,
                                                   omega=omega, cmd=cmd, previous_action=action, config=config,
                                                   object_obs=oo, policy_type=ptype, encoder_frame_stack=efs)
            t_compute.append(time.perf_counter() - t0)
            # metrics @50Hz
            pr = d.xmat[plate].reshape(3, 3)
            rel = pr.T @ (d.xpos[obj] - d.xpos[plate])
            log["t"].append(t); log["pelvis_z"].append(float(d.xpos[pelvis][2]))
            log["obj_tilt"].append(tilt_deg(d.xmat[obj])); log["plate_tilt"].append(tilt_deg(d.xmat[plate]))
            log["obj_rel_xy"].append(float(np.linalg.norm(rel[:2]))); log["obj_rel_z"].append(float(rel[2]))
            log["cmd"].append(cmd.tolist()); log["base_xy"].append(d.xpos[pelvis][:2].tolist())
            if fail is None:
                if d.xpos[pelvis][2] < 0.45: fail = ("robot_fall", t)
                elif log["obj_tilt"][-1] > 45: fail = ("object_tipped", t)
                elif rel[2] < 0 or abs(rel[0]) > 0.127 or abs(rel[1]) > 0.176: fail = ("object_off_tray", t)
                elif d.xpos[plate][2] < 0.6: fail = ("tray_dropped", t)
        if renderer is not None and counter % 20 == 0:  # 25 fps
            renderer.update_scene(d, cam); frames.append(renderer.render().copy())

    if renderer is not None:
        import imageio
        imageio.mimsave(os.path.join(args.out, f"{name}.mp4"), frames, fps=25)
    ot = np.array(log["obj_tilt"]); pt = np.array(log["plate_tilt"])
    bxy = np.array(log["base_xy"])
    res = dict(scenario=name, success=fail is None, fail=fail,
               obj_tilt_mean=float(ot.mean()), obj_tilt_max=float(ot.max()),
               plate_tilt_mean=float(pt.mean()), plate_tilt_max=float(pt.max()),
               obj_slide_max_m=float(np.max(np.abs(np.array(log["obj_rel_xy"]) - log["obj_rel_xy"][0]))),
               pelvis_z_min=float(min(log["pelvis_z"])),
               base_disp_m=float(np.linalg.norm(bxy[-1] - bxy[0])),
               policy_ms_mean=1e3 * float(np.mean(t_compute)), policy_ms_max=1e3 * float(np.max(t_compute)))
    with open(os.path.join(args.out, f"{name}_log.json"), "w") as f:
        json.dump(log, f)
    return res


results = []
for n in names:
    r = run(n); results.append(r)
    print(json.dumps(r), flush=True)
with open(os.path.join(args.out, "summary.json"), "w") as f:
    json.dump(results, f, indent=1)
