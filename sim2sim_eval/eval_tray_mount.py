"""Compare tray mounting variants for the SteadyTray policy in MuJoCo (paired randomized episodes).

Variants (built from deploy/deploy_mujoco/g1_xml/g1_tray_holder.xml):
  holder        : original — tray rests (friction only) on the 3D-printed holder shelves (~0.21 kg each)
  holder_fixed  : same holders, tray rigidly welded to both wrists       (isolates the effect of fixing)
  revo2         : holders removed, BrainCo Revo 2 approximated as rigid body (0.383 kg, 160 x 76 x 30 mm,
                  COM ~10.6 cm from wrist-yaw axis), tray rigidly welded to both hands
  revo2_heavy   : same with 0.50 kg hands (margin for Touch-variant / mounting adapter mass)

Each episode (same seed across variants): random cup pose on tray (x +-5 cm, y +-8 cm, yaw), cup mass,
friction, random joystick-like command sequence (bang-bang, like the real remote), camera-like object obs
(30 Hz, delay, noise). Level "hard" adds base velocity pushes and larger delay.

Usage: python -I eval_tray_mount.py --out DIR --episodes 50 --workers 24
"""
import argparse, json, os, sys, time, xml.etree.ElementTree as ET
from collections import deque
from multiprocessing import Pool
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_XML = os.path.join(REPO, "deploy/deploy_mujoco/g1_xml/g1_tray_holder.xml")
VARIANTS = ["holder", "holder_fixed", "revo2", "revo2_heavy", "revo2_urdf", "revo2_rest", "revo2_soft",
            "revo2_palm", "revo2_palm_wall", "revo2_open", "revo2_open_up", "revo2_open_clamp"]
# tray NOT fixed, supported by palm-like surfaces (holder boxes: 0 shelf, 1 outer wall, 2 top lip, 3 back stop)
REST = {"revo2_rest": (0, 1, 2, 3), "revo2_palm": (0,), "revo2_palm_wall": (0, 1, 3)}
# Human-like carry: both palms up, hand open (all finger joints 0, thumb spread sideways), tray resting on the
# palms/fingers. Real Revo2 link meshes are the collision geometry (fingers held rigid at the pose). dz: hand
# raised on the flange adapter so the tray sits at the trained holder height (+21 mm). clamp: tray softly fixed.
OPEN = {"revo2_open": dict(dz=0.0, clamp=False), "revo2_open_up": dict(dz=0.021, clamp=False),
        "revo2_open_clamp": dict(dz=0.0, clamp=True)}
OPEN_Q = {}  # open hand
# heights above the wrist axis at the default arm pose: open-hand top under the tray (fingertip pads) and the G1
# wrist roll/pitch/yaw housings, which are 6 mm higher -> with a direct mount the tray also rests on the wrists
HAND_TOP, WRIST_TOP = 0.0242, 0.0300
FREE_TRAY = {"holder", *REST, "revo2_open", "revo2_open_up"}
LEVELS = {
    "nominal": dict(obs_delay=0.05, push=False),
    "hard": dict(obs_delay=0.06, push=True),
    # beyond training: pushes +-0.8 m/s (trained +-0.5), camera delay at the 75 ms limit found earlier
    "stress": dict(obs_delay=0.075, push=True, push_mag=0.8),
}
CMDS = [[0, 0, 0], [0.5, 0, 0], [-0.3, 0, 0], [0, 0.4, 0], [0, -0.4, 0], [0, 0, 0.4], [0, 0, -0.4],
        [0.5, 0, 0.4], [0.5, 0, -0.4]]
CMD_P = np.array([3, 3, 1.5, 1, 1, 1, 1, 1, 1], dtype=float); CMD_P /= CMD_P.sum()


def build_xml(variant, out_dir):
    tree = ET.parse(BASE_XML); root = tree.getroot()
    wb = root.find("worldbody")
    for side in ("left", "right"):
        wrist = root.find(f".//body[@name='{side}_wrist_yaw_link']")
        if variant.startswith("revo2"):
            for g in [g for g in wrist.findall("geom") if variant not in REST and (g.get("type") == "box" or "tray_holder" in (g.get("mesh") or ""))]:
                wrist.remove(g)  # remove holder shelves (collision only; mass is in the inertial below)
            # MJCF wrist_yaw_link mass 0.2846 = bare wrist link 0.0846 + tray holder 0.2 (URDF used in
            # training). Replace it with the bare wrist link so the holder mass is not counted twice.
            inert = wrist.find("inertial")
            sgn = 1 if side == "left" else -1
            inert.attrib = {"pos": f"0.02200381568 {sgn * 0.00049485096} 0.00053861123", "mass": "0.08457647",
                            "fullinertia": f"4.929128828e-05 5.973338134e-05 3.928083826e-05 "
                                           f"{-sgn * 4.5735494e-07} 4.45867591e-06 {sgn * 4.3217198e-07}"}
            if variant in REST:
                # tray RESTS on the palms (not clamped): keep the shelf collision boxes as the palm/finger
                # support surface, drop the holder visual mesh, and use the official Revo2 mass instead of the holder
                for g in [g for g in wrist.findall("geom") if "tray_holder" in (g.get("mesh") or "")]:
                    wrist.remove(g)
                boxes = [g for g in wrist.findall("geom") if g.get("type") == "box"]
                for k, g in enumerate(boxes):
                    if k not in REST[variant]:
                        wrist.remove(g)
            if variant in OPEN:
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "revo2"))
                from hand_pose import hand_parts, mesh_file
                parts, r = hand_parts(side, OPEN_Q)
                I = np.array(r["inertia"])
                asset = root.find("asset")
                hand = ET.SubElement(wrist, "body", name=f"{side}_revo2", pos=f"0.0415 0 {OPEN[variant]['dz']}",
                                     xyaxes="0 0 1 0 -1 0")  # palm up, fingers forward
                ET.SubElement(hand, "inertial", pos=" ".join(f"{v:.5f}" for v in r["com"]), mass=f"{r['mass']:.4f}",
                              fullinertia=f"{I[0,0]:.4e} {I[1,1]:.4e} {I[2,2]:.4e} {I[0,1]:.4e} {I[0,2]:.4e} {I[1,2]:.4e}")
                for mesh, pos, quat in parts:
                    if "visual" in mesh:
                        continue  # *_visual_link duplicates the base/thumb shell
                    ET.SubElement(asset, "mesh", name=f"rv2_{mesh}", file=mesh_file(side, mesh))
                    ET.SubElement(hand, "geom", type="mesh", mesh=f"rv2_{mesh}", pos=" ".join(f"{v:.5f}" for v in pos),
                                  quat=" ".join(f"{v:.6f}" for v in quat), density="0", rgba="0.12 0.12 0.14 1",
                                  contype="1", conaffinity="1", condim="3", friction="1.0 0.005 0.0001",
                                  solref="0.002 1", solimp="0.9 0.95 0.001")
                continue
            if variant in ("revo2_urdf", "revo2_soft") or variant in REST:
                # Official BrainCo URDF (brainco-description/revo2_system), all 23 links merged into one rigid
                # body at a tray-grasp finger posture (revo2/revo2_composite.py). Hand base on the wrist
                # flange; hand +z (fingers) along wrist +x, hand +x (palm/finger-curl side) up (wrist +z).
                r = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "revo2", f"revo2_{side}_grasp.json")))
                I = np.array(r["inertia"])
                hand = ET.SubElement(wrist, "body", name=f"{side}_revo2", pos="0.0415 0 0",
                                     xyaxes="0 0 1 0 -1 0")  # hand x -> wrist z, hand y -> wrist -y
                ET.SubElement(hand, "inertial", pos=" ".join(f"{v:.5f}" for v in r["com"]), mass=f"{r['mass']:.4f}",
                              fullinertia=f"{I[0,0]:.4e} {I[1,1]:.4e} {I[2,2]:.4e} {I[0,1]:.4e} {I[0,2]:.4e} {I[1,2]:.4e}")
                ET.SubElement(hand, "geom", type="box", pos="0 0 0.045", size="0.02 0.038 0.045",
                              contype="0", conaffinity="0", density="0", rgba="0.15 0.15 0.15 1")
                continue
            m = 0.383 if variant == "revo2" else 0.50
            a, b, c = 0.16, 0.076, 0.03
            I = [m / 12 * (b * b + c * c), m / 12 * (a * a + c * c), m / 12 * (a * a + b * b)]
            hand = ET.SubElement(wrist, "body", name=f"{side}_revo2", pos="0.0415 0 0")
            ET.SubElement(hand, "inertial", pos="0.065 0 0.015", mass=f"{m}", diaginertia=" ".join(f"{v:.3e}" for v in I))
            ET.SubElement(hand, "geom", type="box", pos="0.05 0 0.02", size="0.05 0.038 0.015",
                          contype="0", conaffinity="0", density="0", rgba="0.15 0.15 0.15 1")
            ET.SubElement(hand, "geom", type="box", pos="0.13 0 0.025", size="0.03 0.035 0.01",
                          contype="0", conaffinity="0", density="0", rgba="0.15 0.15 0.15 1")
    if variant in OPEN:  # tray starts resting on the open palms
        z0 = 0.888 + max(WRIST_TOP, HAND_TOP + OPEN[variant]["dz"]) + 0.008 + 0.0005
        root.find(".//body[@name='plate']").set("pos", f"0.30225 0.0 {z0:.4f}")
        root.find(".//body[@name='object']").set("pos", f"0.30225 0.0 {z0 + 0.076:.4f}")
    if variant not in FREE_TRAY:
        eq = root.find("equality") or ET.SubElement(root, "equality")
        ct = root.find("contact") or ET.SubElement(root, "contact")
        for side in ("left", "right"):
            b2 = f"{side}_revo2" if variant.startswith("revo2") else f"{side}_wrist_yaw_link"
            # relpose omitted -> relative pose at qpos0 (tray at its nominal place on the hands)
            # revo2_soft: compliant grip (rubber-pad-like), weld time constant 30 ms, under-damped
            ET.SubElement(eq, "weld", body1="plate", body2=b2, solref="0.03 0.5" if variant in ("revo2_soft", "revo2_open_clamp") else "0.004 1")
            ET.SubElement(ct, "exclude", body1="plate", body2=f"{side}_wrist_yaw_link")
    path = os.path.join(os.path.dirname(BASE_XML), f"_variant_{variant}.xml")  # meshdir is relative
    tree.write(path)
    return path


def episode(job):
    variant, level, ep, xml_path, duration = job[:5]
    video = job[5] if len(job) > 5 else None
    close_up = job[6] if len(job) > 6 else False  # zoom on the left hand/tray edge, colour the holder parts
    hd = job[7] if len(job) > 7 else None  # HD multi-camera render: {'size':(W,H), 'cams':[{track,distance,elevation,azimuth}]}
    hd_frames = {}
    frames = []
    import mujoco, torch
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.join(REPO, "deploy")); sys.path.insert(0, os.path.join(REPO, "deploy/deploy_mujoco"))
    from scripts.policy_runner import compute_policy_action
    from scripts.config import Config
    from deploy_mujoco import pd_control, get_object_pose
    from scipy.spatial.transform import Rotation as R
    global _POLICY
    if "_POLICY" not in globals():
        _POLICY = torch.jit.load(os.path.join(REPO, "exported/policy_9999.pt"))
    cfg = Config(os.path.join(REPO, "deploy/configs/g1_29dof_walk.yaml"))
    L = LEVELS[level]
    rng = np.random.default_rng(1000 + ep)  # identical across variants
    m = mujoco.MjModel.from_xml_path(xml_path); d = mujoco.MjData(m); m.opt.timestep = cfg.simulation_dt

    pelvis, plate, obj = m.body("pelvis").id, m.body("plate").id, m.body("object").id
    # --- randomize cup
    oq = m.jnt_qposadr[m.body_jntadr[obj]]
    pq = m.jnt_qposadr[m.body_jntadr[plate]]
    dx, dy, yaw = rng.uniform(-0.05, 0.05), rng.uniform(-0.08, 0.08), rng.uniform(-np.pi, np.pi)
    cup_mass = rng.uniform(0.05, 0.8); fr = rng.uniform(0.5, 1.0)
    d.qpos[oq:oq + 3] = d.qpos[pq:pq + 3] + [dx, dy, 0.008 + 0.06 + 0.004]
    qx = R.from_euler("z", yaw).as_quat(); d.qpos[oq + 3:oq + 7] = [qx[3], qx[0], qx[1], qx[2]]
    s = cup_mass / m.body_mass[obj]; m.body_mass[obj] *= s; m.body_inertia[obj] *= s
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == obj:
            m.geom_friction[g, 0] = fr
    # --- command schedule
    sched, t = [(0.0, np.zeros(3))], 1.0
    while t < duration:
        sched.append((t, np.array(CMDS[rng.choice(len(CMDS), p=CMD_P)], dtype=np.float32))); t += rng.uniform(2, 4)
    pushes = []
    if L["push"]:
        t = rng.uniform(3, 5)
        while t < duration:
            pushes.append((t, rng.uniform(-1, 1, 2) * L.get('push_mag', 0.4))); t += rng.uniform(4, 6)
    obs_rng = np.random.default_rng(5000 + ep)

    def cmd_at(t):
        c = sched[0][1]
        for ts, cc in sched:
            if t >= ts: c = cc
        return c

    action = np.zeros(cfg.num_actions, dtype=np.float32)
    target = cfg.default_angles[cfg.policy_to_robot].copy()
    fs = deque([np.zeros(cfg.num_obs, dtype=np.float32)] * 5, maxlen=5)
    efs = deque([np.zeros(103, dtype=np.float32)] * 32, maxlen=32)
    mujoco.mj_forward(m, d)
    wrist_dofs = [m.jnt_dofadr[m.joint(f"{s}_wrist_{a}_joint").id] - 6 for s in ("left", "right") for a in ("roll", "pitch", "yaw")]
    arm_dofs = list(range(15, 29))
    frc_lim = np.array([m.jnt_actfrcrange[m.dof_jntid[6 + i]][1] for i in range(cfg.num_actions)])
    obs_hist, held, last_upd = [], None, -1e9
    tilt, ptilt, slide, sat, effort, xs = [], [], [], [], [], []
    rel0 = None; fail = None; pi = 0
    wl_id, wr_id = m.body('left_wrist_yaw_link').id, m.body('right_wrist_yaw_link').id
    lift, trel = [], []; tray0 = None
    n_steps = int(duration / m.opt.timestep)
    for i in range(n_steps):
        tau = pd_control(target, d.qpos[7:7 + cfg.num_actions], cfg.kps, 0, d.qvel[6:6 + cfg.num_actions], cfg.kds)
        d.ctrl[:] = tau
        if pi < len(pushes) and d.time >= pushes[pi][0]:
            d.qvel[0:2] += pushes[pi][1]; pi += 1
        mujoco.mj_step(m, d)
        if hd is not None and i % 20 == 0:
            import cv2
            if not hd_frames:
                W, H = hd['size']; hrend = mujoco.Renderer(m, H, W); hcams = []
                for cs in hd['cams']:
                    c_ = mujoco.MjvCamera(); c_.type = mujoco.mjtCamera.mjCAMERA_FREE
                    c_.distance, c_.elevation, c_.azimuth = cs['distance'], cs['elevation'], cs['azimuth']; hcams.append(c_)
                    hd_frames[cs['name']] = []
            cmd_now = cmd_at(d.time); pushing = any(0 <= d.time - tp < 0.4 for tp, _ in pushes)
            label = {(0, 0, 0): 'stand', (0.5, 0, 0): 'forward 0.5', (-0.3, 0, 0): 'backward 0.3', (0, 0.4, 0): 'left 0.4',
                     (0, -0.4, 0): 'right 0.4', (0, 0, 0.4): 'turn left', (0, 0, -0.4): 'turn right',
                     (0.5, 0, 0.4): 'forward + turn left', (0.5, 0, -0.4): 'forward + turn right'}.get(tuple(float(round(float(v), 2)) + 0.0 for v in cmd_now), str(cmd_now))
            for cs, c_ in zip(hd['cams'], hcams):
                bid = m.body(cs['track']).id  # look at a point fixed in that body's frame (yaw-only for stability)
                yaw = np.arctan2(d.xmat[bid][3], d.xmat[bid][0]); Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
                c_.lookat[:] = d.xpos[bid] + Rz @ np.array(cs.get('offset', (0, 0, 0)))
                c_.azimuth = cs['azimuth'] + np.degrees(yaw) if cs.get('relative_az', True) else cs['azimuth']
                hrend.update_scene(d, c_); img = hrend.render().copy()
                sc = img.shape[1] / 1280
                cv2.putText(img, f"{hd.get('title', '')}", (int(20 * sc), int(45 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * sc, (255, 255, 255), max(1, int(2 * sc)), cv2.LINE_AA)
                cv2.putText(img, f"t = {d.time:4.1f} s   cmd: {label}", (int(20 * sc), img.shape[0] - int(25 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * sc, (255, 255, 255), max(1, int(2 * sc)), cv2.LINE_AA)
                if cs.get('caption'):
                    for li, line in enumerate(cs['caption'].split('\n')):
                        cv2.putText(img, line, (int(20 * sc), int((85 + 38 * li) * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * sc, (255, 255, 160), max(1, int(2 * sc)), cv2.LINE_AA)
                if pushing:
                    cv2.putText(img, "PUSH!", (img.shape[1] - int(170 * sc), int(45 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 1.3 * sc, (255, 80, 80), max(1, int(3 * sc)), cv2.LINE_AA)
                if fail is not None:
                    cv2.putText(img, f"FAIL: {fail[0]}", (int(20 * sc), int(95 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * sc, (255, 60, 60), max(1, int(3 * sc)), cv2.LINE_AA)
                hd_frames[cs['name']].append(img)
        if video is not None and hd is None and i % 20 == 0:
            if not frames:
                rend = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                cam.trackbodyid = pelvis; cam.distance = 2.0; cam.elevation = -20; cam.azimuth = 135
                if close_up:
                    wl = m.body("left_wrist_yaw_link").id
                    cam.trackbodyid = wl; cam.distance = 0.55; cam.elevation = -15; cam.azimuth = 200
                    cols = [(0.2, 0.6, 1, 1), (1, 0.5, 0, 1), (1, 0.85, 0, 1), (0.3, 0.9, 0.3, 1)]; k = 0
                    for g in range(m.ngeom):
                        if m.geom_bodyid[g] == wl and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and k < 4:
                            m.geom_rgba[g] = cols[k]; k += 1
                        if m.geom_bodyid[g] == plate:
                            m.geom_rgba[g] = (1, 0, 0, 0.5)
            rend.update_scene(d, cam); frames.append(rend.render().copy())
        if (i + 1) % cfg.control_decimation:
            continue
        t = d.time
        o = get_object_pose(d, m).copy()
        o[:3] += obs_rng.normal(0, 0.003, 3)
        q = R.from_quat([o[4], o[5], o[6], o[3]]); q = R.from_rotvec(np.radians(obs_rng.normal(0, 2.0, 3))) * q
        xyzw = q.as_quat(); o[3:] = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]
        obs_hist.append((t, o))
        avail = [x for (tt, x) in obs_hist if tt <= t - L["obs_delay"]]
        obs_hist = [(tt, x) for (tt, x) in obs_hist if tt > t - L["obs_delay"] - 0.1]
        if t - last_upd >= 1 / 30 - 1e-9 and avail:
            held, last_upd = avail[-1], t
        oo = held if held is not None else obs_hist[0][1]
        action, target = compute_policy_action(policy=_POLICY, frame_stack=fs, qj=d.qpos[7:7 + cfg.num_actions].astype(np.float32),
                                               dqj=d.qvel[6:6 + cfg.num_actions].astype(np.float32), quat=d.qpos[3:7].astype(np.float32),
                                               omega=d.qvel[3:6].astype(np.float32), cmd=cmd_at(t), previous_action=action, config=cfg,
                                               object_obs=oo, policy_type="distillation", encoder_frame_stack=efs)
        # metrics
        pr = d.xmat[plate].reshape(3, 3); rel = pr.T @ (d.xpos[obj] - d.xpos[plate])
        if rel0 is None: rel0 = rel.copy()
        ct = float(np.degrees(np.arccos(np.clip(d.xmat[obj][8], -1, 1))))
        tilt.append(ct); ptilt.append(float(np.degrees(np.arccos(np.clip(d.xmat[plate][8], -1, 1)))))
        slide.append(float(np.linalg.norm(rel[:2] - rel0[:2])))
        sat.append(float(np.mean(np.abs(tau[wrist_dofs]) >= frc_lim[wrist_dofs] - 1e-6)))
        effort.append(float(np.mean(np.abs(np.clip(tau[arm_dofs], -frc_lim[arm_dofs], frc_lim[arm_dofs])) / frc_lim[arm_dofs])))
        xs.append(d.xpos[pelvis][:2].copy())
        # tray pose relative to the two wrists: height above each support and roll relative to the hands
        hz = []
        for wid in (wl_id, wr_id):
            Rw = d.xmat[wid].reshape(3, 3); hz.append((Rw.T @ (d.xpos[plate] - d.xpos[wid]))[2])
        if tray0 is None: tray0 = hz
        lift.append(max(hz[0] - tray0[0], hz[1] - tray0[1]))
        Rt = Rw.T @ pr  # tray orientation in right-wrist frame
        trel.append(float(np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))))
        if fail is None:
            if d.xpos[pelvis][2] < 0.45: fail = ("robot_fall", t)
            elif d.xpos[plate][2] < d.xpos[pelvis][2]:  # tray below pelvis: dropped (free tray) or robot falling (fixed)
                fail = ("tray_dropped", t) if variant in FREE_TRAY else ("robot_fall", t)
            elif ct > 45: fail = ("cup_tipped", t)
            elif rel[2] < 0 or abs(rel[0]) > 0.127 or abs(rel[1]) > 0.176: fail = ("cup_off_tray", t)
        if fail is not None:
            break
    if hd is not None and hd_frames:
        import imageio
        for name, fr in hd_frames.items():
            fr += [fr[-1]] * 25
            imageio.mimsave(video.replace('.mp4', f'_{name}.mp4'), fr, fps=25, quality=9, macro_block_size=8)
    if video is not None and frames:
        import imageio
        for _ in range(25): frames.append(frames[-1])
        imageio.mimsave(video, frames, fps=25)
    return dict(variant=variant, level=level, ep=ep, success=fail is None, fail=fail,
                cup_tilt_mean=float(np.mean(tilt)), cup_tilt_p95=float(np.percentile(tilt, 95)),
                tray_tilt_mean=float(np.mean(ptilt)), cup_slide_max=float(np.max(slide)),
                wrist_sat_frac=float(np.mean(sat)), arm_effort=float(np.mean(effort)),
                dist=float(np.linalg.norm(xs[-1] - xs[0])), t_end=float(d.time),
                cup_mass=cup_mass, fric=fr, tray_lift_max_mm=1e3 * float(np.max(lift)),
                tray_lift_t=float(np.argmax(lift) * cfg.control_dt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--variants", nargs="*", default=VARIANTS); ap.add_argument("--levels", nargs="*", default=list(LEVELS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    xmls = {v: build_xml(v, a.out) for v in a.variants}
    jobs = [(v, l, e, xmls[v], a.duration) for l in a.levels for e in range(a.episodes) for v in a.variants]
    t0 = time.time(); res = []
    with Pool(a.workers) as p, open(os.path.join(a.out, "episodes.jsonl"), "w") as f:
        for k, r in enumerate(p.imap_unordered(episode, jobs)):
            res.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
    print("total", time.time() - t0)
