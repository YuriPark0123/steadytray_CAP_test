"""Floating AprilTag on water in a transparent cylinder on the tray (SteadyTray policy, MuJoCo, holder mount A).

MuJoCo has no fluid, so the water uses the standard equivalent mechanical model of liquid sloshing
(Abramson NASA SP-106 / Ibrahim 2005) for the first lateral mode of an upright cylinder:
  * liquid mass split into a rigid part m0 and a pendulum m1 (2-DoF) of length L = g / w^2, with
    w^2 = g k tanh(k h), k = xi / R, xi = 1.841, m1/mL = 2 tanh(xi h/R) / (xi (xi^2-1) h/R), viscous damping ratio zeta.
    The pendulum pushes back on the container, so the robot feels the sloshing.
  * free surface (linear potential flow): eta(r, th) = A J1(k r)/J1(xi) cos(th - th_A); a pendulum angle psi maps exactly
    to the wall amplitude A = R * 2/(xi^2-1) * psi (same modal equation, same static limit: surface normal || specific force).
  * floating marker plate (6 x 6 cm, tag 5 cm): sits on the surface, tilts with the surface slope averaged over the plate,
    drifts with the surface flow velocity (first-order drag), stopped by the wall.
The policy sees the tag pose (camera frame, 30 Hz, delay, noise) exactly like the cup tag.

Arms per container config:  live  = policy sees the floating tag
                            blind = policy sees a tag rigidly fixed to the container (= what the water does with no reaction
                                    to it; baseline for "does the policy calm the water down or stir it up")
plus `rigid` = the original rigid cup (current real-world experience).
Scenarios: start (stand 2 s, forward 0.5 m/s for 4 s, stop, stand to 14 s), push (stand, 0.4 m/s push at 3 s, to 12 s),
random (random joystick sequence + pushes every 4-6 s, 20 s).
Usage: python -I eval_slosh.py --out DIR --episodes 30 --workers 26
"""
import argparse, json, os, sys, time, xml.etree.ElementTree as ET
from collections import deque
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_XML = os.path.join(REPO, "deploy/deploy_mujoco/g1_xml/g1_tray_holder.xml")
XI = 1.8412
G = 9.81
H_WATER = 0.07          # water depth
BOTTOM = 0.004          # container bottom thickness
WALL_EXTRA = 0.04       # container wall above water (max freeboard modelled; visibility evaluated for 1-4 cm)
FREEBOARDS = (0.01, 0.02, 0.03, 0.04)
PLATE_HALF = 0.03       # 6 x 6 cm coated plate
TAG_HALF = 0.025        # 5 cm tag
DIAMS = (0.10, 0.125, 0.15)
ZETAS = (0.01, 0.05, 0.10, 0.20)  # clean water ~1 %; higher = floating plate / wall friction / thickened liquid (slime-like)
OBS_DELAY = 0.06
T_RELEASE = 2.0         # water held still while the robot settles after spawn (the tray drops ~6 mm onto the holders)
SCEN = {"start": 16.0, "push": 13.0, "random": 22.0}
EVENT_T = {"start": 7.0, "push": 4.0}  # the event after which settling is measured (stop / push)


def variants():
    v = ["rigid"]
    for D in DIAMS:
        for z in ZETAS:
            for arm in ("live", "blind"):
                v.append(f"D{int(round(D * 1000))}_z{int(round(z * 100))}_{arm}")
    return v


def parse(v):
    if v == "rigid":
        return None
    D, z, arm = v.split("_")
    return dict(D=int(D[1:]) / 1000, zeta=int(z[1:]) / 100, arm=arm)


def slosh_params(D, zeta, h=H_WATER):
    R = D / 2; k = XI / R
    w2 = G * k * np.tanh(k * h); w = np.sqrt(w2)
    mL = 1000 * np.pi * R * R * h
    m1 = mL * 2 * np.tanh(XI * h / R) / (XI * (XI ** 2 - 1) * h / R)
    return dict(R=R, k=k, w=w, f=w / 2 / np.pi, L=G / w2, mL=mL, m1=m1, m0=mL - m1, zeta=zeta, h=h,
                c1=2 / (XI ** 2 - 1))


def build_xml(v, vis=False):
    p = parse(v)
    tree = ET.parse(BASE_XML); root = tree.getroot(); wb = root.find("worldbody")
    if p is None:
        path = os.path.join(os.path.dirname(BASE_XML), f"_slosh_{v}{'_vis' if vis else ''}.xml"); tree.write(path); return path
    sp = slosh_params(p["D"], p["zeta"])
    par = next(e for e in root.iter() if any(c.get("name") == "object" and c.tag == "body" for c in e))
    par.remove(par.find("body[@name='object']"))
    R, h = sp["R"], sp["h"]; Hc = BOTTOM + h + WALL_EXTRA
    z0 = 0.934 + 0.008 + 0.0005
    c = ET.SubElement(wb, "body", name="container", pos=f"0.30225 0 {z0}")
    ET.SubElement(c, "freejoint", name="container_free")
    # contact body: solid cylinder (transparent wall look), 0.12 kg container
    ET.SubElement(c, "geom", name="container_geom", type="cylinder", size=f"{R + 0.002} {Hc / 2}", pos=f"0 0 {Hc / 2}",
                  mass="0.12", rgba="0.75 0.9 1 0.18", friction="0.8 0.005 0.0001", contype="1", conaffinity="1",
                  solref="0.002 1", solimp="0.9 0.95 0.001")
    # rigid part of the water (no collision)
    ET.SubElement(c, "geom", type="cylinder", size=f"{R} {h / 2}", pos=f"0 0 {BOTTOM + h / 2}", mass=f"{sp['m0']:.4f}",
                  contype="0", conaffinity="0", rgba="0.3 0.6 1 0.0" if not vis else "0.3 0.6 1 0.0")
    # sloshing pendulum: pivot at liquid CG + L, bob at liquid CG
    pv = ET.SubElement(c, "body", name="slosh_pivot", pos=f"0 0 {BOTTOM + h / 2 + sp['L']:.5f}")
    I = sp["m1"] * sp["L"] ** 2; damp = 2 * sp["zeta"] * sp["w"] * I
    ET.SubElement(pv, "joint", name="slosh_x", type="hinge", axis="1 0 0", damping=f"{damp:.6e}", range="-1.3 1.3", limited="true")
    ET.SubElement(pv, "joint", name="slosh_y", type="hinge", axis="0 1 0", damping=f"{damp:.6e}", range="-1.3 1.3", limited="true")
    bob = ET.SubElement(pv, "body", name="slosh_bob", pos=f"0 0 {-sp['L']:.5f}")
    ET.SubElement(bob, "geom", type="sphere", size="0.004", mass=f"{sp['m1']:.4f}", contype="0", conaffinity="0", rgba="0 0 1 0")
    # visual-only mocap bodies: water surface + floating tag plate
    s = ET.SubElement(wb, "body", name="surface_vis", mocap="true", pos="0 0 -1")
    ET.SubElement(s, "geom", type="cylinder", size=f"{R - 0.001} 0.0015", contype="0", conaffinity="0", rgba="0.25 0.55 1 0.55")
    mk = ET.SubElement(wb, "body", name="marker_vis", mocap="true", pos="0 0 -1")
    ET.SubElement(mk, "geom", type="box", size=f"{PLATE_HALF} {PLATE_HALF} 0.0015", pos="0 0 -0.0015", contype="0", conaffinity="0", rgba="1 1 1 1")
    ET.SubElement(mk, "geom", type="box", size=f"{TAG_HALF} {TAG_HALF} 0.0004", pos="0 0 0.0002", contype="0", conaffinity="0", rgba="0.05 0.05 0.05 1")
    ET.SubElement(mk, "geom", type="box", size=f"{TAG_HALF * 0.45} {TAG_HALF * 0.45} 0.0005", pos="0.006 -0.004 0.0004", contype="0", conaffinity="0", rgba="1 1 1 1")
    if vis:
        visel = root.find("visual") if root.find("visual") is not None else ET.SubElement(root, "visual")
        gl = visel.find("global") if visel.find("global") is not None else ET.SubElement(visel, "global")
        gl.set("offwidth", "1920"); gl.set("offheight", "1080")
        q = visel.find("quality") if visel.find("quality") is not None else ET.SubElement(visel, "quality")
        q.set("shadowsize", "8192"); q.set("offsamples", "8")
    path = os.path.join(os.path.dirname(BASE_XML), f"_slosh_{v}{'_vis' if vis else ''}.xml"); tree.write(path)
    return path


class Water:
    """Free surface + floating plate, all in the container frame (origin = container bottom-outside centre)."""

    def __init__(self, sp, rng):
        from scipy.special import j1
        self.sp, self.j1 = sp, j1
        self.J1xi = j1(XI)
        self.A = np.zeros(2); self.Aprev = None; self.Adot = np.zeros(2)
        self.rmax = sp["R"] - PLATE_HALF * np.sqrt(2) - 0.002
        ang = rng.uniform(0, 2 * np.pi); rr = rng.uniform(0, 0.6) * max(self.rmax, 0)
        self.p = np.array([np.cos(ang), np.sin(ang)]) * rr; self.v = np.zeros(2)
        self.yaw = rng.uniform(-np.pi, np.pi)
        self.ktanh = sp["k"] * np.tanh(sp["k"] * sp["h"])

    def mode(self, x, y):  # J1(k r)/J1(xi) * (x/r, y/r)
        r = np.hypot(x, y)
        if r < 1e-6:
            f = self.sp["k"] / 2 / self.J1xi
        else:
            f = self.j1(self.sp["k"] * r) / self.J1xi / r
        return np.array([x * f, y * f])

    def eta(self, x, y, A=None):
        return float(self.mode(x, y) @ (self.A if A is None else A))

    def grad(self, x, y, A, a=1e-3):
        return np.array([(self.eta(x + a, y, A) - self.eta(x - a, y, A)) / (2 * a),
                         (self.eta(x, y + a, A) - self.eta(x, y - a, A)) / (2 * a)])

    def step(self, bob_rel, dt, c_drag=10.0):
        sp = self.sp
        self.A = sp["R"] * sp["c1"] * np.array(bob_rel[:2]) / sp["L"]
        if self.Aprev is not None:
            self.Adot = (self.A - self.Aprev) / dt
        self.Aprev = self.A.copy()
        u = self.grad(self.p[0], self.p[1], self.Adot) / self.ktanh  # surface flow velocity = grad(phi)
        self.v += dt * c_drag * (u - self.v); self.p += dt * self.v
        r = np.linalg.norm(self.p)
        if r > self.rmax:
            n = self.p / r; self.p = n * self.rmax; vn = self.v @ n
            if vn > 0: self.v -= vn * n

    def plate_local(self):
        """plate (tag) pose in container frame: position, rotation matrix"""
        a = PLATE_HALF; x, y = self.p
        gx = (self.eta(x + a, y) - self.eta(x - a, y)) / (2 * a)
        gy = (self.eta(x, y + a) - self.eta(x, y - a)) / (2 * a)
        n = np.array([-gx, -gy, 1.0]); n /= np.linalg.norm(n)
        ez = np.array([0, 0, 1.0]); ax = np.cross(ez, n); s = np.linalg.norm(ax)
        from scipy.spatial.transform import Rotation as R
        Rt = R.from_rotvec(ax / s * np.arcsin(min(s, 1.0))).as_matrix() if s > 1e-9 else np.eye(3)
        Rp = Rt @ R.from_euler("z", self.yaw).as_matrix()
        z = BOTTOM + self.sp["h"] + self.eta(x, y) + 0.003
        return np.array([x, y, z]), Rp


def pose_in_cam(m, d, pos_w, R_w):
    from scipy.spatial.transform import Rotation as R
    cs = m.site("d435_camera_frame").id
    cp, cr = d.site_xpos[cs], d.site_xmat[cs].reshape(3, 3)
    p = cr.T @ (pos_w - cp); q = R.from_matrix(cr.T @ R_w).as_quat()
    return np.array([*p, q[3], q[0], q[1], q[2]], dtype=np.float32)


def episode(job):
    variant, scen, ep = job[:3]
    video = job[3] if len(job) > 3 else None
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
    p = parse(variant)
    xml = build_xml(variant, vis=True) if video is not None else \
        os.path.join(os.path.dirname(BASE_XML), f"_slosh_{variant}.xml")  # pre-built in __main__ (no concurrent writes)
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m); m.opt.timestep = cfg.simulation_dt
    rng = np.random.default_rng(2000 + ep)
    duration = SCEN[scen]
    pelvis, plate = m.body("pelvis").id, m.body("plate").id
    torso = m.body("torso_link").id
    dx, dy = rng.uniform(-0.03, 0.03), rng.uniform(-0.05, 0.05)
    fr = rng.uniform(0.5, 1.0)
    if p is None:  # rigid cup, same randomisation as eval_tray_mount.py
        obj = m.body("object").id; oq = m.jnt_qposadr[m.body_jntadr[obj]]; pq = m.jnt_qposadr[m.body_jntadr[plate]]
        d.qpos[oq:oq + 3] = d.qpos[pq:pq + 3] + [dx, dy, 0.008 + 0.06 + 0.004]
        qx = R.from_euler("z", rng.uniform(-np.pi, np.pi)).as_quat(); d.qpos[oq + 3:oq + 7] = [qx[3], qx[0], qx[1], qx[2]]
        cup_mass = rng.uniform(0.05, 0.8); s_ = cup_mass / m.body_mass[obj]; m.body_mass[obj] *= s_; m.body_inertia[obj] *= s_
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == obj: m.geom_friction[g, 0] = fr
        cont = obj; water = None; sp = None
    else:
        sp = slosh_params(p["D"], p["zeta"])
        cont = m.body("container").id; cq = m.jnt_qposadr[m.body_jntadr[cont]]
        d.qpos[cq] += dx; d.qpos[cq + 1] += dy
        m.geom_friction[m.geom("container_geom").id, 0] = fr
        bob = m.body("slosh_bob").id
        water = Water(sp, rng)
        mk_mocap = m.body_mocapid[m.body("marker_vis").id]; sf_mocap = m.body_mocapid[m.body("surface_vis").id]
    # commands / pushes
    sched, pushes = [(0.0, np.zeros(3))], []
    if scen == "start":
        sched += [(3.0, np.array([0.5, 0, 0], np.float32)), (7.0, np.zeros(3, np.float32))]
    elif scen == "push":
        ang = rng.uniform(0, 2 * np.pi); pushes.append((4.0, 0.4 * np.array([np.cos(ang), np.sin(ang)])))
    else:
        from eval_tray_mount import CMDS, CMD_P
        t = 3.0
        while t < duration:
            sched.append((t, np.array(CMDS[rng.choice(len(CMDS), p=CMD_P)], dtype=np.float32))); t += rng.uniform(2, 4)
        t = rng.uniform(5, 7)
        while t < duration:
            pushes.append((t, rng.uniform(-1, 1, 2) * 0.4)); t += rng.uniform(4, 6)
    obs_rng = np.random.default_rng(6000 + ep)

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
    arm_dofs = [6 + i for i in range(15, 29)]
    obs_hist, held, last_upd = [], None, -1e9
    S = {k: [] for k in ("t", "tag_tilt", "A_mm", "tray_w", "arm_v", "torso_w", "drift_mm")}
    vis_ok = {fb: [] for fb in FREEBOARDS}
    Amax = 0.0; fail = None; pi = 0
    frames = []
    n_steps = int(duration / m.opt.timestep)
    tag_pose_w = None
    for i in range(n_steps):
        tau = pd_control(target, d.qpos[7:7 + cfg.num_actions], cfg.kps, 0, d.qvel[6:6 + cfg.num_actions], cfg.kds)
        d.ctrl[:] = tau
        if pi < len(pushes) and d.time >= pushes[pi][0]:
            d.qvel[0:2] += pushes[pi][1]; pi += 1
        if water is not None and d.time < T_RELEASE:  # still water until released
            for jn in ("slosh_x", "slosh_y"):
                jid = m.joint(jn).id; d.qpos[m.jnt_qposadr[jid]] = 0; d.qvel[m.jnt_dofadr[jid]] = 0
        mujoco.mj_step(m, d)
        Rc, pc = d.xmat[cont].reshape(3, 3), d.xpos[cont]
        if water is not None:
            water.step(Rc.T @ (d.xpos[bob] - d.xpos[m.body("slosh_pivot").id]), m.opt.timestep)
            if d.time >= T_RELEASE: Amax = max(Amax, float(np.linalg.norm(water.A)))
            pl, Rpl = water.plate_local()
            tag_pose_w = (pc + Rc @ pl, Rc @ Rpl)
            # visuals
            d.mocap_pos[mk_mocap] = tag_pose_w[0]
            q = R.from_matrix(tag_pose_w[1]).as_quat(); d.mocap_quat[mk_mocap] = [q[3], q[0], q[1], q[2]]
            gx, gy = water.grad(0, 0, water.A)
            n = np.array([-gx, -gy, 1.0]); n /= np.linalg.norm(n); ax_ = np.cross([0, 0, 1.0], n); s_ = np.linalg.norm(ax_)
            Rs = R.from_rotvec(ax_ / s_ * np.arcsin(min(s_, 1))).as_matrix() if s_ > 1e-9 else np.eye(3)
            d.mocap_pos[sf_mocap] = pc + Rc @ np.array([0, 0, BOTTOM + sp["h"]])
            q = R.from_matrix(Rc @ Rs).as_quat(); d.mocap_quat[sf_mocap] = [q[3], q[0], q[1], q[2]]
        if video is not None and i % 20 == 0:
            video["render"](m, d, frames, cmd_at, pushes, fail, water)
        if (i + 1) % cfg.control_decimation:
            continue
        t = d.time
        if water is None:
            o = get_object_pose(d, m).copy()
            tag_R = d.xmat[cont].reshape(3, 3)
        elif p["arm"] == "live":
            o = pose_in_cam(m, d, *tag_pose_w); tag_R = tag_pose_w[1]
        else:  # blind: tag rigidly on the container at rest water level
            o = pose_in_cam(m, d, pc + Rc @ np.array([0, 0, BOTTOM + sp["h"] + 0.003]), Rc); tag_R = Rc
        o[:3] += obs_rng.normal(0, 0.003, 3)
        q = R.from_quat([o[4], o[5], o[6], o[3]]); q = R.from_rotvec(np.radians(obs_rng.normal(0, 2.0, 3))) * q
        xyzw = q.as_quat(); o[3:] = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]
        obs_hist.append((t, o))
        avail = [x for (tt, x) in obs_hist if tt <= t - OBS_DELAY]
        obs_hist = [(tt, x) for (tt, x) in obs_hist if tt > t - OBS_DELAY - 0.1]
        if t - last_upd >= 1 / 30 - 1e-9 and avail:
            held, last_upd = avail[-1], t
        oo = held if held is not None else obs_hist[0][1]
        action, target = compute_policy_action(policy=_POLICY, frame_stack=fs, qj=d.qpos[7:7 + cfg.num_actions].astype(np.float32),
                                               dqj=d.qvel[6:6 + cfg.num_actions].astype(np.float32), quat=d.qpos[3:7].astype(np.float32),
                                               omega=d.qvel[3:6].astype(np.float32), cmd=cmd_at(t), previous_action=action, config=cfg,
                                               object_obs=oo, policy_type="distillation", encoder_frame_stack=efs)
        # ---- metrics (50 Hz)
        true_tag_R = tag_pose_w[1] if water is not None else tag_R
        S["t"].append(t)
        S["tag_tilt"].append(float(np.degrees(np.arccos(np.clip(true_tag_R[2, 2], -1, 1)))))
        S["A_mm"].append(1e3 * float(np.linalg.norm(water.A)) if water is not None else 0.0)
        w6 = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, plate, w6, 0)
        S["tray_w"].append(float(np.degrees(np.linalg.norm(w6[:3]))))
        S["arm_v"].append(float(np.sqrt(np.mean(d.qvel[arm_dofs] ** 2))))
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, torso, w6, 0)
        S["torso_w"].append(float(np.degrees(np.linalg.norm(w6[:3]))))
        S["drift_mm"].append(1e3 * float(np.linalg.norm(water.p)) if water is not None else 0.0)
        if water is not None:  # can the head camera see all 4 tag corners over the rim (not through the wall)?
            cs = m.site("d435_camera_frame").id
            cam_c = Rc.T @ (d.site_xpos[cs] - pc)
            for fb in FREEBOARDS:
                rim = BOTTOM + sp["h"] + fb; ok = True
                for cx, cy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    P0 = Rc.T @ (tag_pose_w[0] + tag_pose_w[1] @ np.array([cx * TAG_HALF, cy * TAG_HALF, 0]) - pc)
                    dv = cam_c - P0; a2 = dv[0] ** 2 + dv[1] ** 2; b2 = 2 * (P0[0] * dv[0] + P0[1] * dv[1])
                    c2 = P0[0] ** 2 + P0[1] ** 2 - sp["R"] ** 2
                    tt = (-b2 + np.sqrt(max(b2 * b2 - 4 * a2 * c2, 0))) / (2 * a2)
                    if P0[2] + tt * dv[2] < rim: ok = False; break
                vis_ok[fb].append(ok)
        if fail is None:
            ctilt = float(np.degrees(np.arccos(np.clip(d.xmat[cont][8], -1, 1))))
            rel = d.xmat[plate].reshape(3, 3).T @ (d.xpos[cont] - d.xpos[plate])
            if d.xpos[pelvis][2] < 0.45: fail = ("robot_fall", t)
            elif d.xpos[plate][2] < d.xpos[pelvis][2]: fail = ("tray_dropped", t)
            elif ctilt > 45: fail = ("container_tipped", t)
            elif rel[2] < 0 or abs(rel[0]) > 0.127 or abs(rel[1]) > 0.176: fail = ("container_off_tray", t)
        if fail is not None and video is None:
            break
    if video is not None:
        video["save"](frames)
    # 0.5 s window RMS / max series for decay analysis
    arr = {k: np.array(v) for k, v in S.items()}
    nw = int(len(arr["t"]) // 25)
    win = {k: [float(np.sqrt(np.mean(arr[k][j * 25:(j + 1) * 25] ** 2))) for j in range(nw)] for k in ("tag_tilt", "tray_w", "arm_v", "torso_w")}
    win["A_mm_max"] = [float(np.max(arr["A_mm"][j * 25:(j + 1) * 25])) for j in range(nw)]
    out = dict(variant=variant, scen=scen, ep=ep, success=fail is None, fail=fail, t_end=float(d.time), win=win,
               A_max_mm=1e3 * Amax, drift_max_mm=float(np.max(arr["drift_mm"])) if len(arr["drift_mm"]) else 0.0,
               fric=fr)
    if sp is not None:
        out.update(f_hz=sp["f"], m_water=sp["mL"], vis_frac={str(fb): float(np.mean(v)) if v else 0.0 for fb, v in vis_ok.items()},
                   spill={str(fb): bool(Amax > fb) for fb in FREEBOARDS})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--variants", nargs="*", default=variants()); ap.add_argument("--scens", nargs="*", default=list(SCEN))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for v in a.variants: build_xml(v)
    jobs = [(v, s, e) for s in a.scens for e in range(a.episodes) for v in a.variants]
    t0 = time.time()
    with Pool(a.workers) as pool, open(os.path.join(a.out, "episodes.jsonl"), "w") as f:
        for k, r in enumerate(pool.imap_unordered(episode, jobs)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
    print("total", time.time() - t0)
