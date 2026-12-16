"""Low-level simulation layer: G1 + Revo2 right hand in MuJoCo.

Everything below the Code-as-Policy API lives here: joint PD with gravity compensation, palm-frame IK,
Cartesian min-jerk motions, hand posture control, tactile (fingertip contact) readout, head-camera rendering and
video recording. The CaP layer (api.py) only calls the public methods of `G1Revo2Sim`.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = os.path.dirname(os.path.abspath(__file__))

ARM = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
       "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
ARM_L = [n.replace("right_", "left_") for n in ARM]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
FINGERS = ["thumb_metacarpal", "thumb_proximal", "index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal"]
# hand postures (Revo2 actuated DoF order = FINGERS), radians
HAND_PRESETS = {
    "open":      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "pre_grasp": [1.2, 0.0, 0.15, 0.15, 0.15, 0.15],   # thumb swung into opposition, fingers relaxed
    "power":     [1.2, 0.75, 1.30, 1.30, 1.30, 1.30],  # wrap the object with all fingers (target past contact)
    "pinch":     [1.2, 0.65, 1.10, 1.10, 0.0, 0.0],    # thumb + index + middle fingertips
}


def _gains(name):
    if "hip" in name or "knee" in name or "ankle" in name or "waist" in name:
        return 300.0, 8.0
    if "shoulder" in name:
        return 120.0, 4.0
    if "elbow" in name:
        return 100.0, 3.0
    return 40.0, 1.2      # wrist


class G1Revo2Sim:
    def __init__(self, xml=os.path.join(HERE, "assets", "scene.xml"), stand=None, control_hz=100, record=True,
                 ik_waist=True):
        if not os.path.exists(xml):           # fresh checkout: scene.xml is generated (absolute mesh paths)
            import build_scene; build_scene.build(out=xml)
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep
        self.decim = int(round(1.0 / control_hz / self.dt))
        m = self.m
        # the 29 G1 joints in model (= motor) order; the Revo2 finger joints are nested inside the wrists
        self.robot_j = [j for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE and not any(
            f in m.joint(j).name for f in ("thumb", "index", "middle", "ring", "pinky"))]
        assert len(self.robot_j) == 29, len(self.robot_j)
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.robot_j])
        self.vadr = np.array([m.jnt_dofadr[j] for j in self.robot_j])
        names = [m.joint(j).name for j in self.robot_j]
        self.names = names
        self.kp = np.array([_gains(n)[0] for n in names]); self.kd = np.array([_gains(n)[1] for n in names])
        self.act_robot = np.array([m.actuator(n.replace("_joint", "")).id for n in names])
        self.tau_lim = m.actuator_ctrlrange[self.act_robot, 1]
        self.act_hand = np.array([m.actuator(f"rv2_{f}").id for f in FINGERS])
        self.has_left = all(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"rv2l_{f}") >= 0 for f in FINGERS)
        self.act_hand_l = np.array([m.actuator(f"rv2l_{f}").id for f in FINGERS]) if self.has_left else None
        self.hand_des_l = np.zeros(6)
        self.arm_l_idx = np.array([names.index(n) for n in ARM_L])
        self.arm_idx = np.array([names.index(n) for n in ARM])        # index into robot_j
        self.ik_names = (WAIST[::2] if ik_waist else []) + ARM          # waist yaw/pitch optional
        self.ik_idx = np.array([names.index(n) for n in self.ik_names])
        self.palm = m.site("right_palm").id
        self.palm_l = m.site("left_palm").id if self.has_left else None
        self.q_des = np.zeros(29)
        if stand:
            for n, v in stand.items():
                self.q_des[names.index(n)] = v
        self.d.qpos[self.qadr] = self.q_des
        self.hand_des = np.zeros(6)
        mujoco.mj_forward(m, self.d)
        self.home_q = self.q_des.copy()
        self._ik_d = mujoco.MjData(m)
        lo, hi = m.jnt_range[self.robot_j].T
        self.q_lo, self.q_hi = lo + 0.02, hi - 0.02
        # waist used only as needed: lean forward (pitch -0.05..0.35 rad), turn +-WAIST_YAW_LIM; motion cost 1/IK_WAIST_W
        import task_config as _C
        yl = getattr(_C, "WAIST_YAW_LIM", 0.5)
        for n, (a, b) in {"waist_yaw_joint": (-yl, yl), "waist_pitch_joint": (-0.05, getattr(_C, "WAIST_PITCH_MAX", 0.35))}.items():
            i = names.index(n); self.q_lo[i], self.q_hi[i] = a, b
        ww = getattr(_C, "IK_WAIST_W", 0.1)
        self.ik_w = np.array([ww if "waist" in n else 1.0 for n in self.ik_names])   # inverse joint weights
        # geoms for tactile / grasp checks
        def _hg(side):
            return {g for g in range(m.ngeom) if m.geom_contype[g] == 2 and
                    m.body(m.geom_bodyid[g]).name.startswith(side + "_") and "_link" in m.body(m.geom_bodyid[g]).name
                    and any(k in m.body(m.geom_bodyid[g]).name for k in ("thumb", "index", "middle", "ring", "pinky", "hand_base"))}
        self.hand_geoms = _hg("right")
        self.hand_geoms_l = _hg("left")
        # recording
        self.record = record
        self.frames, self.head_frames = [], []
        self._vid_every = max(1, int(round(1 / 30 / self.dt)))
        self._steps = 0
        if record:
            self._r_ext = mujoco.Renderer(m, 540, 720)
            self.cam = mujoco.MjvCamera(); self.cam.lookat[:] = [0.36, -0.08, 0.80]
            self.cam.distance = 1.05; self.cam.azimuth = -140; self.cam.elevation = -24
            if getattr(_C, "TRAY_VARIANT", "flat") != "flat":     # whole tray + both hands in view
                self.cam.lookat[:] = [0.30, 0.0, 0.82]; self.cam.distance = 1.45; self.cam.azimuth = -150; self.cam.elevation = -22
        self._r_cam = mujoco.Renderer(m, 480, 640)
        self.time_log = []

    # ------------------------------------------------------------------ stepping
    def _ctrl(self):
        d = self.d
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        tau = self.kp * (self.q_des - q) - self.kd * qd + d.qfrc_bias[self.vadr]
        d.ctrl[self.act_robot] = np.clip(tau, -self.tau_lim, self.tau_lim)
        d.ctrl[self.act_hand] = self.hand_des
        if self.has_left:
            d.ctrl[self.act_hand_l] = self.hand_des_l

    def step(self, seconds):
        n = max(1, int(round(seconds / self.dt)))
        for _ in range(n):
            self._ctrl()
            mujoco.mj_step(self.m, self.d)
            self._steps += 1
            if self.record and self._steps % self._vid_every == 0:
                self._grab()

    # ------------------------------------------------------------------ base motion (walking)
    def walk(self, dx, dy, speed=0.15, carry=()):
        """Simulated walking: the robot base is fixed in this model, so the world (desk + free objects) is moved by
        (-dx, -dy) instead, gradually and with physics running. The world frame therefore stays the robot frame,
        exactly like on the real robot. Bodies named in `carry` (an object held in the hand) are not moved."""
        m, d = self.m, self.d
        dist = float(np.hypot(dx, dy))
        if dist < 1e-4:
            return
        n = max(1, int(np.ceil(dist / speed / 0.01)))
        step = -np.array([dx, dy]) / n
        desk = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom(g).name not in ("floor",)]
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                and m.body(m.jnt_bodyid[j]).name not in carry]
        for _ in range(n):
            for g in desk:
                m.geom_pos[g][:2] += step
            for j in free:
                a = m.jnt_qposadr[j]; d.qpos[a:a + 2] += step
            mujoco.mj_forward(m, d)
            self.step(0.01)
        self.step(0.3)

    def desk_edge_x(self):
        """Simulation ground truth of the desk front edge (used only when there is no depth image)."""
        g = self.m.geom("desk").id
        return float(self.m.geom_pos[g][0] - self.m.geom_size[g][0])

    def _grab(self):
        self._r_ext.update_scene(self.d, self.cam); ext = self._r_ext.render()
        import cv2
        head = cv2.resize(self.render_head(), (320, 240), interpolation=cv2.INTER_AREA)
        frame = ext.copy(); frame[8:8 + 240, -8 - 320:-8] = head
        self.frames.append(frame)

    def save_video(self, path, fps=30):
        import imageio.v2 as iio
        if self.frames:
            iio.mimsave(path, self.frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)

    # ------------------------------------------------------------------ sensing
    def render_head(self):
        self._r_cam.update_scene(self.d, "head_d435")
        return self._r_cam.render()

    def camera_frame(self, depth=False):
        """Head D435 image (+ aligned depth) + intrinsics + camera pose, in the format perception.py expects (same as
        the real robot). Simulated depth gets 2 mm + 0.5 % Gaussian noise."""
        from perception import CameraFrame, intrinsics_from_fovy
        rgb = self.render_head()
        pos, R, fovy = self.head_camera()
        dep = None
        if depth:
            self._r_cam.enable_depth_rendering(); self._r_cam.update_scene(self.d, "head_d435")
            dep = self._r_cam.render().copy(); self._r_cam.disable_depth_rendering()
            rng = getattr(self, "_depth_rng", None) or np.random.default_rng(0); self._depth_rng = rng
            dep = dep + rng.normal(0, 1, dep.shape) * (0.002 + 0.005 * dep)
        return CameraFrame(rgb=rgb, K=intrinsics_from_fovy(rgb.shape[1], rgb.shape[0], fovy), cam_pos=pos, cam_R=R, depth=dep)

    def arm_capsules(self, q=None):
        """Capsules (a, b, radius) around both forearms and hands, from forward kinematics (to remove the robot's own
        arms from the depth points)."""
        q = self.d.qpos[self.qadr].copy() if q is None else q
        out = []
        for sd in ("right", "left"):
            P = self.body_positions([f"{sd}_shoulder_yaw_link", f"{sd}_elbow_link", f"{sd}_wrist_yaw_link"], q)
            palm, Rp = self.palm_pose(q, sd)
            tip = palm + Rp[:, 2] * 0.09
            out += [(P[0], P[1], 0.07), (P[1], P[2], 0.065), (P[2], palm, 0.075), (palm, tip, 0.07)]
        return out

    def camera_pose(self, q=None):
        """Head camera (world position, MuJoCo camera rotation) for joint vector q (FK only)."""
        d = self._ik_d; d.qpos[:] = self.d.qpos; d.qpos[self.qadr] = self.q_des if q is None else q
        mujoco.mj_kinematics(self.m, d); mujoco.mj_camlight(self.m, d)
        c = self.m.camera("head_d435").id
        return d.cam_xpos[c].copy(), d.cam_xmat[c].reshape(3, 3).copy()

    def in_view(self, point, q=None, margin=40, size=(640, 480)):
        """Pixel of a world point in the head camera for q, and whether it is inside the image (margin px)."""
        pos, R = self.camera_pose(q)
        pc = R.T @ (np.asarray(point) - pos)
        if pc[2] > -0.05:
            return None, False
        f = 0.5 * size[1] / np.tan(np.radians(float(self.m.cam_fovy[self.m.camera("head_d435").id])) / 2)
        u = size[0] / 2 + f * pc[0] / -pc[2]; v = size[1] / 2 - f * pc[1] / -pc[2]
        return (u, v), bool(margin <= u <= size[0] - margin and margin <= v <= size[1] - margin)

    def head_camera(self):
        """(world position, world rotation of the MuJoCo camera frame [x right, y up, -z optical axis], fovy deg)."""
        c = self.m.camera("head_d435").id
        return self.d.cam_xpos[c].copy(), self.d.cam_xmat[c].reshape(3, 3).copy(), float(self.m.cam_fovy[c])

    def palm_pose(self, q=None, side="right"):
        site = self.palm if side == "right" else self.palm_l
        if q is None:
            return self.d.site_xpos[site].copy(), self.d.site_xmat[site].reshape(3, 3).copy()
        d = self._ik_d; d.qpos[:] = self.d.qpos; d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        return d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()

    # ------------------------------------------------------------------ planning scene (perceived geometry)
    def set_planning_scene(self, boxes=(), cyls=(), held=None):
        """Pose the invisible, physics-free planning geoms from perception (nothing here reads the simulator state):
        boxes: [(pos, R, half_sizes, tag)], cyls: [(pos, R, radius, half_height, tag)] in world;
        held: None or (pos, R, radius, half_height) of the held object in the right hand-base frame.
        tag (e.g. 'handle', 'rim', 'clutter') lets a check ignore some of them (the hands must touch the posts)."""
        m, d = self.m, self._ik_d
        if not hasattr(self, "_plan_slots"):
            self._plan_slots = {"box": [], "cyl": []}
            for kind in ("box", "cyl"):
                k = 0
                while mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"plan_{kind}_{k}") >= 0:
                    g = m.geom(f"plan_{kind}_{k}").id
                    self._plan_slots[kind].append((g, m.body_mocapid[m.geom_bodyid[g]])); k += 1
            self._plan_held = m.geom("plan_held").id if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plan_held") >= 0 else None
        self.plan_geoms = []                                   # (geom id, tag)
        q = np.zeros(4)
        for kind, items in (("box", boxes), ("cyl", cyls)):
            slots = self._plan_slots[kind]
            if len(items) > len(slots):
                raise ValueError(f"too many planning {kind}es: {len(items)} > {len(slots)}")
            for (g, mid), it in zip(slots, list(items) + [None] * (len(slots) - len(items))):
                if it is None:
                    d.mocap_pos[mid] = [0, 0, -5]; m.geom_size[g] = [0.001, 0.001, 0.001]; m.geom_rbound[g] = 0.002
                    continue
                pos, R = it[0], it[1]
                mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1)); d.mocap_pos[mid] = pos; d.mocap_quat[mid] = q
                if kind == "box":
                    m.geom_size[g] = it[2]; m.geom_rbound[g] = float(np.linalg.norm(it[2])); tag = it[3]
                else:
                    m.geom_size[g] = [it[2], it[3], 0]; m.geom_rbound[g] = float(np.hypot(it[2], it[3])); tag = it[4]
                self.plan_geoms.append((g, tag))
        self.plan_held_on = False
        if self._plan_held is not None:
            g = self._plan_held
            if held is None:
                m.geom_pos[g] = [0, 0, -3]; m.geom_size[g] = [0.001, 0.001, 0]; m.geom_rbound[g] = 0.002
            else:
                mujoco.mju_mat2Quat(q, np.asarray(held[1], float).reshape(-1))
                m.geom_pos[g] = held[0]; m.geom_quat[g] = q; m.geom_size[g] = [held[2], held[3], 0]
                m.geom_rbound[g] = float(np.hypot(held[2], held[3])); self.plan_held_on = True

    def clearance(self, q=None, side="right", ignore=(), distmax=0.05, with_held=True):
        """Smallest distance (m, capped at distmax) between the forearm + hand collision geoms of `side` (plus the
        held object) and the planning geoms whose tag is not in `ignore`, for joint vector q (FK only)."""
        m = self.m
        if not hasattr(self, "_arm_geoms"):
            self._arm_geoms = {}
        if side not in self._arm_geoms:
            self._arm_geoms[side] = [g for g in range(m.ngeom) if m.geom_contype[g] == 2 and m.body(m.geom_bodyid[g]).name.startswith(side + "_")
                                     and any(k in m.body(m.geom_bodyid[g]).name for k in ("elbow", "wrist", "hand", "thumb", "index", "middle", "ring", "pinky"))]
        arm = list(self._arm_geoms[side])
        if side == "right" and with_held and getattr(self, "plan_held_on", False):
            arm.append(self._plan_held)
        obs = [g for g, tag in getattr(self, "plan_geoms", []) if tag not in ignore]
        if not obs:
            return float(distmax)
        d = self._ik_d; d.qpos[:] = self.d.qpos; d.qpos[self.qadr] = self.q_des if q is None else q
        mujoco.mj_kinematics(m, d)
        best = distmax
        ft = np.zeros(6)
        for a in arm:
            for b in obs:
                best = min(best, mujoco.mj_geomDistance(m, d, a, b, best, ft))
        return float(best)

    def simulate_palm_path(self, waypoints, q0=None, check_every=10, ignore=()):
        """Kinematic dry run of successive move_palm() calls [(pos, R, duration), ...] from q0 (default q_des):
        the same interpolated IK as the real motion, so the redundant arm/waist configuration matches what will be
        executed. Returns (final q, min clearance along the path, final position error)."""
        q = (self.q_des if q0 is None else q0).copy()
        saved = self.q_des
        worst = 1.0; ep = 0.0
        try:
            for pos, rot, dur in waypoints:
                p0, R0 = self.palm_pose(q)
                sl = Slerp([0, 1], Rot.from_matrix(np.stack([R0, rot])))
                n = max(2, int(dur * 100))
                for i in range(1, n + 1):
                    s_ = i / n; s_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
                    self.q_des = q
                    q, _, _ = self.ik(p0 + s_ * (pos - p0), sl(s_).as_matrix(), iters=30)
                    if i % check_every == 0:
                        worst = min(worst, self.clearance(q, ignore=ignore))
                self.q_des = q
                q, ep, _ = self.ik(pos, rot, iters=200)
                worst = min(worst, self.clearance(q, ignore=ignore))
        finally:
            self.q_des = saved
        return q, worst, ep

    def body_positions(self, names, q=None):
        """World positions of bodies for joint vector q (FK only), e.g. to keep the hand clear of obstacles."""
        d = self._ik_d; d.qpos[:] = self.d.qpos; d.qpos[self.qadr] = self.q_des if q is None else q
        mujoco.mj_kinematics(self.m, d)
        return np.array([d.xpos[self.m.body(n).id] for n in names])

    def debug_state(self):
        op, Ro = self.body_pose("object")
        return dict(sim_t=round(float(self.d.time), 2), obj=np.round(op, 3).tolist(),
                    obj_tilt=round(float(np.degrees(np.arccos(np.clip(Ro[2, 2], -1, 1)))), 1),
                    palm=np.round(self.palm_pose()[0], 3).tolist(), touch=sorted(self.contacts("object")))

    def tactile(self, side="right"):
        """Per-finger contact with anything outside the robot (stand-in for the Revo2 Touch sensors)."""
        out = {k: False for k in ("thumb", "index", "middle", "ring", "pinky", "palm")}
        hg = self.hand_geoms if side == "right" else self.hand_geoms_l
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if ga in hg and self.m.geom_contype[gb] != 2:
                    n = self.m.body(self.m.geom_bodyid[ga]).name
                    k = next((f for f in ("thumb", "index", "middle", "ring", "pinky") if f in n), "palm")
                    out[k] = True
        return out

    def contacts(self, body_name, side="right"):
        """Hand links touching `body_name` (tactile readout of the Revo2 Touch fingers/palm)."""
        b = self.m.body(body_name).id
        hg = self.hand_geoms if side == "right" else self.hand_geoms_l
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            for ga, gb in ((g1, g2), (g2, g1)):
                if ga in hg and self.m.geom_bodyid[gb] == b:
                    n = self.m.body(self.m.geom_bodyid[ga]).name
                    out.add(n.replace(side + "_", "").replace("_link", ""))
        return out

    def body_pose(self, name):
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    # ------------------------------------------------------------------ IK
    def ik(self, pos, rot, q0=None, iters=150, tol_p=2e-3, tol_r=0.03, rot_w=0.4, waist_yaw=None):
        """Damped least squares on the palm site. Returns (q[29], pos_err, rot_err).
        waist_yaw: hold the torso at this yaw (e.g. chosen so the head camera keeps looking at the object)."""
        if waist_yaw is not None:
            i = self.names.index("waist_yaw_joint"); lo, hi = self.q_lo[i], self.q_hi[i]
            self.q_lo[i] = self.q_hi[i] = float(np.clip(waist_yaw, lo, hi))
            try:
                q0 = (self.q_des if q0 is None else q0).copy(); q0[i] = self.q_lo[i]
                return self.ik(pos, rot, q0=q0, iters=iters, tol_p=tol_p, tol_r=tol_r, rot_w=rot_w)
            finally:
                self.q_lo[i], self.q_hi[i] = lo, hi
        m, d = self.m, self._ik_d
        q = (self.q_des if q0 is None else q0).copy()
        target_q = Rot.from_matrix(rot)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        cols = self.vadr[self.ik_idx]
        rest = self.home_q[self.ik_idx]
        for it in range(iters):
            d.qpos[:] = self.d.qpos; d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            p = d.site_xpos[self.palm]; Rm = d.site_xmat[self.palm].reshape(3, 3)
            ep = pos - p
            er = (target_q * Rot.from_matrix(Rm).inv()).as_rotvec()
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.palm)
            J = np.vstack([jp[:, cols], rot_w * jr[:, cols]])
            e = np.r_[ep, rot_w * er]
            lam = 1e-3 + 0.05 * np.linalg.norm(e) ** 2
            Wi = np.diag(self.ik_w)                      # weighted DLS: waist joints cost 1/IK_WAIST_W
            JWJt = J @ Wi @ J.T + lam * np.eye(6)
            dq = Wi @ J.T @ np.linalg.solve(JWJt, e)
            # null-space pull toward the home posture (keeps the elbow low and the torso upright)
            N = np.eye(len(cols)) - Wi @ J.T @ np.linalg.solve(JWJt, J)
            pull = 0.05 * (rest - q[self.ik_idx]); pull[["waist" in n for n in self.ik_names]] *= 4
            dq += N @ pull
            step = np.clip(dq, -0.2, 0.2)
            q[self.ik_idx] = np.clip(q[self.ik_idx] + step, self.q_lo[self.ik_idx], self.q_hi[self.ik_idx])
        d.qpos[self.qadr] = q; mujoco.mj_kinematics(m, d)
        p = d.site_xpos[self.palm]; Rm = d.site_xmat[self.palm].reshape(3, 3)
        return q, float(np.linalg.norm(pos - p)), float(np.linalg.norm((target_q * Rot.from_matrix(Rm).inv()).as_rotvec()))

    # ------------------------------------------------------------------ motions
    def move_palm(self, pos, rot, duration=1.5, settle=0.3):
        """Min-jerk Cartesian motion of the palm frame (from its current commanded pose). Returns max IK error."""
        p0, R0 = self.palm_pose(self.q_des)
        slerp = Slerp([0, 1], Rot.from_matrix(np.stack([R0, rot])))
        n = max(2, int(duration * 100))
        worst = 0.0
        for i in range(1, n + 1):
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            q, ep, er = self.ik(p0 + s * (pos - p0), slerp(s).as_matrix(), iters=30)
            worst = max(worst, ep)
            self.q_des = q
            self.step(duration / n)
        q, ep, er = self.ik(pos, rot, iters=200)
        self.q_des = q
        self.step(settle)
        return ep, er

    def move_palm_guarded(self, direction, max_dist=0.12, speed=0.04, stall=0.006):
        """Move the palm along `direction` at `speed` until the measured palm lags the command by > `stall`
        (contact: the compliant arm is blocked) or max_dist. Then hold at the measured pose.
        Uses only joint encoders + FK, so it runs identically on the real robot. Returns (contact, travelled)."""
        u = np.asarray(direction, float); u /= np.linalg.norm(u)
        p0, R = self.palm_pose(self.q_des)
        dt = 0.01; n = int(max_dist / speed / dt)
        self.guard_stop = None
        for i in range(1, n + 1):
            q, ep, _ = self.ik(p0 + u * speed * dt * i, R, iters=20)
            if ep > 0.004 and i > 5:
                # the target is out of the arm's reach: a lag here is not a contact (it used to be taken for one and
                # the object was let go 1.5-4.5 cm above the tray)
                q, ep2, _ = self.ik(p0 + u * speed * dt * i, R, q0=self.q_des, iters=100)
                if ep2 > 0.004:
                    pm = self.palm_pose(self.d.qpos[self.qadr].copy())[0]
                    self.q_des = self.ik(pm, R, iters=50)[0]; self.step(0.15)
                    self.guard_stop = "reach"; return False, float(np.dot(pm - p0, u))
            self.q_des = q; self.step(dt)
            pm = self.palm_pose(self.d.qpos[self.qadr].copy())[0]
            lag = float(np.dot(p0 + u * speed * dt * i - pm, u))
            if lag > stall and i > 5:
                self.guard_stop = "contact"
                travelled = float(np.dot(pm - p0, u))
                q, _, _ = self.ik(pm, R, iters=50); self.q_des = q; self.step(0.15)
                return True, travelled
        return False, max_dist

    def move_joints(self, q_target, duration=1.5):
        q0 = self.q_des.copy(); n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.q_des = q0 + s * (q_target - q0)
            self.step(duration / n)

    def set_hand(self, q6, duration=0.6, side="right"):
        self.set_hands(**{side: q6}, duration=duration)

    def set_hands(self, right=None, left=None, duration=0.6):
        """Interpolate one or both hands to 6-DoF targets at the same time."""
        r0, l0 = self.hand_des.copy(), self.hand_des_l.copy()
        r1 = r0 if right is None else np.asarray(right, float)
        l1 = l0 if left is None else np.asarray(left, float)
        n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            self.hand_des = r0 + (i / n) * (r1 - r0); self.hand_des_l = l0 + (i / n) * (l1 - l0)
            self.step(duration / n)

    # ------------------------------------------------------------------ both arms (tray handles)
    def ik_dual(self, targets, q0=None, iters=150, tol_p=2e-3, tol_r=0.03, rot_w=0.4, waist=False):
        """DLS IK for both palm sites at once. targets = {'right': (pos, R), 'left': (pos, R)}.
        Waist locked by default (symmetric hold). Returns (q[29], {side: pos_err}, {side: rot_err})."""
        m, d = self.m, self._ik_d
        q = (self.q_des if q0 is None else q0).copy()
        names = (WAIST[::2] if waist else []) + ARM + ARM_L
        idx = np.array([self.names.index(n) for n in names]); cols = self.vadr[idx]
        w = np.array([self.ik_w[0] if "waist" in n else 1.0 for n in names]); Wi = np.diag(w)
        rest = self.home_q[idx]
        sides = list(targets)
        sites = {"right": self.palm, "left": self.palm_l}
        tq = {s: Rot.from_matrix(targets[s][1]) for s in sides}
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))

        def errs():
            out = {}
            for sd in sides:
                p = d.site_xpos[sites[sd]]; Rm = d.site_xmat[sites[sd]].reshape(3, 3)
                out[sd] = (targets[sd][0] - p, (tq[sd] * Rot.from_matrix(Rm).inv()).as_rotvec())
            return out
        for it in range(iters):
            d.qpos[:] = self.d.qpos; d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            E = errs()
            if all(np.linalg.norm(E[sd][0]) < tol_p and np.linalg.norm(E[sd][1]) < tol_r for sd in sides):
                break
            Js, es = [], []
            for sd in sides:
                mujoco.mj_jacSite(m, d, jp, jr, sites[sd])
                Js += [jp[:, cols].copy(), rot_w * jr[:, cols].copy()]; es += [E[sd][0], rot_w * E[sd][1]]
            J = np.vstack(Js); e = np.concatenate(es)
            lam = 1e-3 + 0.05 * np.linalg.norm(e) ** 2
            JWJt = J @ Wi @ J.T + lam * np.eye(len(e))
            dq = Wi @ J.T @ np.linalg.solve(JWJt, e)
            N = np.eye(len(cols)) - Wi @ J.T @ np.linalg.solve(JWJt, J)
            pull = 0.05 * (rest - q[idx]); pull[[("waist" in n) for n in names]] *= 4   # back to facing forward
            dq += N @ pull
            q[idx] = np.clip(q[idx] + np.clip(dq, -0.2, 0.2), self.q_lo[idx], self.q_hi[idx])
        d.qpos[self.qadr] = q; mujoco.mj_kinematics(m, d)
        E = errs()
        return q, {sd: float(np.linalg.norm(E[sd][0])) for sd in sides}, {sd: float(np.linalg.norm(E[sd][1])) for sd in sides}

    def move_palms(self, targets, duration=1.5, settle=0.3, waist=False):
        """Synchronous min-jerk Cartesian motion of both palms. targets = {'right': (pos, R), 'left': (pos, R)}.
        Returns the worst final position error per side."""
        starts = {sd: self.palm_pose(self.q_des, sd) for sd in targets}
        sl = {sd: Slerp([0, 1], Rot.from_matrix(np.stack([starts[sd][1], targets[sd][1]]))) for sd in targets}
        n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            tg = {sd: (starts[sd][0] + s * (targets[sd][0] - starts[sd][0]), sl[sd](s).as_matrix()) for sd in targets}
            self.q_des, _, _ = self.ik_dual(tg, iters=30, waist=waist)
            self.step(duration / n)
        self.q_des, ep, er = self.ik_dual(targets, iters=200, waist=waist)
        self.step(settle)
        return ep, er
