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
                 ik_waist=True, render_camera=True):
        if not os.path.exists(xml):           # fresh checkout: scene.xml is generated (absolute mesh paths)
            import build_scene; build_scene.build(out=xml)
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep
        self.decim = int(round(1.0 / control_hz / self.dt))
        m = self.m
        # the 29 G1 joints = joints of the G1 motors (actuators that are not Revo2 finger actuators), in motor order
        self.robot_j = [int(m.actuator_trnid[a, 0]) for a in range(m.nu) if not m.actuator(a).name.startswith("rv2")]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.robot_j])
        self.vadr = np.array([m.jnt_dofadr[j] for j in self.robot_j])
        names = [m.joint(j).name for j in self.robot_j]
        self.kp = np.array([_gains(n)[0] for n in names]); self.kd = np.array([_gains(n)[1] for n in names])
        self.act_robot = np.array([m.actuator(n.replace("_joint", "")).id for n in names])
        self.tau_lim = m.actuator_ctrlrange[self.act_robot, 1]
        self.act_hand = np.array([m.actuator(f"rv2_{f}").id for f in FINGERS])
        self.arm_idx = np.array([names.index(n) for n in ARM])        # index into robot_j
        self.ik_names = (WAIST[::2] if ik_waist else []) + ARM          # waist yaw/pitch optional
        self.ik_idx = np.array([names.index(n) for n in self.ik_names])
        self.palm = m.site("right_palm").id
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
        # waist used only as needed: lean forward (pitch -0.05..0.35 rad), turn +-0.5 rad; 10x motion cost in IK
        for n, (a, b) in {"waist_yaw_joint": (-0.5, 0.5), "waist_pitch_joint": (-0.05, 0.35)}.items():
            i = names.index(n); self.q_lo[i], self.q_hi[i] = a, b
        self.ik_w = np.array([0.1 if "waist" in n else 1.0 for n in self.ik_names])   # inverse joint weights
        # geoms for tactile / grasp checks
        self.hand_geoms = {g for g in range(m.ngeom) if m.geom_contype[g] == 2 and
                           m.body(m.geom_bodyid[g]).name.startswith("right_") and "_link" in m.body(m.geom_bodyid[g]).name
                           and any(k in m.body(m.geom_bodyid[g]).name for k in ("thumb", "index", "middle", "ring", "pinky", "hand_base"))}
        # recording
        self.record = record
        self.frames, self.head_frames = [], []
        self._vid_every = max(1, int(round(1 / 30 / self.dt)))
        self._steps = 0
        if record:
            self._r_ext = mujoco.Renderer(m, 540, 720)
            self.cam = mujoco.MjvCamera(); self.cam.lookat[:] = [0.36, -0.08, 0.80]
            self.cam.distance = 1.05; self.cam.azimuth = -140; self.cam.elevation = -24
        self._r_cam = mujoco.Renderer(m, 480, 640) if render_camera else None
        self.time_log = []

    # ------------------------------------------------------------------ stepping
    def _ctrl(self):
        d = self.d
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        tau = self.kp * (self.q_des - q) - self.kd * qd + d.qfrc_bias[self.vadr]
        d.ctrl[self.act_robot] = np.clip(tau, -self.tau_lim, self.tau_lim)
        d.ctrl[self.act_hand] = self.hand_des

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
        # This scene's static BVH has two leaves under the floor-sized root.
        # Moving only geom_pos leaves the desk collision box at its initial position.
        root = m.body_bvhadr[0]
        nodes = range(root, root + m.body_bvhnum[0])
        moving_leaves = [i for i in nodes if m.bvh_nodeid[i] in desk]
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                and m.body(m.jnt_bodyid[j]).name not in carry]
        for _ in range(n):
            for g in desk:
                m.geom_pos[g][:2] += step
            for i in moving_leaves:
                m.bvh_aabb[i, :2] += step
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

    def camera_frame(self):
        """Head D435 image + intrinsics + camera pose, in the format perception.py expects (same as the real robot)."""
        from perception import CameraFrame, intrinsics_from_fovy
        rgb = self.render_head()
        pos, R, fovy = self.head_camera()
        return CameraFrame(rgb=rgb, K=intrinsics_from_fovy(rgb.shape[1], rgb.shape[0], fovy), cam_pos=pos, cam_R=R)

    def head_camera(self):
        """(world position, world rotation of the MuJoCo camera frame [x right, y up, -z optical axis], fovy deg)."""
        c = self.m.camera("head_d435").id
        return self.d.cam_xpos[c].copy(), self.d.cam_xmat[c].reshape(3, 3).copy(), float(self.m.cam_fovy[c])

    def palm_pose(self, q=None):
        if q is None:
            return self.d.site_xpos[self.palm].copy(), self.d.site_xmat[self.palm].reshape(3, 3).copy()
        d = self._ik_d; d.qpos[:] = self.d.qpos; d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        return d.site_xpos[self.palm].copy(), d.site_xmat[self.palm].reshape(3, 3).copy()

    def debug_state(self):
        op, Ro = self.body_pose("object")
        return dict(sim_t=round(float(self.d.time), 2), obj=np.round(op, 3).tolist(),
                    obj_tilt=round(float(np.degrees(np.arccos(np.clip(Ro[2, 2], -1, 1)))), 1),
                    palm=np.round(self.palm_pose()[0], 3).tolist(), touch=sorted(self.contacts("object")))

    def tactile(self):
        """Per-finger contact with anything outside the robot (stand-in for the Revo2 Touch sensors)."""
        out = {k: False for k in ("thumb", "index", "middle", "ring", "pinky", "palm")}
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if ga in self.hand_geoms and self.m.geom_contype[gb] != 2:
                    n = self.m.body(self.m.geom_bodyid[ga]).name
                    k = next((f for f in ("thumb", "index", "middle", "ring", "pinky") if f in n), "palm")
                    out[k] = True
        return out

    def contacts(self, body_name):
        """Hand links touching `body_name` (tactile readout of the Revo2 Touch fingers/palm)."""
        b = self.m.body(body_name).id
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            for ga, gb in ((g1, g2), (g2, g1)):
                if ga in self.hand_geoms and self.m.geom_bodyid[gb] == b:
                    n = self.m.body(self.m.geom_bodyid[ga]).name
                    out.add(n.replace("right_", "").replace("_link", ""))
        return out

    def body_pose(self, name):
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    # ------------------------------------------------------------------ IK
    def ik(self, pos, rot, q0=None, iters=150, tol_p=2e-3, tol_r=0.03, rot_w=0.4):
        """Damped least squares on the palm site. Returns (q[29], pos_err, rot_err)."""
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
            Wi = np.diag(self.ik_w)                      # weighted DLS: waist joints are 10x more expensive
            JWJt = J @ Wi @ J.T + lam * np.eye(6)
            dq = Wi @ J.T @ np.linalg.solve(JWJt, e)
            # null-space pull toward the home posture (keeps the elbow low and the torso upright)
            N = np.eye(len(cols)) - Wi @ J.T @ np.linalg.solve(JWJt, J)
            pull = 0.05 * (rest - q[self.ik_idx]); pull[self.ik_w < 1] *= 4
            dq += N @ pull
            step = np.clip(dq, -0.2, 0.2)
            q[self.ik_idx] = np.clip(q[self.ik_idx] + step, self.q_lo[self.ik_idx], self.q_hi[self.ik_idx])
        d.qpos[self.qadr] = q; mujoco.mj_kinematics(m, d)
        p = d.site_xpos[self.palm]; Rm = d.site_xmat[self.palm].reshape(3, 3)
        return q, float(np.linalg.norm(pos - p)), float(np.linalg.norm((target_q * Rot.from_matrix(Rm).inv()).as_rotvec()))

    # ------------------------------------------------------------------ motions
    def move_palm(self, pos, rot, duration=1.5, settle=0.3, guard=None):
        """Min-jerk Cartesian motion of the palm frame (from its current commanded pose). Returns max IK error."""
        p0, R0 = self.palm_pose(self.q_des)
        slerp = Slerp([0, 1], Rot.from_matrix(np.stack([R0, rot])))
        n = max(2, int(duration * 100))
        worst = 0.0
        for i in range(1, n + 1):
            if guard is not None and i % 2 == 1:
                guard()
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            q, ep, er = self.ik(p0 + s * (pos - p0), slerp(s).as_matrix(), iters=30)
            worst = max(worst, ep)
            self.q_des = q
            self.step(duration / n)
        q, ep, er = self.ik(pos, rot, iters=200)
        self.q_des = q
        if guard is None:
            self.step(settle)
        else:
            for _ in range(round(settle / .02)):
                guard()
                self.step(.02)
            guard()
        return ep, er

    def move_palm_guarded(self, direction, max_dist=0.12, speed=0.04, stall=0.006):
        """Move the palm along `direction` at `speed` until the measured palm lags the command by > `stall`
        (contact: the compliant arm is blocked) or max_dist. Then hold at the measured pose.
        Uses only joint encoders + FK, so it runs identically on the real robot. Returns (contact, travelled)."""
        u = np.asarray(direction, float); u /= np.linalg.norm(u)
        p0, R = self.palm_pose(self.q_des)
        dt = 0.01; n = int(max_dist / speed / dt)
        for i in range(1, n + 1):
            q, _, _ = self.ik(p0 + u * speed * dt * i, R, iters=20)
            self.q_des = q; self.step(dt)
            pm = self.palm_pose(self.d.qpos[self.qadr].copy())[0]
            lag = float(np.dot(p0 + u * speed * dt * i - pm, u))
            if lag > stall and i > 5:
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

    def set_hand(self, q6, duration=0.6):
        h0 = self.hand_des.copy(); q6 = np.asarray(q6, float); n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            self.hand_des = h0 + (i / n) * (q6 - h0)
            self.step(duration / n)
