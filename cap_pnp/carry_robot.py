"""Simulation backend for the full chain: G1Revo2Sim (CaP arm control) + left arm/hand + SteadyTray policy.

Two control modes in ONE MuJoCo simulation:
  'cap'    : the pelvis is welded to a mocap body (stand-in for the stock locomotion controller); joints are driven
             by G1Revo2Sim's PD + gravity compensation. All CaP pick-and-place calls run here.
  'policy' : the weld is off; the SteadyTray policy (50 Hz) drives all 29 joints with the deploy PD gains. Until the
             tray is lifted the arm targets are overridden (`arm_w` blends scripted -> policy).
"""
import os, sys, time
from collections import deque
from typing import NamedTuple
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from timing_stats import summarize_ms
import carry_config as K          # noqa: E402
import task_config as C           # noqa: E402
from robot import G1Revo2Sim, FINGERS   # noqa: E402

ARM_J = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")

class CarrySample(NamedTuple):
    time: float
    tray_tilt: float
    can_tilt: float
    can_position: list
    tray_z: float
    pelvis_z: float
    can_on_tray: bool
    contacts: list
    pelvis_xy: list

    def stable(self):
        return self.pelvis_z > 0.55 and self.can_on_tray and min(self.contacts) > 0 and self.tray_tilt < 25


def load_policy(path=None):
    """SteadyTray deploy code + JIT policy (same loop as deploy/deploy_mujoco)."""
    import torch
    torch.set_num_threads(1)
    for p in ("deploy", "deploy/deploy_mujoco"):
        sys.path.insert(0, os.path.join(ROOT, p))
    from scripts.config import Config
    from scripts import policy_runner
    from deploy_mujoco import get_object_pose
    cfg = Config(os.path.join(ROOT, "deploy/configs/g1_29dof_walk.yaml"))
    pol = torch.jit.load(path or os.path.join(ROOT, K.POLICY), map_location="cpu")
    return dict(cfg=cfg, pr=policy_runner, get_object_pose=get_object_pose, policy=pol,
              enc_dim=pol.state_dict()["student_encoder.embed.weight"].shape[1])


class G1CarrySim(G1Revo2Sim):
    def __init__(self, xml, stand=None, record=False, policy_path=None, render_camera=True):
        super().__init__(xml, stand=stand, record=record, render_camera=render_camera)
        m = self.m
        self.names = [m.joint(j).name for j in self.robot_j]
        self.act_hand_l = np.array([m.actuator(f"rv2l_{f}").id for f in FINGERS])
        self.hand_des_l = np.zeros(6)
        self.arms = {}
        for side in ("left", "right"):
            idx = np.array([self.names.index(f"{side}_{j}_joint") for j in ARM_J])
            self.arms[side] = dict(idx=idx, dof=self.vadr[idx], body=m.body(f"{side}_wrist_yaw_link").id)
        self.weld = m.equality("base_weld").id
        self.pelvis, self.tray_b, self.obj_b = m.body("pelvis").id, m.body("tray").id, m.body("object").id
        self.mode, self.policy_path = "cap", policy_path
        self.P = None
        self._timing = {}
        self._inference_ms = []
        self.cmd = np.zeros(3, np.float32)
        self.elbow_bias = K.ELBOW_BIAS
        self.caption = ""
        self.log = []  # CarrySample at 50 Hz
        self.arm_indices = np.concatenate([a["idx"] for a in self.arms.values()])
        self.elbows = [self.names.index(f"{side}_elbow_joint") for side in self.arms]
        self.post_ids = [m.geom(f"{side}_post").id for side in self.arms]
        self.desk_id = m.geom("desk").id
        self.desk_contacts = set()
        self.grasp_monitor = None
        self.noslip = m.opt.noslip_iterations
        self.pose_errors = []
        self._writer = None
        self.states_path = None
        self._poses = []
        self._vid_every = round(1 / (20 * self.dt))

    # ------------------------------------------------------------------ control
    def _ctrl(self):
        d = self.d
        if self._steps % 10 == 0:
            if self.grasp_monitor is not None:
                self.grasp_monitor.sample(d.time, self.hand_des, d.actuator_length[self.act_hand])
            for pair in d.contact.geom:
                if self.desk_id in pair:
                    other = pair[1] if pair[0] == self.desk_id else pair[0]
                    if self.m.geom_contype[other] == 2:
                        self.desk_contacts.add(self.m.body(self.m.geom_bodyid[other]).name)
        if self.mode == "cap":
            super()._ctrl()
        else:
            if self._pstep % self._dec == 0:
                self._policy_tick()
            self._pstep += 1
            q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
            d.ctrl[self.act_robot] = self.cfg.kps * (self.target - q) - self.cfg.kds * qd
            # Keep the compliant, gravity-compensated CaP arm controller through closure.
            # Blend its gains and bias out over the same interval as its targets.
            ix = self.arm_indices
            tau = self.kp[ix] * (self.target[ix] - q[ix]) - self.kd[ix] * qd[ix] + d.qfrc_bias[self.vadr[ix]]
            a = self.act_robot[ix]
            d.ctrl[a] = (1 - self.arm_w) * tau + self.arm_w * d.ctrl[a]
            d.ctrl[self.act_hand] = self.hand_des
        d.ctrl[self.act_hand_l] = self.hand_des_l

    def _infer(self, frames, encoder_frames, previous):
        d, P = self.d, self.P
        return P["pr"].compute_policy_action(
            policy=P["policy"], frame_stack=frames, qj=d.qpos[self.qadr].astype(np.float32),
            dqj=d.qvel[self.vadr].astype(np.float32), quat=d.qpos[3:7].astype(np.float32),
            omega=d.qvel[3:6].astype(np.float32), cmd=self.cmd, previous_action=previous, config=self.cfg,
            object_obs=P["get_object_pose"](d, self.m, C.OBJECT["half_h"]), policy_type="distillation",
            encoder_frame_stack=encoder_frames)

    def _policy_tick(self):
        start = time.monotonic()
        self.action, tgt = self._infer(self.fs, self.efs, self.action)
        self._inference_ms.append((time.monotonic() - start) * 1000)
        d = self.d
        tgt = np.asarray(tgt, float).copy()
        tgt[self.elbows] -= self.elbow_bias
        for side, A in self.arms.items():
            tgt[A["idx"]] = (1 - self.arm_w) * self.arm_cmd[side] + self.arm_w * tgt[A["idx"]]
        self.target = tgt
        st = self.state()
        self.log.append(CarrySample(round(float(d.time), 2), st["tray_tilt"], st["obj_tilt"], st["obj_in_tray"], st["tray_z"],
                         st["pelvis_z"], st["can_on_tray"], st["post_contacts"], st["pelvis_xy"]))

    def _history(self):
        return (deque([np.zeros(self.cfg.num_obs, np.float32)] * 5, maxlen=5),
                deque([np.zeros(self.P["enc_dim"], np.float32)] * 32, maxlen=32))

    def prepare_policy(self):
        """Pay the import, deserialization and JIT costs before CaP. Discard all dummy history."""
        if "warmup_ms" in self._timing:
            return
        t0 = time.monotonic()
        self.P = load_policy(self.policy_path)
        self._timing["load_ms"] = round((time.monotonic() - t0)*1000, 3)
        cfg = self.cfg = self.P["cfg"]
        assert abs(cfg.simulation_dt - self.dt) < 1e-9
        default = np.asarray(cfg.default_angles[cfg.policy_to_robot], float).copy()   # robot order
        for side, A in self.arms.items():
            for j, i in zip(ARM_J, A["idx"]):
                default[i] = K.ARM_CARRY[j] * (1 if side == "left" else K.MIRROR[j])
        cfg.default_angles[cfg.policy_to_robot] = default.astype(np.float32)          # carry pose = policy default
        frames, encoder_frames = self._history()
        action = np.zeros(cfg.num_actions, np.float32)
        warmup = []
        for _ in range(5):
            start = time.monotonic()
            action, target = self._infer(frames, encoder_frames, action)
            warmup.append(round((time.monotonic()-start)*1000, 3))
            if not np.all(np.isfinite(target)):
                raise RuntimeError("non-finite SteadyTray warmup")
        self._timing["warmup_ms"] = warmup

    def timing_report(self):
        if self.P is None:
            return None
        return dict(self._timing, inference=summarize_ms(self._inference_ms, self.cfg.control_dt * 1000))

    def start_policy(self):
        """Activate the prepared policy only after the caller verifies both hands."""
        self.prepare_policy()  # legacy programs can also call this without preloading
        cfg = self.cfg
        self.target = self.q_des.copy()
        self.arm_cmd = {s: self.q_des[A["idx"]].copy() for s, A in self.arms.items()}
        self.arm_w = 0.0
        self.action = np.zeros(cfg.num_actions, np.float32)
        self.fs, self.efs = self._history()
        self._dec, self._pstep = int(cfg.control_decimation), 0
        self.d.eq_active[self.weld] = 0
        self.mode = "policy"

    # ------------------------------------------------------------------ two-hand motion
    def camera_frame(self):
        """Aligned RGB-D using the same camera, scene and exposure time."""
        f = super().camera_frame()
        self._r_cam.enable_depth_rendering()
        try:
            f.depth = self._r_cam.render()
        finally:
            self._r_cam.disable_depth_rendering()
        return f

    def tray_pose_gt(self):
        """(centre of the tray top surface, yaw), simulation ground truth."""
        R = self.d.xmat[self.tray_b].reshape(3, 3)
        return self.d.xpos[self.tray_b] + R @ [0, 0, C.TRAY["half"][2]], float(np.arctan2(R[1, 0], R[0, 0]))

    @staticmethod
    def wrist_targets(top, yaw, out=0.0, up=0.0):
        """Wrist (wrist_yaw_link) poses for holding the handles of a tray whose top-surface centre is `top`.
        out = metres outside the handles, up = extra height. Returns {side: (pos, R)}."""
        c, s = np.cos(yaw), np.sin(yaw); Rt = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        res = {}
        for side, sg in (("left", 1.0), ("right", -1.0)):
            p = np.array([K.POST_XY[0] - K.POST_IN_WRIST[0] - K.APPROACH_BACK,
                          sg * (K.POST_XY[1] + K.POST_IN_WRIST[1] + out), K.PC + K.APPROACH_UP + up])
            res[side] = (np.asarray(top) + Rt @ p, Rt)
        return res

    def wrist_ik(self, targets, q0=None, iters=200):
        """Joint targets (29) putting both wrists at `targets` {side: (pos, R)}; arms only, seeded with the carry
        pose. Returns (q, largest position error)."""
        m, d = self.m, self._ik_d
        q = (self.q_des if q0 is None else q0).copy()
        if q0 is None:
            for side, A in self.arms.items():
                q[A["idx"]] = [K.ARM_CARRY[j] * (1 if side == "left" else K.MIRROR[j]) for j in ARM_J]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:] = self.d.qpos; d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            worst = 0.0
            for side, (pos, R) in targets.items():
                A = self.arms[side]; b = A["body"]
                err = np.r_[pos - d.xpos[b], Rot.from_matrix(R @ d.xmat[b].reshape(3, 3).T).as_rotvec()]
                worst = max(worst, float(np.linalg.norm(err[:3])) + 0.05 * float(np.linalg.norm(err[3:])))
                mujoco.mj_jacBody(m, d, jp, jr, b)
                J = np.vstack([jp[:, A["dof"]], jr[:, A["dof"]]])
                dq = np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err), -0.2, 0.2)
                q[A["idx"]] = np.clip(q[A["idx"]] + dq, self.q_lo[A["idx"]], self.q_hi[A["idx"]])
            if worst < 1e-3:
                break
        return q, worst

    def approach_obstacle(self, waypoints, top, yaw):
        """Sample joint interpolation with pre-curled fingers against the measured tray and desk.

        Use scratch data only. Allow the intended contacts during the subsequent
        horizontal insertion, never during the approach from below the rim.
        """
        m, d = self.m, self._ik_d
        d.qpos[:] = self.d.qpos
        adr = m.joint("tray_free").qposadr[0]
        d.qpos[adr:adr + 3] = top - [0, 0, C.TRAY["half"][2]]
        d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for side in self.arms:
            for name, angle in zip(FINGERS, K.HANDLE_PRE):
                d.qpos[m.joint(f"{side}_{name}_joint").qposadr] = angle
                if name.endswith("_proximal"):
                    distal = name.replace("proximal", "distal")
                    ratio = 1.0 if name.startswith("thumb") else 1.155
                    d.qpos[m.joint(f"{side}_{distal}_joint").qposadr] = angle * ratio
        start = self.q_des
        for target in waypoints:
            for t in np.linspace(0, 1, 41):
                d.qpos[self.qadr] = start + t * (target - start)
                mujoco.mj_fwdPosition(m, d)
                for a, b in d.contact.geom:
                    if m.geom_contype[a] == 2:
                        a, b = b, a
                    if m.geom_contype[b] == 2 and (m.geom_bodyid[a] == self.tray_b or a == self.desk_id):
                        return m.geom(a).name
            start = target
        return None

    def servo_wrists(self, targets, gain=0.08):
        """One resolved-rate step (call at 50 Hz) of both arms towards wrist targets, using the measured wrist
        poses. Updates the scripted arm commands before hand-over. Returns the largest position error (m)."""
        m, d = self.m, self.d
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        worst = 0.0
        for side, (pos, R) in targets.items():
            A = self.arms[side]; b = A["body"]
            err = np.r_[pos - d.xpos[b], Rot.from_matrix(R @ d.xmat[b].reshape(3, 3).T).as_rotvec()]
            worst = max(worst, float(np.linalg.norm(err[:3])))
            mujoco.mj_jacBody(m, d, jp, jr, b)
            J = np.vstack([jp[:, A["dof"]], jr[:, A["dof"]]])
            dq = np.clip(gain * J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err), -0.03, 0.03)
            cur = self.q_des[A["idx"]]
            new = np.clip(cur + dq, self.q_lo[A["idx"]], self.q_hi[A["idx"]])
            self.q_des[A["idx"]] = new
        return worst

    def set_hands(self, q6, duration=0.6, which=range(6)):
        """Both hands to the same 6 finger targets (only the DoF in `which` move)."""
        w = list(which); q6 = np.asarray(q6, float)
        r0, l0 = self.hand_des.copy(), self.hand_des_l.copy()
        n = max(2, int(duration * 50))
        for i in range(1, n + 1):
            self.hand_des[w] = r0[w] + i / n * (q6[w] - r0[w])
            self.hand_des_l[w] = l0[w] + i / n * (q6[w] - l0[w])
            self.step(duration / n)

    # ------------------------------------------------------------------ world
    def walk(self, dx, dy, speed=0.15, carry=()):
        super().walk(dx, dy, speed=speed, carry=tuple(carry) + ("pelvis",))

    def post_contacts(self):
        """Count matching robot links in contact with each post, excluding tray/desk contacts."""
        m = self.m
        links = [set(), set()]
        for a, b in self.d.contact.geom:
            for i, post in enumerate(self.post_ids):
                if post == a or post == b:
                    body = m.body(m.geom_bodyid[b if post == a else a]).name
                    if body.startswith(("left_", "right_")[i]):
                        links[i].add(body)
        return [len(v) for v in links]

    def state(self):
        d = self.d
        Rt, Ro = d.xmat[self.tray_b].reshape(3, 3), d.xmat[self.obj_b].reshape(3, 3)
        loc = Rt.T @ (d.xpos[self.obj_b] - d.xpos[self.tray_b])
        tilt = lambda R: round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), 2)
        hx, hy, hz = C.TRAY["half"]
        inside = np.all(np.abs(loc[:2]) < np.array([hx, hy]) - K.RIM)
        on = bool(inside and abs(loc[2] - hz - C.OBJECT["half_h"]) < 0.015 and tilt(Ro) < 30)
        return dict(can_on_tray=on, post_contacts=self.post_contacts(),
                    pelvis_xy=d.xpos[self.pelvis, :2].round(3).tolist(),
                    yaw_deg=round(float(np.degrees(np.arctan2(d.xmat[self.pelvis, 3], d.xmat[self.pelvis, 0]))), 1),
                    tray_tilt=tilt(Rt), obj_tilt=tilt(Ro), obj_in_tray=np.round(loc, 4).tolist(),
                    pelvis_z=round(float(d.xpos[self.pelvis][2]), 3), tray_z=round(float(d.xpos[self.tray_b][2]), 3))

    def start_video(self, path):
        import imageio.v2 as iio
        self._writer = iio.get_writer(path, fps=1 / (self._vid_every * self.dt), codec="libx264",
                                      quality=7, macro_block_size=4)

    def close(self):
        last = self.d, self.mode, self.caption
        desk_pos = self.m.geom_pos[self.desk_id].copy()
        try:
            if self.states_path and self._poses:
                times, positions, desks, modes, captions = zip(*self._poses)
                with open(self.states_path, "wb") as f:
                    np.savez_compressed(f, time=times, qpos=positions, desk=desks, mode=modes, caption=captions)
            if self._writer is not None:
                # Rendering can take longer than a control step. Replay recorded states only
                # after the last physics step, including the desk transform used by CaP walk.
                replay = mujoco.MjData(self.m)
                for t, q, desk, mode, label in self._poses:
                    self.m.geom_pos[self.desk_id] = desk
                    replay.qpos[:] = q
                    replay.time = t
                    mujoco.mj_forward(self.m, replay)
                    self.d, self.mode, self.caption = replay, mode, label
                    self._render_pose()
        finally:
            self.d, self.mode, self.caption = last
            self.m.geom_pos[self.desk_id] = desk_pos
            if self._writer is not None:
                self._writer.close()
            if self.record:
                self._r_ext.close()
            if self._r_cam is not None:
                self._r_cam.close()

    def _grab(self):
        if self._writer is not None or self.states_path:
            self._poses.append((float(self.d.time), self.d.qpos.copy(),
                                self.m.geom_pos[self.desk_id].copy(), self.mode, self.caption))
        else:
            self._render_pose()

    def _render_pose(self):
        import cv2
        if self.mode == "policy":
            self.cam.lookat[:] = (self.d.xpos[self.pelvis] + self.d.xpos[self.tray_b]) / 2
            self.cam.distance = 2.25
            yaw = np.degrees(np.arctan2(self.d.xmat[self.pelvis, 3], self.d.xmat[self.pelvis, 0]))
            self.cam.azimuth = yaw - 125
            self.cam.elevation = -14
        elif self.caption in ("hands to the handles", "grasping the handles", "LLM: handoff"):
            self.cam.lookat[:] = self.d.xpos[self.tray_b] + [-0.10, 0, 0.08]
            self.cam.azimuth = -125
            self.cam.elevation = -32
        self._r_ext.update_scene(self.d, self.cam)
        frame = self._r_ext.render()
        frame[8:152, -200:-8] = cv2.resize(self.render_head(), (192, 144), interpolation=cv2.INTER_AREA)
        stage = "CaP (base held)" if self.mode == "cap" else "SteadyTray policy"
        for label, y in ((self.caption or "pick and place", 28), (f"{self.d.time:5.1f}s   {stage}", 524)):
            for color, stroke in (((20, 18, 16), 4), ((255, 255, 255), 1)):
                cv2.putText(frame, label, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, stroke, cv2.LINE_AA)
        if self._writer is not None:
            self._writer.append_data(frame)
        else:
            self.frames.append(frame)
