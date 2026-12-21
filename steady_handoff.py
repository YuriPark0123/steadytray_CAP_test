"""Hand the lifted tray from bottle_to_tray (Unitree locomotion + rt/arm_sdk) to the SteadyTray policy (rt/lowcmd).

12-21 user: after the tray is up in the SteadyTray posture, start SteadyTray straight away, without a jolt that
could tip the bottle over.

Sequence (all in the bottle_to_tray process, so the Revo2 hands keep their grip and the camera stays open):
  prepare   keep the trained leg/waist references. The arms use the planned carry posture unless
            starting directly at the table, where all trained references are retained.
            The standing controller keeps its load compensation during preparation;
            its motor targets are not a policy reference pose.
  mirror    Unitree's locomotion service writes rt/lowcmd at 1 kHz (legs + arm_sdk blended arms). We subscribe to it
            and, from the moment we call ReleaseMode, publish the newest standing command it sent. Until the service
            stops both writers send the same command; after it stops its last standing command keeps going.
  hold      HOLD_S more of that command while the policy runs on real observations (history filled, not applied).
  blend     transition from held to policy PD (legs/waist LEG_BLEND_S, arms ARM_BLEND_S).
            Weight every position and velocity by gain to interpolate commanded torque.
  policy    the plain deploy_real loop (50 Hz policy, joystick velocity command), published at 500 Hz.
            Only the arm gravity difference between the Revo2 and training models is added to policy PD.
  stop      SELECT on the remote, Ctrl-C, a non-finite / out-of-limit target or > TILT_STOP_DEG body tilt:
            damping on all joints (as deploy_real). The hands keep holding.

Everything before ReleaseMode can fail with NotStarted: the caller then puts the tray down as before.
"""
import gc
import os
import queue
import signal
import struct
import sys
import threading
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ST_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "steadytray"))
ST_POLICY = os.path.join(ST_ROOT, "exported", "policy_9999.pt")
ST_CONFIG = os.path.join(ST_ROOT, "deploy", "configs", "g1_29dof_walk.yaml")

PUB_DT = 0.002               # rt/lowcmd period; policy has its own 20 ms clock
HOLD_S = 0.4                 # s of held command after the service stopped
LEG_BLEND_S = 1.0
ARM_BLEND_S = 2.0
ARM_GRAV = 1.0               # scale of the Revo2 minus training gravity residual
GRAV_MAX = 10.0
TILT_STOP_DEG = 40.0
TAG_WAIT_S = 3.0             # the object tag must be seen within this before the switch
TAG_MAX_AGE = 0.3
SERVICE_FRESH_S = 0.05       # the newest standing service command must be this recent before the switch
SERVICE_GONE_S = 0.02        # no service message for this long = service stopped
RELEASE_TIMEOUT_S = 6.0
READY_TIMEOUT_S = 5.0       # bounded preparation under the existing standing controller
HISTORY_FRAMES = 32
READY_FRAMES = 5             # consecutive fresh observations after the history is full

MARK = 0x53545259            # reserve[0] of our own rt/lowcmd messages ("STRY")
LEGS = np.arange(12)
WAIST = np.arange(12, 15)
PITCH = 14
ARMS = np.arange(15, 29)
UPPER = np.arange(12, 29)


class NotStarted(Exception):
    """Handoff refused before the locomotion service was touched: the caller may still put the tray down."""


def torque_match(packet, q, dq, policy, target, gravity):
    """Compare two command laws at the same state. Neither is measured motor torque."""
    ref, speed, kp, kd, tau = packet[:, :5].T
    standing = kp * (ref - q) + kd * (speed - dq) + tau
    required = q + (standing + policy.kds * dq - gravity) / policy.kps
    goal = target.copy()
    goal[PITCH] = np.clip(goal[PITCH], *policy.pitch_limits)
    full = policy.kps * (goal - q) - policy.kds * dq + gravity
    return standing, full, required


def input_issue(inputs, policy):
    """Check deploy units before filling history. Do not mask bad measurements by clipping."""
    q, dq, quat, gyro, velocity, previous, obj = inputs
    for label, x, n in (("관절각", q, 29), ("관절 속도", dq, 29), ("IMU 자세", quat, 4),
                        ("각속도", gyro, 3), ("속도 명령", velocity, 3), ("직전 행동", previous, 29),
                        ("물체 관측", obj, policy.obj_dim)):
        if n and (np.shape(x) != (n,) or not np.isfinite(x).all()):
            return f"{label} 크기 또는 유한값 확인 필요"
    if abs(np.linalg.norm(quat) - 1.) > .01:
        return "IMU 자세 쿼터니언 길이 이상"
    if policy.obj_dim == 7:
        if abs(np.linalg.norm(obj[3:]) - 1.) > .01:
            return "물체 자세 쿼터니언 길이 이상"
        if obj[0] <= 0 or np.max(np.abs(obj[:3])) > 1.:
            return "카메라 기준 물체 위치 범위 이탈"
    if np.any(velocity):
        return "전환 준비 중 정지 명령 필요"
    if np.max(np.abs(previous)) > 100.:
        return "직전 행동이 학습 관측 범위 초과"
    cfg = policy.cfg
    if hasattr(cfg, "joint_limits_lower"):
        bad = np.flatnonzero((q < cfg.joint_limits_lower) | (q > cfg.joint_limits_upper))
        if bad.size:
            return f"관절 실측 범위 초과 · {policy.training_gravity.joints[bad[0]]}"
    return ""


LOG = None                   # bottle_to_tray sets this to its own log (terminal + run.log)


def log(*a):
    if LOG is not None:
        LOG(*a)
    else:
        print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def _deploy_imports():
    d = os.path.join(ST_ROOT, "deploy")
    if d not in sys.path:
        sys.path.insert(0, d)
    from scripts.config import Config
    from scripts import policy_runner
    from scripts.apriltag_camera import AprilTagDetector
    return Config, policy_runner, AprilTagDetector


def sticks(raw):
    """Unitree wireless_remote. Reject corrupt axes independently of the stop button."""
    if raw is None or len(raw) < 24:
        return None
    axes = struct.unpack_from("<ff8xf", bytes(raw), 4)  # lx, rx, ly
    return axes if all(abs(a) <= 1.05 for a in axes) else None


def selected(raw):
    return raw is not None and len(raw) >= 4 and bool(raw[2] & 8)


def joystick(raw, cfg, back_ly=-1):
    cmd = np.zeros(3, np.float32)
    axes = sticks(raw)
    if axes is None or selected(raw):
        return cmd, selected(raw)
    lx, rx, ly = axes
    for i, (axis, limits) in enumerate(zip((-back_ly * ly, -lx, -rx),
                                           (cfg.vel_x_cmd, cfg.vel_y_cmd, cfg.yaw_cmd))):
        if abs(axis) > .1:
            cmd[i] = limits[int(axis > 0)] * min(1., (abs(axis) - .1) / .9)
    return cmd, False


def check_remote(iface, back_ly, config=ST_CONFIG):
    """Receive only. No motion client, LowCmd writer, camera or hand connection."""
    from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    import yaml
    from types import SimpleNamespace
    with open(config) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))
    ChannelFactoryInitialize(0, iface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sample = deque(maxlen=1)
    sub.Init(lambda m: sample.append((time.monotonic(), bytes(m.wireless_remote))), 1)
    try:
        log("수신 전용 · 구동 차단 상태에서만 확인하세요. 15초 후 종료")
        for i in range(75):
            time.sleep(.2)
            if not sample or time.monotonic() - sample[-1][0] > .3:
                if i % 5 == 4:
                    log("새 rt/lowstate 없음")
                continue
            raw = sample[-1][1]
            axes = sticks(raw)
            if selected(raw):
                break
            if axes is not None:
                cmd, _ = joystick(raw, cfg, back_ly)
                log(f"왼쪽 스틱 ly={axes[2]:+.3f}  예상 vx={cmd[0]:+.3f} m/s (후진은 음수)")
    except KeyboardInterrupt:
        pass
    finally:
        sub.Close()


class TrainingGravity:
    """Reference arm gravity in robot order, without free tray/contact forces."""
    def __init__(self, xml):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        self.d = mujoco.MjData(self.m)
        self.joints = [self.m.joint(i + 1).name for i in range(29)]
        if self.m.jnt_qposadr[1] != 7 or self.m.jnt_dofadr[29] != 34:
            raise ValueError("SteadyTray 기준 모델의 관절 순서 확인 필요")

    def __call__(self, q):
        self.d.qpos[7:36] = q
        self.mj.mj_forward(self.m, self.d)
        return self.d.qfrc_bias[6:35].copy()


class Policy:
    """SteadyTray JIT policy + deploy config, loaded off the control path."""

    def __init__(self, path=ST_POLICY, config=ST_CONFIG):
        import torch
        torch.set_num_threads(1)
        Config, pr, AprilTagDetector = _deploy_imports()
        self.pr = pr
        self.cfg = Config(config)
        self.training_gravity = TrainingGravity(os.path.join(ST_ROOT, self.cfg.xml_path))
        self.net = torch.jit.load(path, map_location="cpu").eval()
        self.type = pr.detect_policy_type(self.net)
        self.enc_dim = pr.detect_encoder_obs_size(self.net) if self.type == "distillation" else None
        self.obj_dim = None if self.enc_dim is None else self.enc_dim - 96
        cam = dict(self.cfg.camera) if hasattr(self.cfg, "camera") else {}
        if not cam:
            import yaml
            with open(config) as f:
                cam = yaml.safe_load(f).get("camera", {})
        self.cam_cfg = cam
        # Pose math of the deploy detector (training camera frame = G1 head D435 site); no camera opened here.
        self.tag = AprilTagDetector(object_obs_size=self.obj_dim or 7, **cam) if self.obj_dim else None
        self.default0 = np.asarray(self.cfg.default_angles[self.cfg.policy_to_robot], float).copy()
        self.scale = np.asarray(self.cfg.action_scale[self.cfg.policy_to_robot], float)
        self.kps = np.asarray(self.cfg.kps, float)
        self.kds = np.asarray(self.cfg.kds, float)
        if (not np.isfinite([self.kps, self.kds, self.scale]).all() or np.any(self.kps <= 0)
                or np.any(self.kds < 0) or np.any(self.scale <= 0)):
            raise ValueError("SteadyTray 정책 게인 또는 행동 배율 오류")
        order = self.cfg.policy_to_robot
        if ([self.cfg.policy_joints[i] for i in order] != self.training_gravity.joints
                or not np.array_equal(np.asarray(order)[self.cfg.robot_to_policy], np.arange(29))):
            raise ValueError("정책 관절 순서와 배포 모델 불일치")
        lo, hi = np.asarray(self.cfg.joint_limits_lower, float), np.asarray(self.cfg.joint_limits_upper, float)
        self.pitch_limits = float(lo[PITCH]), float(hi[PITCH])
        if not np.isfinite(self.pitch_limits).all() or not lo[PITCH] < 0 < hi[PITCH]:
            raise ValueError("허리 pitch 관절 범위 설정 오류")
        c, h = (lo + hi) / 2, (hi - lo) / 2 * 1.7                    # deploy_real --soft_limit_factor default
        self.soft = (c - h, c + h)
        self.reset()
        for _ in range(5):                                          # JIT warm-up
            self.step(np.zeros(29), np.zeros(29), np.array([1., 0, 0, 0]), np.zeros(3), np.zeros(3),
                      np.zeros(29), np.zeros(self.obj_dim or 0))
        self.reset()

    def reset(self):
        cfg = self.cfg
        self.frames = deque([np.zeros(cfg.num_obs, np.float32)] * 5, maxlen=5)
        self.enc = (deque([np.zeros(self.enc_dim, np.float32)] * 32, maxlen=32) if self.enc_dim else None)

    def set_default(self, upper):
        """Override arms only. Never use the arm_sdk integrator or held waist as policy defaults."""
        d = self.default0.copy()
        d[ARMS] = np.asarray(upper)[len(WAIST):]
        self.cfg.default_angles[self.cfg.policy_to_robot] = d.astype(np.float32)
        self.default = d

    def action_of(self, target):
        """The action that would have produced `target` (robot order), for the last-action observation."""
        return ((np.asarray(target, float) - self.default) / self.scale).astype(np.float32)

    def step(self, q, dq, quat, gyro, cmd, prev_action, obj):
        a, tgt = self.pr.compute_policy_action(
            policy=self.net, frame_stack=self.frames, qj=np.asarray(q, np.float32), dqj=np.asarray(dq, np.float32),
            quat=np.asarray(quat, np.float32), omega=np.asarray(gyro, np.float32), cmd=np.asarray(cmd, np.float32),
            previous_action=np.asarray(prev_action, np.float32), config=self.cfg,
            object_obs=None if obj is None or not self.obj_dim else np.asarray(obj, np.float32),
            policy_type=self.type, encoder_frame_stack=self.enc)
        return np.asarray(a, np.float32), np.asarray(tgt, float)


class TagObs:
    """Object tag pose for the policy from the already-open bottle_to_tray RealSense stream (left IR + depth).
    Orientation: the deploy detector's math on the IR image. Position: rescaled to the depth at the tag, so a tag
    that is not exactly cfg tag_size still gives the right distance."""

    def __init__(self, cam, policy, tag_id=None):
        self.cam, self.P = cam, policy
        self.tag_id = int(policy.cam_cfg.get("tag_id", 0) if tag_id is None else tag_id)
        self.obs, self.t, self.size = None, -np.inf, None
        self.lock = threading.Lock()
        self._run = False

    def start(self):
        fx, fy, cx, cy = self.cam.K
        self.P.tag.camera_params = [fx, fy, cx, cy]
        self._run = True
        self.thr = threading.Thread(target=self._loop, daemon=True)
        self.thr.start()

    def stop(self):
        self._run = False

    def join(self):
        if hasattr(self, "thr"):
            self.thr.join(timeout=.5)

    def latest(self):
        with self.lock:
            return (None if self.obs is None else self.obs.copy()), time.monotonic() - self.t

    def _loop(self):
        import cv2
        while self._run:
            try:
                with self.cam.lock:
                    if self.cam.pipe is None:
                        time.sleep(.05); continue
                    fr = self.cam.pipe.wait_for_frames(200)
                    depth, ir = fr.get_depth_frame(), fr.get_infrared_frame(1)
                    if not depth or not ir:
                        continue
                    img = np.asarray(ir.get_data()).copy()
                    raw = np.asarray(depth.get_data()).copy()
                obs = self.measure(img, raw, cv2)
                if obs is not None and np.isfinite(obs).all():
                    with self.lock:
                        if len(obs) == 7 and self.obs is not None and obs[3:] @ self.obs[3:] < 0:
                            obs[3:] *= -1
                        self.obs, self.t = obs, time.monotonic()
            except Exception:  # noqa: BLE001  (a lost frame must never stop the control loop)
                time.sleep(.02)

    def measure(self, img, raw, cv2):
        dets = [d for d in self.P.tag.detector.detect(img) if d.tag_id == self.tag_id]
        if not dets:
            return None
        d = dets[0]
        obs, _ = self.P.tag._process_detection(d)
        c = np.asarray(d.corners, float)
        u0, v0 = np.maximum(np.floor(c.min(0)).astype(int), 0)
        u1, v1 = np.ceil(c.max(0)).astype(int) + 1
        z = raw[v0:v1, u0:u1].astype(np.float32) * self.cam.scale     # tag box only (keeps the GIL free)
        mask = np.zeros(z.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(c - [u0, v0]).astype(np.int32), 1)
        sel = (mask > 0) & (z > .05)
        if sel.sum() >= 15:
            zz = z[sel]
            rx, ry = self.cam.rx[v0:v1, u0:u1][sel], self.cam.ry[v0:v1, u0:u1][sel]
            p = np.median(np.c_[rx * zz, ry * zz, zz], 0)
            n_pnp = float(np.linalg.norm(obs[:3]))
            if n_pnp > 1e-3:
                k = float(np.linalg.norm(p)) / n_pnp
                obs[:3] *= k
                self.size = float(self.P.cam_cfg.get("tag_size", .05)) * k
        return obs.astype(np.float32)


class ServiceCapture:
    """Newest standing command of Unitree's locomotion service on rt/lowcmd (ours are marked and ignored)."""

    def __init__(self, strict=False):
        self.strict = strict
        self.invalid_source = False
        if strict:
            from unitree_sdk2py.utils.crc import CRC
            self.crc = CRC()
        from cyclonedds.qos import Policy as DDS, Qos
        from unitree_sdk2py.core.channel import ChannelFactory
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        self.lock = threading.Lock()
        self.cmd = None          # (q, dq, kp, kd, tau, mode) arrays of 29
        self.mode_machine = self.mode_pr = 0
        self.t_any = self.t_stand = -np.inf
        self.n = 0
        # Filter BEFORE local delivery. A Python MARK check alone is too late:
        # ddspy_write can wait for our reader listener while holding the GIL.
        # Keep the SDK's own participant and all foreign writers visible.
        self._sub = ChannelFactory().CreateChannel("rt/lowcmd", LowCmd_)
        self._sub.SetReader(Qos(DDS.IgnoreLocal.Participant), self._on, 10)

    def _on(self, m):
        now = time.monotonic()
        if getattr(self, "strict", False):
            # IgnoreLocal.Participant already filters our writer. A remote
            # copy of our marker is another controller, never our own echo.
            try:
                ok = (int(m.reserve[0]) != MARK and m.crc == self.crc.Crc(m)
                      and m.mode_pr == 0 and m.mode_machine in (2,5))
            except Exception:
                ok = False
            if not ok:
                with self.lock:
                    self.invalid_source = True
                    self.t_any = now
                return
        elif int(m.reserve[0]) == MARK:
            return
        a = np.array([[c.q, c.dq, c.kp, c.kd, c.tau, c.mode] for c in m.motor_cmd[:29]], float)
        with self.lock:
            self.t_any = now; self.n += 1
            if np.all(a[LEGS, 2] > 1.0):                            # standing (kp on every leg joint), not damping
                self.cmd, self.t_stand = a, now
                self.mode_machine, self.mode_pr = int(m.mode_machine), int(m.mode_pr)

    def snapshot(self):
        with self.lock:
            return (None if self.cmd is None else self.cmd.copy()), self.t_stand, self.t_any, self.mode_machine, self.mode_pr


class Handoff:
    def __init__(self, rb, kin, cam, policy, logger=log, back_ly=-1, adjust_pose=None, verify_hold=None,
                 legs_only=False, from_grasp=False, preview=False, guard=None, field=None):
        self.rb, self.kin, self.cam, self.P = rb, kin, cam, policy
        self.from_grasp, self.preview = from_grasp, preview
        if from_grasp and (legs_only or adjust_pose is not None):
            raise ValueError("파지 직후 인계는 별도 팔 자세 보정 없이 전신 정책만 사용합니다")
        # 12-21 user: run the policy with the handles held. The waist needs ~17 Nm to carry the tray forward
        # (1221_165309), the policy's waist kp 28.5 within +-30 deg gives at most 13.7 Nm. legs_only: the policy
        # drives the 12 leg joints; waist + arms keep the captured standing (arm_sdk) command and gains.
        # The policy sees the upper body at its default with zero upper action.
        self.legs_only = legs_only
        self.pub = self.tags = None
        self.log, self.back_ly = logger, back_ly
        self.adjust_pose, self.verify_hold = adjust_pose, verify_hold
        self.stop_reason = self.damp_sent = None
        self.select_start = getattr(rb, "select_count", 0)
        self.neutral_ticks = 0
        self.velocity = np.zeros(3, np.float32)
        self.next_log = 0.
        self.requests = queue.SimpleQueue()
        self.results = queue.SimpleQueue()
        self.worker = None
        self.pending = None
        self.preflight_trace = deque(maxlen=HISTORY_FRAMES)
        self.transition_trace = deque(maxlen=400)
        self.recorder = None
        if guard is not None and not from_grasp:
            raise ValueError("정지 인계용 WBC는 보행 중 사용할 수 없습니다")
        if field is not None and (not from_grasp or guard is None or legs_only):
            raise ValueError("WBC 실기 모드는 정지 파지와 인계 검사가 필요합니다")
        self.field, self.field_deadline = field, None
        self.guard = guard
        self.guard_trace = deque(maxlen=4000)
        self.inference_s = 0.

    def _guard_packet(self, packet, phase):
        if self.guard is None:
            return
        # No concurrent calls. The release worker performs the last preflight
        # check before setting release_requested. Only the publisher follows.
        sample = getattr(self.rb, "st_sample", None)
        tag_age = self.tags.latest()[1] if self.tags else 0.
        now = time.monotonic()
        elapsed = now - self.pending if self.pending is not None else self.inference_s
        error = ""
        try:
            self.guard.check(sample, packet, now, tag_age, elapsed)
            if time.monotonic() - sample[6] > .010:
                raise RuntimeError("WBC 검사 중 관절 상태 10 ms 초과")
        except Exception as exc:
            error = str(exc)
            if phase == "prepare":
                raise NotStarted(error) from exc
            raise
        finally:
            self.guard_trace.append(dict(time=now, phase=phase, metrics=self.guard.metrics.copy(),
                                         error=error, check_s=time.monotonic() - now))

    def _interrupt(self, *_):
        # Do not raise inside a DDS callback, acquire locks or interrupt the damping sequence.
        self.stop_reason = "Ctrl-C"

    def _check_stop(self):
        if selected(getattr(self.rb, "remote", None)) or getattr(self.rb, "select_count", 0) != self.select_start:
            self.stop_reason = self.stop_reason or "SELECT"
        return self.stop_reason

    def _preflight(self):
        if self._check_stop():
            self.log(f"  SteadyTray 전환 전 중지 요청 ({self.stop_reason})")
            raise KeyboardInterrupt
        now = time.monotonic()
        if self.field is not None and self.rb.field_fault:
            raise NotStarted(self.rb.field_fault)
        if getattr(self.rb, "fault", None):
            raise NotStarted(f"팔 제어 오류 ({self.rb.fault})")
        if now - getattr(self.rb, "t_state", now) > .3:
            raise NotStarted("기립 상태 수신 지연")


    # ------------------------------------------------------------------ before the switch (can still back out)
    def prepare(self, upper_hold):
        P = self.P
        self._preflight()
        if hasattr(self.kin, "m") and P.training_gravity.joints != [self.kin.m.joint(i).name for i in range(29)]:
            raise NotStarted("기준 모델과 실제 모델의 관절 순서 불일치")
        if not all(np.isfinite(pair).all() and pair[0] < 0 < pair[1]
                   for pair in (P.cfg.vel_x_cmd, P.cfg.vel_y_cmd, P.cfg.yaw_cmd)):
            raise NotStarted("속도 범위 설정 오류")
        # Keep the trained observation/action origin when starting below the carry
        # pose. The motor command at blend weight zero is still the actual hold.
        P.set_default(P.default0[UPPER] if self.from_grasp else upper_hold)
        P.reset()
        self.tags = None
        if P.obj_dim:
            self.tags = TagObs(self.cam, P)
            self.tags.start()
            t0 = time.monotonic()
            while True:
                self._preflight()
                obs, age = self.tags.latest()
                if obs is not None and age < TAG_MAX_AGE:
                    break
                if time.monotonic() - t0 > TAG_WAIT_S:
                    self.tags.stop()
                    raise NotStarted(f"물체 태그(ID {self.tags.tag_id})가 {TAG_WAIT_S:.0f}초 동안 안 보임")
                time.sleep(.02)
            self.log(f"  SteadyTray 물체 관측: 카메라 기준 위치 {np.round(obs[:3]*1000).astype(int).tolist()} mm"
                + (f", 태그 크기 추정 {self.tags.size*1000:.0f} mm" if self.tags.size else ""))
        try:
            self.svc = ServiceCapture(strict=True) if self.field is not None else ServiceCapture()
        except Exception as e:
            raise NotStarted(f"기립 명령 수신기 초기화 실패 (DDS 자기 송신 제외 필수) · {e}") from e
        t0 = time.monotonic()
        while True:
            self._preflight()
            cmd, t_stand, t_any, *_ = self.svc.snapshot()
            if cmd is not None and time.monotonic() - t_stand < SERVICE_FRESH_S:
                break
            if time.monotonic() - t0 > 1.0:
                raise NotStarted("Unitree 기립 제어 명령(rt/lowcmd)이 안 보임: 로봇이 서 있는 모드인지 확인")
            time.sleep(.01)
        # Warm the same worker used after the switch. A blocked inference must not block Ctrl-C.
        self.worker = threading.Thread(target=self._infer, name="steady-policy", daemon=True)
        self.worker.start()

    def _target_error(self, q, *, preparing=False):
        lo, hi = self.P.soft
        if preparing:
            lo, hi = lo.copy(), hi.copy()
            lo[PITCH], hi[PITCH] = self.P.pitch_limits
        invalid = ~np.isfinite(self.target) | (self.target < lo) | (self.target > hi)
        if self.legs_only:
            invalid[UPPER] = False                                  # upper-body outputs are never sent
        names = getattr(self.P.training_gravity, "joints", None)
        details = []
        for i in np.flatnonzero(invalid):
            name = names[i] if names else f"joint[{i}]"
            v = self.target[i]
            excess = max(lo[i] - v, v - hi[i]) if np.isfinite(v) else np.nan
            details.append(f"{name} 실제 {np.degrees(q[i]):+.2f}° 목표 {np.degrees(v):+.2f}° "
                           f"범위 [{np.degrees(lo[i]):.2f}, {np.degrees(hi[i]):.2f}]° "
                           + (f"초과 {np.degrees(excess):.2f}°" if np.isfinite(v) else "비유한값"))
        return invalid, " / ".join(details)

    def _standing_reference(self, q):
        # No policy action has been applied yet. Unitree's PD targets include
        # load support (especially at the ankles). Keep those in the motor
        # packet only. Seed leg history from the same LowState as the observation.
        ref = q.copy()
        ref[UPPER] = getattr(self.rb, "q_des", q)[UPPER]
        return ref

    def _valid_hold(self, cmd):
        lo, hi = self.P.pitch_limits
        return (cmd is not None and np.isfinite(cmd).all() and lo <= cmd[PITCH, 0] <= hi
                and cmd[PITCH, 2] > 0 and np.all(cmd[:, 2:4] >= 0))

    def _pitch_support_error(self, cmd, q, dq):
        """Compare commanded torques at one state. This is not a load sensor.

        At full blend the policy sends zero pitch velocity and zero pitch
        feedforward. Can any allowed PD target match the standing command?
        """
        i = PITCH
        ref, speed, kp, kd, tau = cmd[i, :5]
        pk, dk = self.P.kps[i], self.P.kds[i]
        if not (pk > 0 and dk >= 0 and np.isfinite([pk, dk, q[i], dq[i]]).all()):
            return "허리 pitch 지지 계산 입력 이상"
        standing = kp * (ref - q[i]) + kd * (speed - dq[i]) + tau
        required = q[i] + (standing + dk * dq[i]) / pk
        lo, hi = self.P.pitch_limits
        if lo <= required <= hi:
            return ""
        bound = pk * (np.clip(required, lo, hi) - q[i]) - dk * dq[i]
        return (f"허리 pitch 지지 명령 재현 불가 · 기립 {standing:+.2f} Nm, "
                f"정책 한계 {bound:+.2f} Nm, 필요 목표 {np.degrees(required):+.2f}° "
                f"허용 [{np.degrees(lo):+.2f}, {np.degrees(hi):+.2f}]°")

    def _check_release_support(self):
        cmd, stamp, any_stamp, *_ = self.svc.snapshot()
        if any_stamp > stamp:
            raise NotStarted("기립 이외의 송신 감지")
        sample = getattr(self.rb, "st_sample", None)
        q, dq = sample[:2] if sample is not None else (self.rb.q, self.rb.dq)
        now = time.monotonic()
        if now - min(stamp, getattr(self.rb, "t_state", now)) > SERVICE_FRESH_S:
            raise NotStarted("전환 직전 기립 명령 또는 관절 수신 지연")
        if not self._valid_hold(cmd):
            raise NotStarted("전환 직전 기립 명령 이상")
        if self.from_grasp:
            gyro = sample[3] if sample is not None else self.rb.gyro
            if self.tags and self.tags.latest()[1] > 3 * self.P.cfg.control_dt:
                raise NotStarted("파지 직후 전환 전 물체 관측 지연")
            if not np.isfinite(gyro).all() or self._unstable(q, dq, gyro):
                raise NotStarted("파지 직후 전환 전 기립 또는 상체 자세 변화")
            invalid, detail = self._target_error(q, preparing=True)
            if invalid.any():
                raise NotStarted(f"파지 직후 전환 전 정책 목표 변경 · {detail}")
        reason = self._support_error(cmd, q, dq)
        if reason:
            raise NotStarted(reason)
        self._guard_packet(cmd, "prepare")
        if self.field is not None:
            try:
                self.field.preflight(self, cmd)
            except Exception as exc:
                raise NotStarted(f"WBC 사전 검사 실패 · {exc}") from exc
        if time.monotonic() - stamp > SERVICE_FRESH_S:
            raise NotStarted("검사 중 기립 명령 지연")
        return cmd

    def _support_error(self, cmd, q, dq, match=None):
        if not self.legs_only:
            reason = self._pitch_support_error(cmd, q, dq)
            if reason:
                return reason
        cfg = self.P.cfg
        if not hasattr(cfg, "joint_limits_lower"):
            return ""
        if match is None:
            match = torque_match(cmd, q, dq, self.P, self.target, self._arm_gravity(q))
        hold, full, required = match
        if not np.isfinite(match).all():
            return "관절 지지 계산 비유한값"
        invalid = (required < cfg.joint_limits_lower) | (required > cfg.joint_limits_upper)
        if self.legs_only:
            invalid[UPPER] = False
        for i in np.flatnonzero(invalid):
            return (f"{self.P.training_gravity.joints[i]} 지지 명령 재현 불가 · 기립 {hold[i]:+.2f} Nm, "
                    f"정책 {full[i]:+.2f} Nm, 필요 목표 {np.degrees(required[i]):+.2f}°")
        return ""

    def _blend(self, hold, reference, w, grav):
        """Return motor targets and the corresponding reference for the next observation."""
        p = self.P
        kp = (1 - w) * hold[:, 2] + w * p.kps
        kd = (1 - w) * hold[:, 3] + w * p.kds
        tau = (1 - w) * hold[:, 4] + w * grav
        # Blend kp*q and kd*dq, so the motor law is affine in w at ANY
        # measured position and velocity, even with unequal controller gains.
        if not (np.all(kp >= 0) and np.all(kd >= 0) and kp[PITCH] > 0):
            raise RuntimeError("전환 제어 게인 이상")
        share = np.divide(w * p.kps, kp, out=w.copy(), where=kp > 0)
        target = self.target.copy()
        # The unmodified policy output has already passed the full soft-limit check.
        target[PITCH] = min(max(target[PITCH], p.pitch_limits[0]), p.pitch_limits[1])
        q = (1 - share) * hold[:, 0] + share * target
        speed_share = np.divide((1 - w) * hold[:, 3], kd, out=1 - w, where=kd > 0)
        dq = speed_share * hold[:, 1]
        ref = (1 - share) * reference + share * target
        return q, kp, kd, tau, dq, ref

    def _prepare_step(self, inputs):
        t0 = time.monotonic()
        self.requests.put_nowait(inputs)
        while True:
            self._preflight()
            try:
                result = self.results.get(timeout=.01)
                break
            except queue.Empty:
                if time.monotonic() - t0 > .3:
                    raise NotStarted("기립 중 정책 추론 시간 초과")
        self.inference_s = time.monotonic() - t0
        if isinstance(result, BaseException):
            raise NotStarted(f"기립 중 정책 추론 실패 ({result})")
        self.action, self.target = result

    def _unstable(self, q, dq, gyro):
        if np.max(np.abs(dq[:12])) > .5 or np.linalg.norm(gyro) > .25:
            return "기립 균형 조정 중"
        if np.max(np.abs(dq[UPPER])) > .35:
            return "팔·허리 움직임 안정화 중"
        if hasattr(self.rb, "q_des"):
            err = np.max(np.abs(self.rb.q_des[UPPER] - q[UPPER]))
            if err > np.radians(4):
                return f"상체 추종 오차 {np.degrees(err):.2f}° · 기존 팔 제어로 보정 중"
        return ""

    def _check_adjustment(self):
        self._preflight()
        now = time.monotonic()
        if now - self.svc.snapshot()[1] > SERVICE_FRESH_S:
            raise NotStarted("팔 보정 중 기립 명령 수신 지연")
        if self.tags and self.tags.latest()[1] > TAG_MAX_AGE:
            raise NotStarted("팔 보정 중 물체 태그 수신 지연")

    def _await_ready(self):
        """Observe the live hold without publishing lowcmd. Never feed rejected targets back."""
        P = self.P
        deadline = time.monotonic() + READY_TIMEOUT_S
        frames = good = repeats = 0
        prior_bad = None
        adjusted = False
        last_state = last_cmd = -np.inf
        tick = time.monotonic()
        next_log = 0.
        reason = "관측 이력 준비 중"
        while time.monotonic() < deadline:
            self._preflight()
            start = time.monotonic()
            cmd, stamp, *_ = self.svc.snapshot()
            state = getattr(self.rb, "t_state", start)
            reason = ""
            if (cmd is None or start - stamp > SERVICE_FRESH_S or start - state > SERVICE_FRESH_S
                    or stamp <= last_cmd or state <= last_state):
                reason = "새 기립 명령·관절 상태 대기"
            elif self.tags and self.tags.latest()[1] > TAG_MAX_AGE:
                reason = "물체 태그 재측정 중"
            else:
                last_cmd, last_state = stamp, state
                if not np.isfinite(cmd).all():
                    raise NotStarted("기립 제어 명령에 비유한값")
                if not frames and not self.from_grasp and hasattr(self.rb, "q_des"):
                    P.set_default(self.rb.q_des[UPPER].copy())
                if not self._valid_hold(cmd):
                    raise NotStarted("기립 명령 허리 pitch 목표 또는 게인 이상")
                inputs = self._inputs(None, False)
                q, dq, quat, gyro = inputs[:4]
                reason = input_issue(inputs, P)
                if not reason and self.tilt_deg() > TILT_STOP_DEG:
                    raise NotStarted("몸 기울기 한도 초과")
                if self.tags and self.input_age > 3 * P.cfg.control_dt:
                    reason = "물체 관측 지연 · 새 태그 대기"
                reason = reason or self._unstable(q, dq, gyro)
            if reason:
                if frames:
                    P.reset()
                frames = good = repeats = 0
                prior_bad = None
            else:
                # Snapshot the exact inference inputs before the next live state arrives.
                planned = getattr(self.rb, "q_des", q).copy()
                integral = getattr(self.rb, "I", np.zeros(29)).copy()
                self._prepare_step(inputs)
                frames += 1
                match = torque_match(cmd, q, dq, P, self.target, self._arm_gravity(q))
                self.preflight_trace.append(dict(
                    time=start, frame=frames, q=q, dq=dq, quat=quat, gyro=gyro, velocity=inputs[4],
                    previous_action=inputs[5], object_obs=inputs[6] if inputs[6] is not None else np.empty(0),
                    planned=planned, integral=integral, standing=cmd[:, 0].copy(), standing_pd=cmd.copy(),
                    reference=P.default.copy(), tau_est=self.input_tau, tag_age=self.input_age,
                    standing_torque=match[0], full_policy_torque=match[1], required_target=match[2],
                    action=self.action.copy(), target=self.target.copy()))
                if frames == HISTORY_FRAMES:
                    active = LEGS if self.legs_only else np.arange(29)
                    diff = match[1] - match[0]
                    names = getattr(P.training_gravity, "joints", range(29))
                    largest = active[np.argsort(-np.abs(diff[active]))[:3]]
                    self.log("  기립 → 정책 지지 토크 계산값 (Nm) · " + " / ".join(
                        f"{names[i]} {match[0][i]:+.2f} → {match[1][i]:+.2f}" for i in largest))
                    ankles = [4, 10]
                    self.log(f"  발목 pitch 좌우 · 실측 {np.degrees(q[ankles]).round(1).tolist()}° "
                             f"기립 명령 {np.degrees(cmd[ankles,0]).round(1).tolist()}° · 정책 이력은 다리 실측 기준")
                    self.log(f"  허리 pitch 실제 {np.degrees(q[14]):+.2f}° · 계획 {np.degrees(planned[14]):+.2f}° "
                             f"· 적분 보정 {np.degrees(integral[14]):+.2f}° · 기립 명령 {np.degrees(cmd[14,0]):+.2f}° "
                             f"· 정책 기준 {np.degrees(P.default[14]):+.2f}° · 정책 목표 {np.degrees(self.target[14]):+.2f}°")
                invalid, detail = self._target_error(q, preparing=True)
                if not np.isfinite(self.target).all() or not np.isfinite(self.action).all():
                    raise NotStarted(f"정책 출력 비유한값 {detail}")
                if frames >= HISTORY_FRAMES and detail:
                    good = 0
                    reason = "정책 목표 관절값 이상 · " + detail
                    violation = np.where(invalid, np.sign(self.target - (P.soft[0] + P.soft[1]) / 2), 0)
                    repeats = repeats + 1 if np.array_equal(prior_bad, violation) else 1
                    prior_bad = violation
                    if (not adjusted and self.adjust_pose and not invalid[:15].any()
                            and repeats >= READY_FRAMES and deadline - time.monotonic() > 1.5):
                        adjusted = True
                        self._check_adjustment()
                        if self.adjust_pose(invalid, self.target.copy(), self._check_adjustment):
                            P.reset()
                            frames = repeats = 0
                            reason = "양손 파지 유지 · 보정 후 관측 이력 재구성"
                elif frames >= HISTORY_FRAMES and (support := self._support_error(cmd, q, dq, match)):
                    reason = support
                    good = repeats = 0
                    prior_bad = None
                elif frames >= HISTORY_FRAMES:
                    if good == 0 and self.verify_hold:
                        self.verify_hold()
                        self._preflight()
                    self._guard_packet(cmd, "prepare")
                    good += 1
                    repeats = 0
                    prior_bad = None
                    if good >= READY_FRAMES:
                        self._preflight()
                        now = time.monotonic()
                        if (now < deadline and now - state < SERVICE_FRESH_S and now - stamp < SERVICE_FRESH_S
                                and (not self.tags or self.tags.latest()[1] <= TAG_MAX_AGE)):
                            self.log(f"  SteadyTray 전환 준비 완료 · 기립·상체·정책 목표 {good}회 연속 정상")
                            return
                        good = 0
                        reason = "전환 직전 센서 갱신 대기"
            if reason and start >= next_log:
                self.log(f"  SteadyTray 파지 유지 · {reason}")
                next_log = start + .5
            # Absolute cadence avoids accumulating the scheduler delay over 32 frames.
            tick = max(tick + P.cfg.control_dt, start + .9 * P.cfg.control_dt)
            time.sleep(max(0., tick - time.monotonic()))
        raise NotStarted(f"{READY_TIMEOUT_S:g}초 내 전환 조건 미충족 ({reason or '연속 정상 관측 부족'})")

    # ------------------------------------------------------------------ helpers
    def _inputs(self, prev, enabled):
        rb = self.rb
        sample = getattr(rb, "st_sample", None)
        if sample is None:
            q, dq, quat, gyro, raw = rb.q.copy(), rb.dq.copy(), rb.quat.copy(), rb.gyro.copy(), rb.remote
        else:
            q, dq, quat, gyro, raw = sample[:5]
        self.input_tau = sample[5].copy() if sample is not None and len(sample) > 5 else np.full(29, np.nan)
        norm = np.linalg.norm(quat)
        if abs(norm - 1.) <= .01:
            quat = quat / norm
        if prev is None:
            prev = self.P.action_of(self._standing_reference(q))
        obj, age = self.tags.latest() if self.tags else (None, 0.)
        self.input_age = age
        if obj is not None and obj.shape == (7,):
            norm = np.linalg.norm(obj[3:])
            if abs(norm - 1.) <= .01:
                obj = obj.copy()
                obj[3:] /= norm
        axes = sticks(raw)
        desired, stop = joystick(raw, self.P.cfg, self.back_ly)
        if stop:
            self.stop_reason = self.stop_reason or "SELECT"
        if self.from_grasp or not enabled or age > TAG_MAX_AGE or axes is None or stop:
            self.neutral_ticks = 0
            self.velocity.fill(0)
        elif self.neutral_ticks < 10:
            self.neutral_ticks = 0 if desired.any() else self.neutral_ticks + 1
            if self.neutral_ticks == 10:
                self.log("  스틱 중립 확인 · 이동 입력 허용")
        else:
            # Release or reversal cancels the old direction immediately.
            self.velocity[desired * self.velocity <= 0] = 0
            step = .6 * self.P.cfg.control_dt
            self.velocity += np.clip(desired - self.velocity, -step, step)
        now = time.monotonic()
        if enabled and now >= self.next_log:
            ly = axes[2] if axes else float("nan")
            status = "이동 명령 잠금" if self.from_grasp else f"중립확인={self.neutral_ticks == 10}"
            self.log(f"  SteadyTray ly={ly:+.3f} vx={self.velocity[0]:+.3f} vy={self.velocity[1]:+.3f} "
                     f"yaw={self.velocity[2]:+.3f} {status} "
                     f"몸 기울기={self.tilt_deg():.1f}° 각속도={np.linalg.norm(gyro):.2f} rad/s 태그 경과={age:.2f}s")
            self.next_log = now + .25
        return q, dq, quat, gyro, self.velocity.copy(), prev, obj

    def _infer(self):
        # One in flight, no backlog. Only the main thread owns the DDS writer.
        while True:
            args = self.requests.get()
            if args is None:
                return
            try:
                self.results.put(self.P.step(*args))
            except BaseException as exc:
                self.results.put(exc)
                return

    def _poll_policy(self, now, prev, enabled):
        if self.pending is not None:
            if self.guard is not None and now - self.pending > .010:
                metrics = np.full(10, np.nan)
                metrics[2] = now - self.pending
                self.guard_trace.append(dict(time=now, phase="timeout", metrics=metrics,
                                             error="정책 추론 10 ms 초과", check_s=0.))
                raise RuntimeError("정책 추론 10 ms 초과")
            if now - self.pending > .3:
                raise RuntimeError("정책 추론 300 ms 초과")
            try:
                result = self.results.get_nowait()
            except queue.Empty:
                return
            self.inference_s = now - self.pending
            self.pending = None
            if isinstance(result, BaseException):
                raise result
            self.action, self.target = result
        if now >= self.next_policy:
            inputs = self._inputs(prev, enabled)
            if self.guard is not None and (reason := input_issue(inputs, self.P)):
                raise RuntimeError(reason)
            self.requests.put_nowait(inputs)
            self.pending = now
            self.next_policy = max(self.next_policy + self.P.cfg.control_dt, now + self.P.cfg.control_dt * .9)
            return inputs

    def _arm_gravity(self, q):
        # The policy already learned support for the nominal arms and holders.
        delta = self.kin.gravity(q) - self.P.training_gravity(q)
        grav = np.zeros(29)
        grav[ARMS] = ARM_GRAV * np.clip(delta[ARMS], -GRAV_MAX, GRAV_MAX)
        return grav

    def _record_transition(self, now, wl, wa, packet=None, sent=False):
        # The raw policy target may be rejected. Never label it as transmitted.
        sample = getattr(self.rb, "st_sample", None)
        q, dq, quat, gyro = sample[:4] if sample is not None else (
            self.rb.q, self.rb.dq, self.rb.quat, self.rb.gyro)
        self.transition_trace.append(dict(
            time=now, leg_weight=wl, arm_weight=wa, q=q.copy(), dq=dq.copy(),
            tau_est=sample[5].copy() if sample is not None and len(sample) > 5 else np.full(29, np.nan),
            quat=quat.copy(), gyro=gyro.copy(), target=self.target.copy(),
            sent=sent, command=np.column_stack(packet) if packet is not None else np.full((29, 5), np.nan)))

    def _publish(self, q, kp, kd, tau, dq=None):
        m = self.msg
        for i in range(29):
            c = m.motor_cmd[i]
            c.mode = 1
            c.q = float(q[i]); c.dq = 0.0 if dq is None else float(dq[i])
            c.kp = float(kp[i]); c.kd = float(kd[i]); c.tau = float(tau[i])
        m.reserve[0] = MARK
        m.crc = self._crc.Crc(m)
        if self.field_deadline is not None:
            # Recheck after serialization and CRC, immediately before Write.
            if (not self.released or self._check_stop() or self.rb.fault or self.rb.field_fault
                    or time.monotonic()-self.svc.snapshot()[2] <= SERVICE_GONE_S
                    or time.monotonic() >= self.field_deadline):
                return False
        sent = self.pub.Write(m)
        return (sent is True) if self.field is not None else sent

    def _damp(self, why):
        self.log(f"⛔ SteadyTray 정지: {why} -> 전 관절 감쇠 (손은 계속 쥠)")
        z = np.zeros(29)
        sent = 0
        for _ in range(250):
            if time.monotonic() - self.svc.snapshot()[2] <= SERVICE_GONE_S:
                self.log("다른 제어기 송신 감지 · 감쇠 송신 중단")
                break
            sent += self._publish(z, z, np.full(29, 8.0), z) is not False
            time.sleep(PUB_DT)
        self.damp_sent = sent
        self.log(f"  감쇠 명령 송신 {sent}/250 · 실제 감쇠 여부는 현장 확인 필요")

    def _release(self):
        try:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
            c = MotionSwitcherClient(); c.SetTimeout(1.0); c.Init()
            while time.monotonic() - self.t0 < RELEASE_TIMEOUT_S:
                if self.stop_reason and not self.release_requested:
                    self.release_error = self.stop_reason
                    return
                code, data = c.CheckMode()
                if code != 0 or not isinstance(data, dict) or not isinstance(data.get("name"), str):
                    self.release_error = f"CheckMode 응답 이상 ({code})"
                    return
                if not data["name"]:
                    if self.release_requested:
                        self.released = True
                    else:
                        self.release_error = "해제 요청 전 제어 모드 없음"
                    return
                if not self.release_requested:
                    if self._check_stop() or time.monotonic() - self.t0 >= RELEASE_TIMEOUT_S:
                        self.release_error = self.stop_reason or "ReleaseMode 시간 초과"
                        return
                    self._check_release_support()
                    if self._check_stop() or time.monotonic() - self.t0 >= RELEASE_TIMEOUT_S:
                        self.release_error = self.stop_reason or "ReleaseMode 시간 초과"
                        return
                    self.release_requested = True
                    c.ReleaseMode()  # one request only, subsequent iterations only observe
                time.sleep(.3)
            self.release_error = "ReleaseMode 시간 초과"
        except Exception as e:  # noqa: BLE001
            self.release_error = f"ReleaseMode 실패 ({e})"

    def tilt_deg(self):
        u = self.rb.up_W()
        return float(np.degrees(np.arccos(np.clip(u[2], -1, 1))))

    # ------------------------------------------------------------------ the switch and the policy loop
    def run(self, upper_hold, on_switch=None):
        """prepare -> switch -> policy until SELECT / Ctrl-C / fault. Returns why it stopped.
        NotStarted propagates only from prepare (nothing switched yet)."""
        main = threading.current_thread() is threading.main_thread()
        if main:
            old = signal.signal(signal.SIGINT, self._interrupt)
        try:
            return self._run(upper_hold, on_switch)
        finally:
            try:
                if self.field is not None:
                    self.field.close()
                if self.worker is not None:
                    self.requests.put_nowait(None)
                    self.worker.join(timeout=.2)
                if self.tags is not None:
                    self.tags.stop()
                    self.tags.join()
                if self.recorder is not None and getattr(self, "_full", False):
                    self.recorder.finish()
            finally:
                if main:
                    signal.signal(signal.SIGINT, old)

    def _start_field_monitor(self):
        if self.field is not None:
            try:
                self.field.start_monitor()
                gc.collect()  # pay the full collection cost before checking release
            except Exception as exc:
                raise NotStarted(f"WBC 파지 확인 실패 · {exc}") from exc

    def _run(self, upper_hold, on_switch):
        if self.preview:
            # The diagnostic path never constructs a lowcmd publisher or a release worker.
            self.prepare(upper_hold)
            self._await_ready()
            self._start_field_monitor()
            self._preflight()
            self._check_release_support()
            return "preview"
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        self.prepare(upper_hold)
        P = self.P
        self._crc, self.msg = CRC(), unitree_hg_msg_dds__LowCmd_()
        cmd, _, _, mm, mpr = self.svc.snapshot()
        self.msg.mode_machine, self.msg.mode_pr = mm, mpr
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_); self.pub.Init()
        self._await_ready()
        self._start_field_monitor()
        self._preflight()
        last_cmd = self._check_release_support()
        if self.tags and self.tags.latest()[1] > TAG_MAX_AGE:
            raise NotStarted("전환 직전 물체 태그 수신 지연")
        self.released, self.release_error, self.release_requested = False, None, False
        self.log("▶ SteadyTray로 전환: Unitree 보행 제어 해제, 같은 명령을 이어서 송신")
        self.t0 = time.monotonic()
        rel = threading.Thread(target=self._release, name="steady-release", daemon=True)
        self._preflight()
        rel.start()
        hold = None            # (q, dq, kp, kd, tau) frozen once the service has stopped
        t_hold = t_gone = release_ack = None
        self.next_policy = self.t0
        why = "?"
        nxt = time.monotonic()
        grav = np.zeros(29)
        first_write = True
        next_pitch_log = 0.
        try:
            while True:
                now = time.monotonic()
                if self._check_stop() and hold is not None:
                    why = self.stop_reason
                    break
                if hold is None:
                    cmd, t_stand, t_any, machine, mode = self.svc.snapshot()
                    gone = now - t_any > SERVICE_GONE_S
                    if not self._valid_hold(cmd):
                        self.stop_reason = self.stop_reason or "기립 명령 이상"
                        cmd = last_cmd
                    else:
                        last_cmd = cmd
                    if now - getattr(self.rb, "t_state", now) > .3:
                        self.stop_reason = self.stop_reason or "로봇 상태 수신 300 ms 초과"
                    if now - self.t0 > RELEASE_TIMEOUT_S and not self.released:
                        self.stop_reason = self.stop_reason or "기립 해제 대기 시간 초과"
                    if not self.release_requested and not self.released:
                        # Do not mirror while CheckMode/preflight is still running.
                        if self.release_error or not rel.is_alive():
                            why = self.stop_reason or self.release_error or "해제 요청 미확인"
                            if (gone or t_any > t_stand or self.release_error == "해제 요청 전 제어 모드 없음"):
                                if on_switch is not None:
                                    on_switch()
                            return why
                        if self.stop_reason and now - self.t0 > RELEASE_TIMEOUT_S:
                            break
                        time.sleep(PUB_DT)
                        continue
                    if self.released and release_ack is None:
                        release_ack = now
                    if not gone:
                        t_gone = None
                        if release_ack is not None and t_any >= release_ack:
                            # Release succeeded but there is still a writer. Do not fight it
                            # with either our lowcmd or an arm_sdk return trajectory.
                            if on_switch is not None:
                                on_switch()
                            self.log("⛔ 해제 후에도 다른 rt/lowcmd 송신 지속 · 제어 상태 확인 필요")
                            return self.stop_reason or "다른 제어기 송신 지속"
                    if gone and t_gone is None:
                        t_gone = now
                        self.log(f"  Unitree 제어기 송신 정지 확인 (해제 요청 후 {now - self.t0:.2f} s)")
                    if gone and (self.released or self.stop_reason or self.release_error):
                        hold = cmd.copy(); t_hold = now
                        if on_switch is not None:
                            on_switch()                             # arm_sdk was still feeding the service until now
                        if self.stop_reason or not self.released:
                            why = self.stop_reason or self.release_error or "기립 송신 중단 후 해제 응답 미확인"
                            break
                        self.log(f"  기립 인계 허리 pitch 목표 {np.degrees(hold[PITCH,0]):+.2f}° "
                                 f"kp={hold[PITCH,2]:.2f} kd={hold[PITCH,3]:.2f} "
                                 f"tau={hold[PITCH,4]:+.2f} Nm · SteadyTray 정책으로 연결")
                        sample = getattr(self.rb, "st_sample", None)
                        reference = self._standing_reference(self.rb.q if sample is None else sample[0])
                        feedback = reference
                    elif self.release_error and not gone:
                        why = self.release_error
                        if self.release_requested and on_switch is not None:
                            on_switch()  # a late release cannot be excluded
                        self.log(f"⚠ {why} · 해제 상태 불확실, 자동 복귀 금지")
                        return self.stop_reason or why
                    elif self.stop_reason and not gone and not self.released and (
                            not rel.is_alive() or now - self.t0 > RELEASE_TIMEOUT_S):
                        if self.release_requested and on_switch is not None:
                            on_switch()  # an outstanding release RPC precludes arm_sdk replay
                        return self.stop_reason
                    if not gone and (t_any > t_stand or now - t_stand > SERVICE_FRESH_S):
                        raise RuntimeError("기립 이외의 송신 감지")
                    if hold is not None and time.monotonic() - self.svc.snapshot()[2] <= SERVICE_GONE_S:
                        return "전환 후 다른 제어기 송신 감지 · 송신 중단"
                    if self.stop_reason and not gone:
                        raise RuntimeError(self.stop_reason)
                    if self.field is not None:
                        self.field.sensors(self)
                        if machine != self.rb.field_machine or mode != 0 or not np.all(cmd[:, 5] == 1):
                            raise RuntimeError("기립 모터 모드 변경")
                    self._guard_packet(cmd, "mirror")
                    if self._publish(cmd[:, 0], cmd[:, 2], cmd[:, 3], cmd[:, 4], cmd[:, 1]) is False:
                        raise RuntimeError("기립 명령 복제 송신 실패")
                    if first_write:
                        first_write = False
                        self.log("  기립 명령 첫 송신 완료 · DDS 자기 송신 제외")
                    if not self.stop_reason:
                        self._poll_policy(now, None, False)
                else:
                    if time.monotonic() - self.svc.snapshot()[2] <= SERVICE_GONE_S:
                        return "전환 후 다른 제어기 송신 감지 · 송신 중단"
                    if self.field is not None:
                        why = self.field.run(self, hold)
                        break
                    t = now - t_hold - HOLD_S
                    wl = float(np.clip(t / LEG_BLEND_S, 0, 1))
                    wa = float(np.clip(t / ARM_BLEND_S, 0, 1))
                    w = np.r_[np.full(15, wl), np.full(14, wa)]
                    if self.legs_only:
                        w[UPPER] = 0.; wa = wl                      # upper body stays on the held command
                    if now - getattr(self.rb, "t_state", now) > .3:
                        why = "로봇 상태 수신 300 ms 초과"; break
                    inputs = self._poll_policy(now, P.action_of(feedback), wa >= 1)
                    if self._check_stop():
                        why = self.stop_reason; break
                    if not np.isfinite(self.action).all():
                        self._record_transition(now, wl, wa)
                        why = "정책 행동 비유한값"; break
                    if self._target_error(self.rb.q)[0].any():
                        self._record_transition(now, wl, wa)
                        why = "정책 목표 관절값 이상 · " + self._target_error(self.rb.q)[1]; break
                    tilt = self.tilt_deg()
                    if not np.isfinite(tilt) or tilt > TILT_STOP_DEG:
                        why = f"몸 기울기 {tilt:.1f}°"; break
                    if now >= getattr(self, "next_grav", 0.):
                        grav = self._arm_gravity(self.rb.q.copy())
                        if not np.isfinite(grav).all():
                            why = "팔 중력 보상값 이상"; break
                        self.next_grav = now + P.cfg.control_dt
                    self.q_cmd, kp, kd, tau, dq, feedback = self._blend(hold, reference, w, grav)
                    if self.guard is not None:
                        try:
                            self._guard_packet(np.column_stack((self.q_cmd, dq, kp, kd, tau)), "blend" if wa < 1 else "hold")
                        except Exception:
                            self._record_transition(now, wl, wa, (self.q_cmd, dq, kp, kd, tau))
                            raise
                    sent = self._publish(self.q_cmd, kp, kd, tau, dq)
                    if inputs is not None or sent is False:
                        self._record_transition(now, wl, wa, (self.q_cmd, dq, kp, kd, tau), sent is not False)
                    if sent is False:
                        why = "정책 명령 송신 실패"; break
                    if now >= next_pitch_log and (wl < 1 or not getattr(self, "_full", False)
                                                  or self.q_cmd[PITCH] != self.target[PITCH]):
                        self.log(f"  허리 pitch 전환 {wl:.0%} · 실측 {np.degrees(self.rb.q[PITCH]):+.2f}° "
                                 f"정책 {np.degrees(self.target[PITCH]):+.2f}° "
                                 f"송신 {np.degrees(self.q_cmd[PITCH]):+.2f}°")
                        next_pitch_log = now + .25
                    if (self.recorder is not None and self.recorder.worker is None and getattr(self, "_full", False)
                            and inputs is not None):
                        age = self.tags.latest()[1] if self.tags else np.inf
                        neutral = sent is not False and self.neutral_ticks == 10 and not inputs[4].any()
                        try:
                            self.recorder.observe(now, self.rb.t_state, inputs[0], inputs[1], inputs[3], tilt,
                                                  inputs[6], age, neutral)
                        except Exception as exc:
                            self.log(f"  자세 기록 중단 ({exc}) · 제어 유지")
                            self.recorder = None
                    if wa >= 1 and not getattr(self, "_full", False):
                        self._full = True
                        mode = "책상 앞 시험 · 이동 명령 0 고정" if self.from_grasp else "스틱을 중립에 두세요"
                        self.log(f"SteadyTray 전환 완료 · {mode} (SELECT 또는 Ctrl-C = 감쇠)")
                        if self.recorder is not None:
                            self.log("  안정 자세 기록 대기 · 저장 완료까지 스틱 중립 유지")
                end = time.monotonic()
                nxt = max(nxt + PUB_DT, end + PUB_DT * .25)
                time.sleep(nxt - end)
        except KeyboardInterrupt:
            why = "Ctrl-C"
        except Exception as e:  # noqa: BLE001
            why = f"오류 ({e})"
            self.stop_reason = self.stop_reason or why
        finally:
            if self.tags is not None:
                self.tags.stop()
        if hold is None:
            self.stop_reason = self.stop_reason or why
            if not self.release_requested:
                rel.join(RELEASE_TIMEOUT_S)
            if on_switch is not None and (self.release_requested or self.released or rel.is_alive()
                                          or time.monotonic() - self.svc.snapshot()[2] > SERVICE_GONE_S):
                on_switch()
        if not self.released or time.monotonic() - self.svc.snapshot()[2] <= SERVICE_GONE_S:
            self.log("제어권 불확실 · 감쇠 송신 안 함")
            return why
        if self.field is not None and self.field.reason:
            why = f"{self.field.reason} · {why}"
        self._damp(why)
        return why
