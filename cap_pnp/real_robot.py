"""Real-robot backend for api.RobotAPI (same interface as robot.G1Revo2Sim).

STATUS: written against the Unitree SDK2 python API used by deploy/deploy_real/deploy_real.py and the
G1 `rt/arm_sdk` convention (motor_cmd[29].q = blend weight). NOT run on hardware yet. Items marked
`VERIFY` must be checked on the robot before the first run (see README "Real robot").

Architecture (identical maths to the simulation):
  - Kinematics/IK: the same MuJoCo model (assets/scene.xml) driven with MEASURED joint angles, so the policy,
    perception and IK code paths are the ones validated in simulation.
  - Arm + waist: rt/arm_sdk (Unitree's balance controller keeps the legs standing; the robot must be in its
    standing locomotion mode with zero velocity command). Joint position targets at 100 Hz, PD on the motor.
  - Hand: BrainCo Revo2 Touch via the BrainCo SDK, wrapped in Revo2Adapter (6 DoF in grasp_config order).
  - Camera: RealSense colour stream on the head D435i; camera pose = FK(torso) * T_torso_cam.
"""
import os, sys, time, threading
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task_config as C
from perception import CameraFrame

ARM_SDK_TOPIC = "rt/arm_sdk"
LOWSTATE_TOPIC = "rt/lowstate"
WEIGHT_IDX = 29                       # G1: motor_cmd[29].q is the arm_sdk blend weight (kNotUsedJoint)
UPPER = list(range(12, 29))           # waist (12-14) + left arm (15-21) + right arm (22-28), MuJoCo == motor order
# PD gains sent with the targets (VERIFY: start soft; Unitree's arm example uses kp=60, kd=1.5)
KP = {"waist": 120.0, "shoulder": 60.0, "elbow": 50.0, "wrist": 30.0}
KD = {"waist": 3.0, "shoulder": 1.5, "elbow": 1.2, "wrist": 0.8}


def _gain(name, table):
    for k in ("waist", "shoulder", "elbow", "wrist"):
        if k in name:
            return table[k]
    return table["shoulder"]


class Revo2Adapter:
    """Revo2 Touch hand (side='right' or 'left') through the BrainCo SDK (pip `bc-stark-sdk` 2.x, Modbus RTU 460800).

    Positions in radians in the simulation order
        (thumb_metacarpal, thumb_proximal, index, middle, ring, pinky).
    The SDK uses the normalised order [Thumb(flex), ThumbAux(opposition), Index, Middle, Ring, Pinky], 0..1000
    (0 = open). thumb_metacarpal (URDF 0..1.553 rad, spec "thumb aux 0..90 deg") is SDK index 1 and
    thumb_proximal (URDF 0..1.047, spec "thumb flex 0..59 deg") is SDK index 0. The spec ranges match SIM_MAX,
    so the map is linear. Checked on this robot (2026-12-16): right hand = FTDI if00 (ttyUSB0), slave id 0x7F,
    firmware 1.0.22; touch sensors read 0 normal force with nothing held.
    VERIFY on hardware: (1) the linear rad <-> 0..1000 map against the sim poses, (2) TOUCH_THRESHOLD with a
    real grasp (normal-force units are the SDK's raw units).

    The SDK is asyncio-only; one event loop runs in a background thread and every call is submitted to it.
    LEFT hand: port / slave id NOT checked on the robot yet (VERIFY). Defaults: FTDI second channel (if01) and
    BrainCo's default left id 0x7E; override with $REVO2_LEFT_PORT / $REVO2_LEFT_ID (e.g. 0x7E) or the arguments.
    `dry_run=True` (or a missing SDK) never opens the port: commands are only stored.
    """
    SIM_MAX = np.array([1.57, 1.03, 1.41, 1.41, 1.41, 1.41])
    SDK_MAX = 1000.0
    SIM_TO_SDK = [1, 0, 2, 3, 4, 5]          # sdk[i] = sim[SIM_TO_SDK[i]]  (swap the two thumb joints)
    PORT = "/dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if00-port0"
    SLAVE_ID = 0x7F
    TOUCH_THRESHOLD = 50                     # max(normal_force1..3) at or above this counts as contact (VERIFY)
    FINGERS = ("thumb", "index", "middle", "ring", "pinky")

    PORT_LEFT = "/dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0"     # VERIFY
    SLAVE_ID_LEFT = 0x7E                                                     # VERIFY

    def __init__(self, port=None, slave_id=None, dry_run=False, speed=500, side="right"):
        self.side = side
        if side == "left":
            self.port = port or os.environ.get("REVO2_LEFT_PORT", self.PORT_LEFT)
            env_id = os.environ.get("REVO2_LEFT_ID")
            self.slave_id = slave_id if slave_id is not None else (int(env_id, 0) if env_id else self.SLAVE_ID_LEFT)
        else:
            self.port = port or self.PORT
            self.slave_id = self.SLAVE_ID if slave_id is None else slave_id
        self.speed = int(speed)
        self.q_cmd = np.zeros(6)
        self.sdk = None
        if dry_run:
            print("[Revo2Adapter] dry run: hand commands are stored only")
            return
        try:
            from bc_stark_sdk import main_mod as libstark
        except ImportError:
            print("[Revo2Adapter] BrainCo SDK not found: hand commands are stored only (dry run)")
            return
        import asyncio
        self._lib, self._asyncio = libstark, asyncio
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        self._client = self._call(self._open, timeout=40.0)
        self.sdk = libstark
        self.q_cmd = self.get_positions()

    # ---------------------------------------------------------------- SDK plumbing
    def _call(self, make, timeout=3.0):
        """Run `make()` inside the SDK loop thread: SDK calls need a running loop when they are created."""
        async def run():
            r = make()
            return await r if self._asyncio.iscoroutine(r) or hasattr(r, "__await__") else r
        return self._asyncio.run_coroutine_threadsafe(run(), self._loop).result(timeout)

    async def _open(self, wait=30.0):
        """Open the port and wait for the hand (it does not answer for a while after power-on, and the first
        request after opening the port is often lost)."""
        lib, aio = self._lib, self._asyncio
        t_end = self._loop.time() + wait
        while True:
            client = await lib.modbus_open(self.port, lib.Baudrate.Baud460800)
            try:
                info = await aio.wait_for(client.get_device_info(self.slave_id), 3.0)
                break
            except Exception as e:  # noqa: BLE001
                lib.modbus_close(client)
                if self._loop.time() > t_end:
                    raise RuntimeError(f"Revo2 0x{self.slave_id:02X} on {self.port} not answering: {e}")
                await aio.sleep(2.0)
        if self.side not in str(info.hand_type).lower():
            raise RuntimeError(f"expected the {self.side} hand on {self.port}, got {info.description}")
        await client.set_finger_unit_mode(self.slave_id, lib.FingerUnitMode.Normalized)
        if info.uses_revo2_touch_api():
            await client.touch_sensor_setup(self.slave_id, 0x1F)
            await aio.sleep(1.0)
        print(f"[Revo2Adapter] {info.description}")
        return client

    def close(self):
        if self.sdk is not None:
            try:
                self._call(lambda: self._lib.modbus_close(self._client))
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
            self.sdk = None

    # ---------------------------------------------------------------- interface used by G1Revo2Real
    def set_positions(self, q6):
        q6 = np.clip(np.asarray(q6, float), 0, self.SIM_MAX)
        self.q_cmd = q6
        if self.sdk is None:
            return
        raw = np.round(q6 / self.SIM_MAX * self.SDK_MAX).astype(int)
        sdk = [int(raw[j]) for j in self.SIM_TO_SDK]
        self._call(lambda: self._client.set_finger_positions_and_speeds(self.slave_id, sdk, [self.speed] * 6))

    def get_positions(self):
        if self.sdk is None:
            return self.q_cmd.copy()
        sdk = np.asarray(list(self._call(lambda: self._client.get_finger_positions(self.slave_id))), float)
        q = np.zeros(6)
        for i, j in enumerate(self.SIM_TO_SDK):
            q[j] = sdk[i] / self.SDK_MAX * self.SIM_MAX[j]
        return q

    def raw_touch(self):
        """Max normal force per finger (raw SDK units), to calibrate TOUCH_THRESHOLD."""
        if self.sdk is None:
            return {}
        items = self._call(lambda: self._client.get_touch_sensor_status(self.slave_id))
        return {n: int(max(it.normal_force1, it.normal_force2, it.normal_force3)) for n, it in zip(self.FINGERS, items)}

    def touch(self):
        """Fingertip contact booleans from the Touch sensors (Revo2 Touch has no palm sensor: palm is always False)."""
        out = {k: False for k in self.FINGERS + ("palm",)}
        if self.sdk is None:
            return out
        items = self._call(lambda: self._client.get_touch_sensor_status(self.slave_id))
        for name, it in zip(self.FINGERS, items):
            out[name] = max(it.normal_force1, it.normal_force2, it.normal_force3) >= self.TOUCH_THRESHOLD
        return out


class G1Revo2Real:
    def __init__(self, net_iface, dry_run=True, xml=os.path.join(HERE, "assets", "scene.xml"), cam_extrinsics=None,
                 left_hand=False):
        # kinematic twin: same model and IK as the simulation, never stepped
        from robot import G1Revo2Sim
        self.kin = G1Revo2Sim(xml, stand=C.STAND, record=False)
        self.m, self.d = self.kin.m, self.kin.d
        self.names = list(self.kin.names)          # G1 joints in motor order
        self.q_lo, self.q_hi = self.kin.q_lo, self.kin.q_hi
        self.dry_run = dry_run
        self.hand = Revo2Adapter(dry_run=dry_run, side="right")
        # left hand only when asked for (its port / slave id are not verified yet): otherwise commands are stored only,
        # its touch reads False, so a two-hand stage fails at handles_grasped() instead of the whole run at start-up
        self.hand_l = Revo2Adapter(dry_run=dry_run or not left_hand, side="left")
        self.q_meas = np.zeros(29); self.dq_meas = np.zeros(29)
        self._have_state = threading.Event()
        self.q_des = None; self.weight = 0.0
        self.cam_extrinsics = cam_extrinsics      # 4x4 torso->camera (MuJoCo camera axes); None = model pose
        if not dry_run:
            from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC
            ChannelFactoryInitialize(0, net_iface)
            self._crc = CRC(); self._cmd = unitree_hg_msg_dds__LowCmd_()
            self._pub = ChannelPublisher(ARM_SDK_TOPIC, LowCmd_); self._pub.Init()
            self._sub = ChannelSubscriber(LOWSTATE_TOPIC, LowState_); self._sub.Init(self._on_state, 10)
            if not self._have_state.wait(3.0):
                raise RuntimeError("no rt/lowstate: check the network interface and that the robot is on")
        else:
            self.q_meas[:] = self.kin.q_des; self._have_state.set()
        self.q_des = self.q_meas.copy()
        self.home_q = self.q_meas.copy()          # the posture the robot is in when the program starts
        self.kin.home_q = self.home_q.copy()
        self._stop = False
        self._thr = threading.Thread(target=self._loop, daemon=True); self._thr.start()
        self._rs = None

    # ---------------------------------------------------------------- state / command loop
    def _on_state(self, msg):
        for i in range(29):
            self.q_meas[i] = msg.motor_state[i].q; self.dq_meas[i] = msg.motor_state[i].dq
        self._have_state.set()

    def _loop(self, hz=100):
        dt = 1.0 / hz
        while not self._stop:
            t0 = time.time()
            if not self.dry_run:
                for i in UPPER:
                    mc = self._cmd.motor_cmd[i]
                    mc.q = float(self.q_des[i]); mc.dq = 0.0; mc.tau = 0.0
                    mc.kp = _gain(self.names[i], KP); mc.kd = _gain(self.names[i], KD)
                self._cmd.motor_cmd[WEIGHT_IDX].q = float(self.weight)
                self._cmd.crc = self._crc.Crc(self._cmd)
                self._pub.Write(self._cmd)
            else:
                self.q_meas[:] = self.q_des           # dry run: perfect tracking
            time.sleep(max(0.0, dt - (time.time() - t0)))

    # ---------------------------------------------------------------- base motion (stock locomotion)
    def walk(self, dx, dy, speed=0.15, carry=()):
        """Walk (dx, dy) metres in the current robot frame with Unitree's stock locomotion controller (the legs are
        never commanded by this program). Open loop: the caller re-detects the objects afterwards. The arms keep
        following q_des through rt/arm_sdk while walking."""
        dist = float(np.hypot(dx, dy))
        if dist < 0.01:
            return
        T = dist / speed
        vx, vy = dx / T, dy / T
        if self.dry_run:
            print(f"[dry-run] walk dx={dx:+.3f} dy={dy:+.3f} (vx={vx:+.2f} vy={vy:+.2f} for {T:.1f}s) -- not sent")
            return
        if getattr(self, "_loco", None) is None:
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            self._loco = LocoClient(); self._loco.SetTimeout(10.0); self._loco.Init()
        code = self._loco.SetVelocity(vx, vy, 0.0, T)
        if code != 0:
            raise RuntimeError(f"LocoClient.SetVelocity refused (code {code}): is the robot in the stock walking mode?")
        time.sleep(T + 0.2)
        self._loco.StopMove()
        time.sleep(1.0)                               # let the gait settle before looking again

    def engage(self, seconds=2.0):
        """Ramp the arm_sdk weight 0 -> 1 holding the current posture (no jump)."""
        self.q_des = self.q_meas.copy()
        for k in range(1, 51):
            self.weight = k / 50; time.sleep(seconds / 50)

    def disengage(self, seconds=2.0):
        for k in range(49, -1, -1):
            self.weight = k / 50; time.sleep(seconds / 50)

    def close(self):
        self._stop = True; self._thr.join(timeout=1.0)
        self.hand.close(); self.hand_l.close()
        if self._rs is not None:
            self._rs.stop()

    # ---------------------------------------------------------------- interface used by api.RobotAPI
    def step(self, seconds):
        time.sleep(seconds)

    def _sync_kin(self):
        self.d.qpos[self.kin.qadr] = self.q_meas
        import mujoco; mujoco.mj_kinematics(self.m, self.d)

    def ik(self, pos, R, q0=None, iters=150, **kw):
        self._sync_kin(); self.kin.q_des = self.q_des.copy()
        return self.kin.ik(pos, R, q0=self.q_des if q0 is None else q0, iters=iters, **kw)

    def palm_pose(self, q=None, side="right"):
        self._sync_kin()
        return self.kin.palm_pose(self.q_meas.copy() if q is None else q, side)

    def body_positions(self, names, q=None):
        self._sync_kin()
        return self.kin.body_positions(names, self.q_des if q is None else q)

    def body_pose(self, name):
        self._sync_kin()
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def set_planning_scene(self, *a, **kw):
        return self.kin.set_planning_scene(*a, **kw)

    def clearance(self, q=None, **kw):
        self._sync_kin()
        return self.kin.clearance(self.q_des if q is None else q, **kw)

    def simulate_palm_path(self, waypoints, q0=None, **kw):
        self._sync_kin()
        return self.kin.simulate_palm_path(waypoints, q0=self.q_des if q0 is None else q0, **kw)

    def ik_dual(self, targets, q0=None, iters=150, **kw):
        self._sync_kin(); self.kin.q_des = self.q_des.copy()
        return self.kin.ik_dual(targets, q0=self.q_des if q0 is None else q0, iters=iters, **kw)

    def move_palms(self, targets, duration=1.5, settle=0.3, waist=False):
        """Both palms, same min-jerk profile as the simulation; per-tick joint step limit."""
        from scipy.spatial.transform import Rotation as Rot, Slerp
        starts = {sd: self.palm_pose(self.q_des, sd) for sd in targets}
        sl = {sd: Slerp([0, 1], Rot.from_matrix(np.stack([starts[sd][1], targets[sd][1]]))) for sd in targets}
        n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            tg = {sd: (starts[sd][0] + s * (targets[sd][0] - starts[sd][0]), sl[sd](s).as_matrix()) for sd in targets}
            q, _, _ = self.ik_dual(tg, iters=30, waist=waist); self.q_des = self._limit_step(q); time.sleep(duration / n)
        q, ep, er = self.ik_dual(targets, iters=200, waist=waist); self.q_des = self._limit_step(q); time.sleep(settle)
        return {sd: float(np.linalg.norm(self.palm_pose(None, sd)[0] - targets[sd][0])) for sd in targets}, er

    def move_palm(self, pos, R, duration=1.5, settle=0.3):
        from scipy.spatial.transform import Rotation as Rot, Slerp
        p0, R0 = self.palm_pose(self.q_des)
        sl = Slerp([0, 1], Rot.from_matrix(np.stack([R0, R])))
        n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            q, _, _ = self.ik(p0 + s * (pos - p0), sl(s).as_matrix(), iters=30)
            self.q_des = self._limit_step(q); time.sleep(duration / n)
        q, ep, er = self.ik(pos, R, iters=200); self.q_des = self._limit_step(q); time.sleep(settle)
        pm, Rm = self.palm_pose()
        return float(np.linalg.norm(pm - pos)), er

    def _limit_step(self, q, max_step=0.05):
        """Safety: at most 0.05 rad change per 10 ms tick on any joint, within joint limits."""
        dq = np.clip(q - self.q_des, -max_step, max_step)
        return np.clip(self.q_des + dq, self.kin.q_lo, self.kin.q_hi)

    def move_palm_guarded(self, direction, max_dist=0.12, speed=0.04, stall=0.006):
        u = np.asarray(direction, float); u /= np.linalg.norm(u)
        p0, R = self.palm_pose(self.q_des); dt = 0.01
        self.guard_stop = None
        for i in range(1, int(max_dist / speed / dt) + 1):
            tgt = p0 + u * speed * dt * i
            q, ep, _ = self.ik(tgt, R, iters=20)
            if ep > 0.004 and i > 5:                  # out of reach: a lag now would not be a contact
                q, ep2, _ = self.ik(tgt, R, q0=self.q_des, iters=100)
                if ep2 > 0.004:
                    pm = self.palm_pose()[0]
                    q, _, _ = self.ik(pm, R, iters=50); self.q_des = self._limit_step(q); time.sleep(0.15)
                    self.guard_stop = "reach"; return False, float(np.dot(pm - p0, u))
            self.q_des = self._limit_step(q); time.sleep(dt)
            pm = self.palm_pose()[0]
            if float(np.dot(tgt - pm, u)) > stall and i > 5:
                self.guard_stop = "contact"
                q, _, _ = self.ik(pm, R, iters=50); self.q_des = self._limit_step(q); time.sleep(0.15)
                return True, float(np.dot(pm - p0, u))
        return False, max_dist

    def move_joints(self, q_target, duration=1.5):
        q0 = self.q_des.copy(); n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.q_des = self._limit_step(q0 + s * (q_target - q0)); time.sleep(duration / n)

    def set_hand(self, q6, duration=0.6, side="right"):
        self.set_hands(**{side: q6}, duration=duration)

    def set_hands(self, right=None, left=None, duration=0.6):
        r0, l0 = self.hand.q_cmd.copy(), self.hand_l.q_cmd.copy()
        r1 = r0 if right is None else np.asarray(right, float); l1 = l0 if left is None else np.asarray(left, float)
        n = max(2, int(duration * 50))
        for i in range(1, n + 1):
            if right is not None:
                self.hand.set_positions(r0 + i / n * (r1 - r0))
            if left is not None:
                self.hand_l.set_positions(l0 + i / n * (l1 - l0))
            time.sleep(duration / n)

    def tactile(self, side="right"):
        return (self.hand if side == "right" else self.hand_l).touch()

    def camera_frame(self, depth=False):
        """RGB (+ depth aligned to colour, metres) from the head D435. VERIFY: depth scale / align on the robot."""
        import pyrealsense2 as rs
        if self._rs is None:
            self._rs = rs.pipeline(); cfg = rs.config()
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            for _ in range(3):                        # the first frames after opening are often lost
                prof = self._rs.start(cfg)
                try:
                    self._rs.wait_for_frames(5000); break
                except RuntimeError:
                    self._rs.stop()
            else:
                raise RuntimeError("RealSense gives no frames")
            intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self._K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
            self._dscale = prof.get_device().first_depth_sensor().get_depth_scale()
            self._align = rs.align(rs.stream.color)
            for _ in range(15):
                self._rs.wait_for_frames(5000)        # auto-exposure settle
        fs = self._align.process(self._rs.wait_for_frames(5000))
        rgb = np.asanyarray(fs.get_color_frame().get_data()).copy()
        depth = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * self._dscale
        self._sync_kin()
        if self.cam_extrinsics is None:               # model pose of the head camera (VERIFY with a calibration)
            c = self.m.camera("head_d435").id
            pos, R = self.d.cam_xpos[c].copy(), self.d.cam_xmat[c].reshape(3, 3).copy()
        else:
            tb = self.m.body("torso_link").id
            Tw = np.eye(4); Tw[:3, :3] = self.d.xmat[tb].reshape(3, 3); Tw[:3, 3] = self.d.xpos[tb]
            T = Tw @ self.cam_extrinsics; pos, R = T[:3, 3], T[:3, :3]
        return CameraFrame(rgb=rgb, K=self._K, cam_pos=pos, cam_R=R, depth=depth)

    def arm_capsules(self, q=None):
        self._sync_kin()
        return self.kin.arm_capsules(self.q_meas.copy() if q is None else q)

    def camera_pose(self, q=None):
        self._sync_kin()
        return self.kin.camera_pose(self.q_des if q is None else q)

    def in_view(self, point, q=None, **kw):
        self._sync_kin()
        return self.kin.in_view(point, self.q_des if q is None else q, **kw)
