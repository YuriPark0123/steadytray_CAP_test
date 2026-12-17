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


class BalanceLost(RuntimeError):
    """The base tilted or the legs started stepping during an arm motion."""
from perception import CameraFrame
from timing_stats import FrameTiming, Timings

ARM_SDK_TOPIC = "rt/arm_sdk"
LOWSTATE_TOPIC = "rt/lowstate"
# Local slow-down for first hardware trials: CAP_SLOW=k stretches every arm/hand motion k times and caps
# the joint speed at 2/k rad/s (_limit_step). Unset or 1 = original behaviour.
SLOW = max(1.0, float(os.environ.get("CAP_SLOW", "1")))
# Local gravity feedforward for arm_sdk: tau = CAP_GRAV * g(q_meas) on waist + arms, clamped to GRAV_MAX_NM.
# Without it the PD-only arm sags ~6 cm at the pre-grasp pose (model estimate). Unset or 0 = original (tau=0).
GRAV = min(1.0, max(0.0, float(os.environ.get("CAP_GRAV", "0"))))
GRAV_MAX_NM = 8.0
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
    """Revo2 Touch RIGHT hand through the BrainCo SDK (pip `bc-stark-sdk` 2.x, Modbus RTU 460800).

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
    `dry_run=True` (or a missing SDK) never opens the port: commands are only stored.
    """
    SIM_MAX = np.array([1.57, 1.03, 1.41, 1.41, 1.41, 1.41])
    SDK_MAX = 1000.0
    SIM_TO_SDK = [1, 0, 2, 3, 4, 5]          # sdk[i] = sim[SIM_TO_SDK[i]]  (swap the two thumb joints)
    PORT = "/dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if00-port0"
    SLAVE_ID = 0x7F
    TOUCH_THRESHOLD = 50                     # max(normal_force1..3) at or above this counts as contact (VERIFY)
    FINGERS = ("thumb", "index", "middle", "ring", "pinky")

    def __init__(self, port=None, slave_id=None, dry_run=False, speed=500, side="right"):
        if side not in ("left", "right") or (side == "left" and (not port or slave_id is None)):
            raise ValueError("specify the hand side, left port and slave ID explicitly")
        self.side = side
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
        if self.side not in str(info.hand_type).lower() or not info.uses_revo2_touch_api():
            lib.modbus_close(client)
            raise RuntimeError(f"expected the {self.side} Touch hand on {self.port}, got {info.description}")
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
        if q6.shape != (6,) or not np.isfinite(q6).all():
            raise ValueError("invalid finger command")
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
        if sdk.shape != (6,) or not np.isfinite(sdk).all() or not np.all((0 <= sdk) & (sdk <= self.SDK_MAX)):
            raise RuntimeError("invalid normalized finger feedback")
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
        items = list(items)
        if len(items) != len(self.FINGERS):
            raise RuntimeError("incomplete Revo2 touch response")
        for name, it in zip(self.FINGERS, items):
            out[name] = max(it.normal_force1, it.normal_force2, it.normal_force3) >= self.TOUCH_THRESHOLD
        return out


class G1Revo2Real:
    def __init__(self, net_iface, dry_run=True, xml=os.environ.get("CAP_REAL_XML") or os.path.join(HERE, "assets", "scene.xml"),
                 cam_extrinsics=None, timing=False, twin=None):
        # CAP_REAL_XML=assets/scene_real.xml: Revo2 mounted 90 deg about the finger axis vs the sim model (seen on hardware).
        # kinematic twin: same model and IK as the simulation, never stepped
        from robot import G1Revo2Sim
        self.timing = Timings() if timing else None
        self.last_frame_timing = None
        self.kin = twin if twin is not None else G1Revo2Sim(xml, stand=C.STAND, record=False, render_camera=False)
        self.m, self.d = self.kin.m, self.kin.d
        self.names = [self.m.joint(j).name for j in self.kin.robot_j]
        self.dry_run = dry_run
        if GRAV > 0:                               # separate MjData: the control thread must not touch self.d
            import mujoco
            self._gd = mujoco.MjData(self.m)
            self._gdof = np.array([self.m.jnt_dofadr[j] for j in self.kin.robot_j])
            self.tau_ff = np.zeros(29); self.tau_ff_max = np.zeros(29)
            print(f"[G1Revo2Real] gravity feedforward {GRAV:.2f} (clamp {GRAV_MAX_NM} Nm)")
        self.hand = Revo2Adapter(dry_run=dry_run)
        if not dry_run and self.hand.sdk is None:
            raise RuntimeError("live run requires the Revo2 SDK and touch feedback")
        self.grasp_monitor = None
        self.q_meas = np.zeros(29); self.dq_meas = np.zeros(29)
        self._have_state = threading.Event()
        self.q_des = None; self.weight = 0.0
        self.allow_walk = False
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
        now = time.monotonic()
        self._camera_state = now, self.q_meas.copy()
        self.policy_state = (now, self.q_meas.copy(), self.dq_meas.copy(),
                             np.asarray(msg.imu_state.quaternion, dtype=float).copy(),
                             np.asarray(msg.imu_state.gyroscope, dtype=float).copy())
        q = np.asarray(msg.imu_state.quaternion, dtype=float)              # w x y z
        w, x, y, z = q
        self.imu_rp = (float(np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))),
                       float(np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))))
        self.leg_speed = float(np.max(np.abs(self.dq_meas[:12])))
        self._have_state.set()

    # ---------------------------------------------------------------- balance guard (stock legs stand; arm only)
    BAL_TILT_DEG = float(os.environ.get("CAP_BAL_TILT", "4.0"))    # roll/pitch change from engage
    BAL_LEG_SPEED = float(os.environ.get("CAP_BAL_LEG", "1.0"))    # rad/s on any leg joint = the legs are stepping

    def balance_problem(self):
        """None if the base is steady, else a short reason. Uses the IMU roll/pitch change since engage and
        the leg joint speeds (the stock standing controller steps when the arm/torso push the CoM too far)."""
        if self.dry_run or getattr(self, "imu_rp0", None) is None:
            return None
        dr = self.imu_rp[0] - self.imu_rp0[0]; dp = self.imu_rp[1] - self.imu_rp0[1]
        if max(abs(dr), abs(dp)) > self.BAL_TILT_DEG:
            return f"base tilted roll {dr:+.1f} pitch {dp:+.1f} deg"
        if self.leg_speed > self.BAL_LEG_SPEED:
            return f"legs moving ({self.leg_speed:.1f} rad/s): stepping"
        return None

    def _balance_check(self):
        why = self.balance_problem()
        if why:
            self.balance_lost = why
            raise BalanceLost(why)

    def _loop(self, hz=100):
        dt = 1.0 / hz
        last_publish = None
        while not self._stop:
            t0 = time.time()
            if GRAV > 0:
                self._gravity()
            if not self.dry_run:
                for i in UPPER:
                    mc = self._cmd.motor_cmd[i]
                    mc.q = float(self.q_des[i]); mc.dq = 0.0
                    mc.tau = float(self.tau_ff[i]) if GRAV > 0 else 0.0
                    mc.kp = _gain(self.names[i], KP); mc.kd = _gain(self.names[i], KD)
                self._cmd.motor_cmd[WEIGHT_IDX].q = float(self.weight)
                self._cmd.crc = self._crc.Crc(self._cmd)
                self._pub.Write(self._cmd)
                if self.timing is not None:
                    now = time.monotonic()
                    if last_publish is not None:
                        self.timing.samples["arm_publish_interval"].append((now - last_publish) * 1000)
                    last_publish = now
            elif not getattr(self, "read_only", False):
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
        if not np.isfinite([dx, dy, speed]).all() or not (0 < speed <= .15 and dist <= .120001):
            raise ValueError("invalid walk command")
        T = dist / speed
        vx, vy = dx / T, dy / T
        if self.dry_run:
            print(f"[dry-run] walk dx={dx:+.3f} dy={dy:+.3f} (vx={vx:+.2f} vy={vy:+.2f} for {T:.1f}s) -- not sent")
            return
        if not self.allow_walk:
            raise RuntimeError("base motion disabled; use --allow-walk in a clear workcell")
        if getattr(self, "_loco", None) is None:
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            self._loco = LocoClient(); self._loco.SetTimeout(10.0); self._loco.Init()
        try:
            code = self._loco.SetVelocity(vx, vy, 0.0, T)
            if code != 0:
                raise RuntimeError(f"LocoClient.SetVelocity refused (code {code})")
            time.sleep(T + 0.2)
        finally:
            stop = self._loco.StopMove()
            if stop not in (None, 0):
                raise RuntimeError(f"StopMove failed ({stop})")
        time.sleep(1.0)                               # let the gait settle before looking again

    def look_for_tags(self, ids=(0, 1), yaws_deg=(0, -5, 5, -10, 10, -15, 15, -20, 20), margin=40):
        """CAP_LOOK: turn the waist (yaw only, arms held) until every tag in `ids` is inside the image with
        `margin` px, then make that posture the program's home. Returns the chosen waist yaw offset (deg)."""
        from perception import TagDetector
        det = TagDetector()
        j = self.names.index("waist_yaw_joint")
        base = self.q_des.copy()
        seen = {}
        for dy in yaws_deg:
            q = base.copy(); q[j] = float(np.clip(base[j] + np.radians(dy), -0.5, 0.5))
            self.move_joints(q, 0.8)
            time.sleep(0.4 * SLOW)
            f = self.camera_frame(); f = self.camera_frame()          # second frame: after the motion
            tags = det.detect(f)
            ok = {}
            for k in ids:
                if k not in tags:
                    ok[k] = None; continue
                pc = f.cam_R.T @ (tags[k].pos - f.cam_pos)
                u = f.K[0, 0] * pc[0] / -pc[2] + f.K[0, 2]; v = -f.K[1, 1] * pc[1] / -pc[2] + f.K[1, 2]
                ok[k] = (round(float(u)), round(float(v)))
            inside = all(ok[k] is not None and margin <= ok[k][0] <= 640 - margin and margin <= ok[k][1] <= 480 - margin
                         for k in ids)
            print(f"[look] waist yaw {np.degrees(q[j]):+.1f} deg (offset {dy:+d}): tags {ok} {'OK' if inside else ''}", flush=True)
            seen[dy] = ok
            if inside:
                self.home_q = self.q_des.copy(); self.kin.home_q = self.home_q.copy()
                return dy
        self.move_joints(base, 0.8)
        raise RuntimeError(f"tags {ids} not all visible for waist offsets {yaws_deg}: {seen}")

    @property
    def palm_shift(self):
        """Metres the right_palm site sits further along the fingers than in the stock model (scene_real.xml)."""
        sid = self.m.site("right_palm").id
        return float(self.m.site_pos[sid][2] - 0.065)

    def gaze_keep_palm(self, yaw_target, duration=1.0):
        """Turn the waist yaw to yaw_target (rad, absolute, |yaw| <= 0.5) while the arm IK holds the commanded palm
        pose: the head camera turns, the hand stays where it is. Stops turning if the palm cannot be held (2 cm).
        The new yaw becomes the IK rest yaw (kin.home_q) so later IK keeps it; go_home still returns to home_q. Returns the reached yaw (rad)."""
        j = self.names.index("waist_yaw_joint")
        yaw_target = float(np.clip(yaw_target, -0.5, 0.5))
        p, R = self.palm_pose(self.q_des)
        k = self.kin
        sel = [i for i, n in enumerate(k.ik_names) if n != "waist_yaw_joint"]
        idx0, w0 = k.ik_idx, k.ik_w
        y0 = float(self.q_des[j])
        n = max(2, int(duration * SLOW * 50))
        try:
            k.ik_idx, k.ik_w = idx0[sel], w0[sel]
            for i in range(1, n + 1):
                if i % 5 == 0:
                    self._balance_check()
                q = self.q_des.copy(); q[j] = y0 + (yaw_target - y0) * i / n
                q, ep, _ = self.ik(p, R, q0=q, iters=40)
                if ep > 0.02:
                    print(f"[gaze] palm cannot be held beyond waist yaw {np.degrees(self.q_des[j]):+.1f} deg", flush=True)
                    break
                self.q_des = self._limit_step(q); time.sleep(duration * SLOW / n)
        finally:
            k.ik_idx, k.ik_w = idx0, w0
        time.sleep(0.3 * SLOW)
        self.kin.home_q[j] = self.q_des[j]
        return float(self.q_des[j])

    def _gravity(self):
        """tau_ff = GRAV * gravity torque at the measured posture (fixed-pelvis model), waist + arms only."""
        import mujoco
        gd = self._gd
        gd.qpos[self.kin.qadr] = self.q_meas; gd.qvel[:] = 0.0
        mujoco.mj_forward(self.m, gd)
        tau = np.zeros(29)
        tau[UPPER] = np.clip(GRAV * gd.qfrc_bias[self._gdof[UPPER]], -GRAV_MAX_NM, GRAV_MAX_NM)
        if not np.isfinite(tau).all():
            tau[:] = 0.0
        self.tau_ff = tau
        self.tau_ff_max = np.maximum(self.tau_ff_max, np.abs(tau))

    def engage(self, seconds=2.0):
        """Ramp the arm_sdk weight 0 -> 1 holding the current posture (no jump)."""
        seconds *= SLOW
        self.q_des = self.q_meas.copy()
        self.imu_rp0 = getattr(self, "imu_rp", None); self.balance_lost = None
        for k in range(1, 51):
            self.weight = k / 50; time.sleep(seconds / 50)

    def disengage(self, seconds=2.0):
        seconds *= SLOW
        for k in range(49, -1, -1):
            self.weight = k / 50; time.sleep(seconds / 50)

    def close(self):
        self._stop = True; self._thr.join(timeout=1.0)
        self.hand.close()
        if self._rs is not None:
            self._rs.stop()

    # ---------------------------------------------------------------- interface used by api.RobotAPI
    def step(self, seconds):
        time.sleep(seconds)

    def _sync_kin(self, q=None):
        self.d.qpos[self.kin.qadr] = self.q_meas if q is None else q
        import mujoco; mujoco.mj_kinematics(self.m, self.d)

    def ik(self, pos, R, q0=None, iters=150, **kw):
        if not self.dry_run and time.monotonic()-self._camera_state[0] > .10:
            raise RuntimeError("stale joint feedback during arm motion")
        self._sync_kin(); self.kin.q_des = self.q_des.copy()
        return self.kin.ik(pos, R, q0=self.q_des if q0 is None else q0, iters=iters, **kw)

    def palm_pose(self, q=None):
        self._sync_kin()
        return self.kin.palm_pose(self.q_meas.copy() if q is None else q)

    def move_palm(self, pos, R, duration=1.5, settle=0.3, guard=None):
        from scipy.spatial.transform import Rotation as Rot, Slerp
        duration *= SLOW
        p0, R0 = self.palm_pose(self.q_des)
        sl = Slerp([0, 1], Rot.from_matrix(np.stack([R0, R])))
        n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            if guard is not None and i % 2 == 1:
                guard()
            if i % 5 == 0:
                self._balance_check()
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            q, _, _ = self.ik(p0 + s * (pos - p0), sl(s).as_matrix(), iters=30)
            self.q_des = self._limit_step(q); time.sleep(duration / n)
        q, ep, er = self.ik(pos, R, iters=200); self.q_des = self._limit_step(q)
        if guard is None:
            time.sleep(settle)
        else:
            for _ in range(round(settle / .02)):
                guard()
                time.sleep(.02)
            guard()
        if os.environ.get("CAP_ZFIX"):                 # vertical-only sag correction, max 2 rounds / 25 mm
            dz = 0.0
            for _ in range(2):
                pm = self.palm_pose()[0]
                err_z = pos[2] - pm[2]
                if abs(err_z) < 0.004:
                    break
                dz = float(np.clip(dz + err_z, -0.025, 0.025))
                q, _, _ = self.ik(pos + [0, 0, dz], R, iters=200)
                for _ in range(max(2, round(0.3 * SLOW / .02))):       # ramp through the step limiter
                    self.q_des = self._limit_step(q)
                    if guard is not None:
                        guard()
                    time.sleep(.02)
            if dz:
                print(f"[move_palm] z correction {dz * 1000:+.1f} mm", flush=True)
        pm, Rm = self.palm_pose()
        self.last_palm_err = pm - pos
        print(f"[move_palm] target {np.round(pos, 3).tolist()} measured {np.round(pm, 3).tolist()} "
              f"err mm (x fwd, y left, z up) {np.round((pm - pos) * 1000, 1).tolist()}", flush=True)
        if os.environ.get("CAP_SNAP") and not self.dry_run:
            self._snap(pos, pm, Rm)
        return float(np.linalg.norm(pm - pos)), er

    def _snap(self, target, pm, Rm):
        """CAP_SNAP=<dir>: save the head-camera view with the palm target (red) and the measured palm (green)."""
        import cv2
        try:
            f = self.camera_frame()
        except Exception as e:  # noqa: BLE001
            print("[snap] camera failed:", e); return
        img = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR)
        def px(p):
            pc = f.cam_R.T @ (np.asarray(p) - f.cam_pos)
            if pc[2] > -1e-3:
                return None
            return int(f.K[0, 0] * pc[0] / -pc[2] + f.K[0, 2]), int(-f.K[1, 1] * pc[1] / -pc[2] + f.K[1, 2])
        for p, col, lab in ((target, (0, 0, 255), "target"), (pm, (0, 255, 0), "palm(model)")):
            u = px(p)
            if u is not None:
                cv2.circle(img, u, 8, col, 2); cv2.putText(img, lab, (u[0] + 10, u[1]), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 2)
        for k, col in ((0, (255, 0, 255)), (2, (255, 255, 0))):      # palm normal (magenta), finger dir (cyan)
            a, b = px(pm), px(pm + Rm[:, k] * 0.06)
            if a is not None and b is not None:
                cv2.arrowedLine(img, a, b, col, 2)
        d = os.environ["CAP_SNAP"]; os.makedirs(d, exist_ok=True)
        self._snap_i = getattr(self, "_snap_i", 0) + 1
        cv2.imwrite(os.path.join(d, f"move_{self._snap_i:02d}.jpg"), img)

    def _limit_step(self, q, max_step=0.05):
        """Safety: at most 0.05 rad change per 10 ms tick on any joint, within joint limits."""
        if SLOW > 1:
            max_step = min(max_step, 0.02 / SLOW)          # CAP_SLOW=2 -> 1 rad/s
        dq = np.clip(q - self.q_des, -max_step, max_step)
        return np.clip(self.q_des + dq, self.kin.q_lo, self.kin.q_hi)

    def move_palm_guarded(self, direction, max_dist=0.12, speed=0.04, stall=0.006):
        speed /= SLOW
        u = np.asarray(direction, float); u /= np.linalg.norm(u)
        p0, R = self.palm_pose(self.q_des); dt = 0.01
        for i in range(1, int(max_dist / speed / dt) + 1):
            tgt = p0 + u * speed * dt * i
            q, _, _ = self.ik(tgt, R, iters=20); self.q_des = self._limit_step(q); time.sleep(dt)
            pm = self.palm_pose()[0]
            if float(np.dot(tgt - pm, u)) > stall and i > 5:
                q, _, _ = self.ik(pm, R, iters=50); self.q_des = self._limit_step(q); time.sleep(0.15)
                return True, float(np.dot(pm - p0, u))
        return False, max_dist

    def move_joints(self, q_target, duration=1.5):
        duration *= SLOW
        q0 = self.q_des.copy(); n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            if i % 5 == 0 and not getattr(self, "_no_balance_check", False):
                self._balance_check()
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.q_des = self._limit_step(q0 + s * (q_target - q0)); time.sleep(duration / n)

    def set_hand(self, q6, duration=0.6):
        duration *= SLOW
        q0 = self.hand.q_cmd.copy(); q6 = np.asarray(q6, float); n = max(2, int(duration * 50))
        timing = self.timing if self.hand.sdk is not None else None
        for i in range(1, n + 1):
            if timing is not None:
                start = time.monotonic()
            self.hand.set_positions(q0 + i / n * (q6 - q0))
            if timing is not None:
                timing.record("hand_write", start)
            time.sleep(duration / n)
            if self.grasp_monitor is not None:
                if timing is not None:
                    read_start = time.monotonic()
                measured = self.hand.get_positions()
                if timing is not None:
                    timing.record("finger_read", read_start)
                self.grasp_monitor.sample(time.monotonic(), self.hand.q_cmd, measured)
            if timing is not None:
                timing.record("hand_step", start)

    @property
    def hand_des(self):
        return self.hand.q_cmd

    def tactile(self):
        if self.timing is None or self.hand.sdk is None:
            return self.hand.touch()
        start = time.monotonic()
        touch = self.hand.touch()
        self.timing.record("touch_read", start)
        return touch

    def camera_frame(self):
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
        # Discard buffered frames after an arm motion. Only compare host timestamps
        # in the host clock domain. Unknown device clocks stay explicitly unknown.
        for _ in range(3):
            frames = self._rs.wait_for_frames(500)
            stamp = FrameTiming.from_rgbd(frames, rs)
            if stamp.age_at_receive is None or stamp.age_at_receive <= 150:
                break
        else:
            raise RuntimeError("RGB-D frames older than 150 ms at receipt")
        self.last_frame_timing = stamp
        if self.dry_run and not getattr(self, "read_only", False):
            joints = self.q_meas.copy()
        else:
            when, joints = self._camera_state
            if time.monotonic() - when > .1:
                raise RuntimeError("no recent joint state for camera pose")
        fs = self._align.process(frames)
        rgb = np.asanyarray(fs.get_color_frame().get_data()).copy()
        depth = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * self._dscale
        self._sync_kin(joints)
        if self.cam_extrinsics is None:
            # mj_kinematics updates bodies and sites, but not the head camera.
            import mujoco
            mujoco.mj_camlight(self.m, self.d)
            c = self.m.camera("head_d435").id
            pos, R = self.d.cam_xpos[c].copy(), self.d.cam_xmat[c].reshape(3, 3).copy()
        else:
            tb = self.m.body("torso_link").id
            Tw = np.eye(4); Tw[:3, :3] = self.d.xmat[tb].reshape(3, 3); Tw[:3, 3] = self.d.xpos[tb]
            T = Tw @ self.cam_extrinsics; pos, R = T[:3, 3], T[:3, :3]
        return CameraFrame(rgb=rgb, K=self._K, cam_pos=pos, cam_R=R, depth=depth)
