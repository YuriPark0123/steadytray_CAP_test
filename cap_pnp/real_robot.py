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
    """Revo2 Touch right hand. Positions in radians in the order
    (thumb_metacarpal, thumb_proximal, index, middle, ring, pinky) like the simulation.
    VERIFY: the BrainCo SDK call names, the position units and the joint mapping below
    (the sim joint ranges are 0..1.57 / 0..1.03 / 0..1.41 rad; the SDK usually uses a normalised 0..1000 scale)."""
    SIM_MAX = np.array([1.57, 1.03, 1.41, 1.41, 1.41, 1.41])
    SDK_MAX = 1000.0

    def __init__(self, port=None, force_limit=None):
        self.sdk = None
        try:
            import bc_stark_sdk  # BrainCo SDK (name per BrainCo docs; VERIFY)
            self.sdk = bc_stark_sdk
        except ImportError:
            print("[Revo2Adapter] BrainCo SDK not found: hand commands are printed only (dry run)")
        self.port, self.force_limit = port, force_limit
        self.q_cmd = np.zeros(6)

    def set_positions(self, q6):
        q6 = np.clip(np.asarray(q6, float), 0, self.SIM_MAX)
        self.q_cmd = q6
        raw = np.round(q6 / self.SIM_MAX * self.SDK_MAX).astype(int)
        if self.sdk is None:
            return
        raise NotImplementedError("VERIFY: call the BrainCo SDK position command here with `raw` (6 values)")

    def get_positions(self):
        if self.sdk is None:
            return self.q_cmd.copy()
        raise NotImplementedError("VERIFY: read the 6 joint positions and map back to radians")

    def touch(self):
        """Fingertip contact booleans from the Touch sensors. VERIFY: threshold on the normal-force channels."""
        if self.sdk is None:
            return {k: False for k in ("thumb", "index", "middle", "ring", "pinky", "palm")}
        raise NotImplementedError("VERIFY: read Revo2 Touch sensors and threshold them")


class G1Revo2Real:
    def __init__(self, net_iface, dry_run=True, xml=os.path.join(HERE, "assets", "scene.xml"), cam_extrinsics=None):
        # kinematic twin: same model and IK as the simulation, never stepped
        from robot import G1Revo2Sim
        self.kin = G1Revo2Sim(xml, stand=C.STAND, record=False)
        self.m, self.d = self.kin.m, self.kin.d
        self.names = [self.m.joint(j).name for j in range(29)]
        self.dry_run = dry_run
        self.hand = Revo2Adapter()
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

    def palm_pose(self, q=None):
        self._sync_kin()
        return self.kin.palm_pose(self.q_meas.copy() if q is None else q)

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
        for i in range(1, int(max_dist / speed / dt) + 1):
            tgt = p0 + u * speed * dt * i
            q, _, _ = self.ik(tgt, R, iters=20); self.q_des = self._limit_step(q); time.sleep(dt)
            pm = self.palm_pose()[0]
            if float(np.dot(tgt - pm, u)) > stall and i > 5:
                q, _, _ = self.ik(pm, R, iters=50); self.q_des = self._limit_step(q); time.sleep(0.15)
                return True, float(np.dot(pm - p0, u))
        return False, max_dist

    def move_joints(self, q_target, duration=1.5):
        q0 = self.q_des.copy(); n = max(2, int(duration * 100))
        for i in range(1, n + 1):
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.q_des = self._limit_step(q0 + s * (q_target - q0)); time.sleep(duration / n)

    def set_hand(self, q6, duration=0.6):
        q0 = self.hand.q_cmd.copy(); q6 = np.asarray(q6, float); n = max(2, int(duration * 50))
        for i in range(1, n + 1):
            self.hand.set_positions(q0 + i / n * (q6 - q0)); time.sleep(duration / n)

    def tactile(self):
        return self.hand.touch()

    def camera_frame(self):
        import pyrealsense2 as rs
        if self._rs is None:
            self._rs = rs.pipeline(); cfg = rs.config()
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            prof = self._rs.start(cfg)
            intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self._K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
            for _ in range(15):
                self._rs.wait_for_frames()            # auto-exposure settle
        rgb = np.asanyarray(self._rs.wait_for_frames().get_color_frame().get_data()).copy()
        self._sync_kin()
        if self.cam_extrinsics is None:               # model pose of the head camera (VERIFY with a calibration)
            c = self.m.camera("head_d435").id
            pos, R = self.d.cam_xpos[c].copy(), self.d.cam_xmat[c].reshape(3, 3).copy()
        else:
            tb = self.m.body("torso_link").id
            Tw = np.eye(4); Tw[:3, :3] = self.d.xmat[tb].reshape(3, 3); Tw[:3, 3] = self.d.xpos[tb]
            T = Tw @ self.cam_extrinsics; pos, R = T[:3, 3], T[:3, :3]
        return CameraFrame(rgb=rgb, K=self._K, cam_pos=pos, cam_R=R)
