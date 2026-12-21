#!/home/unitree/miniforge3/envs/g1_deploy_real/bin/python
"""G1 + Revo2: 보라색 라벨 병(뚜껑 태그 ID0)을 오른손으로 집어 트레이(태그 ID1) 가운데에 놓고,
양손으로 손잡이를 잡아 SteadyTray 시작 자세까지 들어 올린다. --steadytray로 전신 정책에 인계할 수 있다.

  ./bottle_to_tray.py                # 실기 구동 (3초 카운트다운 후 움직임)
  ./bottle_to_tray.py --step         # 단계마다 Enter를 눌러야 진행
  ./bottle_to_tray.py --plan         # 모터/손 명령 없이 인식 + 경로 계산만
  ./bottle_to_tray.py --handles-only # 병 단계를 건너뛰고 손잡이 잡기부터 들기까지
  ./bottle_to_tray.py --handles-only --no-walk # 보행 없이 들기, 팔을 내리지 않고 최대 4회 파지
  ./bottle_to_tray.py --handles-only --no-walk --keep-grip # 양손 파지 유지, 태그 0과 1 확인
  ./bottle_to_tray.py --plan --handles-only --auto-approach --keep-grip # 자동 접근과 파지 유지 경로 계산
  ./bottle_to_tray.py --no-lift      # 손잡이 잡기까지만
  ./bottle_to_tray.py --st-from-grasp --no-walk # 책상 위 파지 후 별도 들기 없이 전신 정책으로 인계
  ./bottle_to_tray.py --st-from-grasp --no-walk --st-preview # 실제 파지 후 정책 출력만 검사하고 회수

정지: Ctrl-C  -> 복귀 시도. 들기 중 복귀 불가 시 트레이 지지 안내를 따른다.
전제: 로봇이 서 있을 것(시작할 때 FSM 501로 자동 전환, --fsm 으로 변경), 머리 D435i, Revo2 오른손 ttyUSB0(0x7F) / 왼손 ttyUSB1(0x7E).
"""
import argparse, asyncio, json, os, select, sys, threading, time
import fcntl
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
import numpy as np
import cv2
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tray_lift
import steady_pose as carry_pose
from kin import Kin, ARM, SIGN, UPPER, PALM_F, PALM_N, TIP_F, INDEX_TOP, HALF_SPAN, hand_axes, wrist_R, rot_between

# ----------------------------------------------------------------------------- task parameters (metres, degrees)
BOTTLE_YAW, BOTTLE_PITCH = -20.0, 8.0      # hand yaw (fingers forward-right) / pitch down while grasping the bottle (--pitch)
PLACE_YAW = -10.0
HANDLE_PITCH = 20.0
HANDLE_LIFT_PITCH = 12.0  # flatter grasp so index fingers support the forward caps sooner
BOTTLE_HC = 0.064                          # palm centre above the table when grasping the bottle; set from the pitch by grasp_height()
BOTTLE_OFF_F = 0.030                       # bottle axis this far towards the fingertips from the palm centre
BOTTLE_STANDOFF = -0.004                   # palm surface to bottle side (negative = press in a little)
PRE_BACK = 0.10                            # pre-grasp distance along -palm normal
PICK_BEHIND = 0.035                        # keep the open thumb behind the overhanging lid during side entry
PICK_DIP = 0.003                           # only while passing the rim, subject to fingertip clearance
CARRY_CLEAR = 0.03                         # bottle bottom above the handle tops while carrying
EXIT_BACK = 0.05                           # after letting go: pull the hand back along its own fingers this far, thumb still closed (farther: wrist meets the robot's body)
EXIT_TURN = 16.0
EXIT_PIVOT = 0.09                          # pivot forward of wrist so fingers turn away without swinging the wrist into the post
EXIT_OFF = 0.006                           # first short leg of the way out: off the bottle side, diagonally
BODY_MIN = 0.03                            # the right wrist / hand (model shapes) stays at least this far from the robot's own trunk and thighs
WALK_OUT = 0.20                            # no clear way home for the arm: step back this far with the hand held, then walk in again
WALK_OUT_SIDE = 0.05                       # stop retrying if the tray shifts this far sideways relative to the held arm
GAP_OK = 0.03                              # handle clearance that is enough: among such spots the one farthest from the robot wins
GAP_MIN = 0.015                            # keep at least this much between the real hand and a handle post
SEAT_PRESS = 0.006                         # put-down: go this far below the expected contact so the bottle sits on the tray
PLACE_DROP = 0.004                         # release height above the tray floor
R_POST = 0.015                             # handle post radius
HANDLE_OFF_F = 0.022
HANDLE_WRAP_F = .013  # post forward of the palm when curling under the cap
HANDLE_OVER = 0.045                        # clear the rim before lowering behind the posts
RIM_PITCH = 7.                             # shallow until the little finger clears the side wall
RIM_HEIGHT = .030                          # height above tray floor, carry_config.py
ENTRY_MARGIN = .003
RIM_TRACK_Z = .002
GRASP_REPEATABILITY = .006
HANDLE_LOOK = 0.025                        # measure above grasp height to leave room for vertical bias
HANDLE_EXIT = .065                         # palm plane from post and cap centres, before rising
CAP_RADIUS = .026
EXIT_MARGIN = .010                         # minimum estimated gap after opening, including the thumb
WAIST_YAW = 12                              # joint index of the waist yaw (+ = torso turns left)
WAIST_SPEED = 0.15                          # rad/s when turning the torso
PLACE_WAISTS = (0.0, 10.0, 20.0, 30.0)         # torso turn [deg] the place search may use (12-20 user: torso may turn)
PLACE_FWD = (0.02, 0.0, -0.015, -0.03)             # place point beyond (+) / before (-) the tray centre; farther from the robot is preferred (12-20 12:05 user)
PUSH_IF_GAP = 0.025                         # handle clearance below this: push the tray to a better spot first if possible
GAP_GOOD = 0.05                             # handle clearance beyond this is not worth moving further from the asked spot
PLACE_LEFT = 0.05                          # put the bottle this far left of the tray centre, along the line between the handles (--place-left, cm)
HANDLE_SEP = 0.314                          # measured distance between the two handle posts
TRAY_CENTRE_AHEAD = 0.085                  # tray centre is this far beyond the line between the two handles
READY = dict(x=0.20, y=0.30, h=0.17, pitch=15.0)
# Where to stand: the midpoint between the two handle posts seen from the robot. Every run that worked had it at
# x 0.35..0.40, y 0.00..0.04 (measured after squaring up to the tray) and the tray turned less than ~7 deg; 12-20 11:48 it was at x 0.29 (too close:
# no way to lift the bottle), 12-19 20:13 at x 0.43 (too far: tray out of reach).
STANCE_X, STANCE_Y = 0.38, 0.02
STANCE_TOL = (0.035, 0.05, 10.0)            # leave the feet alone inside this (forward m, sideways m, turn deg)
STANCE_EXACT = (0.015, 0.025, 4.0)          # asked to stand exactly right (the plan failed from inside STANCE_TOL)
WALK_V, WALK_VY, WALK_W = 0.15, 0.15, 0.30  # speed of one walking move: forward/back, sideways (m/s), turning (rad/s). 12-20 12:32: 0.10 sideways (and 0.04 forward) was ignored, the robot did not step
WALK_LAG = 0.35                             # the legs need about this long to get going: a move lasts distance/speed + this
# (12-20 11:58: 0.30 rad/s x 0.7/0.8/0.9 s turned 6/7/10 deg, 0.11 m/s x 0.8 s went 5 cm -> motion = speed x (time - 0.35 s);
#  without it every short move delivered about half, and chasing a 2 cm target with such moves never settled)
WALK_MAX = (0.40, 35.0)                     # do not start walking when more than this is needed (m, deg)
EDGE_MIN = 0.26                             # never step so far forward that the table edge comes closer than this

KP = np.zeros(29); KD = np.zeros(29)
KP[12:15], KD[12:15] = 120.0, 3.0
for a in (15, 22):
    KP[a:a + 3], KD[a:a + 3] = 60.0, 1.5       # shoulder
    KP[a + 3], KD[a + 3] = 50.0, 1.2           # elbow
    KP[a + 4:a + 7], KD[a + 4:a + 7] = 30.0, 0.8   # wrist
GRAV_MAX = 10.0
KI, I_MAX = 2.0, 0.12                      # joint integrator (rad/s per rad, rad)
TILT_MAX_DEG, LEG_SPEED_MAX, TRACK_MAX = 50.0, 1.5, 0.35
SPEED_SCALE = 1.5          # 12-21 user: arm moves faster (--speed). Contact moves slower than SLOW_MOVE and the monitored tray lift keep their speed
SLOW_MOVE = 0.03           # m/s: put-down / touching the posts / letting go stay as slow as written
# 12-21 user: after the grasp, carry the tray to the SteadyTray policy's default posture
# (steadytray/deploy/configs/g1_29dof_walk.yaml default_angles: waist and both arms all 0).
STEADY_DEFAULT = np.zeros(17)   # joints 12..28 (waist yaw/roll/pitch, left arm, right arm)
STEADY_RISE_MIN = 0.03     # m: always go straight up at least this much before sliding the tray
STEADY_V = 0.03            # m/s tray travel (up, slide, and back)
STEADY_YAW_V = np.radians(10)   # rad/s tray turn
STEADY_PALM_ABOVE = 0.03   # 12-21 user: palms end at least this far above the elbows (seen from the side), else the tray hangs
STEADY_EXTRA_MAX = 0.15    # m: most extra rise allowed to get there
STEADY_PITCH_DEG = 8.0     # 12-21 11:17 run: held only at the near-side posts, the tray turned in the fists and its far edge stayed
                           # on the table. Tip the hands so the far side rises by this much while going up (--tray-pitch).
HANDLE_EXTRA_CLOSE = 20    # normalized position increment after both hands contact the posts
TRAY_TILT_GUARD = False    # 12-21 user: no stop on tray tilt while lifting (--tilt-guard brings back 3 deg / 2.4 deg / 1 deg / front-sag stops)
LEG_EVENTS_MAX = 6                         # pauses for leg motion allowed per run before giving up

HAND_PORT = {"right": ("/dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if00-port0", 0x7F),
             "left": ("/dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0", 0x7E)}
# Revo2 normalised order: [thumb flex, thumb opposition, index, middle, ring, little], 0 = open, 1000 = closed
HAND_BIAS0 = (-0.020, 0.008, -0.010)       # real hand minus model along (palm normal, thumb side, fingers), measured 12-19; used when the camera cannot measure the hand
GRIP_CURRENT = 500                         # motor current that keeps squeezing the bottle after contact (0..1000; --grip)
H_OPEN = [0, 1000, 0, 0, 0, 0]             # fingers straight, thumb swung in front of the palm
HANDLE_THUMB = 140  # partial flex, leaving room for the post
H_HANDLE = [HANDLE_THUMB, 1000, 0, 0, 0, 0]
H_FLAT = [0, 0, 0, 0, 0, 0]                # fingers straight, thumb beside the palm (pointing up)
# Repeated at connection in runs 1221_165309 and 1221_192639. Never a release target.
REVO_START = np.array([400, 400, 50, 50, 50, 50])


def grasp_height(pitch_deg):
    """Lowest palm-centre height for a hand pitched down this much: the little fingertip (lowest point: 4.2 cm below the
    palm centre across the hand, 8 cm ahead along the pitched fingers) stays about 3 mm clear of the table.
    15 deg -> 7.2 cm, 8 deg -> 6.4 cm, 5 deg -> 6.0 cm. Flatter = lower grasp, but the arm reaches less far."""
    a = np.radians(pitch_deg)
    return 0.011 + 0.042 * np.cos(a) + 0.080 * np.sin(a)


class HandedOff(BaseException):
    """The SteadyTray policy took the robot over (and has stopped): no arm_sdk clean-up may run afterwards."""


class Abort(RuntimeError):
    pass


class HandleGripError(Abort):
    """Finger posture or contact failure that may clear after withdrawing."""


class NarrowEntry(Abort):
    """Positive clearance below the entry margin. Never advance on this reading."""


class TrayPositionError(Abort):
    """Signed height error in metres, or None for hand tracking alone."""

    def __init__(self, message, *, height_error=None):
        super().__init__(message)
        self.height_error = height_error


class RegraspPositionError(TrayPositionError):
    """A second approach is possible once the tray is back on the table."""


class EarlySag(Abort):
    """Persistent front sag below the hard tilt limit. Verify landing before any retry."""
    def __init__(self, z, low):
        super().__init__(f"시험 상승 수평 보정 후 앞쪽 처짐 {low[0]:.2f}° · 원위치 복귀")
        self.z = z


class TrayTiltError(Abort):
    def __init__(self, tilt, *, position_ok, front):
        super().__init__(f"트레이 기울기 한도 3° 초과 (측정 {tilt:.3f}°, 초과량 {tilt-3:.3g}°)")
        self.tilt, self.position_ok = tilt, position_ok
        self.front = front


class NoBottleEntry(Abort):
    """Only raised before starting the final approach, while the hand is still empty."""


class NoPlace(Abort):
    """No pose puts the bottle on the tray from where things are now (the tray may be pushed)."""


LOGF = None


def log(*a):
    try:
        print(time.strftime("[%H:%M:%S]"), *a, flush=True)
    except OSError:
        pass  # A closed terminal must not interrupt the stop sequence.
    if LOGF is not None:
        try:
            print(time.strftime("[%H:%M:%S]"), *a, file=LOGF, flush=True)
        except Exception:  # noqa: BLE001
            pass


def default_bias(side, yaw, pitch):
    """Usual offset (L) of the real hand from the model for a hand held at this yaw / pitch."""
    f, n, t = hand_axes(side, yaw, pitch)
    return HAND_BIAS0[0] * n + HAND_BIAS0[1] * t + HAND_BIAS0[2] * f


# ============================================================================= robot (DDS)
class Robot:
    def __init__(self, iface, kin, live, *, defer_commands=False, field=False):
        from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        self.kin, self.live = kin, live
        self.field_crc = None
        if field:
            from unitree_sdk2py.utils.crc import CRC
            self.field_crc = CRC()
            self.field_machine = self.field_tick = self.field_last_crc = None
            self.field_fault = None
        self.select_count = 0
        self.q = np.zeros(29); self.dq = np.zeros(29); self.quat = np.array([1.0, 0, 0, 0]); self.t_state = 0.0
        self._have = threading.Event()
        ChannelFactoryInitialize(0, iface)
        self._sub = ChannelSubscriber("rt/lowstate", LowState_); self._sub.Init(self._on_state, 10)
        if not self._have.wait(3.0):
            raise RuntimeError("rt/lowstate 수신 없음: 네트워크 인터페이스/로봇 전원 확인")
        self.q_des = self.q.copy(); self.I = np.zeros(29); self.int_on = False
        self.weight = 0.0; self.fault = None; self.rp0 = None; self._stop = False
        if live and not defer_commands:
            self.start_publisher()

    def start_publisher(self):
        if not self.live or self._stop or hasattr(self, "_pub"):
            raise Abort("팔 명령 송신 시작 조건 불충족")
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        self._crc = CRC(); self._cmd = unitree_hg_msg_dds__LowCmd_()
        self._pub = ChannelPublisher("rt/arm_sdk", LowCmd_); self._pub.Init()
        self._thr = threading.Thread(target=self._loop, daemon=True); self._thr.start()

    def _on_state(self, msg):
        arrival = time.monotonic()
        if getattr(self, "field_crc", None) is not None:
            from wbc_shadow.observe import decode
            try:
                rc = decode(msg, self.field_crc, self.field_tick, self.field_last_crc)
                if rc or self.field_machine not in (None, int(msg.mode_machine)):
                    self.field_fault = f"LowState 거부 ({rc})"
                    return
                self.field_machine = int(msg.mode_machine)
                self.field_tick, self.field_last_crc = int(msg.tick), int(msg.crc)
            except Exception as exc:
                self.field_fault = f"LowState 검사 실패 ({exc})"
                return
        for i in range(29):
            self.q[i] = msg.motor_state[i].q; self.dq[i] = msg.motor_state[i].dq
        self.quat = np.array(msg.imu_state.quaternion, float)
        self.gyro = np.array(msg.imu_state.gyroscope, float)     # SteadyTray handoff observation
        self.remote = bytes(msg.wireless_remote)
        if len(self.remote) >= 4 and self.remote[2] & 8:
            self.select_count += 1  # preserve brief SELECT presses between policy polls
        # Publish one complete LowState for inference. q and dq are mutated by the next callback.
        tau_est = np.fromiter((m.tau_est for m in msg.motor_state[:29]), float, count=29)
        stamp = arrival
        self.st_sample = (self.q.copy(), self.dq.copy(), self.quat, self.gyro, self.remote, tau_est, stamp)
        self.t_state = stamp
        self._have.set()

    def legs_quiet_for(self):
        """Seconds since the legs last moved faster than LEG_SPEED_MAX (large if never)."""
        return time.monotonic() - getattr(self, "leg_t", -1e9)

    def up_W(self):
        w, x, y, z = self.quat
        return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])

    def roll_pitch_deg(self):
        u = self.up_W()
        return np.degrees([np.arctan2(u[1], u[2]), -np.arcsin(np.clip(u[0], -1, 1))])

    def _check(self):
        if time.monotonic() - self.t_state > 0.3:
            return "lowstate 끊김"
        if self.rp0 is not None and np.max(np.abs(self.roll_pitch_deg() - self.rp0)) > TILT_MAX_DEG:
            return f"몸통 기울어짐 {np.round(self.roll_pitch_deg() - self.rp0, 1)} deg"
        v = float(np.max(np.abs(self.dq[:12])))
        if v > LEG_SPEED_MAX:                   # balance step / sway: the arm pauses (Task.run_path), not a fault
            self.leg_t = time.monotonic(); self.leg_peak = max(getattr(self, "leg_peak", 0.0), v)
        if self.weight >= 1.0 and np.max(np.abs(self.q_des[15:29] - self.q[15:29])) > TRACK_MAX:
            e = self.q_des[15:29] - self.q[15:29]
            names = ["L어깨p", "L어깨r", "L어깨y", "L팔꿈치", "L손목r", "L손목p", "L손목y",
                     "R어깨p", "R어깨r", "R어깨y", "R팔꿈치", "R손목r", "R손목p", "R손목y"]
            big = [f"{names[i]} {np.degrees(e[i]):+.0f}deg" for i in np.argsort(-np.abs(e))[:3]]
            return "팔 추종 오차 과대 (충돌 의심): 명령-실제 " + ", ".join(big)
        return None

    def _loop(self):
        dt = 0.01; nxt = time.monotonic()
        while not self._stop:
            q = self.q.copy()
            if self.fault is None and self.weight > 0:
                self.fault = self._check()
            tau = np.clip(self.kin.gravity(q), -GRAV_MAX, GRAV_MAX)
            if self.int_on and self.weight >= 1.0:
                self.I[UPPER] = np.clip(self.I[UPPER] + KI * dt * (self.q_des[UPPER] - q[UPPER]), -I_MAX, I_MAX)
            for i in UPPER:
                mc = self._cmd.motor_cmd[i]
                mc.q = float(self.q_des[i] + self.I[i]); mc.dq = 0.0
                mc.kp = float(KP[i]); mc.kd = float(KD[i]); mc.tau = float(tau[i])
            self._cmd.motor_cmd[29].q = float(self.weight)
            self._cmd.crc = self._crc.Crc(self._cmd)
            self._pub.Write(self._cmd)
            nxt += dt
            time.sleep(max(0.0, nxt - time.monotonic()))

    def engage(self, seconds=2.5):
        self.q_des = self.q.copy(); self.I[:] = 0; self.rp0 = self.roll_pitch_deg(); self.fault = None
        for k in range(1, 101):
            self.weight = k / 100; time.sleep(seconds / 100)
        self.int_on = True

    def disengage(self, seconds=2.5):
        self.int_on = False
        w0 = self.weight
        # Once handback starts, never interrupt its fade by shutting down the
        # publisher with a nonzero weight. Don't restart any arm trajectory.
        k = 99
        while k >= -1:
            try:
                if k >= 0:
                    self.weight = w0 * k / 100
                    time.sleep(seconds / 100)
                else:
                    time.sleep(.2)  # publish zero for several cycles
                k -= 1
            except KeyboardInterrupt:
                log("  Ctrl-C 수신 · 진행 중인 팔 제어 반납을 마친 뒤 종료합니다")

    def close(self):
        self._stop = True


# ============================================================================= Revo2 hands
@contextmanager
def live_session():
    """Exclude duplicate launches before either DDS or the hand ports are opened."""
    folder = os.path.join(HERE, "logs")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, ".live.lock"), "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0)
            pid = lock.read().strip() or "확인 중"
            raise Abort(f"이미 실행 중인 bottle_to_tray (PID {pid}). 기존 터미널을 확인해 주세요.") from None
        lock.truncate(0)
        lock.write(str(os.getpid()))
        lock.flush()
        yield


def port_owner(path):
    """Best-effort diagnostics only. Never signal a controller or break its lock."""
    try:
        result = subprocess.run(["fuser", path], capture_output=True, text=True, timeout=1)
        pids = [p for p in result.stdout.split() if p.isdigit()]
        if pids:
            return "점유 PID " + ", ".join(pids)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "점유 PID 미확인"


class Hands:
    def __init__(self, live):
        self.live = live; self.dev = {}; self.cmd = {}; self.squeezing = set()
        if not live:
            return
        from bc_stark_sdk import main_mod as lib
        self.lib = lib
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        try:
            for side, (port, sid) in HAND_PORT.items():
                self.dev[side] = (self._call(lambda p=port, s=sid, sd=side: self._open(p, s, sd), 40.0), sid)
                self.cmd[side] = self.get(side)
                log(f"Revo2 {side}: 현재 위치 {self.cmd[side].astype(int).tolist()}")
        except (Exception, KeyboardInterrupt) as e:
            self.stop()  # e.g. left busy after right was already opened
            if isinstance(e, (Abort, KeyboardInterrupt)):
                raise
            raise Abort(f"Revo2 {side} 연결 실패 ({os.path.realpath(port)}): {e}") from e

    def _call(self, make, timeout=3.0):
        async def run():
            r = make()
            return await r if hasattr(r, "__await__") else r
        future = asyncio.run_coroutine_threadsafe(run(), self.loop)
        try:
            return future.result(timeout)
        except (TimeoutError, KeyboardInterrupt):
            future.cancel()
            raise

    async def _connect(self, port, side):
        path = os.path.realpath(port)
        for attempt in range(7):
            try:
                client = await self.lib.modbus_open(port, self.lib.Baudrate.Baud460800)
            except (RuntimeError, OSError) as e:
                if "exclusive lock" not in str(e).lower():
                    raise
                if attempt == 6:
                    raise Abort(f"Revo2 {side} 포트 {path} 잠금 지속 ({port_owner(path)}). "
                                "다른 손 제어 프로그램을 확인해 주세요.") from e
                if attempt == 0:
                    log(f"  Revo2 {side} 포트 {path} 사용 중. 0.5초 간격으로 최대 3초간 재시도")
                await asyncio.sleep(0.5)
                continue
            if attempt:
                log(f"  Revo2 {side} 포트 {path} 연결 복구")
            return client

    async def _close_client(self, client):
        result = self.lib.modbus_close(client)
        if hasattr(result, "__await__"):
            await result

    async def _open(self, port, sid, side, wait=25.0):
        lib = self.lib; t_end = self.loop.time() + wait
        while True:
            client = await self._connect(port, side)
            try:
                info = await asyncio.wait_for(client.get_device_info(sid), 3.0)
                break
            except asyncio.CancelledError:
                await self._close_client(client)
                raise
            except Exception as e:  # noqa: BLE001
                await self._close_client(client)
                if self.loop.time() > t_end:
                    raise RuntimeError(f"Revo2 {side} (0x{sid:02X}, {port}) 응답 없음: {e}")
                await asyncio.sleep(1.5)
        try:
            if side not in str(info.hand_type).lower():
                raise RuntimeError(f"{port}: {side} 손이 아님 ({info.description})")
            await client.set_finger_unit_mode(sid, lib.FingerUnitMode.Normalized)
        except (Exception, asyncio.CancelledError):
            await self._close_client(client)
            raise
        return client

    def set(self, side, pos, speed=500):
        pos = np.clip(np.asarray(pos, float), 0, 1000)
        self.cmd[side] = pos
        if self.live:
            c, sid = self.dev[side]
            self._call(lambda: c.set_finger_positions_and_speeds(sid, [int(v) for v in pos], [int(speed)] * 6))
            self.squeezing.discard(side)                            # a position command ends the current squeeze

    def get(self, side, *, timeout=3.0):
        if not self.live:
            return np.asarray(self.cmd.get(side, np.zeros(6)), float)
        c, sid = self.dev[side]
        return np.asarray(list(self._call(lambda: c.get_finger_positions(sid), timeout)), float)

    def shape(self, sides, pos, seconds=0.8):
        for s in sides:
            self.set(s, pos)
        time.sleep(seconds if self.live else 0)

    def close_fingers(self, sides, target, thumb_flex, lag=150, push=90, thumb_start=0):
        """Close the four fingers step by step; a finger that stops following is held just past where it stopped.
        Then flex the thumb the same way. Returns {side: (measured positions, number of fingers stopped by contact)}."""
        out = {}
        if not self.live:
            return {s: (np.zeros(6), 4) for s in sides}
        cmd = {s: self.get(s) for s in sides}
        for s in sides:
            cmd[s][0], cmd[s][1] = thumb_start, 1000
        fingers, thumb, speed = 14, 8, 400
        for joints, goal, steps in ((range(2, 6), target, fingers), ((0,), thumb_flex, thumb)):
            start = {s: cmd[s].copy() for s in sides}; frozen = {s: set() for s in sides}
            for k in range(1, steps + 1):
                for s in sides:
                    for j in joints:
                        if j not in frozen[s]:
                            cmd[s][j] = start[s][j] + (goal - start[s][j]) * k / steps
                    self.set(s, cmd[s], speed=speed)
                time.sleep(0.13)
                for s in sides:
                    meas = self.get(s)
                    for j in joints:
                        if j not in frozen[s] and cmd[s][j] - meas[j] > lag:
                            frozen[s].add(j); cmd[s][j] = meas[j] + push
                    if frozen[s]:
                        self.set(s, cmd[s], speed=speed)
            if joints != (0,):
                contact = {s: len(frozen[s]) for s in sides}
        time.sleep(0.3)
        for s in sides:
            out[s] = (self.get(s), contact[s])
        return out

    def status(self, side):
        """Motor positions (0..1000), currents (-1000..1000, + = closing), states."""
        if not self.live:
            return np.asarray(self.cmd.get(side, np.zeros(6)), float), np.zeros(6), ["Idle"] * 6
        c, sid = self.dev[side]
        st = self._call(lambda: c.get_motor_status(sid))
        return np.asarray(list(st.positions), float), np.asarray(list(st.currents), float), [str(x).split(".")[-1] for x in st.states]

    def touch(self, side):
        """Fingertip sensor readings, normal force [thumb, index, middle, ring, little], raw units. None if unreadable.
        12-19: on both hands these numbers did not change and the status words were invalid, so they are logged, not relied on."""
        if not self.live:
            return None
        c, sid = self.dev[side]
        try:
            return np.asarray([float(it.normal_force1) for it in self._call(lambda: c.get_touch_sensor_status(sid))][:5])
        except Exception:  # noqa: BLE001
            return None

    def squeeze(self, side, joints, current):
        """Keep pressing these motors (0 = thumb flex, 2..5 = index..little) shut with a fixed motor current.
        A position target only pushes until the motor's stall protection; a current keeps the grip force up.
        Returns the positions after the squeeze has settled."""
        if not self.live:
            return self.get(side)
        c, sid = self.dev[side]; L = self.lib
        fid = {0: L.FingerId.Thumb, 2: L.FingerId.Index, 3: L.FingerId.Middle, 4: L.FingerId.Ring, 5: L.FingerId.Pinky}
        p0 = self.get(side)
        try:
            self.squeezing.add(side)
            for j in joints:
                self._call(lambda j=j: c.set_finger_current(sid, fid[j], int(np.clip(current, 0, 1000))))
            time.sleep(0.7)
            p1 = self.get(side)
            if any(p1[j] < p0[j] - 60 for j in joints):
                raise RuntimeError(f"손가락이 열림 {p0.astype(int).tolist()} -> {p1.astype(int).tolist()}")
        except Exception as e:  # noqa: BLE001
            log(f"  ⚠ {side} 전류 제어로 쥐기 실패 ({e}) -> 위치 명령으로 세게 쥠")
            cmd = self.cmd[side].copy()
            for j in joints:
                cmd[j] = min(1000, p0[j] + 350)
            self.set(side, cmd, speed=600)
            time.sleep(0.7)
        return self.get(side)

    def grip_report(self, side, tag=""):
        pos, cur, st = self.status(side); tch = self.touch(side)
        log(f"  {tag}손가락 위치 {pos.astype(int).tolist()} 전류 {cur.astype(int).tolist()} 촉각 {None if tch is None else tch.astype(int).tolist()}")
        return pos, cur

    def stop(self):
        if self.live and not self.loop.is_closed():
            for side in list(self.squeezing):                       # never leave motors under a constant current when the program ends
                try:
                    self.set(side, np.clip(self.get(side) + [40, 0, 40, 40, 40, 40], 0, 1000))
                except Exception:  # noqa: BLE001
                    pass
            for c, _ in self.dev.values():
                try:
                    self._call(lambda c=c: self._close_client(c))
                except Exception:  # noqa: BLE001
                    pass
            self.dev.clear()
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=1.0)
            if not self.thread.is_alive():
                self.loop.close()


# ============================================================================= camera + perception
class Camera:
    def __init__(self, *, stereo=False):
        self.stereo = stereo
        self.pair = None
        self.pipe = self.rec = self.serial = None
        self.lock = threading.Lock()
        for attempt in range(3):
            try:
                self._open(color=not stereo)
                return
            except (RuntimeError, OSError) as e:
                self._close_pipe()
                if attempt == 2:
                    raise Abort(f"RealSense 시작 실패 ({e})") from e
                time.sleep(1.0)

    def _open(self, color):
        import pyrealsense2 as rs
        cfg = rs.config()
        if self.serial is not None:
            cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.infrared, 1, 1280, 720, rs.format.y8, 30)
        if getattr(self, "stereo", False):
            cfg.enable_stream(rs.stream.infrared, 2, 1280, 720, rs.format.y8, 30)
        if color:
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        # A USB reset invalidates the old stream. Re-enumerate the same device.
        self.pipe = rs.pipeline(rs.context())
        prof = self.pipe.start(cfg)
        device = prof.get_device()
        serial = device.get_info(rs.camera_info.serial_number)
        if self.serial is not None and self.serial != serial:
            raise RuntimeError("다른 RealSense 장치가 연결됨")
        self.serial = serial
        self.pipe.wait_for_frames(6000 if color else 2000)
        self.scale = device.first_depth_sensor().get_depth_scale()
        i = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.K = (i.fx, i.fy, i.ppx, i.ppy)
        if getattr(self, "stereo", False):
            depth = prof.get_stream(rs.stream.depth)
            right = prof.get_stream(rs.stream.infrared, 2)
            x = depth.get_extrinsics_to(right)
            r = right.as_video_stream_profile().get_intrinsics()
            if (not np.allclose(x.rotation, np.eye(3).ravel(), atol=1e-5)
                    or not np.allclose(x.translation[1:], 0, atol=1e-5)
                    or not -.15 < x.translation[0] < -.01
                    or not np.allclose(self.K, (r.fx, r.fy, r.ppx, r.ppy), atol=.01)):
                raise RuntimeError("오른쪽 적외선 영상과 깊이 영상의 정렬 보정값 확인 실패")
            self.fx_baseline = -i.fx * x.translation[0]
        for _ in range(25):
            self.pipe.wait_for_frames(1000)
        uu, vv = np.meshgrid(np.arange(1280, dtype=np.float32), np.arange(720, dtype=np.float32))
        self.rx = (uu - i.ppx) / i.fx; self.ry = (vv - i.ppy) / i.fy

    def _close_pipe(self):
        pipe, self.pipe = self.pipe, None
        if pipe is not None:
            try:
                pipe.stop()
            except (RuntimeError, OSError):
                pass  # the USB device may already be gone

    def _record_one(self):
        if self.pipe is None:
            return
        fr = self.pipe.poll_for_frames()
        if not fr:
            return
        cf = fr.get_color_frame()
        if cf:
            img = np.asarray(cf.get_data()).copy()
        else:
            ir = np.asarray(fr.get_infrared_frame(1).get_data())
            img = cv2.cvtColor(cv2.resize(ir, (640, 480)), cv2.COLOR_GRAY2BGR)
        cv2.putText(img, time.strftime("%H:%M:%S"), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        self.rec.write(img)
        return True

    def start_recording(self, path, fps=5.0):
        """Record colour or IR without waiting for a frame under the measurement lock."""
        self._rec_stop = False
        self.rec = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 480), True)

        def run():
            last = time.monotonic()
            warned = False
            while not self._rec_stop:
                t = time.monotonic()
                if self.lock.acquire(blocking=False):
                    try:
                        if self._record_one():
                            last = t
                            warned = False
                        elif not warned and t - last > 2.0:
                            log("  ⚠ RealSense 녹화 프레임 수신 지연")
                            warned = True
                    except Exception as e:  # recording is optional, only grab() may restart the stream
                        if not warned:
                            log(f"  ⚠ RealSense 녹화 중단 ({e})")
                            warned = True
                    finally:
                        self.lock.release()
                time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - t)))
        self._rec_thr = threading.Thread(target=run, daemon=True); self._rec_thr.start()

    def grab(self, n=5):
        with self.lock:
            if self.pipe is None:
                raise Abort("RealSense 연결 없음")
            # Discard a partial batch on any failure. Never mix pre/post-reset depth.
            for attempt in range(2):
                try:
                    return self._grab(n)
                except (RuntimeError, OSError) as e:
                    if attempt == 0:
                        log(f"  ⚠ RealSense 프레임 수신 실패 ({e}) -> 새 프레임 재시도")
            log("  ⚠ RealSense 재연결 시도 (깊이 + 적외선)")
            self._close_pipe()
            try:
                self._open(color=False)
                batch = self._grab(n)
            except (RuntimeError, OSError) as e:
                self._close_pipe()
                raise Abort(f"RealSense 재연결 실패 ({e}). 새 측정 없이 진행할 수 없음") from e
            log("  RealSense 재연결 완료. 새 깊이 및 적외선 영상 수신")
            return batch

    def _pair_ir(self, frames, depth, z, left):
        self.pair = None
        if getattr(self, "stereo", False):
            right = frames.get_infrared_frame(2)
            # The depth and IR counters can start one frame apart even on
            # identical exposures. Compare capture time in the same clock.
            if any(not f or f.get_frame_timestamp_domain() != depth.get_frame_timestamp_domain()
                   or not abs(f.get_timestamp()-depth.get_timestamp()) <= 1.
                   for f in (right, frames.get_infrared_frame(1))):
                raise RuntimeError("좌우 적외선과 깊이 프레임 동기화 실패")
            self.pair = (left, np.asarray(right.get_data()).copy(), z)
        return z, left

    def _grab(self, n=5):
        for _ in range(4):
            self.pipe.wait_for_frames(1500)
        ds = []
        for _ in range(n):
            fr = self.pipe.wait_for_frames(1500)
            depth = fr.get_depth_frame()
            if not depth:
                raise RuntimeError("깊이 프레임 없음")
            ds.append(np.asarray(depth.get_data()).astype(np.float32))
        infrared = fr.get_infrared_frame(1)
        if not infrared:
            raise RuntimeError("적외선 프레임 없음")
        ir = np.asarray(infrared.get_data()).copy()
        d = np.stack(ds); d[d == 0] = np.nan
        # Preserve missing pixels as NaN, including where all five frames have no depth.
        missing = np.isnan(d).all(axis=0)
        d[0, missing] = 0
        z = np.nanmedian(d, 0) * self.scale
        z[missing] = np.nan
        return self._pair_ir(fr, depth, z, ir)

    def motion_frame(self):
        """One fresh half-resolution depth/IR pair. Never restart a moving stream."""
        with self.lock:
            if self.pipe is None:
                raise Abort("상승 중 RealSense 연결 없음")
            try:
                frames = self.pipe.poll_for_frames()
                # After a pause, discard the frame that was already in the queue.
                now = time.monotonic()
                if not frames or now - getattr(self, "_motion_at", -np.inf) > .20:
                    frames = self.pipe.wait_for_frames(120)
                depth, ir = frames.get_depth_frame(), frames.get_infrared_frame(1)
                if not depth or not ir:
                    raise Abort("상승 중 깊이 또는 적외선 영상 없음")
                number = depth.get_frame_number()
                if number == getattr(self, "_motion_frame", None):
                    raise Abort("상승 중 이전 깊이 영상이 반복됨")
                self._motion_frame, self._motion_at = number, time.monotonic()
                z = np.asarray(depth.get_data())[::2, ::2].astype(np.float32) * self.scale
                z[z == 0] = np.nan
                return self._pair_ir(frames, depth, z, np.asarray(ir.get_data())[::2, ::2].copy())
            except Abort:
                raise
            except (RuntimeError, OSError) as e:
                raise Abort(f"상승 중 새 카메라 영상 수신 실패 ({e})") from e

    def stop(self):
        if self.rec is not None:
            self._rec_stop = True; self._rec_thr.join(timeout=2.0); self.rec.release(); self.rec = None
        with self.lock:
            self._close_pipe()


class Vision:
    def __init__(self, cam, kin, rb, outdir):
        self.cam, self.kin, self.rb, self.out = cam, kin, rb, outdir
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5))
        self.n = 0

    def cloud(self, survey=False):
        """Depth image -> points in L, levelled on the table plane. Returns PL(H,W,3), h(H,W) above table, info."""
        z, ir = self.cam.grab()
        q = self.rb.q.copy()  # the camera may have reconnected during grab()
        pc, Rc = self.kin.camera(q)
        P = np.stack((self.cam.rx * z, self.cam.ry * z, z), -1)
        Pw = P @ Rc.T.astype(np.float32) + pc.astype(np.float32)
        valid = np.isfinite(z) & (z > 0.25) & (z < 1.6)
        up = self.kin.RLW.T @ np.array([0, 0, 1.0])
        sub = Pw[::4, ::4][valid[::4, ::4]]
        xmax = 0.78 if survey else 0.62
        cand = sub[(sub[:, 0] > 0.15) & (sub[:, 0] < xmax) & (np.abs(sub[:, 1]) < 0.5) & (sub[:, 2] > 0.5) & (sub[:, 2] < 0.95)]
        if len(cand) < 2000:
            raise Abort("책상 면이 보이지 않음")
        rng = np.random.default_rng(0); best = (0, None, None)
        for _ in range(250):
            a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
            nrm = np.cross(b - a, c - a); l = np.linalg.norm(nrm)
            if l < 1e-6:
                continue
            nrm = nrm / l * np.sign(nrm @ up)
            if nrm @ up < (0.990 if survey else 0.96):
                continue
            cnt = int((np.abs(cand @ nrm - a @ nrm) < 0.005).sum())
            if cnt > best[0]:
                best = (cnt, nrm, a @ nrm)
        if best[1] is None:
            raise Abort("책상 평면 추정 실패")
        inl = cand[np.abs(cand @ best[1] - best[2]) < 0.006]
        _, _, vt = np.linalg.svd(np.cov((inl - inl.mean(0)).T))
        nrm = vt[2] * np.sign(vt[2] @ up)
        Rcorr = rot_between(nrm, up)                       # camera mounting error: make the table level
        M = (self.kin.RLW @ Rcorr).astype(np.float32)
        self.camera_level = Rc.T @ Rcorr @ Rc  # keep the table calibration when the lifted tray dominates the image
        PL = (Pw - pc.astype(np.float32)) @ M.T + (self.kin.RLW @ pc).astype(np.float32)
        zt = float(np.median(((inl - pc) @ Rcorr.T + pc) @ self.kin.RLW[2]))
        h = PL[..., 2] - zt
        h[~valid] = np.nan
        info = dict(zt=zt, tilt_deg=float(np.degrees(np.arccos(np.clip(nrm @ up, -1, 1)))), cam_xy=(self.kin.RLW @ pc)[:2], q=q)
        return PL, h, ir, info

    def tray_surface(self, centre):
        z, ir = self.cam.grab()
        return self._surface(centre, z, ir, 1)

    def motion_surface(self, centre):
        z, ir = self.cam.motion_frame()
        return self._surface(centre, z, ir, 2)

    def _level_points(self, z, stride):
        pc, Rc = self.kin.camera(self.rb.q.copy())
        P = np.stack((self.cam.rx[::stride, ::stride]*z, self.cam.ry[::stride, ::stride]*z, z), -1)
        # Match cloud() and the IK targets. Rotating just the measurement by
        # another 1.5 degrees shifts its z by 12 mm at a reach of 46 cm.
        level = self.kin.RLW
        return P @ (level @ Rc @ self.camera_level).T.astype(np.float32) + (level @ pc).astype(np.float32)

    def grasp_caps(self, S):
        """Only the top slice of the posts, so fingers below cannot merge with a cap."""
        z, _ = self.cam.grab()
        PL = self._level_points(z, 1)
        h = PL[..., 2] - S["zt"]
        prior = [S["handles"][s]["cap"] for s in ARM]
        top = np.mean([S["handles"][s]["h_top"] for s in ARM])
        pair = self.caps(PL, np.where(np.abs(h-top) <= .010, h, np.nan), [], prior=prior)
        if len(pair) != 2:
            return None
        return np.array([np.r_[cap["c"], cap["h_top"]] for cap in pair])

    def _surface(self, centre, z, ir, stride):
        PL = self._level_points(z, stride)
        up = self.kin.RLW @ self.rb.up_W()
        step = 2 // stride
        height, downhill = tray_lift.surface(PL[::step, ::step], centre, up)
        tags = self.tags(PL, PL[..., 2] - height, ir, stride=stride)
        self.payload = tags[0]["p"][:2].copy() if 0 in tags else None
        tag = tags.get(1)
        return height, downhill, None if tag is None else tag["p"][:2]

    def tags(self, PL, h, ir, stride=1):
        cs, ids, _ = self.det.detectMarkers(ir)
        out = {}
        for c, i in zip(cs, np.asarray(ids).ravel() if ids is not None else ()):
            i = int(i); c = c[0]
            side = float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))
            if i not in (0, 1) or side * stride < 22:
                continue
            mask = np.zeros(ir.shape, np.uint8); cv2.fillConvexPoly(mask, c.astype(np.int32), 1)
            sel = (mask > 0) & np.isfinite(h)
            if sel.sum() * stride**2 < 30:
                continue
            p = np.median(PL[sel], 0); hh = float(np.median(h[sel]))
            if (i == 0 and not 0.04 < hh < 0.35) or (i == 1 and not -0.02 < hh < 0.04):
                continue
            if i not in out or side > out[i]["side"]:
                out[i] = dict(p=p, h=hh, side=side, uv=c.mean(0))
        pair = getattr(self.cam, "pair", None)
        if 1 not in out and pair is not None and pair[0] is ir:
            tag = self.right_tray_tag(PL, h, pair[1], pair[2], stride)
            if tag is not None:
                out[1] = tag
        return out

    def right_tray_tag(self, PL, h, right, z, stride):
        """Project depth samples onto the rectified right IR image of this same exposure."""
        corners, ids, _ = self.det.detectMarkers(right)
        if ids is None or np.count_nonzero(ids == 1) != 1:
            return None
        c = corners[np.flatnonzero(ids.ravel() == 1)[0]][0]
        side = np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1).mean()
        if side < 22:
            return None
        x, y, w, height = cv2.boundingRect(c)
        rows, cols = np.nonzero(np.isfinite(h[y//stride:(y+height)//stride+1])
                                & (z[y//stride:(y+height)//stride+1] > .25)
                                & (z[y//stride:(y+height)//stride+1] < 1.6))
        rows += y//stride
        u = cols*stride - self.cam.fx_baseline/z[rows, cols]
        pixels = np.column_stack((u, rows*stride))
        # Only measured depth within the actual decoded polygon is eligible.
        mask = np.zeros((height, w), np.uint8)
        cv2.fillConvexPoly(mask, (c-[x,y]).astype(np.int32), 1)
        a = np.rint(u).astype(int)-x
        b = rows*stride-y
        ok = (a >= 0) & (a < w) & (b >= 0) & (b < height)
        ok[ok] = mask[b[ok], a[ok]] > 0
        if ok.sum()*stride**2 < .6*cv2.contourArea(c):
            return None
        if np.linalg.norm(np.median(pixels[ok], axis=0)-c.mean(0)) > .10*side:
            return None
        r, col = rows[ok], cols[ok]
        hh = float(np.median(h[r,col]))
        p = np.median(PL[r,col], axis=0)
        if not -.02 < hh < .04 or not np.isfinite(p).all():
            return None
        return dict(p=p, h=hh, side=side/stride, uv=np.array([np.median(col), np.median(r)]), ir=2)

    def caps(self, PL, h, exclude, prior=None, partial=False):
        """Handle top discs: clusters 9..25 cm above the table. Returns list of dict(c=xy, h_top) sorted left, right."""
        # Before walking, one cap may be beyond x=60 cm or y=42 cm. Keep the
        # close-range search unchanged when tracking known handles near the hands.
        xmax, ymax = (0.78, 0.58) if prior is None else (0.60, 0.42)
        res, x0, y0 = 0.004, 0.2, -ymax
        sel = np.isfinite(h) & (h > 0.09) & (h < 0.25) & (PL[..., 0] > x0) & (PL[..., 0] < xmax) & (np.abs(PL[..., 1]) < ymax)
        pts = PL[sel]; hp = h[sel]
        for ex in exclude:                                          # (centre, radius[, only below this height])
            c, r = ex[0], ex[1]
            drop = np.linalg.norm(pts[:, :2] - c, axis=1) <= r
            if len(ex) > 2:
                drop &= hp < ex[2]
            pts, hp = pts[~drop], hp[~drop]
        if len(pts) < 100:
            return []
        ix = ((pts[:, 0] - x0) / res).astype(int); iy = ((pts[:, 1] - y0) / res).astype(int)
        shape = np.ceil([(xmax - x0) / res, (ymax - y0) / res]).astype(int) + 1
        grid = np.zeros(shape, np.int32); np.add.at(grid, (ix, iy), 1)
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats((grid >= 2).astype(np.uint8), connectivity=8)
        found = []
        for k in range(1, nlab):
            if not 40 <= stats[k, cv2.CC_STAT_AREA] <= 700:
                continue
            mask = lab[ix, iy] == k
            p = pts[mask]
            if prior is None and not 0.110 <= np.percentile(hp[mask], 90) <= 0.150:
                continue
            ztop = np.percentile(p[:, 2], 90); top = p[p[:, 2] > ztop - 0.008]
            if np.ptp(top[:, 0]) > 0.10 or np.ptp(top[:, 1]) > 0.10:
                continue
            found.append(dict(c=top[:, :2].mean(0), h_top=float(ztop), n=len(p)))
        if prior is not None:
            res_ = []
            for pr in prior:
                near = [f for f in found if np.linalg.norm(f["c"] - pr) < 0.07]
                if not near:
                    if not partial:
                        return []
                    res_.append(None)
                    continue
                res_.append(min(near, key=lambda f: np.linalg.norm(f["c"] - pr)))
            return res_
        # pair = the two posts of one tray: same height (12-20 01:02: a 23 cm shelf leg was paired with a 13 cm handle),
        # spacing near the known handle spacing
        best = None
        for a in range(len(found)):
            for b in range(a + 1, len(found)):
                delta = found[a]["c"] - found[b]["c"]
                sep = np.linalg.norm(delta); dh = abs(found[a]["h_top"] - found[b]["h_top"])
                if 0.27 < sep < 0.35 and dh < 0.02 and abs(delta[0]) < abs(delta[1]):
                    score = abs(sep - HANDLE_SEP) + 2 * dh
                    if best is None or score < best[0]:
                        best = (score, sorted((found[a], found[b]), key=lambda f: -f["c"][1]))
        return best[1] if best else []

    def scene(self):
        """Full scene measurement with both arms out of the way."""
        for attempt in range(3):
            S = self._scene_once()
            if "handles" in S:
                return S
            if attempt < 2:
                log(f"  손잡이 쌍 미검출 -> 제자리에서 다시 측정 ({attempt+1}/2)")
        return S

    def _scene_once(self):
        PL, h, ir, info = self.cloud(survey=True)
        zt = info["zt"]; S = dict(zt=zt, tilt_deg=info["tilt_deg"])
        tags = self.tags(PL, h, ir)
        ok = np.isfinite(h)
        tab = PL[ok & (np.abs(h) < 0.012) & (np.abs(PL[..., 1]) < 0.25)]
        S["edge_observed"] = len(tab) > 500
        S["x_edge"] = float(np.percentile(tab[:, 0], 1)) if len(tab) > 500 else 0.25
        excl = []
        if 0 in tags:
            lid = tags[0]["p"]; S["lid"] = lid; S["bottle_h"] = tags[0]["h"]
            u = lid[:2] - info["cam_xy"]; u /= np.linalg.norm(u); w = np.array([-u[1], u[0]])
            body = PL[ok & (h > 0.035) & (h < tags[0]["h"] - 0.035) & (np.linalg.norm(PL[..., :2] - lid[:2], axis=-1) < 0.06)]
            axis, half = lid[:2].copy(), 0.03
            if len(body) > 100:
                half = float(np.clip(lid[:2] @ u - np.percentile(body[:, :2] @ u, 10), 0.022, 0.042))
            S["bottle_axis"] = axis; S["bottle_half"] = half; S["bottle_off"] = axis - lid[:2]
            # bottle body: all heights; lid / tag disc: only up to just above the lid, so a handle right next to the
            # bottle (cap ~1 cm higher than the lid) is not cut away with it (12-20 01:02)
            excl.append((axis, half + 0.012))
            excl.append((lid[:2], 0.09, tags[0]["h"] + 0.007))
        if 1 in tags:
            S["tray_tag"] = tags[1]["p"]; S["tray_h"] = max(0.0, tags[1]["h"])
            if tags[1].get("ir") == 2:
                log("  오른쪽 적외선 카메라에서 트레이 태그 1 확인")
        caps = self.caps(PL, h, excl)
        if len(caps) == 2:
            S["handles"] = {}
            for name, cap in zip(("left", "right"), caps):
                c = cap["c"]; h_top = cap["h_top"] - zt
                r_ = np.linalg.norm(PL[..., :2] - c, axis=-1)
                near = h[ok & (r_ < 0.06) & (h > 0.015) & (h < h_top - 0.04)]
                hist, edges = np.histogram(near, bins=np.arange(0.015, max(0.03, h_top - 0.03), 0.004))
                h_puck = float(edges[np.argmax(hist)] + 0.004) if len(near) > 50 and len(hist) else 0.046
                post = PL[ok & (r_ < 0.05) & (h > h_puck + 0.02) & (h < h_top - 0.025)]
                u = c - info["cam_xy"]; u /= np.linalg.norm(u); w = np.array([-u[1], u[0]])
                axis = c - 0.010 * u
                if len(post) > 80:
                    axis = (np.percentile(post[:, :2] @ u, 10) + R_POST) * u + np.median(post[:, :2] @ w) * w
                    if np.linalg.norm(axis - c) > 0.03:
                        axis = c - 0.010 * u
                S["handles"][name] = dict(axis=axis, cap=c, h_top=float(h_top), h_puck=h_puck)
            L, R = S["handles"]["left"]["axis"], S["handles"]["right"]["axis"]
            d = L - R; fwd = np.array([d[1], -d[0]]) / np.linalg.norm(d)
            S["tray_centre"] = (L + R) / 2 + TRAY_CENTRE_AHEAD * fwd
            S["handle_sep"] = float(np.linalg.norm(d))
        self._save(ir, h, tags, S)
        if "handles" not in S:
            log(f"  손잡이 검출 실패 (책상 {zt:.3f} m, 기울기 보정 {info['tilt_deg']:.1f} deg, raw_{self.n:02d}.npz)")
            self._save_raw(self.n, PL, h, info["q"])
        return S

    def relocate(self, S, want):
        """Fast re-measurement with a hand near the scene: returns shifts (xy) of the lid tag / handle caps."""
        PL, h, ir, info = self.cloud()
        out = dict(PL=PL, h=h, info=info, dz=info["zt"] - S["zt"])
        if "bottle" in want:
            tags = self.tags(PL, h, ir)
            out["bottle"] = (tags[0]["p"][:2] - S["lid"][:2]) if 0 in tags else None
        if "handles" in want:
            prior = [S["handles"]["left"]["cap"], S["handles"]["right"]["cap"]]
            caps = self.caps(PL, h, [], prior=prior)
            out["handles"] = [c["c"] - p for c, p in zip(caps, prior)] if len(caps) == 2 else None
        self._save(ir, h, {}, None)
        threading.Thread(target=self._save_raw, args=(self.n, PL, h, info["q"]), daemon=True).start()
        return out

    def _save_raw(self, k, PL, h, q):
        try:
            np.savez_compressed(os.path.join(self.out, f"raw_{k:02d}.npz"), PL=PL.astype(np.float16), h=h.astype(np.float16), q=q)
        except Exception as e:  # noqa: BLE001
            log("원본 저장 실패:", e)

    def place_error(self, S):
        """Bottle held above the tray: (tray centre - bottle axis) in xy, both measured in the same picture, so that
        arm model errors, the robot swaying on its feet and the bottle sitting differently in the hand all cancel."""
        PL, h, ir, info = self.cloud()
        self._save(ir, h, {}, None)
        threading.Thread(target=self._save_raw, args=(self.n, PL, h, info["q"]), daemon=True).start()
        tags = self.tags(PL, h, ir)
        if 0 not in tags:
            return None, "병 뚜껑 태그가 안 보임"
        bottle = tags[0]["p"][:2] + S["bottle_off"]
        ref, cur, names = [], [], []
        if 1 in tags and S.get("tray_tag") is not None:
            ref.append(np.asarray(S["tray_tag"])[:2]); cur.append(tags[1]["p"][:2]); names.append("태그")
        prior = [S["handles"]["left"]["cap"], S["handles"]["right"]["cap"]]
        for nm, pr, c in zip(("왼손잡이", "오른손잡이"), prior, self.caps(PL, h, [(bottle, 0.11)], prior=prior, partial=True) or [None, None]):
            if c is not None:
                ref.append(np.asarray(pr)); cur.append(c["c"]); names.append(nm)
        if not ref:
            return None, "트레이 기준점(태그/손잡이)이 안 보임"
        ref, cur = np.array(ref, float), np.array(cur, float)
        Rm = np.eye(2)
        if len(ref) >= 2:                                           # rigid fit: the robot may have turned a little on its feet
            A = (cur - cur.mean(0)).T @ (ref - ref.mean(0))
            U, _, Vt = np.linalg.svd(A); Rm = U @ np.diag([1, np.linalg.det(U @ Vt)]) @ Vt
        centre = Rm @ (np.asarray(S.get("place_target", S["tray_centre"])) - ref.mean(0)) + cur.mean(0)
        return centre - bottle, "기준 " + "+".join(names)

    def measure_hand(self, side, PL, h, q, exclude, *, isolate=False):
        """Where the open hand really is, from the depth image: offset (L) of the real hand from the model."""
        p, R = self.kin.palm(side, q)
        f, n, t = R[:, 0], SIGN[side] * R[:, 1], R[:, 2]
        sel = np.isfinite(h) & (h > 0.025) & (np.linalg.norm(PL - (p + 0.03 * f).astype(np.float32), axis=-1) < 0.22)
        pixels = np.flatnonzero(sel)
        pts = PL[sel].astype(float)
        for c, r in exclude:
            outside = np.linalg.norm(pts[:, :2] - c, axis=1) > r
            pts, pixels = pts[outside], pixels[outside]
        rel = pts - p
        af, an, at = rel @ f, rel @ n, rel @ t
        keep = (np.abs(an) < 0.07) & (at > -0.08) & (at < 0.11) & (af > -0.10) & (af < 0.26)
        if isolate:
            # A basket beyond the fingers can overlap the hand in a 1-D
            # projection. Require an image component rooted at the knuckles.
            mask = np.zeros(h.shape, np.uint8)
            mask.flat[pixels[keep]] = 1
            # 1221_105610: the basket and right fingers share an image edge.
            # Separate discontinuous 3-D surfaces before labelling in 2-D.
            # Only inspect the hand ROI, leaving holes in the depth map empty.
            y, x = np.nonzero(mask)
            xyz = PL[y, x]
            connected = np.ones(len(x), dtype=bool)
            for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                yy = np.clip(y + dy, 0, h.shape[0] - 1)
                xx = np.clip(x + dx, 0, h.shape[1] - 1)
                connected &= (mask[yy, xx] != 0) & (np.linalg.norm(PL[yy, xx] - xyz, axis=1) < .005)
            mask[y[~connected], x[~connected]] = 0
            # A thin strip of bad depth can connect the fingertips to the
            # basket behind them (1221_101303 raw_05). Remove it before labelling.
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            _, labels = cv2.connectedComponents(mask, connectivity=8)
            ids = labels.ravel()[pixels]
            root = (ids > 0) & (af > -.010) & (af < .040) & (an > -.060) & (an < .010) & (np.abs(at) < .050)
            counts = np.bincount(ids[root], minlength=2)
            best = int(np.argmax(counts))
            if counts[best] < 80 or counts[best] < .65 * counts.sum():
                return None, "손가락 뿌리와 연결된 영역 불명확"
            keep &= ids == best
        af, an, at = af[keep], an[keep], at[keep]
        if len(af) < 150:
            return None, f"점 {len(af)}개 (손이 화면에 없음)"
        # The hand is one unbroken blob along the finger direction. Walk forward from the palm until it ends, so that
        # things standing beyond the fingertips (a basket 8 cm behind the hand on 12-19) are not taken for the fingers.
        cnt, edges = np.histogram(af, bins=np.arange(-0.10, 0.2601, 0.005))
        i0 = 20                                                     # bin starting at af = 0
        thr = max(4.0, 0.04 * float(np.median(cnt[i0 - 8:i0 + 4])))
        if isolate:
            # Require density relative to the visible finger bases too. The
            # wrist bins can be empty, making a few stray pixels look continuous.
            thr = max(thr, .06 * float(np.median(cnt[i0:i0+8])))
            # With the wrist hidden by the thumb the first finger pixels
            # may be a few mm forward of the palm origin.
            seed = np.flatnonzero(cnt[i0:i0+5] >= thr)
            if not len(seed):
                return None, "손가락 시작점 불명확"
            i0 += int(seed[0])
        if cnt[i0 - 3:i0 + 1].max() < thr:
            return None, "모델이 예상한 자리에 손이 안 보임"
        i = i0
        while i < len(cnt) - 1 and not (cnt[i] < thr and cnt[i + 1] < thr):
            i += 1
        m = af < edges[i]
        if not m.any():
            return None, "손가락 영역 불명확"
        fmax = float(np.percentile(af[m], 99))
        tipc = m & (af > fmax - 0.035)
        mid = m & (af > fmax - 0.070) & (af < fmax - 0.025)         # middle of the fingers: the part that meets the object
        if tipc.sum() < 40 or mid.sum() < 40:
            return None, f"손가락 점 부족 ({int(tipc.sum())}/{int(mid.sum())})"
        # the camera looks at the palm side from above: the palm-side face of the fingers is the far end of the spread along the normal
        e = np.array([np.percentile(an[mid], 88), np.percentile(at[tipc], 95) - (INDEX_TOP - 0.003), fmax - (TIP_F - 0.004)])
        if not np.isfinite(e).all() or np.max(np.abs(e)) > 0.06:
            return None, f"측정값 비정상 n,t,f={np.round(e * 1000).tolist()} mm"
        return e[0] * n + e[1] * t + e[2] * f, f"손바닥법선 {e[0]*1000:+.0f} / 위 {e[1]*1000:+.0f} / 손가락방향 {e[2]*1000:+.0f} mm"

    def _save(self, ir, h, tags, S):
        try:
            self.n += 1
            img = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
            for i, t in tags.items():
                cv2.circle(img, tuple(int(v) for v in t["uv"]), 10, (0, 255, 0), 2)
                cv2.putText(img, f"tag{i}", (int(t["uv"][0]) + 12, int(t["uv"][1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(self.out, f"view_{self.n:02d}.jpg"), img)
            hm = np.clip((np.nan_to_num(h, nan=-0.05) + 0.05) / 0.30 * 255, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(self.out, f"height_{self.n:02d}.png"), cv2.applyColorMap(hm, cv2.COLORMAP_JET))
            if S is not None:
                json.dump(S, open(os.path.join(self.out, f"scene_{self.n:02d}.json"), "w"), indent=1,
                          default=lambda o: np.round(np.asarray(o), 4).tolist())
        except Exception as e:  # noqa: BLE001
            log("기록 저장 실패:", e)


# ============================================================================= task
@dataclass
class ReturnPlan:
    moves: list
    ready: np.ndarray
    name: str
    handle_gap: float
    body_gap: float


class Task:
    def __init__(self, args):
        self.a = args; self.live = not args.plan
        self.out = os.path.join(HERE, "logs", time.strftime("%m%d_%H%M%S")); os.makedirs(self.out, exist_ok=True)
        global LOGF
        LOGF = open(os.path.join(self.out, "run.log"), "a")
        log("실행 옵션:", " ".join(sys.argv[1:]) or "(없음)")
        self.kin = Kin()
        self.st_guard = None
        self.st_field = None
        active = getattr(args, "st_wbc", False)
        if self.from_grasp and self.live:
            try:
                from wbc_shadow.guard import Guard
                self.st_guard = Guard(field=True) if active else Guard()
                if self.st_guard.joints.tolist() != [self.kin.m.joint(i).name for i in range(29)]:
                    self.st_guard.close()
                    raise ValueError("WBC 관절 순서 불일치")
            except Exception as exc:
                builder = "build_field.sh" if active else "build.sh"
                raise Abort(f"책상 인계 WBC 검사 초기화 실패 ({exc}) · wbc_shadow/{builder} 확인") from exc
            log("  정지 WBC 실기 모듈 · 자동 손 개방과 보행 금지" if active else "  책상 인계 WBC 검사 사용 · 자세와 발목 지지 추정 전용")
        checked_start = getattr(args, "keep_grip", False) or self.from_grasp
        self.rb = Robot(args.iface, self.kin, self.live, defer_commands=checked_start, **({"field": True} if active else {}))
        time.sleep(0.3)
        self.ensure_fsm(args.fsm)
        self.kin.set_up(self.rb.up_W())
        try:
            self.hands = Hands(self.live)
        except (Abort, KeyboardInterrupt):
            self.rb.close()
            raise
        try:
            if self.from_grasp and self.live:
                # At connection only, cmd still contains the initial get_finger_positions reads.
                self.check_start_hands(initial=self.hands.cmd)
            self.cam = Camera(stereo=checked_start)
        except (Abort, KeyboardInterrupt):
            self.rb.close()
            self.hands.stop()
            raise
        self.vis = Vision(self.cam, self.kin, self.rb, self.out)
        if self.live:
            self.cam.start_recording(os.path.join(self.out, "run.avi"))
        self.home = self.rb.q.copy()
        self.bias = {"left": default_bias("left", 0, HANDLE_PITCH), "right": default_bias("right", BOTTLE_YAW, BOTTLE_PITCH)}
        # the same offset in the hand's own axes (palm normal, thumb side, fingers): follows the hand when it turns
        self.bias_h = {s: np.array(HAND_BIAS0, float) for s in ("left", "right")}
        self.rest = {}; self.raise_path = {}; self.raised = []
        self.holding = False; self.gripping_handles = False; self.engaged = False
        self.tray_airborne = False
        self.returning_right = False
        self.recovering = False; self.pick = None; self.place_yaw = PLACE_YAW; self.place_out = None; self.place_rest = None; self.place_waist = 0.0; self.grip0 = np.zeros(6); self.touch_alive = False; self.walked = False

    # ------------------------------------------------------------------ helpers
    def ensure_fsm(self, target):
        """Put the robot in the locomotion mode this script was written for (default FSM 501, walk mode for the 3-DoF waist) before anything else."""
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        c = LocoClient(); c.SetTimeout(5.0); c.Init()
        self.loco = c

        def read():
            try:
                code, data = c.GetFsmId()
                return int(data) if code == 0 and data is not None else -1
            except Exception as e:  # noqa: BLE001
                log("FSM 조회 실패:", e)
                return -1
        cur = read()
        log(f"로봇 모드 FSM {cur}")
        if (getattr(self.a, "keep_grip", False) or self.from_grasp) and cur != 501:
            if not self.live:
                log("  계획 모드 · 현재 기립 모드 501 미확인, 실기 인수 불가 (자동 전환 안 함)")
                return
            self.rb.close()
            raise Abort(f"이 모드는 기립 모드 501에서만 가능 (현재 {cur}) · 자동 전환 안 함")
        if cur == target or target <= 0:
            return
        if not self.live:
            log(f"  (실기 실행 시 FSM {target}으로 전환합니다)")
            return
        if cur in (0, 1, 2, 3, -1):
            self.rb.close()
            raise SystemExit(f"⛔ 로봇이 서 있는 모드가 아닙니다 (FSM {cur}). 먼저 세운 뒤 다시 실행하세요.")
        log(f"⚠ 3초 뒤 FSM {cur} -> {target} 으로 전환합니다. 전환 순간 발을 세게 구를 수 있습니다. 로봇을 잡을 준비! (Ctrl-C = 취소)")
        time.sleep(3.0)
        code = c.SetFsmId(target)
        t_end = time.monotonic() + 8.0
        while read() != target:
            if time.monotonic() > t_end:
                self.rb.close()
                raise SystemExit(f"⛔ FSM {target} 전환 실패 (응답 코드 {code}, 현재 {read()}). 리모컨으로 직접 바꿔 주세요.")
            time.sleep(0.5)
        log(f"  FSM {target} 전환됨. 자세가 안정될 때까지 대기...")
        quiet = 0; t_end = time.monotonic() + 15.0
        while quiet < 20:                                  # 2 s without leg motion
            quiet = quiet + 1 if np.max(np.abs(self.rb.dq[:12])) < 0.3 else 0
            if time.monotonic() > t_end:
                self.rb.close()
                raise SystemExit("⛔ 모드 전환 후 15초가 지나도 다리가 멈추지 않습니다. 로봇 상태를 확인하세요.")
            time.sleep(0.1)

    # ------------------------------------------------------------------ walking to a place the arms reach from
    @staticmethod
    def stance_error(S):
        """How the robot has to move so that the tray sits where the arms reach best:
        (turn left [rad], then step forward [m], step left [m])."""
        L = np.asarray(S["handles"]["left"]["axis"], float); R = np.asarray(S["handles"]["right"]["axis"], float)
        u = (L - R) / np.linalg.norm(L - R)
        th = float(np.arctan2(-u[0], u[1]))                         # left post nearer than the right one -> turn left
        m = (L + R) / 2; c, s_ = np.cos(th), np.sin(th)
        return th, float(c * m[0] + s_ * m[1] - STANCE_X), float(-s_ * m[0] + c * m[1] - STANCE_Y)

    @staticmethod
    def moved_scene(S, th, dx, dy):
        """The scene as it will look after the robot has turned left by th and stepped (dx forward, dy left)."""
        c, s_ = np.cos(th), np.sin(th)

        def f(p):
            p = np.asarray(p, float); q = p.copy()
            q[0] = c * p[0] + s_ * p[1] - dx; q[1] = -s_ * p[0] + c * p[1] - dy
            return q
        S2 = dict(S)
        for k in ("lid", "bottle_axis", "tray_tag", "tray_centre", "place_target"):
            if S.get(k) is not None:
                S2[k] = f(S[k])
        S2["handles"] = {k: dict(v, axis=f(v["axis"]), cap=f(v["cap"])) for k, v in S["handles"].items()}
        S2["x_edge"] = S["x_edge"] - dx
        return S2

    def legs_still(self, hold=1.0, give_up=10.0):
        t0 = time.monotonic(); t_q = None
        while True:
            if time.monotonic() - self.rb.t_state > .3:
                raise Abort("다리 정지 확인 중 관절 상태 수신 300 ms 초과")
            if np.max(np.abs(self.rb.dq[:12])) < 0.3:
                t_q = t_q or time.monotonic()
                if time.monotonic() - t_q > hold:
                    return True
            else:
                t_q = None
            if time.monotonic() - t0 > give_up:
                return False
            time.sleep(0.02)

    def _walk_mode(self):
        from unitree_sdk2py.rpc.internal import RPC_ERR_CLIENT_API_TIMEOUT
        try:
            code, mode = self.loco.GetFsmId()
        except Exception as ex:
            raise Abort(f"보행 모드 조회 실패 ({ex})") from ex
        if code == RPC_ERR_CLIENT_API_TIMEOUT:
            raise Abort(f"보행 모드 조회 응답 시간 초과 ({code})")
        if code != 0 or mode is None or (self.a.fsm > 0 and mode != self.a.fsm):
            raise Abort(f"보행 모드 확인 실패 (응답 {code}, FSM {mode})")
        if time.monotonic() - self.rb.t_state > .3:
            raise Abort("보행 전후 관절 상태 수신 300 ms 초과")
        return mode

    def _walk_command(self, v, duration, *, guarded=False):
        """Issue at most one nonzero request. A lost reply does not imply a lost step."""
        from unitree_sdk2py.rpc.internal import RPC_ERR_CLIENT_API_TIMEOUT
        if getattr(self, "walk_timeout", False):
            raise Abort("이전 걷기 응답 시간 초과 · 이번 실행에서 추가 보행 보류")
        mode = self._walk_mode()
        start = time.monotonic()
        try:
            try:
                code = self.loco.SetVelocity(*v, duration)
            except Exception as ex:
                raise Abort(f"걷기 명령 응답 미확인 ({ex}) · 이동 여부 불명") from ex
            if code == RPC_ERR_CLIENT_API_TIMEOUT:
                self.walk_timeout = True
                log(f"  걷기 응답 시간 초과 ({code}, {time.monotonic()-start:.2f}초) · 이동 가능성 있음, 같은 명령 재전송 안 함")
            elif code != 0:
                raise Abort(f"걷기 명령 실패 (응답 {code}, 직전 FSM {mode})")
            elif guarded:
                end = time.monotonic() + duration + .2
                while time.monotonic() < end:
                    self.guard()
                    time.sleep(.02)
            else:
                time.sleep(duration + .2)
        finally:
            # The SDK's StopMove discards the result of this exact zero-velocity call.
            try:
                stop = self.loco.SetVelocity(0., 0., 0., 1.)
            except Exception as ex:
                raise Abort(f"보행 정지 응답 미확인 ({ex}) · 현장 확인 필요") from ex
            if stop != 0:
                raise Abort(f"보행 정지 응답 미확인 (코드 {stop}) · 현장 확인 필요")
        if not self.legs_still():
            raise Abort("걷기 명령 뒤 10초가 지나도 다리가 멈추지 않음")
        time.sleep(0.5)
        if code == RPC_ERR_CLIENT_API_TIMEOUT:
            if self._walk_mode() != mode:
                raise Abort("걷기 응답 시간 초과 뒤 FSM 변경")
            log(f"  보행 정지 응답·다리 정지·FSM {mode} 확인")
            return False
        return True

    def walk_pulse(self, v, duration, *, recovery_tol=None):
        """One bounded walking command, followed by a fresh scene with the legs at rest."""
        confirmed = self._walk_command(v, duration)
        self.kin.set_up(self.rb.up_W())
        self.home = self.rb.q.copy()
        S = self.vis.scene()
        if any(key not in S for key in ("handles", "tray_centre")):
            raise Abort("걸은 뒤 트레이 손잡이 인식 실패 (기록 폴더의 view 사진 확인)")
        if not confirmed:
            th, dx, dy = self.stance_error(S)
            log(f"  응답 지연 후 재측정 · 남은 거리 앞 {dx*100:+.1f} / 왼쪽 {dy*100:+.1f} cm, 회전 {np.degrees(th):+.1f}°")
            edge = S.get("x_edge", np.nan)
            if (recovery_tol is None or not S.get("edge_observed") or not np.isfinite(edge) or edge < EDGE_MIN
                    or time.monotonic() - self.rb.t_state > .3 or not np.isfinite(self.rb.q).all()
                    or not np.max(np.abs(self.rb.dq[:12])) < .3
                    or not (abs(dx) <= recovery_tol[0] and abs(dy) <= recovery_tol[1]
                            and abs(np.degrees(th)) <= recovery_tol[2])):
                raise Abort("걷기 응답 시간 초과 후 목표 위치 미확인 · 추가 보행 보류")
            log("  재측정한 위치가 허용 범위 안 · 보행을 마치고 경로 검사 진행")
        return S

    @staticmethod
    def approach_room(S, dx, tol):
        """Keep the measured stance error separate from the executable step."""
        edge = S.get("x_edge", np.nan)
        if not S.get("edge_observed") or not np.isfinite(edge):
            raise Abort("책상 앞 모서리 미확인 · 자동 접근 보류")
        room = max(0., edge - EDGE_MIN)
        if dx > room + tol[0] + 1e-6:
            raise Abort(f"책상 여유 부족 · 손잡이 기준 전진 목표 {dx*100:.1f} cm "
                        f"(허용 범위까지 최소 {(dx-tol[0])*100:.1f} cm), 전진 가능 {room*100:.1f} cm "
                        f"(모서리 {edge*100:.1f} cm, 최소 {EDGE_MIN*100:.1f} cm) · "
                        "회전·옆걸음 보류, 손잡이가 로봇 쪽에 있는지 확인")
        return room

    @staticmethod
    def check_tray_layout(S):
        """A floor tag behind the near rim contradicts the assumed handle orientation."""
        if S.get("tray_tag") is None:
            return
        th, _, _ = Task.stance_error(S)
        offset = np.dot(np.subtract(S["tray_tag"][:2], S["tray_centre"]), [np.cos(th), np.sin(th)])
        if offset < -tray_lift.FLAT_HALF[0] - tray_lift.TAG_TRACKING:
            raise Abort(f"트레이 태그가 예상 중심보다 몸쪽으로 {-offset*100:.1f} cm · "
                        "트레이 방향 또는 태그 위치 확인 필요 (손잡이가 로봇 쪽인 배치만 지원)")

    def auto_stance(self, S, exact=False):
        """Standing where the arms cannot do the job (too close / too far / turned)? Walk there in short pulses,
        looking at the tray again after each one. Arms are not touched yet. Returns the scene seen from the new place."""
        keep = getattr(self.a, "keep_grip", False)
        if keep and self.live:
            self.check_approach_start(S)
        th, dx, dy = self.stance_error(S)
        tol = STANCE_EXACT if exact else STANCE_TOL
        inner = STANCE_EXACT if exact else tuple(0.85 * t for t in STANCE_TOL)   # stop as soon as the arms can work from here
        if abs(dx) <= tol[0] and abs(dy) <= tol[1] and abs(np.degrees(th)) <= tol[2]:
            self.check_tray_layout(S)
            log(f"서 있는 위치 OK (맞추려면 앞 {dx*100:+.0f} / 왼쪽 {dy*100:+.0f} cm, 회전 {np.degrees(th):+.0f} deg: 허용 범위 안)")
            return S
        log(f"기준 기립 위치와의 차이 · 왼쪽으로 {np.degrees(th):+.0f} deg 회전, 앞 {dx*100:+.0f} / 왼쪽 {dy*100:+.0f} cm (음수 = 뒤 / 오른쪽)")
        if abs(dx) + abs(dy) > WALK_MAX[0] or abs(np.degrees(th)) > WALK_MAX[1]:
            raise Abort("걸어서 옮기기에는 너무 멀리 벗어나 있음 -> 로봇을 책상 앞에 다시 세워 주세요")
        room = self.approach_room(S, dx, tol)
        self.check_tray_layout(S)
        if not self.live:
            if dx > room:
                dx = room
                log(f"  책상 여유 반영 후 전진 계획 {dx*100:+.1f} cm")
            log("  (계획 모드: 걷지 않고, 걸어간 뒤의 위치를 가정해서 계산)")
            return self.moved_scene(S, th, dx, dy)
        log("3초 뒤 로봇이 걷습니다. 주변을 비워 주세요! (Ctrl-C = 취소)")
        time.sleep(3.0)
        if self.from_grasp:
            self.check_start_hands()
            self.check_start_gap(S)
        if keep:
            S = self.vis.scene()
            self.check_approach_start(S)
            self.check_tray_layout(S)
        lag = {"turn": WALK_LAG, "fwd": WALK_LAG, "side": WALK_LAG}
        spd = {"turn": WALK_W, "fwd": WALK_V, "side": WALK_VY}
        for k in range(10):
            th, dx, dy = self.stance_error(S)
            room = self.approach_room(S, dx, tol)
            if abs(dx) <= tol[0] and abs(dy) <= tol[1] and abs(np.degrees(th)) <= tol[2]:
                break                                               # good enough for the arms: stop walking
            if abs(np.degrees(th)) > inner[2]:
                kind = "turn"; run = abs(th) / spd[kind]            # seconds of actual turning
                v = (0.0, 0.0, float(np.sign(th) * spd[kind]))
                log(f"  걷기 {k + 1}: 회전 {np.degrees(th):+.0f} deg")
            else:
                c_, s_ = np.cos(th), np.sin(th)
                step_x = min(dx, room)
                d = np.array([c_ * step_x - s_ * dy, s_ * step_x + c_ * dy])
                # one direction per move, the one farther outside its limit: a small speed component is ignored by
                # the walking controller (12-20 12:32: 0.10 m/s sideways with 0.04 back = no step at all, six times)
                if abs(d[0]) / inner[0] >= abs(d[1]) / inner[1]:
                    if d[0] > room + 1e-6:
                        raise Abort("전진 후 책상 여유 미확인")
                    kind = "fwd"; run = abs(d[0]) / spd[kind]; v = (float(np.sign(d[0]) * spd[kind]), 0.0, 0.0)
                    log(f"  걷기 {k + 1}: 앞 {d[0]*100:+.0f} cm")
                else:
                    kind = "side"; run = abs(d[1]) / spd[kind]; v = (0.0, float(np.sign(d[1]) * spd[kind]), 0.0)
                    log(f"  걷기 {k + 1}: 왼쪽 {d[1]*100:+.0f} cm")
            T = float(min(run + lag[kind], 5.0))
            if keep:
                self.check_approach_start(S)
            recover = getattr(self.a, "steadytray", False) and self.a.handles_only and not keep
            S = self.walk_pulse(v, T, recovery_tol=tol if recover else None)
            if keep:
                self.check_approach_start(S)
            th2, dx2, dy2 = self.stance_error(S)
            turned = th - th2; went = np.array([dx - dx2, dy - dy2])
            log(f"    -> 손잡이 기준 추정 이동 · 회전 {np.degrees(turned):+.1f} deg, 앞 {went[0]*100:+.1f} / 왼쪽 {went[1]*100:+.1f} cm ({v[0]:+.2f}, {v[1]:+.2f} m/s, {v[2]:+.2f} rad/s x {T:.1f} s)")
            self.check_tray_layout(S)
            if getattr(self, "walk_timeout", False):
                break  # walk_pulse already verified the new stance against tol
            # how long the legs really took to get going this time -> use it for the next move of the same kind
            if kind == "turn":
                progress = turned * np.sign(th)
                moved = np.degrees(progress) > 1.0
            else:
                # Project the measured change back onto the commanded robot axis.
                progress = float(went @ [c_*v[0] + s_*v[1], -s_*v[0] + c_*v[1]]) / spd[kind]
                moved = progress > .01
            if abs(dx2) <= tol[0] and abs(dy2) <= tol[1] and abs(np.degrees(th2)) <= tol[2]:
                break
            if not moved:
                raise Abort("명령 방향으로 자동 접근 이동 미확인 · 추가 보행 보류")
            moving = progress / spd[kind]
            lag[kind] = float(np.clip(0.5 * lag[kind] + 0.5 * (T - moving), 0.1, 0.9))
        else:
            raise Abort("자동 접근 10회 후 기준 기립 위치 미확인 · 추가 보행 보류")
        th, dx, dy = self.stance_error(S)
        self.walked = True
        log(f"걸어서 옮기기 끝: 남은 차이 앞 {dx*100:+.0f} / 왼쪽 {dy*100:+.0f} cm, 회전 {np.degrees(th):+.0f} deg")
        self.report(S)
        return S

    def step(self, msg):
        log("▶", msg)
        if self.a.step and self.live:
            input("    Enter = 진행, Ctrl-C = 중단 > ")

    def guard(self):
        if getattr(self.rb, "field_fault", None):
            raise Abort(self.rb.field_fault)
        if self.rb.fault and (not self.recovering or getattr(self, "handle_exit_blocked", False)):
            raise Abort(self.rb.fault)
        if self.live and getattr(self, "tray_airborne", False):
            # Detect uneven sag during motion, between stationary camera checks.
            left, right = self.palm_offsets()
            if not np.isfinite([left, right]).all() or np.linalg.norm(left - right) > 0.025:
                raise Abort("트레이를 든 양손의 상대 위치 추종 오차가 큼")

    def palm_offsets(self):
        q, target = self.rb.q.copy(), self.rb.q_des
        return np.array([self.kin.palm(s, q)[0] - self.kin.palm(s, target)[0] for s in ARM])

    def index_heights(self, q=None):
        q = self.rb.q.copy() if q is None else q
        heights = []
        for s in ARM:
            p, R = self.kin.palm(s, q)
            n, t, f = self.bias_h[s]
            edge = tray_lift.index_edge(s, p + R @ [f, SIGN[s]*n, t], R)
            heights.append(edge[2])
        return np.array(heights)

    def wait_legs(self, settle=0.8, give_up=8.0):
        """Legs moved (balance step/sway): hold the arm where it is until they have been still for `settle` s.
        Returns the time spent. Abort only if they do not settle, the body tilts (guard) or it keeps happening."""
        t0 = time.monotonic()
        self.leg_events = getattr(self, "leg_events", 0) + 1
        log(f"  ⏸ 다리 움직임 감지({self.rb.leg_peak:.1f} rad/s, {self.leg_events}번째) -> 팔을 멈추고 균형이 잡힐 때까지 대기")
        while self.rb.legs_quiet_for() < settle:
            self.guard()
            if time.monotonic() - t0 > give_up:
                raise Abort(f"다리가 {give_up:.0f}초 동안 멈추지 않음 (계속 발을 딛는 중)")
            time.sleep(0.02)
        dt = time.monotonic() - t0
        log(f"  ▶ 다리 멈춤 확인({dt:.1f}초 대기) -> 이어서 진행. IMU roll/pitch {np.round(self.rb.roll_pitch_deg(), 1).tolist()} deg")
        self.rb.leg_peak = 0.0
        if self.leg_events > LEG_EVENTS_MAX:
            raise Abort(f"다리 움직임이 {self.leg_events}번 반복됨 -> 자세가 불안정해서 중단")
        return dt

    def run_path(self, qs, T=None, speed=0.6, history=None, monitor=None, *, waypoint_progress=False, scale=None, on_tick=None):
        """Use steady progress across monitored ascent legs, min-jerk elsewhere."""
        pts = [self.rb.q_des.copy()] + [np.asarray(q, float) for q in qs]
        seg = np.array([np.max(np.abs(b - a)) for a, b in zip(pts[:-1], pts[1:])])
        cum = np.r_[0, np.cumsum(seg)]; total = cum[-1]
        if total < 1e-4:
            return
        if scale is None:                                           # monitored tray lift: its own rate control
            scale = 1.0 if monitor is not None else float(getattr(self.a, "speed", SPEED_SCALE))
        T = max((T or 0) / scale, total / (speed * scale), 0.6)
        if not self.live:
            if history is not None:
                history.extend(pts[:-1])
            self.rb.q_des = pts[-1].copy(); self.rb.q[:] = pts[-1]
            return
        n = int(T * 100); t0 = last_check = time.monotonic()
        phase, rate, tick = 0., getattr(self, "ascent_rate", 1.), 0
        if monitor is None:
            rate = 1.
        progress = 0.
        while phase < n:
            self.guard()
            if on_tick is not None:
                on_tick()
            if self.rb.legs_quiet_for() < 0.05:
                t0 += self.wait_legs()
            if monitor is not None:
                now = time.monotonic()
                if now - last_check >= .10:
                    # The previous command remains fixed during sensing. Never
                    # skip forward through the path to recover camera latency.
                    rate = monitor(progress if waypoint_progress else phase / n)
                    if not .25 <= rate <= 1.:
                        raise Abort("상승 속도 조절 범위 초과")
                    self.ascent_rate = rate
                    last_check = time.monotonic()
                    t0 += last_check - now
                    self.guard()
                    if self.rb.legs_quiet_for() < .05:
                        t0 += self.wait_legs()
            phase = min(float(n), phase + rate)
            tick += 1
            s = phase / n
            if monitor is None or waypoint_progress:
                s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            u = s * total; k = min(int(np.searchsorted(cum, u, side="right")) - 1, len(seg) - 1)
            a = 0.0 if seg[k] < 1e-9 else (u - cum[k]) / seg[k]
            progress = (k + a) / len(seg)
            if history is not None:
                history.append(self.rb.q_des.copy())
            self.rb.q_des = pts[k] + a * (pts[k + 1] - pts[k])
            time.sleep(max(0.0, t0 + tick * 0.01 - time.monotonic()))
        self.rb.q_des = pts[-1].copy()

    def bias_at(self, s, yaw, pitch):
        """Real-hand minus model offset (L) for the hand held at this yaw / pitch (measured offset is hand-fixed)."""
        f, n, t = hand_axes(s, yaw, pitch); b = self.bias_h[s]
        return b[0] * n + b[1] * t + b[2] * f

    def plan_cart(self, targets, q_from=None, waist=None, loose=False, elbow=None, ramp=False):
        """targets {side: (p_true, yaw, pitch)} -> joint waypoints along straight palm lines (2.5 cm steps).
        waist: waist yaw [rad] to turn to along the way (None = keep).
        loose: free-air move (carry above the handles): intermediate waypoints may miss the straight line by up to
        2.5 cm (12-20: the lifted grasp pose has the elbow at its stretch limit, the first steps sideways missed by
        8-13 mm and the run stopped although the goal itself was reachable). The goal stays strict."""
        q = (self.rb.q_des if q_from is None else q_from).copy()
        w0 = float(q[WAIST_YAW])
        start = {s: self.kin.palm(s, q) for s in targets}
        goal = {s: (np.asarray(p, float) - self.bias_at(s, yaw, pitch), wrist_R(s, yaw, pitch)) for s, (p, yaw, pitch) in targets.items()}
        dist = max(np.linalg.norm(goal[s][0] - start[s][0]) for s in targets)
        ang = max(np.linalg.norm(cv2.Rodrigues(start[s][1].T @ goal[s][1])[0]) for s in targets)
        N = max(2, int(np.ceil(max(dist / 0.025, ang / 0.12))))
        if ramp:
            N = max(N, 10)  # blend the elbow swivel over the pull, keeping the fingertips on their line
        way = []
        if waist is not None:
            N = max(N, int(np.ceil(abs(waist - w0) / 0.05)))
        for j in range(1, N + 1):
            a = j / N
            if waist is not None:                                   # turn the torso in the second half (elbow is free by then)
                q[WAIST_YAW] = w0 + float(np.clip((a - 0.4) / 0.6, 0, 1)) * (waist - w0)
            for s in targets:
                p0, R0 = start[s]; p1, R1 = goal[s]
                R = R0 @ cv2.Rodrigues(a * cv2.Rodrigues(R0.T @ R1)[0])[0]
                rest = self.rest.get(s)
                if s == "right" and elbow is not None:
                    # Bias only the redundant IK posture, never command these shoulder angles directly.
                    rest = rest.copy()
                    rest[1:3] += np.asarray(elbow) * (min(1.0, 1.5 * a) if ramp else 1.0)
                q, ep, er = self.kin.ik(s, p0 + a * (p1 - p0), R, q, rest=rest, iters=60 if j < N else 200)
                tp, tr = (0.025, 0.20) if (loose and j < N) else (0.008, 0.08)
                if ep > tp or er > tr:
                    raise Abort(f"{s} 손 목표에 닿지 않음 (경유점 {j}/{N}에서 오차 {ep*1000:.0f} mm, {np.degrees(er):.0f} deg) 목표 {np.round(p1, 3).tolist()}")
            way.append(q.copy())
        return way, dist

    def plan_carry(self, p_true, yaw, waist, q_from=None, seeds=()):
        """Right hand holding the bottle, free air above the handles: move to p_true. Straight line if it works, else a
        joint-space move between two IK solutions (12-20 01:19: from the lifted grasp pose, elbow at its stretch limit,
        the straight line missed by 3-4 cm in its first steps). The joint move is checked: hand never more than 1 cm
        below the carry height, bottle never tilted more than 20 deg from the planned turn; else a via point 6 cm higher."""
        try:
            return self.plan_cart({"right": (p_true, yaw, BOTTLE_PITCH)}, q_from=q_from, waist=waist, loose=True)
        except Abort as ex:
            ex0 = ex
        q0 = (self.rb.q_des if q_from is None else q_from).copy()
        # detour: first forward (away from the body), then across, then to the goal (12-20 01:17: close to the body at
        # carry height the arm has a band it cannot cross on a straight line; 30+ cm ahead it reaches everywhere)
        pt0, _ = self.kin.palm("right", q0)
        pt0 = pt0 + self.bias_at("right", yaw, BOTTLE_PITCH)
        gt = np.asarray(p_true, float)
        for xv in (0.32, 0.35, 0.38, 0.30):
            if xv < max(pt0[0], gt[0]) - 0.005 and xv != 0.30:
                continue
            try:
                ways, dist, q = [], 0.0, q0
                for k, (tp, wv) in enumerate(((np.r_[xv, pt0[1], gt[2]], None), (np.r_[xv, gt[1], gt[2]], waist), (gt, waist))):
                    yv = yaw if k else (yaw + float(np.degrees(np.arctan2(*self.kin.palm("right", q0)[1][[1, 0], 0])))) / 2
                    w_, d_ = self.plan_cart({"right": (tp, yv, BOTTLE_PITCH)}, q_from=q, waist=wv, loose=True)
                    ways += w_; dist += d_; q = w_[-1]
                log(f"  병 옮기는 길: 직선은 안 됨 -> 앞으로 x={xv:.2f} 까지 나갔다가 옆으로 옮김")
                return ways, dist
            except Abort:
                continue
        w = float(q0[WAIST_YAW]) if waist is None else waist
        Rg = wrist_R("right", yaw, BOTTLE_PITCH); pg = np.asarray(p_true, float) - self.bias_at("right", yaw, BOTTLE_PITCH)
        p0, R0 = self.kin.palm("right", q0)
        zmin = min(p0[2], pg[2]) - 0.01
        rest = self.rest.get("right")

        def seg_ok(qa, qb, Ra, Rb):
            for a in np.linspace(0, 1, 25):
                p, R = self.kin.palm("right", qa + a * (qb - qa))
                Rd = Ra @ cv2.Rodrigues(a * cv2.Rodrigues(Ra.T @ Rb)[0])[0]
                if p[2] < zmin or np.linalg.norm(cv2.Rodrigues(Rd.T @ R)[0]) > 0.35:
                    return False
            return True

        for seed in [q0] + [np.asarray(x, float) for x in seeds]:
            sd = seed.copy(); sd[WAIST_YAW] = w
            qg, ep, er = self.kin.ik("right", pg, Rg, sd, rest=rest, iters=300)
            if ep > 0.006 or er > 0.08:
                continue
            if seg_ok(q0, qg, R0, Rg):
                return [qg], float(np.linalg.norm(pg - p0))
            qm = q0 + 0.5 * (qg - q0)
            Rm = R0 @ cv2.Rodrigues(0.5 * cv2.Rodrigues(R0.T @ Rg)[0])[0]
            qv, ep, er = self.kin.ik("right", (p0 + pg) / 2 + [0, 0, 0.06], Rm, qm, rest=rest, iters=300)
            if ep < 0.01 and er < 0.1 and seg_ok(q0, qv, R0, Rm) and seg_ok(qv, qg, Rm, Rg):
                return [qv, qg], float(np.linalg.norm(pg - p0)) + 0.12
        raise Abort(f"병 옮기는 경로 없음 (직선: {ex0}; 관절 경로도 실패)")

    def cart(self, targets, speed=0.10, T=None, waist=None, loose=False):
        w0 = float(self.rb.q_des[WAIST_YAW])
        way, dist = self.plan_cart(targets, waist=waist, loose=loose)
        tw = 0.0 if waist is None else abs(waist - w0) / WAIST_SPEED
        self.run_path(way, T=max(T or 0, dist / speed, tw), scale=1.0 if speed < SLOW_MOVE else None)
        if self.live:
            time.sleep(0.25)
        return way

    def clearance(self, side, qa, qb, S):
        worst = 9.0
        for a in np.linspace(0, 1, 30):
            P = self.kin.hand_points(side, qa + a * (qb - qa))
            m = P[:, 0] > S["x_edge"] - 0.03
            if m.any():
                worst = min(worst, float((P[m, 2] - S["zt"]).min()))
        return worst

    @staticmethod
    def check_lift_tags(S):
        issues = []
        for key, label in (("tray_tag", "트레이 태그 1"), ("lid", "물체 태그 0")):
            if S.get(key) is None or not np.isfinite(S[key]).all():
                issues.append(f"{label} 인식 실패")
        if "handles" not in S or "bottle_half" not in S:
            issues.append("양쪽 손잡이 또는 병 크기 미확인")
        if issues:
            raise Abort(" / ".join(issues))
        try:
            centre, yaw = tray_lift.tray_pose(S["handles"], TRAY_CENTRE_AHEAD, S["zt"])
            local = tray_lift.turn(yaw)[:2,:2].T @ (S["lid"][:2] - centre[:2])
            spacing = np.linalg.norm(np.subtract(S["handles"]["left"]["axis"], S["handles"]["right"]["axis"]))
            gap = tray_lift.payload_clearance(local, S["bottle_half"], spacing)
        except tray_lift.LiftError as exc:
            raise Abort(str(exc)) from exc
        return local, gap

    def check_approach_start(self, S):
        if (self.engaged or self.raised or self.gripping_handles or self.holding
                or self.tray_airborne or self.rb.fault):
            raise Abort("팔이 자유로운 시작 자세에서만 자동 접근 가능")
        if ("handles" not in S or "tray_centre" not in S or not S.get("edge_observed")
                or not np.isfinite(S.get("x_edge", np.nan)) or S["x_edge"] < EDGE_MIN):
            raise Abort("자동 접근 전 손잡이 또는 책상 여유 미확인")
        self.check_lift_tags(S)
        if not np.isfinite(self.rb.q).all() or not self.legs_still():
            raise Abort("자동 접근 전 기립 안정 미확인")
        code, mode = self.loco.GetFsmId()
        if code or mode != 501 or time.monotonic()-self.rb.t_state > .3:
            raise Abort("자동 접근 전 기립 모드 또는 관절 상태 미확인")

    def verify_lift_scene(self, S):
        if self.from_grasp:
            self.check_start_hands()
        current = self.vis.scene()
        if "handles" not in current or "tray_centre" not in current:
            raise Abort("인수 직전 손잡이 재측정 실패")
        self.check_lift_tags(current)
        for label, diff, limit in [
                ("책상 높이", abs(current["zt"]-S["zt"]), .007),
                ("책상 모서리", abs(current["x_edge"]-S["x_edge"]), .020),
                ("트레이 태그", np.linalg.norm(current["tray_tag"]-S["tray_tag"]), .012),
                ("물체 태그", np.linalg.norm(current["lid"]-S["lid"]), .012),
                *((s + " 손잡이", np.linalg.norm(np.subtract(current["handles"][s]["cap"], S["handles"][s]["cap"])), .012)
                  for s in ARM)]:
            if not np.isfinite(diff) or diff > limit:
                raise Abort(f"인수 전 {label} 위치 변화 {diff*1000:.1f} mm · 인수 보류")
        self.check_lift_start(current)
        self.payload_half = max(S["bottle_half"], current["bottle_half"])

    def check_start_gap(self, S):
        q = self.rb.q.copy()
        if self.rb.fault or not np.isfinite(q).all() or time.monotonic() - self.rb.t_state > .3:
            raise Abort("손잡이 접근 전 관절 상태 미확인")
        for side in ARM:
            gap = self.handle_gap(side, q, S)
            if not np.isfinite(gap) or gap < GAP_MIN:
                raise Abort(f"{side} 손이 손잡이 밖에 있는지 미확인 · 추정 여유 {gap*1000:.1f} mm")

    def check_lift_start(self, S):
        if self.live:
            code, mode = self.loco.GetFsmId()
            if code or mode != 501 or self.rb.fault or time.monotonic() - self.rb.t_state > .3:
                raise Abort("기립 모드 또는 관절 상태 미확인 · 팔 제어 인수 보류")
        q = self.rb.q.copy()
        if not np.isfinite(q).all() or np.max(np.abs(q[UPPER] - self.home[UPPER])) > .05:
            raise Abort("팔 시작 자세 변경 · 재측정 필요")
        if not np.isfinite([S["x_edge"], S["zt"]]).all():
            raise Abort("책상 위치 미확인")
        if self.live and self.from_grasp:
            self.check_start_gap(S)
        for side in ARM:
            pts = self.kin.hand_points(side, q)
            over = pts[:, 0] > S["x_edge"] - .030
            if not np.isfinite(pts).all() or np.any(pts[over, 2] < S["zt"] + .020):
                raise Abort(f"{side} 손과 책상 여유 20 mm 미확인 · 인수 보류")
            self.plan_raise(side, S)

    def plan_raise(self, side, S):
        """Joint path from the hanging start posture to the ready pose above the table, clear of the table edge."""
        sg = -SIGN[side]; zt = S["zt"]; q0 = self.home
        qr, ep, _ = self.kin.ik(side, [READY["x"], sg * READY["y"], zt + READY["h"]], wrist_R(side, 0, READY["pitch"]), q0, iters=300)
        if ep > 0.005:
            raise Abort(f"{side} 준비 자세 IK 실패 (위치 오차 {ep*1000:.1f} mm, 한도 5 mm)")
        cands = [[]]
        for x, y, hh, pitch in ((0.10, 0.27, 0.10, 60), (0.06, 0.30, 0.06, 70), (0.12, 0.30, 0.14, 45), (0.03, 0.34, 0.02, 80)):
            qv, ep, er = self.kin.ik(side, [x, sg * y, zt + hh], wrist_R(side, 0, pitch), q0, iters=300)
            if ep < 0.01 and er < 0.1:
                cands.append([qv])
        best = None
        for via in cands:
            pts = [q0] + via + [qr]
            cl = min(self.clearance(side, a, b, S) for a, b in zip(pts[:-1], pts[1:]))
            if best is None or cl > best[0]:
                best = (cl, via)
            if cl > 0.035:
                break
        cl, via = best
        log(f"  {side} 팔 올리는 경로: 경유점 {len(via)}개, 책상 모서리 여유 {cl*100:.1f} cm")
        if cl < 0.02:
            raise Abort(f"{side} 손을 책상 위로 올릴 안전한 경로가 없음 (여유 {cl*100:.1f} cm). 로봇을 2~3 cm 뒤로 옮겨 주세요.")
        self.rest[side] = qr[ARM[side]].copy(); self.raise_path[side] = via + [qr]
        return via + [qr]

    def raise_arm(self, side, S):
        path = self.plan_raise(side, S)
        way = [np.where(np.isin(np.arange(29), ARM[side]), q, self.rb.q_des) for q in path]
        self.raised.append(side)
        self.run_path(way, speed=0.5)

    def lower_arm(self, side):
        path = [self.raise_path[side][-1]] + self.raise_path[side][-2::-1] + [self.home]
        way = [np.where(np.isin(np.arange(29), ARM[side]), q, self.rb.q_des) for q in path]
        self.run_path(way, speed=0.5)
        if side in self.raised:
            self.raised.remove(side)

    def settle(self, t=0.7):
        if self.live:
            time.sleep(t)
            self.guard()
            if self.rb.legs_quiet_for() < 0.8:          # never measure with the camera while the body is still moving
                self.wait_legs()

    # ------------------------------------------------------------------ poses
    def bottle_palm(self, axis_xy, zt, yaw, hc, half):
        f, n, t = hand_axes("right", yaw, BOTTLE_PITCH)
        fh = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
        return np.r_[axis_xy, zt + hc] - (half + BOTTLE_STANDOFF) * n - BOTTLE_OFF_F * fh, n, fh, f

    def plan_bottle_entry(self, S, pg, n, fh, zt, q_from=None):
        """Pass behind the lid, then slide along the bottle side into the original grasp."""
        start = self.rb.q_des if q_from is None else q_from
        failures = []
        for back, dip in ((PICK_BEHIND, PICK_DIP), (PICK_BEHIND, 0.0), (0.020, 0.0), (0.0, 0.0)):
            offset = back * fh + [0, 0, dip]
            targets = [pg - 0.075 * n - offset, pg - 0.016 * n - offset, pg - 0.009 * n, pg] if back else [pg]
            q = start.copy()
            moves = []
            try:
                for pt in targets:
                    way, d = self.plan_cart({"right": (pt, BOTTLE_YAW, BOTTLE_PITCH)}, q_from=q)
                    moves.append((way, d / 0.04))
                    q = way[-1]
            except Abort as ex:
                failures.append(f"{back*1000:.0f} mm 경유: {ex}")
                continue
            path = [qi for way, _ in moves for qi in way]
            g, b = self.arm_gaps(S, start, path, thumb_n=0.104)
            low = min(self.finger_floor(qi) for qi in self.joint_samples(start, path)) - zt
            if g < GAP_MIN or b < BODY_MIN or low < (0.005 if dip else 0.003):
                failures.append(f"뒤 {back*1000:.0f}/아래 {dip*1000:.0f} mm: 몸통 {b*1000:.1f}, 손잡이 {g*1000:.1f}, 책상 {low*1000:.1f} mm")
                continue
            if q_from is None:
                log(f"  병 접근: 뒤로 {back*1000:.0f} mm, 아래 {dip*1000:.0f} mm 경유, 손끝과 책상 여유 {low*1000:.1f} mm")
            return moves
        if q_from is None:
            for why in failures:
                log("  병 접근 후보 탈락 -", why)
        raise NoBottleEntry("병 접근 중 책상, 손잡이와 몸통을 피할 경로가 없음")

    def check_entry_and_lift(self, scene):
        """Predict the same pre-grasp, contact, test lift and full lift without moving."""
        zt = scene["zt"]
        pg, n, fh, _ = self.bottle_palm(scene["bottle_axis"], zt, BOTTLE_YAW, BOTTLE_HC, scene["bottle_half"])
        q = self.raise_path["right"][-1]
        for h in (0.05, 0.0):
            pre = pg - PRE_BACK * n + [0, 0, h]
            way, _ = self.plan_cart({"right": (pre, BOTTLE_YAW, BOTTLE_PITCH)}, q_from=q)
            q = way[-1]
        moves = self.plan_bottle_entry(scene, pg, n, fh, zt, q_from=q)
        way, _ = self.plan_cart({"right": (pg + [0, 0, 0.03], BOTTLE_YAW, BOTTLE_PITCH)}, q_from=moves[-1][0][-1])
        lift = max(hd["h_top"] for hd in scene["handles"].values()) + CARRY_CLEAR
        self.plan_carry(pg + [0, 0, lift], BOTTLE_YAW, None, q_from=way[-1])

    def entry_step(self, S):
        """Try a single lateral or backward step with the measured hand offset.
        Keep the tray in range. Prefer shifting the bottle towards the right shoulder."""
        for dx, dy in ((0.0, 0.04), (-0.03, 0.0), (0.0, -0.04)):
            candidate = self.moved_scene(S, 0.0, dx, dy)
            th, x, y = self.stance_error(candidate)
            if abs(x) > STANCE_TOL[0] or abs(y) > STANCE_TOL[1] or abs(np.degrees(th)) > STANCE_TOL[2]:
                continue
            try:
                self.check_entry_and_lift(candidate)
            except Abort:
                continue
            return dx, dy
        return None

    def retry_bottle_stance(self, S, approach, requested_left):
        """Retrace only the empty-hand approach. Never walk with an arm over the table."""
        self.guard()
        self.step("병 접근 여유 부족 -> 접근 경로를 되짚어 오른팔을 내림")
        for way, duration in reversed(approach):
            self.run_path(way, T=duration)
        self.lower_arm("right")
        self.settle()
        if self.raised or self.holding or self.gripping_handles:
            raise Abort("팔 복귀 상태를 확인할 수 없어 보행 중지")
        if self.live:
            self.rb.disengage()
            self.engaged = False
            self.guard()
            if not self.legs_still():
                raise Abort("팔 회수 뒤 다리가 멈추지 않아 보행 중지")
            self.kin.set_up(self.rb.up_W())
            self.home = self.rb.q.copy()
        step = self.entry_step(S)
        if step is None:
            raise Abort("짧게 걸어도 병 접근과 들어 올리기가 가능한 위치가 없음")
        dx, dy = step
        self.step(f"병 접근 재시도: 앞 {dx*100:+.0f} / 왼쪽 {dy*100:+.0f} cm 이동")
        if self.live:
            log("3초 뒤 로봇이 걷습니다. 주변을 비워 주세요! (Ctrl-C = 취소)")
            time.sleep(3.0)
            v = (float(np.sign(dx) * WALK_V), float(np.sign(dy) * WALK_VY), 0.0)
            fresh = self.walk_pulse(v, abs(dx) / WALK_V + abs(dy) / WALK_VY + WALK_LAG)
            self.walked = True
        else:
            log("  (계획 모드: 이동 후 장면을 가정해 병 접근 재계산)")
            fresh = self.moved_scene(S, 0.0, dx, dy)
        if "lid" not in fresh or "bottle_axis" not in fresh:
            raise Abort("병 접근 재시도 보행 뒤 병이 보이지 않음")
        if fresh["bottle_axis"][1] > fresh["handles"]["right"]["axis"][1] - 0.02:
            raise Abort("병이 손잡이 사이로 이동해 접근 재시도 중지")
        old_th, old_x, old_y = self.stance_error(S)
        th, x, y = self.stance_error(fresh)
        log(f"  재시도 보행 실측(트레이 기준): 앞 {(old_x-x)*100:+.1f} / 왼쪽 {(old_y-y)*100:+.1f} cm, 회전 {np.degrees(old_th-th):+.1f} deg")
        self.S = fresh
        self.report(fresh)
        self.rest.clear()
        self.raise_path.clear()
        self.a.place_left = requested_left
        self.plan_raise("right", fresh)
        self.check_entry_and_lift(fresh)
        self.precheck(fresh, True)
        if self.place_gap < GAP_MIN:
            raise Abort("다시 선 자리에서 병 놓기 여유 부족")
        if self.live:
            self.step("재측정과 경로 확인 완료 -> 팔 제어권 재인수")
            self.rb.engage()
            self.engaged = True
            self.guard()
        return fresh

    def finger_floor(self, q):
        p, R = self.kin.palm("right", q)
        bias = np.roll(self.bias_h["right"], 1)  # normal, up, fingers -> wrist x, y, z
        return float(p[2] + np.min((self._HAND_GRID + bias - [PALM_F, PALM_N, 0]) @ R[2]))

    def handle_palm(self, side, hd, zt, yaw=0.):
        f, n, _ = hand_axes(side, yaw, 0.)
        hc = (hd["h_puck"] + hd["h_top"] - 0.012) / 2
        return np.r_[hd["axis"], zt + hc] - (R_POST + 0.002) * n - HANDLE_OFF_F * f, n

    # hand volume for handle clearance, wrist frame (x = fingers, y = palm normal * SIGN, z = thumb side):
    # palm/finger slab from the back of the hand (-3.5 cm) to the palm surface, wrist housing and forearm as cylinders
    _HAND_GRID = np.array([[fx, ny, tz] for fx in np.linspace(0.0, 0.26, 9) for ny in (-0.035, -0.012, 0.012)
                           for tz in (-0.042, 0.0, 0.043)])
    WRIST_R, FORE_R = 0.060, 0.060            # measured from depth (12-19 22:43): arm surface 5.5-6.4 cm from the model axis

    def handle_gap(self, side, q, S, thumb=True, thumb_n=0.104):
        """Smallest horizontal gap (m) between the REAL hand/wrist/forearm (model + current bias) and the surface of any
        handle post, counting only points at post height (table .. post top + 2 cm). 9 if none is there."""
        k = self.kin; k._fk(q)
        b = k.wrist[side]; sg = SIGN[side]
        R = k.d.xmat[b].reshape(3, 3); o = k.d.xpos[b]
        G = self._HAND_GRID * [1, sg, 1]
        pts = [(o + R @ v, 0.0) for v in G]
        if thumb:
            pts.append((o + R @ np.array([0.1365, sg * thumb_n, 0.02]), 0.01))
        el = k.d.xpos[k.elbow[side]].copy()
        for a in np.linspace(0.0, 1.0, 6):                            # wrist housing .. forearm .. elbow
            pts.append((o + a * (el - o), self.WRIST_R if a < 0.2 else self.FORE_R))
        bh = self.bias_h[side]                                      # hand-fixed offset, in this posture
        bL = (R @ np.array([bh[2], sg * bh[0], bh[1]])) @ k.RLW.T
        P = np.array([p for p, _ in pts]) @ k.RLW.T + bL
        rad = np.array([r for _, r in pts])
        worst = 9.0; self._gap_who = ""
        names = {"left": "왼손잡이", "right": "오른손잡이"}
        for hn, hd in S["handles"].items():
            z1 = S["zt"] + hd["h_top"] + 0.02
            m = (P[:, 2] + rad > S["zt"]) & (P[:, 2] - rad < z1)
            if m.any():
                d = np.linalg.norm(P[m, :2] - np.asarray(hd["axis"])[:2], axis=1) - R_POST - rad[m]
                if float(d.min()) < worst:
                    i = int(np.argmin(d)); part = np.flatnonzero(m)[i]
                    kind = "손" if part < len(G) else ("엄지" if thumb and part == len(G) else "손목/팔뚝")
                    worst = float(d.min()); self._gap_who = f"{names.get(hn, hn)}-{kind}"
        return worst

    @staticmethod
    def exit_legs(pp, yaw):
        """Way out after the four fingers have let go (thumb stays as it is: 12-20 12:05 opening it hit the lid disc and
        tipped the bottle). The thumb sits behind the bottle (wrist side), the straight fingers lie along its palm side.
        Unload the seating pressure, then keep the hand level through the pull and turn.
        Turning about a point on the palm moves the wrist away from the right post.
        Only then lift to the original exit height. Returns [(palm target, hand yaw)]."""
        f, n, t = hand_axes("right", yaw, BOTTLE_PITCH)
        fh = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
        a = pp - EXIT_OFF * (fh + n)
        b = pp - EXIT_BACK * fh - EXIT_OFF * n
        v = (PALM_F - EXIT_PIVOT) * f + PALM_N * n
        c_, s_ = np.cos(np.radians(-EXIT_TURN)), np.sin(np.radians(-EXIT_TURN))
        c = b - v + np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]) @ v
        return [(a, yaw), (b, yaw), (c, yaw - EXIT_TURN), (c + [0, 0, 0.09], yaw - EXIT_TURN)]

    def body_gap(self, q, side="right"):
        """Smallest distance (m) between the wrist / hand and the robot's own trunk and thighs (model shapes).
        The IK knows nothing of the body: a hand pulled back towards the robot must be checked with this."""
        k = self.kin; m = k.m
        if not hasattr(self, "_bg"):
            nm = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
            col = [g for g in range(m.ngeom) if m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0]
            trunk = [g for g in col if nm(g) in ("pelvis", "waist_yaw_link", "waist_roll_link", "torso_link") or "_hip_" in nm(g)]
            arms = {s: [g for g in col if nm(g) in (f"{s}_wrist_roll_link", f"{s}_wrist_pitch_link",
                    f"{s}_wrist_yaw_link", f"{s}_revo2", f"{s}_hand_base_link")] for s in ARM}
            self._bg = (trunk, arms)
        k._fk(q)
        trunk, arms = self._bg
        return min(float(mujoco.mj_geomDistance(m, k.d, a, t, 0.5, None)) for a in arms[side] for t in trunk)

    def place_path_gap(self, yaw, S, q0, pp=None, from_above=True):
        """Simulate put-down + withdraw for this hand yaw; return (min gap m, where).
        pp = palm at the release pose (default: from S["place_target"])."""
        zt = S["zt"]; half = S["bottle_half"]
        lift = max(v["h_top"] for v in S["handles"].values()) + CARRY_CLEAR
        if pp is None:
            pp, _, _, _ = self.bottle_palm(S["place_target"], zt, yaw, BOTTLE_HC + S.get("tray_h", 0.003) + PLACE_DROP, half)
        hold_n = 0.014 + 2 * half + 0.01                         # thumb wrapped around the far side of the bottle (stays so on the way out)
        legs = ([("내려놓기", pp + [0, 0, 0.03], yaw), ("내려놓기", pp, yaw)] if from_above else []) + \
               [(nm_, p_, y_) for nm_, (p_, y_) in zip(("손 빼기(뒤로)", "손 빼기(뒤로)", "손 빼기(돌리기)", "손 빼기(위로)"), self.exit_legs(pp, yaw))]
        q = q0; worst = (9.0, "")
        start = pp + [0, 0, lift]
        q, _, _ = self.kin.ik("right", start - self.bias_at("right", yaw, BOTTLE_PITCH), wrist_R("right", yaw, BOTTLE_PITCH), q0,
                              rest=self.rest.get("right"), iters=300)
        for name, tgt, yv in legs:
            way, _ = self.plan_cart({"right": (tgt, yv, BOTTLE_PITCH)}, q_from=q)
            for qq in way:
                g = self.handle_gap("right", qq, S, thumb=True, thumb_n=hold_n)
                if g < worst[0]:
                    worst = (g, f"{name}, {self._gap_who}")
            q = way[-1]
        return worst

    def choose_elbow(self, S, yaw, q0, base_rest):
        """The arm has a free elbow swivel. Try rest postures with the shoulder rolled / yawed so the elbow sits
        closer to the body or higher, and keep the one whose put-down + withdraw stays farthest from the handles."""
        _, n2, _, _ = self.bottle_palm(S["place_target"], S["zt"], yaw, BOTTLE_HC, S["bottle_half"])
        best = None
        for droll in (0.0, 0.25, -0.25, 0.5, -0.5):
            for dyaw in (0.0, 0.35, -0.35):
                r = np.array(base_rest, float).copy(); r[1] += droll; r[2] += dyaw
                self.rest["right"] = r
                try:
                    g, where = self.place_path_gap(yaw, S, q0)
                except Abort:
                    continue
                if best is None or g > best[0] + 0.002:
                    best = (g, droll, dyaw, r, where)
        self.rest["right"] = base_rest
        return best

    def choose_place(self, S, ready_q, yaws, pp=None, from_above=True):
        """Pick hand yaw + withdraw vector with the largest handle clearance among poses the arm reaches."""
        best = None; rows = []
        for yaw in yaws:
            _, n2, _, _ = self.bottle_palm(S["place_target"], S["zt"], yaw, BOTTLE_HC, S["bottle_half"])
            back = -n2 * np.array([1, 1, 0]); back /= np.linalg.norm(back)
            cands = [(EXIT_BACK, 0, None)]                           # the withdraw actually used: back along the fingers (exit_legs)
            for d, rot, v in cands:
                try:
                    g, where = self.place_path_gap(yaw, S, ready_q, pp=pp, from_above=from_above)
                except Abort:
                    continue
                rows.append((yaw, d, rot, g, where))
                # prefer a larger gap; among equal gaps (within 3 mm) prefer a longer withdraw (clears the lid disc)
                key = (round(g / 0.003), d)
                if best is None or key > best[0]:
                    best = (key, yaw, v, g, where, d, rot)
        if best is None:
            return None
        for yaw, d, rot, g, where in sorted(rows, key=lambda r: -r[3])[:4]:
            log(f"  손잡이 여유 후보: yaw {yaw:+.0f} / 뒤로 {d*100:.1f} cm 빼기 -> 최소 {g*100:.1f} cm ({where})")
        return best

    def choose_place_pose(self, S):
        """Where (near the asked spot), with which hand yaw and torso turn to put the bottle down.
        12-20 12:05 user: farther from the robot. So the spots are tried from the farthest row (PLACE_FWD) to the
        nearest; in a row every candidate must reach the release pose and the carry pose above it and keep GAP_OK to
        the handles over put-down + way out backwards + lift; they are ordered by clearance (capped), smaller torso
        turn, closeness to the asked spot, and the first whose whole move (grasp, lift, carry, put-down, way out)
        plans through wins. If no row has such a candidate, the best-clearance one of all rows that plans through."""
        zt = S["zt"]; half = S["bottle_half"]
        lift = max(v["h_top"] for v in S["handles"].values()) + CARRY_CLEAR
        hz = BOTTLE_HC + S.get("tray_h", 0.003) + PLACE_DROP
        uL = np.asarray(S["handles"]["left"]["axis"], float) - np.asarray(S["handles"]["right"]["axis"], float); uL /= np.linalg.norm(uL)
        fw = np.array([-uL[1], uL[0]]) if uL[1] > 0 else np.array([uL[1], -uL[0]])
        if fw[0] < 0:
            fw = -fw                                                 # away from the robot
        asked = self.a.place_left
        lefts = sorted({asked, 3.0, 0.0, -2.0}, key=lambda v: abs(v - asked))
        saved_rest = self.rest.get("right")
        ready = {}
        for wdeg in PLACE_WAISTS:
            q0 = self.home.copy(); q0[WAIST_YAW] = np.radians(wdeg)
            ready[wdeg], _, _ = self.kin.ik("right", [READY["x"], -READY["y"], zt + READY["h"]], wrist_R("right", 0, READY["pitch"]), q0, iters=300)
        pg, _, _, _ = self.bottle_palm(S["bottle_axis"], zt, BOTTLE_YAW, BOTTLE_HC, half)
        r0 = ready[PLACE_WAISTS[0]] if PLACE_WAISTS[0] == 0.0 else self.kin.ik("right", [READY["x"], -READY["y"], zt + READY["h"]], wrist_R("right", 0, READY["pitch"]), self.home.copy(), iters=300)[0]

        def whole_move(row):
            """Plan the real sequence for this candidate; raises Abort where it does not go through."""
            g, where, wdeg, left, dx, yaw, tgt, rw = row
            self.rest["right"] = r0[ARM["right"]]
            qg, _, _ = self.kin.ik("right", pg - self.bias_at("right", BOTTLE_YAW, BOTTLE_PITCH), wrist_R("right", BOTTLE_YAW, BOTTLE_PITCH), r0, rest=r0[ARM["right"]], iters=300)
            way, _ = self.plan_cart({"right": (pg + [0, 0, 0.03], BOTTLE_YAW, BOTTLE_PITCH)}, q_from=qg)
            way, _ = self.plan_cart({"right": (pg + [0, 0, lift], BOTTLE_YAW, BOTTLE_PITCH)}, q_from=way[-1], loose=True)
            pp, _, _, _ = self.bottle_palm(tgt, zt, yaw, hz, half)
            way, _ = self.plan_carry(pp + [0, 0, lift], yaw, np.radians(wdeg), q_from=way[-1], seeds=[rw])
            # ... and on from that very posture: put-down, way out backwards, up (12-20 12:17: reachable from the
            # ready posture but 11 mm short when coming from the carry)
            qq = way[-1]; bg = 9.0
            for tg_, yv in [(pp + [0, 0, 0.03], yaw), (pp - [0, 0, SEAT_PRESS], yaw)] + self.exit_legs(pp, yaw):
                w2, _ = self.plan_cart({"right": (tg_, yv, BOTTLE_PITCH)}, q_from=qq); qq = w2[-1]
                bg = min([bg] + [self.body_gap(x) for x in w2])
            if bg < BODY_MIN:
                raise Abort(f"손을 빼는 길에서 손목이 로봇 몸통에 {bg*100:.1f} cm 까지 가까워짐")
            self.exit_body_gap = bg

        key = lambda r: (round(min(r[0], GAP_GOOD) / 0.005), -r[2], -abs(r[3] - asked))
        chosen = None; rest_rows = []
        try:
            for dx in PLACE_FWD:                                    # farthest from the robot first
                rows = []
                for wdeg in PLACE_WAISTS:
                    rw = ready[wdeg]
                    self.rest["right"] = rw[ARM["right"]]
                    for left in lefts:
                        tgt = np.asarray(S["tray_centre"], float) + left / 100.0 * uL + dx * fw
                        for yaw in (0.0, 10.0, 20.0, 30.0, -10.0):
                            pp, _, _, _ = self.bottle_palm(tgt, zt, yaw, hz, half)
                            e = 0.0
                            for dz in (lift, 0.0):
                                _, ep, er = self.kin.ik("right", pp + [0, 0, dz] - self.bias_at("right", yaw, BOTTLE_PITCH), wrist_R("right", yaw, BOTTLE_PITCH), rw, rest=rw[ARM["right"]], iters=300)
                                e = max(e, ep, er * 0.1)
                                if e > 0.003:
                                    break
                            if e > 0.003:                           # 3 mm: room for the hand offset measured after the grasp
                                continue
                            try:
                                g, where = self.place_path_gap(yaw, S, rw, pp=pp)
                            except Abort:
                                continue
                            rows.append((g, where, wdeg, left, dx, yaw, tgt, rw))
                rows.sort(key=key, reverse=True)
                good = [r for r in rows if r[0] >= GAP_OK]
                rest_rows += [r for r in rows if r[0] < GAP_OK] + good[8:]
                log(f"  트레이 가운데 기준 앞 {dx*100:+.1f} cm 줄: 손이 닿는 후보 {len(rows)}개, 그중 손잡이 여유 {GAP_OK*100:.0f} cm 이상 {len(good)}개")
                for row in good[:8]:
                    g, where, wdeg, left, _, yaw, *_ = row
                    try:
                        whole_move(row)
                        chosen = row
                        break
                    except Abort as ex:
                        log(f"    탈락: 몸통 {wdeg:+.0f}, 왼쪽 {left:+.0f} cm, 손 yaw {yaw:+.0f} (여유 {g*100:.1f} cm): {ex}")
                if chosen is not None:
                    break
            if chosen is None:                                      # nothing with enough clearance: the best of the rest
                rest_rows.sort(key=lambda r: r[0], reverse=True)
                for row in rest_rows[:12]:
                    try:
                        whole_move(row)
                        chosen = row
                        break
                    except Abort:
                        continue
        finally:
            self.rest["right"] = saved_rest
        if chosen is None:
            raise NoPlace("트레이 위 어디에도(몸통을 돌려도) 병을 놓고 손을 빼는 자세가 나오지 않음")
        g, where, wdeg, left, dx, yaw, tgt, rw = chosen
        self.place_gap = g
        S["place_target"] = tgt; self.a.place_left = left
        self.place_yaw = yaw; self.place_waist = float(np.radians(wdeg)); self.place_rest = None
        self.ready_w = rw
        log(f"병 놓기 결정: 트레이 가운데에서 왼쪽 {left:+.0f} cm / 앞 {dx*100:+.1f} cm ({tgt[0]:.3f}, {tgt[1]:.3f}), 손 yaw {yaw:+.0f} deg, "
            f"몸통 {wdeg:+.0f} deg 돌림, 손잡이까지 최소 {g*100:.1f} cm ({where})")
        log(f"  손을 빼는 동안 손목과 로봇 몸통 사이 최소 {getattr(self, 'exit_body_gap', 9.0)*100:.1f} cm")
        if g < 0.01:
            log("  ⚠ 손잡이 여유 1 cm 미만: 트레이를 로봇 기준 오른쪽으로 옮기면 여유가 커짐")

    @staticmethod
    def shifted(S, d):
        """Copy of the scene with the tray moved by d (xy)."""
        S2 = dict(S); d = np.asarray(d, float)
        S2["handles"] = {k: dict(v, axis=np.asarray(v["axis"], float) + d, cap=np.asarray(v["cap"], float) + d) for k, v in S["handles"].items()}
        S2["tray_centre"] = np.asarray(S["tray_centre"], float) + d
        if S.get("tray_tag") is not None:
            S2["tray_tag"] = np.r_[np.asarray(S["tray_tag"], float)[:2] + d, np.asarray(S["tray_tag"], float)[2:]]
        return S2

    def tray_free_of_bottle(self, S, d):
        """Tray footprint (rough rectangle around the handles, tray body ahead of them) stays clear of the bottle all along the slide."""
        if "bottle_axis" not in S:
            return True
        b = np.asarray(S["bottle_axis"], float)[:2]; r = S.get("bottle_half", 0.03) + 0.03
        L = np.asarray(S["handles"]["left"]["axis"], float)[:2]; R = np.asarray(S["handles"]["right"]["axis"], float)[:2]
        u = (L - R) / np.linalg.norm(L - R); fw = np.array([u[1], -u[0]])
        if fw[0] < 0:
            fw = -fw
        for a in np.linspace(0, 1, 6):
            m = (L + R) / 2 + a * np.asarray(d, float)
            v = b - m; cu, cf = v @ u, v @ fw
            hu = np.linalg.norm(L - R) / 2 + 0.05
            du = max(0.0, abs(cu) - hu); df = max(0.0, -0.05 - cf, cf - 0.30)
            if np.hypot(du, df) < r:
                return False
        return True

    def quick_place_ok(self, S2):
        """Cheap test: a place pose (and the carry pose above it) the right hand reaches, with margin, near the tray middle."""
        zt = S2["zt"]; half = S2["bottle_half"]
        lift = max(v["h_top"] for v in S2["handles"].values()) + CARRY_CLEAR
        hz = BOTTLE_HC + S2.get("tray_h", 0.003) + PLACE_DROP
        L = np.asarray(S2["handles"]["left"]["axis"], float); R = np.asarray(S2["handles"]["right"]["axis"], float)
        uL = (L - R) / np.linalg.norm(L - R)
        q0 = self.home.copy()
        rw, _, _ = self.kin.ik("right", [READY["x"], -READY["y"], zt + READY["h"]], wrist_R("right", 0, READY["pitch"]), q0, iters=300)
        for left in (3.0, 0.0):
            tgt = np.asarray(S2["tray_centre"], float) + left / 100 * uL
            for yaw in (0.0, 10.0, 20.0):
                pp, _, _, _ = self.bottle_palm(tgt, zt, yaw, hz, half)
                ok = True
                for dz in (lift, 0.0):
                    _, ep, er = self.kin.ik("right", pp + [0, 0, dz] - self.bias_at("right", yaw, BOTTLE_PITCH), wrist_R("right", yaw, BOTTLE_PITCH), rw, rest=rw[ARM["right"]], iters=200)
                    if ep > 0.002 or er > 0.05:
                        ok = False; break
                if ok:
                    return True
        return False

    PUSH_OFF = 0.03                            # pushing: the hand comes down from above to this far outside the post, then in

    def push_poses(self, s, hd, zt):
        """Grasp pose on a handle post for pushing, the pose just outside it, and the pose above that (hand comes from above)."""
        p, n = self.handle_palm(s, hd, zt)
        out = p - self.PUSH_OFF * n
        above = np.r_[out[:2], zt + hd["h_top"] + 0.08]
        return p, out, above

    def push_hands(self, S, d):
        """Hands that can hold their handle for a slide by d: grasp / outside / above poses reachable before and after,
        and the hand stays clear of the bottle."""
        zt = S["zt"]; ok = []
        S2 = self.shifted(S, d)
        for s in ("left", "right"):
            r = self._push_ready[s]; good = True
            p, out, above = self.push_poses(s, S["handles"][s], zt)
            p2, _, _ = self.push_poses(s, S2["handles"][s], zt)
            for tgt in (p, out, above, p2):
                _, ep, er = self.kin.ik(s, tgt - self.bias_at(s, 0, HANDLE_PITCH), wrist_R(s, 0, HANDLE_PITCH), r, rest=r[ARM[s]], iters=200)
                if ep > 0.005 or er > 0.08:
                    good = False; break
            if good and "bottle_axis" in S:
                b = np.asarray(S["bottle_axis"], float)[:2]; rb = S.get("bottle_half", 0.03) + 0.07
                if min(np.linalg.norm(out[:2] - b), np.linalg.norm(p[:2] - b), np.linalg.norm(p2[:2] - b)) < rb:
                    good = False
            if good:
                ok.append(s)
        return ok

    def plan_push(self, S):
        """Smallest tray slide (one or both hands on the handles) after which the bottle can be put on it. None if there is none."""
        zt = S["zt"]
        self._push_ready = {}
        for s in ("left", "right"):
            self._push_ready[s], _, _ = self.kin.ik(s, [READY["x"], -SIGN[s] * READY["y"], zt + READY["h"]], wrist_R(s, 0, READY["pitch"]), self.home, iters=300)
        cands = []
        for dx in (0.0, -0.03, -0.06, -0.09, 0.03):
            for dy in (0.0, -0.03, -0.06, -0.09, -0.12, 0.03, 0.06):
                if dx or dy:
                    cands.append(np.array([dx, dy]))
        cands.sort(key=np.linalg.norm)
        best = None
        for d in cands:
            S2 = self.shifted(S, d)
            if min(v["axis"][0] for v in S2["handles"].values()) < S["x_edge"] + 0.06:
                continue                                            # tray would hang over the table edge
            if not self.tray_free_of_bottle(S, d):
                continue
            hands = self.push_hands(S, d)
            if not hands or not self.quick_place_ok(S2):
                continue
            if len(hands) == 2:
                return d, hands
            if best is None:
                best = (d, hands)                                   # one hand works: keep looking a little for two
        return best

    @staticmethod
    def joint_samples(start, way):
        """Sample the same joint interpolation as run_path, including both endpoints."""
        yield start
        q = start
        for end in way:
            n = max(1, int(np.ceil(np.max(np.abs(end[UPPER] - q[UPPER])) / 0.06)))
            for i in range(1, n + 1):
                yield q + (end - q) * (i / n)
            q = end

    def arm_gaps(self, S, start, way, thumb_n=None):
        g = b = 9.0
        for sample in self.joint_samples(start, way):
            g = min(g, self.handle_gap("right", sample, S, thumb=thumb_n is not None, thumb_n=thumb_n))
            b = min(b, self.body_gap(sample))
        return g, b

    def plan_withdrawal(self, S, pp, yaw):
        """Plan from the corrected release pose through ready before moving the elbow.
        The thumb stays folded until the lift ends. Only then may the wrist pitch change."""
        legs = self.exit_legs(pp, yaw)
        best = fallback = None
        margin = -np.inf
        for elbow in (None, (-0.8, 1.3), (-1.0, 1.5), (-1.2, 1.8), (-1.3, 2.0)):
            self.guard()
            q = self.rb.q_des.copy()
            moves = []
            g = b = 9.0
            try:
                for i, ((pt, y), speed) in enumerate(zip(legs, (0.010, 0.020, 0.020, 0.030))):
                    way, d = self.plan_cart({"right": (pt, y, BOTTLE_PITCH)}, q_from=q,
                                            elbow=elbow if i else None, ramp=i == 1 and elbow is not None)
                    gi, bi = self.arm_gaps(S, q, way, thumb_n=0.024 + 2 * S["bottle_half"])
                    g, b = min(g, gi), min(b, bi)
                    if g < GAP_MIN or b < BODY_MIN:
                        break
                    moves.append((way, d / speed))
                    q = way[-1]
            except Abort:
                continue
            if len(moves) != len(legs):
                continue
            route = self.plan_return(S, legs[-1][1], q, elbow)
            if route is None:
                if fallback is None:
                    fallback = moves
                continue
            extra = min(b - BODY_MIN, route.body_gap - BODY_MIN, g - GAP_MIN, route.handle_gap - 0.025)
            if extra > margin:
                margin = extra
                best = moves, route, elbow, g, b
            if margin >= 0.005:  # enough reserve; prefer the smaller swivel
                break
        if best is not None:
            moves, route, elbow, g, b = best
            name = "기본" if elbow is None else "팔꿈치를 바깥쪽으로 벌림"
            log(f"  손 빼기: {name}, 손잡이 여유 {g*100:.1f} cm, 몸통 여유 {b*100:.1f} cm")
            return moves, route
        if fallback is None:
            raise Abort("보정된 위치에서 손잡이와 몸통을 피하며 손을 뺄 경로가 없음")
        log("  팔만으로 준비 자세까지 갈 수 없음 -> 확인한 경로로 손을 뺀 뒤 후진 검토")
        return fallback, None

    def plan_return(self, S, yaw, start, elbow=None):
        """Plan the raised hand to ready, including the final joint move. No motor commands."""
        zt = S["zt"]
        p0, _ = self.kin.palm("right", start); p0 = p0 + self.bias_at("right", yaw, BOTTLE_PITCH)
        zo = zt + max(v["h_top"] for v in S["handles"].values()) + 0.03 + 0.055   # palm height with the hand's lower edge 3 cm above the handle tops
        hx = min(v["axis"][0] for v in S["handles"].values())
        xb = min(p0[0], hx - 0.13)                                  # behind the handle line (finger tips included)
        qh = np.where(np.isin(np.arange(29), ARM["right"]), self.raise_path["right"][-1], start); qh[WAIST_YAW] = 0.0
        up = ((p0[0], p0[1], max(zo, p0[2])), yaw, None)
        # Keep the wrist forward until it has crossed the torso. Pulling towards x=0.27..0.30
        # during the crossing left only 1.2..1.8 cm to the torso in the 13:10 run.
        high = max(zo + 0.04, p0[2] + 0.01)
        here = ((p0[0], p0[1], p0[2] + 0.01), yaw, 0.0)                # torso straight first, hand held: the turned torso's right side is what comes close to the hand (12-20 13:02)
        low = max(zo, p0[2])
        high_route = ("몸통 정면, 손을 높이 들어 앞 39 cm에서 오른쪽으로",
                      [here, ((p0[0], p0[1], high), yaw, None), ((0.39, -0.24, high), 0, None)])
        cands = [
            ("몸통 먼저 정면으로, 위로 올린 뒤 오른쪽 손잡이 위로", [here, up, ((0.27, -0.27, low), 0, None)]),
            ("몸통 먼저 정면으로, 위로 올린 뒤 오른쪽 (앞쪽)", [here, up, ((0.30, -0.24, low), 0, None)]),
            ("위로 더 올린 뒤 오른쪽 손잡이 위로 넘어감", [up, ((0.27, -0.27, low), 0, 0.0)]),
            ("위로 더 올린 뒤 오른쪽 (앞쪽)", [up, ((0.30, -0.24, low), 0, 0.0)]),
            ("뒤로 먼저 (손잡이 줄 뒤로) 그 다음 오른쪽", [((xb, p0[1], p0[2]), yaw, None), ((xb, -0.27, p0[2]), 0, 0.0)]),
            ("지금 높이로 바로 오른쪽", [((0.27, -0.27, p0[2]), 0, 0.0)]),
        ]
        cands.insert(0 if elbow is not None else 2, high_route)
        # Clear the post vertically before straightening the waist. The 13:30 run
        # nudged the tray during the low waist turn, before the lateral crossing.
        lift_first = ("손잡이 위로 먼저 올리고 몸통 정면, 오른쪽으로",
                      [((p0[0], p0[1], high), yaw, None), ((p0[0], p0[1], high), yaw, 0.0),
                       ((0.39, -0.24, high), 0, None)])
        cands.insert(0, lift_first)
        for candidate in cands:
            name, legs = candidate
            pitches = (BOTTLE_PITCH, 15.0, 0.0) if candidate is high_route else (BOTTLE_PITCH,)
            for pitch in dict.fromkeys(pitches):
                self.guard()
                q = start
                moves = []
                g = b = 9.0
                try:
                    for leg in legs:
                        pt, y, w = leg
                        pv = BOTTLE_PITCH if leg is here else pitch
                        way, d = self.plan_cart({"right": (pt, y, pv)}, q_from=q, waist=w, loose=True, elbow=elbow)
                        gi, bi = self.arm_gaps(S, q, way)
                        g, b = min(g, gi), min(b, bi)
                        if g < 0.025 or b < BODY_MIN:
                            break
                        tw = 0.0 if w is None else abs(w - q[WAIST_YAW]) / WAIST_SPEED
                        moves.append((way, max(d / 0.08, tw)))
                        q = way[-1]
                except Abort:
                    continue
                if len(moves) != len(legs):
                    continue
                gi, bi = self.arm_gaps(S, q, [qh])
                g, b = min(g, gi), min(b, bi)
                if g >= 0.025 and b >= BODY_MIN:
                    return ReturnPlan(moves, qh, f"{name}, 손 숙임 {pitch:.0f} deg", g, b)
        return None

    def run_return(self, route):
        log(f"  돌아가는 길: {route.name} (손잡이 여유 {route.handle_gap*100:.1f} cm, 몸통 여유 {route.body_gap*100:.1f} cm)")
        for way, duration in route.moves:
            self.run_path(way, T=duration)
            if self.live:
                time.sleep(0.25)
        self.run_path([route.ready], speed=0.5)

    def walk_out(self, S, yaw):
        """No arm-only way home is clear of the handles and of the robot's own body (12-20 user: then walk). The robot
        steps straight back with the hand held where it is between the handles, lowers the arm out there, looks at
        the table again and walks back in. Sets self.S to the scene seen from the new place."""
        # hand above the handle tops first, if the arm can (the body sways sideways a few cm with every step)
        p0, _ = self.kin.palm("right", self.rb.q_des); p0 = p0 + self.bias_at("right", yaw, BOTTLE_PITCH)
        zo = S["zt"] + max(v["h_top"] for v in S["handles"].values()) + 0.03 + 0.055
        for z in (zo, (zo + p0[2]) / 2):
            if z <= p0[2] + 0.005:
                break
            try:
                way, d_ = self.plan_cart({"right": ((p0[0], p0[1], z), yaw, BOTTLE_PITCH)})
            except Abort:
                continue
            b = min(self.body_gap(x) for x in way)
            if b >= BODY_MIN - 0.005:
                log(f"  걷기 전에 손을 {(z - p0[2])*100:.0f} cm 더 올림 (손 아래쪽이 손잡이 꼭대기보다 {(z - 0.055 - zo + 0.085)*100:.0f} cm 위, 몸통까지 {b*100:.1f} cm)")
                self.run_path(way, T=d_ / 0.04)
                break
        g0 = self.handle_gap("right", self.rb.q_des, S, thumb=False)
        qh = np.where(np.isin(np.arange(29), ARM["right"]), self.raise_path["right"][-1], self.rb.q_des); qh[WAIST_YAW] = 0.0
        bh = min(self.body_gap(self.rb.q_des + a * (qh - self.rb.q_des)) for a in np.linspace(0, 1, 15))
        log(f"  걸어 나올 때 손잡이 옆 여유 {'충분(손잡이보다 위)' if g0 > 1 else f'{g0*100:.1f} cm'}, 나온 뒤 팔을 내리는 동안 몸통까지 최소 {bh*100:.1f} cm")
        if self.a.no_walk:
            raise Abort("팔만으로 돌아갈 길이 없음 (손잡이 / 몸통에 걸림) 그리고 --no-walk 라서 걸어 나올 수 없음")
        # torso straight before walking, hand held where it is, if that keeps the wrist off the body: walking with the
        # torso turned 30 deg and the arm out front was unsteady (12-20 13:02)
        if abs(float(self.rb.q_des[WAIST_YAW])) > 0.02:
            p1, _ = self.kin.palm("right", self.rb.q_des); p1 = p1 + self.bias_at("right", yaw, BOTTLE_PITCH)
            try:
                way, _ = self.plan_cart({"right": (p1, yaw, BOTTLE_PITCH)}, waist=0.0)
            except Abort as ex:
                log(f"  몸통은 돌린 채로 걸음 ({ex})")
            else:
                b = min(self.body_gap(x) for x in way); g = min(self.handle_gap("right", x, S, thumb=False) for x in way)
                if b >= BODY_MIN - 0.005 and g >= 0.02:
                    log(f"  걷기 전에 몸통을 정면으로 (손은 그 자리, 몸통까지 {b*100:.1f} cm)")
                    self.run_path(way, T=abs(float(self.rb.q_des[WAIST_YAW])) / WAIST_SPEED)
                else:
                    log(f"  몸통은 돌린 채로 걸음 (정면으로 돌리면 몸통까지 {b*100:.1f} / 손잡이까지 {g*100:.1f} cm)")
        if not self.live:
            log(f"  (계획 모드) 실행하면 손을 든 채 뒤로 {WALK_OUT*100:.0f} cm 걸어 나온 뒤, 영상으로 실제 거리를 확인하고 팔을 내림")
            self.run_path([qh])
            return

        def midpoint(scene):
            return np.mean([scene["handles"][s]["axis"] for s in ("left", "right")], axis=0)

        start = midpoint(S)
        gone = 0.0
        for k in range(3):
            self.guard()
            want = WALK_OUT - gone
            self.step(f"팔만으로 돌아갈 길이 없음 -> 손을 든 채 뒤로 {want*100:.0f} cm 걸어 나옴" if k == 0 else f"덜 걸어 나옴 -> 뒤로 {want*100:.0f} cm 더")
            T = want / WALK_V + WALK_LAG
            self.guard()
            if not self._walk_command((-WALK_V, 0., 0.), T, guarded=True):
                raise Abort("팔을 든 채 후진 중 응답 시간 초과 · 추가 보행 보류")
            self.guard()
            self.rb.leg_peak = 0.0
            self.kin.set_up(self.rb.up_W())
            S2 = self.vis.scene()                                   # how far did it really go? (13:02: hardly at all, then the arm came down onto the tray)
            self.guard()
            if any(key not in S2 for key in ("handles", "tray_centre")):
                raise Abort("후진 뒤 손잡이가 안 보여 팔 회수 경로를 확인할 수 없음")
            prev = gone
            gone, side = midpoint(S2) - start
            log(f"    -> 손잡이 기준 누적 후진 {gone*100:+.1f} cm / 왼쪽 {-side*100:+.1f} cm (이번 후진 {(gone-prev)*100:+.1f} cm)")
            if abs(side) >= WALK_OUT_SIDE or gone - prev < 0.01:
                log("  ⚠ 옆으로 치우치거나 후진이 부족해 추가 보행 중지 -> 현재 위치에서 팔 회수 경로 재계산")
                break
            if gone >= WALK_OUT - 0.05:
                break
        # arm down only along a way that stays clear of the handles as they are seen now
        self.step("후진 뒤 현재 위치에서 경로를 확인하고 오른팔 회수")
        self.guard()
        qn = self.rb.q_des.copy(); qn[WAIST_YAW] = 0.0
        qh = np.where(np.isin(np.arange(29), ARM["right"]), self.raise_path["right"][-1], qn)
        path = np.linspace(self.rb.q_des, qh, 25)
        g = min(self.handle_gap("right", q, S2, thumb=False) for q in path)
        b = min(self.body_gap(q) for q in path)
        log(f"  준비 자세 직행 경로: 손잡이 여유 {'충분' if g > 1 else f'{g*100:.1f} cm'}, 몸통 여유 {b*100:.1f} cm")
        if gone >= WALK_OUT - 0.05 and abs(side) < WALK_OUT_SIDE and g >= 0.025 and b >= BODY_MIN:
            self.run_path([qh], speed=0.4)
        else:
            route = self.plan_return(S2, yaw, self.rb.q_des)
            if route is None:
                raise Abort("후진 뒤 손잡이와 몸통을 피할 수 있는 팔 회수 경로가 없음")
            self.run_return(route)
        self.lower_arm("right")
        self.guard()
        self.returning_right = False
        self.step("책상을 다시 보고 제자리로 걸어 들어감")
        S2 = self.vis.scene()
        if any(key not in S2 for key in ("handles", "tray_centre")):
            raise Abort("뒤로 걸은 뒤 트레이 손잡이 인식 실패 (기록 폴더의 view 사진 확인)")
        S2 = self.auto_stance(S2)
        if "lid" not in S2 and "lid" in S:
            S2["lid"] = S["lid"]
        try:
            self.precheck(S2, False)
        except Abort as ex:
            self.skip_handles = True
            log(f"  ⚠ 걸어 들어온 자리에서 손잡이에 손이 닿지 않음 ({ex}) -> 손잡이 잡기 생략")
        self.S = S2

    def push_tray(self, S, d, hands):
        """Hands on the handles (from above), slide the tray by d along the table, let go, arms down (camera view clear)."""
        zt = S["zt"]
        names = {"left": "왼손", "right": "오른손"}
        self.step(f"트레이 밀기: {'+'.join(names[s] for s in hands)}으로 손잡이를 잡고 앞뒤 {d[0]*100:+.0f} / 좌우 {d[1]*100:+.0f} cm 옮김 (+ = 앞 / 왼쪽)")
        self.bias = {s: default_bias(s, 0, HANDLE_PITCH) for s in ("left", "right")}
        self.bias_h = {s: np.array(HAND_BIAS0, float) for s in ("left", "right")}
        for s in hands:
            if s not in self.raised:
                self.hands.shape([s], H_OPEN)
                self.raise_arm(s, S)
        self.hands.shape(hands, [0, 1000, 120, 120, 120, 120], 0.8)
        P = {s: self.push_poses(s, S["handles"][s], zt) for s in hands}
        self.cart({s: (P[s][2], 0, HANDLE_PITCH) for s in hands}, speed=0.08)          # above, outside the post
        self.cart({s: (P[s][1], 0, HANDLE_PITCH) for s in hands}, speed=0.04)          # straight down beside it
        self.cart({s: (P[s][0], 0, HANDLE_PITCH) for s in hands}, speed=0.025)         # in, palm on the post
        self.rb.int_on = False
        self.push_grasp = (S, tuple(hands), self.rb.q_des.copy())
        self.gripping_handles = True
        res = self.hands.close_fingers(hands, target=1000, thumb_flex=650)
        for s, (pos, n_contact) in res.items():
            log(f"  {s} 손가락 위치 {pos.astype(int).tolist()}, 기둥에 걸린 손가락 {n_contact}개")
        self.step("트레이를 천천히 밂")
        self.cart({s: (P[s][0] + np.r_[d, 0.004], 0, HANDLE_PITCH) for s in hands}, speed=0.025)   # 4 mm up: slide, no pressing
        self.settle(0.5)
        self.step("손잡이를 놓고 옆으로 완전히 뺀 뒤 위로 올림")
        self.release_handles()
        self.hands.shape(hands, H_OPEN, 0.6)
        self.go_home()
        self.settle(1.0)

    def precheck(self, S, do_bottle):
        """Before taking over the arms: are the grasp / place / handle poses within reach from where the robot stands?"""
        zt = S["zt"]; bad = []
        ready = {}
        for s in ("left", "right"):
            ready[s], _, _ = self.kin.ik(s, [READY["x"], -SIGN[s] * READY["y"], zt + READY["h"]], wrist_R(s, 0, READY["pitch"]), self.home, iters=300)
        todo = []
        if do_bottle:
            pg, n, _, _ = self.bottle_palm(S["bottle_axis"], zt, BOTTLE_YAW, BOTTLE_HC, S["bottle_half"])
            self.choose_place_pose(S)
            ready["right_w"] = self.ready_w
            pp, _, _, _ = self.bottle_palm(S["place_target"], zt, self.place_yaw, BOTTLE_HC + 0.007, S["bottle_half"])
            todo += [("병 접근", "right", pg - PRE_BACK * n, BOTTLE_YAW, BOTTLE_PITCH), ("병 잡기", "right", pg, BOTTLE_YAW, BOTTLE_PITCH),
                     ("트레이에 놓기", "right_w", pp, self.place_yaw, BOTTLE_PITCH)]
        # final step (both hands on the handles): side approach, else from above; if neither reaches, skip only that
        # step instead of refusing the whole run (12-20 user: do not stop)
        self.handle_above = {}; self.skip_handles = False; hbad = []
        for s in ("left", "right"):
            p, out, above = self.push_poses(s, S["handles"][s], zt)
            _, n = self.handle_palm(s, S["handles"][s], zt)
            e = {}
            errors = {}
            for nm, tgt in (("grasp", p), ("side", p - PRE_BACK * n), ("out", out), ("above", above)):
                _, ep, er = self.kin.ik(s, tgt - self.bias_at(s, 0, HANDLE_PITCH), wrist_R(s, 0, HANDLE_PITCH), ready[s], rest=ready[s][ARM[s]], iters=300)
                errors[nm] = f"위치 오차 {ep*1000:.1f} mm, 방향 오차 {np.degrees(er):.1f}°"
                e[nm] = ep if np.isfinite([ep, er]).all() and er < 0.08 else np.inf
            if e["grasp"] > 0.006:
                hbad.append(f"{s} 손잡이 잡기({errors['grasp']})")
            elif e["side"] > 0.006:
                if e["out"] < 0.006 and e["above"] < 0.006:
                    self.handle_above[s] = True
                    log(f"  {s} 손잡이: 옆 10 cm 접근은 안 닿음 -> 위에서 내려와 잡음")
                else:
                    hbad.append(f"{s} 손잡이 옆 접근({errors['side']})")
        if hbad:
            if not do_bottle:
                bad += hbad
            else:
                self.skip_handles = True
                log("  ⚠ 마지막 손잡이 잡기는 손이 닿지 않아 생략 (병 놓기만 함): " + ", ".join(hbad))
        for name, s, p, yaw, pitch in todo:
            r = ready[s]; s = s.replace("_w", "")
            _, ep, er = self.kin.ik(s, p - self.bias_at(s, yaw, pitch), wrist_R(s, yaw, pitch), r, rest=r[ARM[s]], iters=300)
            if ep > 0.006 or er > 0.08:
                bad.append(f"{name}({ep*1000:.0f} mm)")
        if bad:
            hx = [S["handles"][k]["axis"][0] for k in ("left", "right")]
            hint = f" (손잡이 앞 거리 좌우 {hx[0]*100:.1f} / {hx[1]*100:.1f} cm, 기준 {STANCE_X*100:.1f} cm)"
            raise Abort("현재 위치에서 계획한 손바닥 위치·방향 미충족 · " + ", ".join(bad) + hint)
        log("도달 가능 확인: 모든 목표 자세 OK")

    # ------------------------------------------------------------------ phases
    def report(self, S):
        log(f"책상 높이 {S['zt']:.3f} m, 앞 모서리 x={S['x_edge']:.3f} m, 카메라 기울기 보정 {S['tilt_deg']:.1f} deg")
        if "lid" in S:
            log(f"병: 축 ({S['bottle_axis'][0]:.3f}, {S['bottle_axis'][1]:.3f}), 높이 {S['bottle_h']*100:.1f} cm, 반폭 {S['bottle_half']*100:.1f} cm")
        if "handles" in S:
            for k, v in S["handles"].items():
                log(f"손잡이 {k}: 축 ({v['axis'][0]:.3f}, {v['axis'][1]:.3f}), 받침 위 {v['h_puck']*100:.1f} cm, 꼭대기 {v['h_top']*100:.1f} cm")
            log(f"손잡이 간격 {S['handle_sep']*100:.1f} cm, 손잡이가 몸쪽일 때 추정한 트레이 가운데 ({S['tray_centre'][0]:.3f}, {S['tray_centre'][1]:.3f})")

    def vis_correct(self, sides, reloc, exclude, yaw=0.0, pitch=HANDLE_PITCH):
        if self.a.no_vis:
            return
        failed = []
        for s in sides:
            d, msg = self.vis.measure_hand(s, reloc["PL"], reloc["h"], reloc["info"]["q"], exclude,
                                           isolate=len(sides) == 2)
            f_, n_, t_ = hand_axes(s, yaw, pitch)
            # At the two-hand observation pose the rim can enter the hand
            # cloud (1220_212651: +46 mm instead of about -20 mm).
            if len(sides) == 2 and d is not None and abs(d @ n_ - HAND_BIAS0[0]) > .040:
                d, msg = None, f"손바닥 법선 보정값이 기본값에서 40 mm 넘게 벗어남 ({msg})"
            if len(sides) == 2 and self.simple_grasp and (d is None or not np.isfinite(d).all()):
                failed.append((s, msg))                             # 11:22/11:23: no stop, borrow the other hand below
                continue
            if getattr(self.a, "keep_grip", False) and (d is None or not np.isfinite(d).all()):
                raise Abort(f"{s} 손 영상 보정 실패 · 파지 유지 시험 진입 보류 ({msg})")
            if d is None:
                log(f"  ⚠ {s} 손 영상 보정 불가: {msg} -> 기존 보정값 {np.round(self.bias_h[s]*1000).tolist()} mm 유지")
            else:
                self.bias[s] = d
                self.bias_h[s] = np.array([d @ n_, d @ t_, d @ f_])
                log(f"  {s} 손 실제 위치 보정: {msg}")
        for s, msg in failed:
            other = "left" if s == "right" else "right"
            f_, n_, t_ = hand_axes(s, yaw, pitch)
            if other not in [x for x, _ in failed]:
                # Same pose and moment: the other hand's (mirror-encoded) correction shares the camera/arm error.
                self.bias_h[s] = self.bias_h[other].copy()
                src = f"{other} 손 보정값"
            else:
                src = "기존 보정값"
            bn, bt, bf = self.bias_h[s]
            self.bias[s] = bn * n_ + bt * t_ + bf * f_
            log(f"  ⚠ {s} 손 영상 보정 불가: {msg} -> {src} {np.round(self.bias_h[s]*1000).tolist()} mm 사용하고 계속")

    def check_grip(self, when):
        """Bottle still in the hand? Gone = the fingers have run (nearly) shut, or the fingertip sensors that felt the
        bottle at the grasp all read nothing while the fingers closed further.
        12-20 11:37: fingers that only crept shut a little under the squeezing current (ring +129, little +224) were
        taken for a lost bottle; the recovery then opened the hand 16 cm above the tray and the bottle fell. The
        fingertip sensors still read 136..252 at that moment, so creeping alone no longer counts."""
        if not self.live:
            return
        pos, cur = self.hands.grip_report("right", f"{when} 확인: ")
        tch = self.hands.touch("right")
        more = pos[2:6] - self.grip0[2:6]
        shut = np.sum(pos[2:6] > 930) >= 3
        felt = self.touch_alive and tch is not None and float(np.max(tch)) >= 25
        crept = np.sum(more > 120) >= 2
        if shut or (crept and self.touch_alive and not felt) or (not self.touch_alive and np.sum(more > 300) >= 3):
            self.holding = False
            raise Abort(f"{when} 병을 놓침 (손가락이 끝까지 감기거나 촉각이 사라짐)")
        if crept:
            log(f"  손가락이 더 감겼지만(최대 +{int(more.max())}) " + ("촉각으로 병이 손 안에 있음을 확인" if felt else "끝까지 감기지 않아 병을 쥔 것으로 봄") + " -> 계속")

    def approach_bottle(self, S):
        zt = S["zt"]; half = S["bottle_half"]
        self.step("오른팔을 책상 위 준비 자세로 올림")
        self.hands.shape(["right"], H_OPEN)
        self.raise_arm("right", S)
        pg, n, fh, f = self.bottle_palm(S["bottle_axis"], zt, BOTTLE_YAW, BOTTLE_HC, half)
        self.step("병 오른쪽 뒤 10 cm 지점으로 접근")
        approach = []
        for h, speed in ((0.05, 0.10), (0.0, 0.06)):
            start = self.rb.q_des.copy()
            pre = pg - PRE_BACK * n + [0, 0, h]
            way = self.cart({"right": (pre, BOTTLE_YAW, BOTTLE_PITCH)}, speed=speed)
            reverse = way[-2::-1] + [start]
            distance = np.linalg.norm(self.kin.palm("right", start)[0] - self.kin.palm("right", way[-1])[0])
            approach.append((reverse, distance / speed))
        self.settle()
        axis = S["bottle_axis"]
        if self.live:
            r = self.vis.relocate(S, ["bottle"])
            if r["bottle"] is None:
                log("  ⚠ 병 태그가 안 보임 -> 처음 위치로 진행")
            else:
                axis = S["bottle_axis"] + r["bottle"]; zt = zt + r["dz"]
                log(f"  병 위치 재측정: 이동 {np.round(r['bottle'] * 1000).tolist()} mm")
            self.vis_correct(["right"], r, [(axis, 0.075)], BOTTLE_YAW, BOTTLE_PITCH)
        pg, n, fh, f = self.bottle_palm(axis, zt, BOTTLE_YAW, BOTTLE_HC, half)
        return pg, n, fh, zt, axis, approach

    def bottle_phase(self, S):
        for attempt in range(2):
            pg, n, fh, zt, axis, approach = self.approach_bottle(S)
            try:
                moves = self.plan_bottle_entry(S, pg, n, fh, zt)
                break
            except NoBottleEntry:
                if attempt or self.a.no_walk:
                    raise
                corrected = dict(S, bottle_axis=axis, zt=zt)
                S = self.retry_bottle_stance(corrected, approach, self.requested_left)
        half = S["bottle_half"]
        self.step("손바닥을 병 옆면에 붙임")
        for way, duration in moves:
            self.run_path(way, T=duration)
        self.settle(0.25)
        self.step("병을 쥠")
        self.rb.int_on = False
        t0 = self.hands.touch("right") if self.live else None
        res = self.hands.close_fingers(["right"], target=800, thumb_flex=550, push=120)["right"]
        log(f"  손가락 위치 {res[0].astype(int).tolist()}, 물체에 걸린 손가락 {res[1]}개")
        if self.live and res[1] < 2:
            self.hands.shape(["right"], H_OPEN)
            self.rb.int_on = True
            self.cart({"right": (pg - 0.06 * n + [0, 0, 0.03], BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.06)
            raise Abort("병이 손에 잡히지 않음 (손가락이 끝까지 감김)")
        grip0 = res[0]
        if self.live and self.a.grip > 0:
            grip0 = self.hands.squeeze("right", [2, 3, 4, 5, 0], self.a.grip)
            self.hands.grip_report("right", f"전류 {self.a.grip} 으로 쥔 뒤: ")
            t1 = self.hands.touch("right")
            if t0 is not None and t1 is not None:
                log(f"  촉각 변화(엄지..새끼) {(t1 - t0).astype(int).tolist()}")
                self.touch_alive = bool(np.max(t1 - t0) >= 40 and np.max(t0) < 25)     # sensors answered to this grasp
                log("  촉각센서: " + ("병을 쥔 것이 느껴짐 -> 놓쳤는지 확인하는 데 사용" if self.touch_alive else "반응 없음 -> 손가락 위치로만 확인"))
            if np.sum(grip0[2:6] > 930) >= 3:
                self.hands.shape(["right"], H_OPEN)
                self.rb.int_on = True
                self.cart({"right": (pg - 0.06 * n + [0, 0, 0.03], BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.06)
                raise Abort("세게 쥐자 손가락이 끝까지 감김 = 병이 손 안에 없음")
        self.grip0 = grip0
        self.holding = True; self.rb.int_on = True; self.pick = pg
        self.step("3 cm 들어 올려 확인")
        self.cart({"right": (pg + [0, 0, 0.03], BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.04)
        self.settle(0.5)
        self.check_grip("들어 올리는 중")
        lift = max(v["h_top"] for v in S["handles"].values()) + CARRY_CLEAR
        c = S["place_target"]
        pp, n2, fh2, f2 = self.bottle_palm(c, zt, self.place_yaw, BOTTLE_HC + S.get("tray_h", 0.003) + PLACE_DROP, half)
        self.step(f"{lift*100:.0f} cm 들어 올려 손잡이 위로 넘김")
        yaw = self.place_yaw
        way, dist = self.plan_carry(pg + [0, 0, lift], BOTTLE_YAW, None)
        self.run_path(way, T=dist / 0.08)
        ready_rest = self.rest.get("right")
        if self.place_rest is not None:                             # elbow posture chosen for handle clearance
            self.rest["right"] = self.place_rest
        uL = np.asarray(S["handles"]["left"]["axis"], float) - np.asarray(S["handles"]["right"]["axis"], float); uL /= np.linalg.norm(uL)
        for k in range(7):                                          # out of reach (hand offset changed after the grasp)? shift right 1 cm at a time
            try:
                way, dist = self.plan_carry(pp + [0, 0, lift], yaw, self.place_waist, seeds=[self.ready_w] if getattr(self, "ready_w", None) is not None else [])
                break
            except Abort as ex:
                if k == 6:
                    raise
                c = np.asarray(S["place_target"], float) - 0.01 * uL
                S["place_target"] = c; self.a.place_left -= 1.0
                pp, n2, fh2, f2 = self.bottle_palm(c, zt, yaw, BOTTLE_HC + S.get("tray_h", 0.003) + PLACE_DROP, half)
                log(f"  ⚠ 트레이 위 목표에 손이 닿지 않음 ({ex}) -> 놓을 자리를 1 cm 오른쪽으로: 가운데에서 왼쪽 {self.a.place_left:.0f} cm")
        if self.place_waist:
            log(f"  몸통을 왼쪽으로 {np.degrees(self.place_waist):.0f} deg 돌리면서 옮김")
        self.run_path(way, T=max(dist / 0.08, abs(self.place_waist - float(self.rb.q_des[WAIST_YAW])) / WAIST_SPEED))
        if self.live:
            time.sleep(0.25)
        self.check_grip("트레이 위로 옮기는 중")
        if self.live and not self.a.no_vis:
            for k in range(2):                                      # look where the bottle really hangs over the tray, and shift
                self.settle()
                e, msg = self.vis.place_error(S)
                if e is None:
                    log(f"  ⚠ 놓을 위치 영상 확인 불가: {msg} -> 계산한 위치에 그대로 놓음")
                    break
                log(f"  병이 놓을 자리에서 벗어난 양: 앞 {-e[0]*1000:+.0f} / 왼쪽 {-e[1]*1000:+.0f} mm ({msg})")
                if np.linalg.norm(e) < 0.006:
                    break
                if np.linalg.norm(e) > 0.09:
                    log("  ⚠ 벗어난 양이 너무 큼 -> 측정을 믿지 않고 그대로 놓음")
                    break
                # do not let the correction push the hand into a handle: shrink it until the put-down keeps GAP_MIN
                for frac in (1.0, 0.75, 0.5, 0.25, 0.0):
                    try:
                        g, _ = self.place_path_gap(yaw, S, self.rb.q_des, pp=pp + np.r_[frac * e, 0.0])
                    except Abort:
                        g = -1.0                                    # that corrected pose is out of reach: try less
                    if g >= GAP_MIN or frac == 0.0:
                        break
                if frac < 1.0:
                    log(f"  보정을 {frac*100:.0f}%만 적용 (전부 적용하면 손잡이 여유 부족). 예상 여유 {g*100:.1f} cm")
                e = frac * e
                if not np.any(e):
                    break
                try:
                    self.cart({"right": (pp + np.r_[e, lift], yaw, BOTTLE_PITCH)}, speed=0.04)
                    pp = pp + np.r_[e, 0.0]
                except Abort as ex:
                    log(f"  ⚠ 보정한 위치는 팔이 닿지 않음 ({ex}) -> 지금 위치에 놓음")
                    break
        self.step("트레이에 내려놓음" + (f" (가운데에서 왼쪽 {self.a.place_left:.0f} cm)" if self.a.place_left else " (가운데)"))
        self.cart({"right": (pp + [0, 0, 0.03], yaw, BOTTLE_PITCH)}, speed=0.035)     # slower (12-20 user)
        # 12-20 01:26: the bottle (narrow, tall) fell over as the hand opened. Seat it: arm compliant (no integral
        # push), go a little below the expected contact so the bottom is surely on the tray, then open slowly,
        # fingers first, thumb last.
        self.rb.int_on = False
        self.cart({"right": (pp - [0, 0, SEAT_PRESS], yaw, BOTTLE_PITCH)}, speed=0.010)
        self.settle(0.4)
        # 12-20 12:05 user: the thumb, opened here, hit the lid disc and tipped the bottle. Now only the four fingers
        # open; the thumb stays closed (held where it is, no longer pressing) and leaves backwards with the hand.
        cur = self.hands.cmd["right"].copy() if self.live else np.zeros(6)
        if self.live:
            cur[0:2] = self.hands.get("right")[0:2]                 # thumb: hold the measured position (ends the current squeeze)
        tgt = cur.copy(); tgt[2:6] = 0
        for a in np.linspace(0.2, 1.0, 5):                          # fingers off the bottle, slowly
            self.hands.shape(["right"], cur + a * (tgt - cur), 0.25)
        self.settle(0.3)
        if self.live:
            for k in range(4):                                      # really straight? bent fingers would drag the bottle along
                m = self.hands.get("right")
                if np.all(m[2:6] < 70):
                    break
                self.hands.shape(["right"], tgt, 0.4)
            else:
                log(f"  ⚠ 손가락이 다 펴지지 않음 {m.astype(int).tolist()} -> 그대로 손을 뺌")
            tgt[0] = max(0.0, tgt[0] - 25)                          # thumb: off the pressure only (2.5 % of its travel), not opened
            self.hands.shape(["right"], tgt, 0.3)
        self.holding = False
        self.returning_right = True
        self.rest["right"] = ready_rest
        withdrawal, route = self.plan_withdrawal(S, pp, yaw)
        self.guard()
        self.step(f"엄지는 접은 채로 손을 몸쪽으로 {EXIT_BACK*100:.0f} cm 빼고, 손끝을 병에서 멀어지게 {EXIT_TURN:.0f} deg 돌린 뒤 위로 올림")
        for i, (way, duration) in enumerate(withdrawal):
            if i == 3:
                self.rb.int_on = True
            self.run_path(way, T=duration)
            if self.live:
                time.sleep(0.25)
        self.guard()
        self.hands.shape(["right"], H_FLAT, 0.6)
        S["lid"] = np.r_[c, zt + S["bottle_h"]]
        self.step("오른팔을 준비 자세로 되돌림")
        if route is not None:
            self.run_return(route)
        else:
            self.walk_out(S, yaw - EXIT_TURN)
        self.returning_right = False

    def handle_frame(self, s, q):
        p, R = self.kin.palm(s, q)
        n, t, f = self.bias_h[s]
        return p + R @ [f, SIGN[s]*n, t], R

    def handle_exit_gap(self, s, q, hd):
        """Horizontal clearance of the open fingers and opposed thumb during ascent."""
        p, R = self.handle_frame(s, q)
        # The finger slab extends 12 mm inward. Use both ends so a turned
        # wrist cannot clear the cap with the palm while leaving the index under it.
        n = SIGN[s] * R[:2, 1]
        n = n / np.linalg.norm(n)
        fingers = [p + R @ [x, SIGN[s]*.012, z] for x in (0., TIP_F)
                   for z in (-HALF_SPAN, INDEX_TOP)]
        thumb = p + R @ [-.030, SIGN[s]*.090, .020]
        return min(min(min((c - a[:2]) @ n for a in fingers),
                       np.linalg.norm(c - thumb[:2]) - .010) - radius
                   for c, radius in ((hd["axis"], R_POST), (hd["cap"], CAP_RADIUS)))

    def plan_handle_exit(self, S, start, sides, stage=None):
        """Move out level, rise separately, then reconnect to the outside entry pose."""
        lateral, above, heights = {}, {}, {}
        for s in sides:
            p, R = self.handle_frame(s, start)
            hd = S["handles"][s]
            yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
            pitch = np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1)))
            f, n, _ = hand_axes(s, yaw, 0.)
            # Keep the opposed thumb behind the cap as it passes the post.
            back = max(0., .027 - (hd["axis"] - p[:2]) @ f[:2])
            off = min((hd[k] - p[:2]) @ n[:2] for k in ("axis", "cap"))
            out = p - max(0., HANDLE_EXIT - off)*n - back*f
            lateral[s] = (out, yaw, pitch)
            heights[s] = p[2]
            high = out.copy()
            high[2] = (self.handle_frame(s, stage)[0][2] if stage is not None
                       else S["zt"] + hd["h_top"] + .080)
            above[s] = (high, yaw, pitch)
        q, moves = start, []
        for targets, speed in ((lateral, .025), (above, .030), (None, .035)):
            if targets is None:
                if stage is None:
                    break
                way = [stage]
                dist = max(np.linalg.norm(self.handle_frame(s, stage)[0] -
                                          self.handle_frame(s, q)[0]) for s in sides)
            else:
                way, dist = self.plan_cart(targets, q_from=q)
            for sample in self.joint_samples(q, way):
                for s in sides:
                    p, R = self.handle_frame(s, sample)
                    tip = p + R @ [TIP_F, 0., -HALF_SPAN]
                    thumb = p + R @ [-.030, SIGN[s]*.090, .020]
                    if not moves and abs(p[2] - heights[s]) > .002:
                        raise Abort(f"{s} 손을 수평으로 뺄 수 없음")
                    if moves and self.handle_exit_gap(s, sample, S["handles"][s]) < EXIT_MARGIN:
                        raise Abort(f"{s} 손이 손잡이 판 밖으로 충분히 빠지지 않음")
                    if self.body_gap(sample, s) < BODY_MIN or tip[2] < S["zt"] + .003:
                        raise Abort(f"{s} 손 회수 중 몸통 또는 책상 여유 부족")
                    if np.linalg.norm(thumb[:2] - S["handles"][s]["cap"]) < .045:
                        raise Abort(f"{s} 손 회수 중 엄지와 손잡이 판 여유 부족")
                    if "lid" in S and min(np.linalg.norm(a[:2] - S["lid"][:2])
                                          for a in (p, tip, thumb)) < .070:
                        raise Abort(f"{s} 손 회수 중 병 여유 부족")
            moves.append((way, dist / speed))
            q = way[-1]
        return moves

    def check_index_overlap(self, handles, way):
        # The probe poses share the original horizontal tray centre and yaw.
        # Only the horizontal overlap is relevant once the tray starts moving.
        for q in way:
            for s in ARM:
                p, R = self.handle_frame(s, q)
                tray_lift.check_index_overlap(s, tray_lift.index_edge(s, p, R), handles[s])

    @staticmethod
    def rim_clearance(S, p, R):
        tip = p + R @ [TIP_F, 0., -HALF_SPAN]
        return tip[2] - S["zt"] - S.get("tray_h", .003) - RIM_HEIGHT

    def check_outer_entry(self, S, side, q, target, *, descending):
        p, R = self.handle_frame(side, q)
        margin = self.rim_clearance(S, p, R)
        gap = self.handle_exit_gap(side, q, S["handles"][side])
        if not np.isfinite([*p, *R.ravel(), gap, margin]).all() or margin < ENTRY_MARGIN:
            raise Abort(f"{side} 옆벽 위 새끼손가락 여유 부족 ({margin*1000:.1f} mm)")
        if gap < EXIT_MARGIN:
            raise Abort(f"{side} 바깥 하강 또는 옆벽 통과 중 윗판 여유 부족 ({gap*1000:.1f} mm)")
        if descending and np.linalg.norm(p[:2] - target[:2]) > .004:
            raise Abort(f"{side} 바깥 하강 중 손 수평 위치 이탈")
        if not descending and abs(p[2] - target[2]) > RIM_TRACK_Z:
            raise Abort(f"{side} 옆벽 통과 중 손 높이 이탈")

    @staticmethod
    def check_entry_fingers(S, side, p, R, centre, yaw):
        """Check the open index along its length, not just at the final curled grasp."""
        hd = S["handles"][side]
        axes = tray_lift.turn(yaw)[:2, :2]
        tip = p + R @ [TIP_F, 0., -HALF_SPAN]
        # The rim slopes up from the flat area. The base top rises toward the wrist.
        local = axes.T @ (tip[:2] - centre[:2])
        floor = centre[2] + np.clip(np.max(np.abs(local) - tray_lift.FLAT_HALF), 0., RIM_HEIGHT)
        xy = axes.T @ (tip[:2] - hd["axis"])
        if np.linalg.norm(xy - [-.024, -SIGN[side]*.014]) < .040 + ENTRY_MARGIN:
            floor = max(floor, S["zt"] + hd["h_puck"], centre[2] + .040 - xy[0]*np.tan(np.radians(10.)))
        if not np.isfinite([*tip, floor]).all() or tip[2] - floor < ENTRY_MARGIN:
            raise Abort(f"{side} 새끼손가락과 트레이 테두리 또는 받침 여유 부족")
        start = tray_lift.index_edge(side, p, R)
        points = start + np.linspace(0., TIP_F - .030, 34)[:, None] * R[:, 0]
        outward = (points[:, :2] - hd["axis"]) @ (-SIGN[side]*axes[:, 1])
        under = S["zt"] + hd["h_top"] - .013 + outward*np.tan(np.radians(12.))
        radial = np.linalg.norm(points[:, :2] - hd["cap"], axis=1) - CAP_RADIUS
        margin = np.min(np.maximum(radial, under - points[:, 2]))
        if not np.isfinite(margin) or margin < ENTRY_MARGIN:
            error = NarrowEntry if np.isfinite(margin) and margin > 0 else Abort
            raise error(f"{side} 진입 중 검지와 윗판 여유 부족 ({margin*1000:.1f} mm)")

    def verify_outer_entry(self, *, descending):
        if not self.live:
            return
        S = self.handle_exit[0]
        phase = "바깥 하강 후" if descending else "옆벽 통과 후"
        z_limit, xy_limit = (ENTRY_MARGIN, .004) if descending else (RIM_TRACK_Z, .010)
        targets = {s: self.handle_frame(s, self.rb.q_des)[0] for s in ARM}
        # The joint controller continues tracking the fixed target. Do not
        # command an extra push, or withdraw on a single small height transient.
        retries = 0
        stable = 0
        for sample in range(retries + 1):
            self.settle(.2 if sample else .6)
            self.check_thumb_position()
            actual = self.rb.q.copy()
            pending = []
            can_wait = True
            for side in ARM:
                p, R = self.handle_frame(side, actual)
                error = p - targets[side]
                gap = self.handle_exit_gap(side, actual, S["handles"][side])
                rim = self.rim_clearance(S, p, R)
                if not np.isfinite([*error, *R.ravel(), gap, rim]).all() or gap < EXIT_MARGIN:
                    self.handle_exit_blocked = True
                    raise Abort(f"{side} {phase} 윗판 밖 여유 미확인")
                xy = np.linalg.norm(error[:2])
                dz = abs(error[2])
                log(f"  {phase} {side} 실제-목표 앞/왼쪽/위 {np.round(error*1000, 3).tolist()} mm"
                    f" · 옆벽 위 {rim*1000:.2f} mm · 윗판 밖 {gap*1000:.2f} mm")
                if dz > z_limit:
                    pending.append(f"{side} 높이 {error[2]*1000:+.3f} mm (한도 ±{z_limit*1000:g} mm)")
                if xy > xy_limit:
                    pending.append(f"{side} 수평 {xy*1000:.3f} mm (한도 {xy_limit*1000:g} mm)")
                if rim < ENTRY_MARGIN:
                    reason = (f"{side} 옆벽 위 새끼손가락 여유 {rim*1000:.2f} mm"
                              f" (최소 {ENTRY_MARGIN*1000:g} mm)")
                    # A marginal reading while still outside can settle with
                    # the same target. Never cross or lower further on it.
                    if descending and 0 < rim and dz <= z_limit and xy <= xy_limit and sample < retries:
                        pending.append(reason)
                    elif dz <= z_limit and xy <= xy_limit:
                        raise Abort(f"{reason} · 안쪽 이동 보류")
                    else:
                        pending.append(reason)
                        can_wait = False
                if dz > z_limit + ENTRY_MARGIN or xy > xy_limit:
                    can_wait = False
            if pending:
                stable = 0
                reason = ", ".join(pending)
                if not can_wait or sample == retries:
                    raise HandleGripError(f"{phase} {reason} · 안쪽 이동 보류")
                log(f"  {reason} · 같은 위치에서 양손 재확인 {sample+1}/{retries}")
                continue
            # Both hands already passed rim, cap and tracking checks on this
            # joint sample. check_outer_entry is for the planned path.
            stable += 1
            if not sample or stable >= 2:
                if sample:
                    log(f"  {phase} 양손 오차 2회 연속 한도 이내 · 손을 빼지 않고 진행")
                return
        raise HandleGripError(f"{phase} 양손 오차 2회 연속 안정 미확인 · 안쪽 이동 보류")

    @property
    def lower_outside(self):
        return self.a.lift and getattr(self.a, "lower_outside", False)

    @property
    def from_grasp(self):
        return getattr(self.a, "st_from_grasp", False)

    @property
    def simple_grasp(self):
        """12-21 user: just grasp. With the simple lift (default) the handles are taken without the checks that only
        the careful lift needs (its lift plan, index-to-plate gap +-2 mm, thumb pre-pose, pre-close height checks)."""
        return bool(self.a.lift and not getattr(self.a, "careful_lift", False))

    def plan_handle_entry(self, S, zt):
        """Plan both arms, including the approach, initial lift and withdrawal."""
        last = None
        lower_first = self.lower_outside
        wrap = self.a.lift or lower_first
        if wrap:
            c, tray_yaw = tray_lift.tray_pose(S["handles"], TRAY_CENTRE_AHEAD, zt + S.get("tray_h", .003))
        # Advance along the pitched fingers so their bottom edge doesn't sweep
        # through the raised bases of the posts on the way to the grasp.
        level_grasp = self.a.lift and getattr(self.a, "level_grasp", False)
        pitches = (HANDLE_LIFT_PITCH, 16., HANDLE_PITCH) if wrap else (HANDLE_PITCH,)
        index_gap = tray_lift.INDEX_GAP
        if level_grasp:
            # Keep the wrist from dropping the full amount implied by a
            # shallower pitch. Verify the cap on both sides before entry.
            pitches = (10.,)
            index_gap = .0042
        candidates = list(product(pitches, (.045, .030)))
        if lower_first:
            # Keep all established routes first. Moving the outside descent
            # 5 mm forward can clear the torso. Recheck the full path and exit.
            candidates.extend((pitch, .025) for pitch in pitches)
        for pitch, back in candidates:
            slope = np.tan(np.radians(pitch))
            for inward in (0., 6., 9., 12.):
                q = self.rb.q_des.copy()
                moves = []
                gap = np.inf
                index_gaps = []
                try:
                    steps = [(back, .085, HANDLE_OVER, .045)]
                    if lower_first:
                        # In precision mode reach the final grasp height while
                        # still clear of the cap, then slide in level.
                        wrist = (back, .027, back*slope, .025)
                        steps.extend([(back, .085, back*slope, .025),
                                      (back, .042, back*slope, .025),
                                      wrist,
                                      (.015, .012, 0., .025)])
                    else:
                        steps.extend([(back, .022, HANDLE_OVER, .035),
                                      (back, .022, back*slope, .025),
                                      (.015, .012, .015*slope, .025)])
                    steps.append((0., 0., 0., .018))
                    for i, (rear, outside, up, speed) in enumerate(steps):
                        crossing = lower_first and i in (1, 2)
                        targets = {}
                        for s in ARM:
                            yaw = SIGN[s] * inward if moves else 0.
                            p, n = self.handle_palm(s, S["handles"][s], zt, yaw)
                            f = hand_axes(s, yaw, 0)[0]
                            if wrap:
                                # Keep the palm clear of the shaft. Use the cap
                                # underside, not pressure on the post, to seat the hand.
                                p += (HANDLE_OFF_F - HANDLE_WRAP_F) * f
                                if moves:
                                    clearance = tray_lift.index_gap(s, p, wrist_R(s, yaw, pitch),
                                                                    S["handles"][s], zt, tray_yaw)
                                    adjust = clearance - index_gap
                                    if self.simple_grasp:
                                        adjust = float(np.clip(adjust, -.006, .006))
                                    elif abs(adjust) > .006:
                                        raise Abort(f"{s} 검지를 판 밑에 맞추기 위한 높이 조정 과대")
                                    p[2] += adjust
                            if crossing:
                                # Use the final yaw for the planned cap clearance,
                                # but keep the straight outside XY until descent ends.
                                yaw = 0.
                                f, n, _ = hand_axes(s, yaw, 0.)
                                p[:2] = S["handles"][s]["axis"] - (R_POST + .002)*n[:2] - HANDLE_WRAP_F*f[:2]
                                rad = np.radians(RIM_PITCH)
                                depth = TIP_F*np.sin(rad) + HALF_SPAN*np.cos(rad)
                                p[2] = max(p[2], c[2] + RIM_HEIGHT + depth + 2*ENTRY_MARGIN - up)
                                if i == 1 and p[2] + up >= self.handle_frame(s, q)[0][2]:
                                    raise Abort(f"{s} 옆벽 여유를 확보하며 바깥에서 먼저 하강할 수 없음")
                            targets[s] = (p - rear*f - outside*n + [0, 0, up], yaw, RIM_PITCH if crossing else pitch)
                        way, dist = self.plan_cart(targets, q_from=q)
                        for sample in self.joint_samples(q, way):
                            for s in ARM:
                                gap = min(gap, self.body_gap(sample, s))
                                if gap < BODY_MIN:
                                    raise Abort(f"{s} 손목과 몸통 여유 {gap*100:.1f} cm")
                                p, R = self.kin.palm(s, sample)
                                n, t, f = self.bias_h[s]
                                p += R @ [f, SIGN[s]*n, t]
                                tip = p + R @ [TIP_F, 0., -HALF_SPAN]
                                if crossing:
                                    self.check_outer_entry(S, s, sample, targets[s][0], descending=i == 1)
                                if lower_first and i >= 2:
                                    self.check_entry_fingers(S, s, p, R, c, tray_yaw)
                                if tip[2] < zt + .003:
                                    raise Abort(f"{s} 새끼손가락과 책상 여유 부족")
                                if moves:
                                    # Conservative point proxy for the opposed thumb, as in handle_gap.
                                    thumb = p + R @ [-.030, SIGN[s]*.090, .020]
                                    if np.linalg.norm(thumb[:2] - S["handles"][s]["cap"]) < .045:
                                        raise Abort(f"{s} 엄지와 손잡이 캡 여유 부족")
                                    if "lid" in S and min(np.linalg.norm(x[:2] - S["lid"][:2])
                                                          for x in (thumb, p, tip)) < .070:
                                        raise Abort(f"{s} 손과 병 여유 부족")
                        moves.append((way, dist / speed))
                        q = way[-1]
                    if self.simple_grasp and not self.from_grasp:
                        # Reject an unreachable SteadyTray posture before moving into the posts.
                        self.plan_steady_pose(q)
                    if self.a.lift and not self.simple_grasp:
                        legs, _ = tray_lift.plan(self.kin, q, c, tray_yaw, self.body_gap, BODY_MIN)
                        for leg in legs:
                            if leg.outward:
                                self.check_index_overlap(S["handles"], leg.way)
                        for pose, expected in ((q, index_gap), (legs[0].way[-1], 0.)):
                            pair = []
                            for s in ARM:
                                palm, R = self.kin.palm(s, pose)
                                n, t, f = self.bias_h[s]
                                palm += R @ [f, SIGN[s]*n, t]
                                clearance = tray_lift.index_gap(s, palm, R, S["handles"][s], zt, tray_yaw)
                                if abs(clearance - expected) > .002 or (expected and clearance < .003):
                                    raise Abort(f"{s} 검지와 판 사이 예상 간격 {clearance*1000:.1f} mm")
                                pair.append(round(float(clearance*1000), 1))
                            index_gaps.append(pair)
                    exit_moves = self.plan_handle_exit(S, q, ARM, moves[0][0][-1])
                except (Abort, tray_lift.LiftError) as e:
                    last = str(e)
                    continue
                log(f"  손잡이 진입: 몸쪽 {back*100:.1f} cm에서 앞으로, 손끝 안쪽 {inward:.0f} deg, 숙임 {pitch:.0f} deg,"
                    f" 손목과 몸통 최소 여유 {gap*100:.1f} cm")
                if index_gaps:
                    log(f"  검지 옆면과 판 밑면 예상 간격(왼손/오른손) {index_gaps[0]} → {index_gaps[1]} mm")
                self.handle_exit = (S, q, moves[0][0][-1], exit_moves)
                if lower_first:
                    drop = [(self.handle_frame(s, moves[0][0][-1])[0][2] -
                             self.handle_frame(s, moves[1][0][-1])[0][2])*1000
                            for s in ARM]
                    log(f"  바깥쪽 85 mm에서 먼저 하강 · 좌우 {np.round(drop, 1).tolist()} mm")
                return moves
        raise Abort(f"몸쪽에서 손잡이로 들어갈 경로 없음 (마지막 후보: {last})")

    def check_thumb_position(self):
        self.guard()
        if self.live:
            for s in ARM:
                pos = self.hands.get(s)
                self.validate_handle_reading(s, pos)
                if not (800 <= pos[1] <= 1000 and abs(pos[0] - HANDLE_THUMB) <= 100):
                    raise HandleGripError(f"{s} 엄지 사전 자세 확인 실패 (굽힘, 대립 {pos[:2].tolist()})")

    def enter_handles(self, moves):
        self.step("양손을 손잡이 뒤쪽 바깥으로 이동")
        lower_first = self.lower_outside
        self.handle_entry = []
        for i, (way, duration) in enumerate(moves):
            if i == 1:
                self.step("엄지를 돌리고 바깥쪽에서 먼저 손을 낮춤" if lower_first else
                          "바깥에서 엄지를 미리 돌려 살짝 굽히고 트레이 옆벽을 넘음")
                self.hands.shape(list(ARM), H_HANDLE, 1.0)
                if not self.simple_grasp:
                    self.check_thumb_position()
            if lower_first and i == 2:
                self.step("양손 높이 확인 후 수평으로 트레이 옆벽 통과")
                self.verify_outer_entry(descending=True)
            if lower_first and i == 3:
                self.step("손잡이 뒤에서 손목 각도를 파지 자세로 맞춤")
                self.verify_outer_entry(descending=False)
            if lower_first and i in (4, 5) and self.live:
                self.settle(.3)
                S = self.handle_exit[0]
                c, yaw = tray_lift.tray_pose(S["handles"], TRAY_CENTRE_AHEAD, S["zt"] + S.get("tray_h", .003))
                actual = self.rb.q.copy()
                for side in ARM:
                    p, R = self.handle_frame(side, actual)
                    self.check_entry_fingers(S, side, p, R, c, yaw)
            first_forward = i == (4 if lower_first else 3)
            if first_forward:
                self.step("엄지를 굽힌 채 몸쪽에서 손잡이를 향해 전진")
                if not self.simple_grasp:
                    self.check_thumb_position()
            history = []
            self.handle_entry.append((history, duration))
            self.run_path(way, T=duration, history=history)
        self.step("손가락을 감기 전 양손 위치 확인")
        # Let both wrists settle at the final waypoint before freezing integral
        # compensation for finger closure.
        self.settle()
        if not self.simple_grasp:
            self.check_thumb_position()
        if self.live and self.a.lift and not self.simple_grasp:
            offsets = self.palm_offsets()
            if self.uneven_heights(offsets):
                log(f"  손가락 닫기 전 좌우 높이 오차 {np.round(offsets[:, 2]*1000, 1).tolist()} mm"
                    " · 손을 편 채 같은 팔 목표에서 안정화")
                self.settle(.6)
                self.check_thumb_position()
                offsets = self.palm_offsets()
            log(f"  손가락 닫기 전 양손 실제-목표(앞/왼쪽/위) {np.round(offsets*1000).tolist()} mm")
            if not np.isfinite(offsets).all():
                raise Abort("손가락 닫기 전 양손 위치 측정 오류")
            # In the 23:39 trial a 14 mm low wrist caught up after closing,
            # lifting one side during the nominal 4 mm take-up.
            if min(offsets[:, 2]) < -2 * tray_lift.INDEX_GAP:
                raise HandleGripError(
                    f"안정화 후 손 높이 오차 {np.round(offsets[:, 2]*1000, 1).tolist()} mm · "
                    "손이 목표보다 10 mm 넘게 낮아 감기 전에 다시 정렬")
            # A high wrist can put the curled index inside the cap even
            # when the planned grasp cleared it. Check before closing.
            if max(offsets[:, 2]) > .005:
                scene = self.handle_exit[0]
                handles, zt = scene["handles"], scene["zt"]
                _, yaw = tray_lift.tray_pose(handles, TRAY_CENTRE_AHEAD, zt)
                actual = self.rb.q.copy()
                for s, dz in zip(ARM, offsets[:, 2]):
                    if dz <= .005:
                        continue
                    p, R = self.handle_frame(s, actual)
                    if not np.isfinite(p).all() or not np.isfinite(R).all():
                        raise Abort(f"{s} 손가락 닫기 전 손 자세 측정 오류")
                    try:
                        gap = tray_lift.index_gap(s, p, R, handles[s], zt, yaw)
                    except tray_lift.LiftError as e:
                        raise HandleGripError(f"손가락 닫기 전 손 높이 +{dz*1000:.1f} mm · {e}") from e
                    if gap < -.002:
                        raise HandleGripError(f"{s} 손 높이 +{dz*1000:.1f} mm · 검지를 감으면 판과"
                                              f" {-gap*1000:.1f} mm 겹칠 것으로 추정해 닫지 않음")
        log("▶ 양손으로 손잡이를 쥠 (엄지 방향 유지, 네 손가락부터 감음)")
        self.rb.int_on = False
        self.gripping_handles = True
        return self.hands.close_fingers(list(ARM), target=1000, thumb_flex=650, thumb_start=HANDLE_THUMB)

    def read_hand_status(self, side):
        try:
            pos, _, states = self.hands.status(side)
        except Exception as exc:
            raise Abort(f"{side} 손 상태 통신 실패 ({exc})") from exc
        self.validate_handle_reading(side, pos)
        return pos, states

    def check_start_hands(self, *, initial=None):
        """Read only. A relaxed thumb at startup is not evidence of release after a grasp."""
        previous = {} if initial is None else initial.copy()
        for side, pos in previous.items():
            self.validate_handle_reading(side, pos)
        for sample in range(2):
            if sample:
                time.sleep(.1)
            for side in ARM:
                pos, states = self.read_hand_status(side)
                opened = pos[0] <= HANDLE_THUMB + 100 and np.all(pos[2:] <= 150)
                relaxed = np.max(np.abs(pos - REVO_START)) <= 5
                stable = side not in previous or np.max(np.abs(pos - previous[side])) <= 5
                if not (opened or relaxed) or not stable or states != ["Idle"] * 6:
                    reason = ("위치 변화" if not stable else "모터 정지 미확인" if states != ["Idle"] * 6
                              else "펴짐 또는 대기 자세와 불일치")
                    raise Abort(f"{side} 손 시작 자세 미확인 ({reason}) · 엄지 굽힘/회전 {pos[:2].tolist()} "
                                f"네 손가락 {pos[2:].tolist()} 상태 {states} · 파지 중 재실행 금지")
                previous[side] = pos.copy()
        log("  양손 시작 자세 2회 확인 · " + " / ".join(
            f"{s} " + ("엄지 부분 굽힘" if p[0] > HANDLE_THUMB + 100 else "펴짐")
            for s, p in previous.items()))

    def open_before_raise(self):
        # One command per hand. Wait for both hands before moving either arm.
        self.hands.shape(list(ARM), H_OPEN)
        deadline = time.monotonic() + 1.5
        while True:
            pending = []
            for side in ARM:
                pos, states = self.read_hand_status(side)
                if np.max(np.abs(pos - H_OPEN)) > 50 or states != ["Idle"] * 6:
                    pending.append(f"{side} 위치 {pos.tolist()} 상태 {states}")
            self.guard()
            if not pending:
                log("  양손 펴짐과 엄지 회전 확인 완료")
                return
            if time.monotonic() >= deadline:
                raise Abort("양손 펴짐 미확인 · 팔 올리기 보류 · " + " / ".join(pending))
            time.sleep(.1)

    def handle_phase(self, S):
        zt = S["zt"]
        self.bias = {s: default_bias(s, 0, HANDLE_PITCH) for s in ("left", "right")}
        self.bias_h = {s: np.array(HAND_BIAS0, float) for s in ("left", "right")}
        verify_open = self.from_grasp and self.live
        if verify_open:
            self.step("팔을 올리기 전 양손을 펴고 엄지 회전 확인")
            self.open_before_raise()
        for s in ("right", "left"):
            if s not in self.raised:
                self.step(f"{s} 팔을 책상 위 준비 자세로 올림")
                if not verify_open:
                    self.hands.shape([s], H_OPEN)
                self.raise_arm(s, S)
        self.hands.shape(["left", "right"], H_FLAT, 0.8)
        self.settle()
        if self.live:                                    # re-measure with the bottle on the tray, arms at ready
            r = self.vis.relocate(S, ["handles", "bottle"] if "lid" in S else ["handles"])
            if r["handles"] is not None:
                for k, d in zip(("left", "right"), r["handles"]):
                    S["handles"][k]["axis"] = S["handles"][k]["axis"] + d; S["handles"][k]["cap"] = S["handles"][k]["cap"] + d
                zt = zt + r["dz"]; S["zt"] = zt
                log(f"  손잡이 재측정: 이동 L {np.round(r['handles'][0]*1000).tolist()} R {np.round(r['handles'][1]*1000).tolist()} mm")
            if r.get("bottle") is not None:
                S["lid"] = np.r_[S["lid"][:2] + r["bottle"], S["lid"][2]]
                c = S["lid"][:2]
                log(f"  병 현재 위치 ({c[0]:.3f}, {c[1]:.3f}), 트레이 가운데에서 {np.linalg.norm(c - S['tray_centre'])*100:.1f} cm")
        pre, hi = {}, {}
        above = getattr(self, "handle_above", {})
        for s in ("left", "right"):
            p, n = self.handle_palm(s, S["handles"][s], zt)
            if above.get(s):                                        # side approach out of reach: come down from above
                _, out, ab = self.push_poses(s, S["handles"][s], zt)
                pre[s] = (out + [0, 0, HANDLE_OVER], 0, HANDLE_PITCH); hi[s] = (ab, 0, HANDLE_PITCH)
            else:
                out = p - PRE_BACK * n
                pre[s] = (out + [0, 0, HANDLE_LOOK], 0, HANDLE_PITCH)
                hi[s] = (out + [0, 0, 0.05], 0, HANDLE_PITCH)
        if "lid" in S:
            for s in ("left", "right"):
                if np.linalg.norm(pre[s][0][:2] - S["lid"][:2]) < (0.09 if above.get(s) else 0.15):
                    raise Abort(f"병이 {s} 손 접근 경로에 있음 (병을 트레이 가운데로 옮긴 뒤 다시 실행)")
        self.step("양손을 손잡이 바깥쪽으로 이동" + (" (" + ", ".join(above) + " 는 위에서 내려옴)" if above else ""))
        self.cart(hi, speed=.10)
        self.cart(pre, speed=.06)
        self.grasp_handles(S)

    def refresh_handles(self, S, retry):
        self.settle()
        if not self.live:
            return
        if retry:
            self.guard()
            errors = np.linalg.norm(self.palm_offsets(), axis=1)
            if not np.isfinite(errors).all() or max(errors) > .015:
                raise Abort("손을 뺀 후에도 양손 위치 추종 오차가 허용 범위 밖이어서 재진입 중단")
        want = ["handles"]
        if retry and "lid" in S:
            want.append("bottle")
        r = self.vis.relocate(S, want)
        if (retry or getattr(self.a, "keep_grip", False) or self.from_grasp) and r["handles"] is None:
            self.settle(.4)
            r = self.vis.relocate(S, want)
            if r["handles"] is None:
                raise Abort("재시도 전 양쪽 손잡이 위치를 확인하지 못함")
        if r["handles"] is not None:
            for s, d in zip(ARM, r["handles"]):
                hd = S["handles"][s]
                hd["axis"] = hd["axis"] + d
                hd["cap"] = hd["cap"] + d
            S["zt"] += r["dz"]
            log(f"  좌우 손잡이 이동(앞/왼쪽) {np.round(np.asarray(r['handles'], float)*1000, 1).tolist()} mm,"
                f" 책상 높이 변화 {r['dz']*1000:+.1f} mm")
        else:
            log("  손잡이 재측정 실패로 이전 위치와 책상 높이 유지")
        if self.a.lift:
            h = S.get("tray_h", .003)
            source = "태그" if "tray_h" in S else "기본값"
            log(f"  들기 전 높이 기준 = 책상 {S['zt']*1000:.1f} + 트레이 바닥({source}) {h*1000:.1f}"
                f" = {(S['zt']+h)*1000:.1f} mm")
            # Compare the same patch before and after grasping, without replacing
            # the table-based reference or taking a new camera calibration.
            if r.get("PL") is not None:
                try:
                    centre, _ = tray_lift.tray_pose(S["handles"], TRAY_CENTRE_AHEAD, S["zt"] + h)
                    z, _ = tray_lift.surface(r["PL"][::2, ::2], centre)
                    log(f"  파지 전 카메라로 본 트레이 중심 {z*1000:.1f} mm"
                        f" (기준 대비 {(z-centre[2])*1000:+.1f} mm, 진단용)")
                except (tray_lift.LiftError, np.linalg.LinAlgError) as e:
                    log(f"  파지 전 트레이 중심 높이 비교 생략 ({e})")
        excl = [(S["handles"][s]["axis"], .06) for s in ARM]
        if "lid" in S:
            if r.get("bottle") is not None:
                S["lid"] = np.r_[S["lid"][:2] + r["bottle"], S["lid"][2]]
            excl.append((S["lid"][:2], .08))
        self.vis_correct(list(ARM), r, excl)
        self.guard()

    def grasp_handles(self, S):
        # release_handles returns to this same observation pose, not to the
        # start of the bottle or walking phase. Never replay an old path.
        attempts = self.handle_attempts()
        keep = getattr(self.a, "keep_grip", False)
        retry_z = None
        for attempt in range(attempts):
            if retry_z is None:
                log(f"▶ 손잡이 파지 시도 {attempt+1}/{attempts}")
                self.refresh_handles(S, retry=bool(attempt))
                moves = self.plan_handle_entry(S, S["zt"])
            try:
                if retry_z is None:
                    res = self.enter_handles(moves)
                    if keep and self.live:
                        self.retained_grip = res
                    for s, (pos, n_contact) in res.items():
                        log(f"  {s} 손가락 위치 {pos.astype(int).tolist()}, 기둥에 걸린 손가락 {n_contact}개")
                if self.from_grasp:
                    self.grasp_handoff(S, res)
                    return
                if self.simple_grasp:
                    try:
                        self.steady_pose(S, res)
                    except Abort:
                        raise
                    except Exception as exc:
                        raise Abort(f"SteadyTray 자세 들기 중단 ({exc})") from exc
                    return
                if self.a.lift:
                    try:
                        if retry_z is None:
                            self.lift_phase(S["handles"], S["zt"] + S.get("tray_h", .003), res)
                        else:
                            self.lift_phase(S["handles"], retry_z, res, retained=True)
                    except EarlySag as e:
                        if (not keep or retry_z is not None or attempt+1 >= attempts or self.tray_airborne
                                or not self.gripping_handles or self.recovering or self.rb.fault):
                            raise
                        self.rb.int_on = False
                        retry_z = e.z
                        log(f"▶ 내려놓기 확인 · 양손을 감은 채 들기만 재시도 {attempt+2}/{attempts}")
                        continue
                    except (HandleGripError, RegraspPositionError):
                        raise
                    except Exception as e:
                        raise Abort(f"트레이 들기 중단 ({e}) · 자동 재파지 대상 아님") from e
                else:
                    self.check_handles(res)
                return
            except (HandleGripError, RegraspPositionError) as e:
                if keep and self.gripping_handles:
                    raise Abort(f"파지 후 검사 실패 · 자동 재파지 생략 ({e})") from e
                if not self.live or self.tray_airborne or not getattr(self, "handle_entry", None):
                    reason = ("계획 모드" if not self.live else
                              "내려놓기 미확인" if self.tray_airborne else "손잡이 진입 기록 없음")
                    log(f"  자동 재파지 불가 ({reason})")
                    raise
                if attempt + 1 == attempts:
                    if not attempt:
                        raise Abort(f"손잡이 파지 실패 ({e}) · 설정한 1회 시도 완료") from e
                    raise Abort(f"손잡이 재시도 실패 ({e}) · 자동 재파지 {attempt}회 사용 완료") from e
                self.guard()
                log(f"  자동 재파지 결정 ({e}) → 손을 풀고 양손을 바깥으로 뺍니다")
                self.release_handles(retry=True)
                self.guard()
                log(f"▶ 손잡이 재시도 {attempt+1}/{attempts-1} · 팔을 내리지 않고 위치를 다시 측정합니다")

    def palm_above_elbow(self, q):
        return np.array([self.kin.palm(s, q)[0][2] - self.kin.elbow_z(s, q) for s in ARM])

    def forearm_up(self, q):
        """Mean elevation (rad) of the elbow -> wrist line of both arms."""
        k = self.kin; k._fk(q); a = []
        for s in ARM:
            e = k.RLW @ k.d.xpos[k.elbow[s]]; w = k.RLW @ k.d.xpos[k.wrist[s]]
            a.append(np.arctan2(w[2] - e[2], np.linalg.norm(w[:2] - e[:2])))
        return float(np.mean(a))

    def plan_steady_pose(self, q0):
        """Joint path that carries the grasped tray, rigid and level, to the SteadyTray default posture.
        The hands end where the policy's default joints (waist and arms all 0) put the palms, the tray squared
        in front (handle line along y) and the waist back to 0. The grip fixes each hand's angle to the tray, so
        the wrists cannot all reach exactly 0 with the tray level; IK keeps the arm joints as close to 0 as it can.
        Phase A: straight up (>= STEADY_RISE_MIN, clears the table). Phase B: slide + turn + waist to 0."""
        qd = q0.copy(); qd[12:29] = STEADY_DEFAULT
        P0 = {s: self.kin.palm(s, q0) for s in ARM}
        Pd = {s: self.kin.palm(s, qd)[0] for s in ARM}
        m0 = (P0["left"][0] + P0["right"][0]) / 2
        v = P0["left"][0] - P0["right"][0]
        yaw0 = float(np.arctan2(-v[0], v[1]))
        md = (Pd["left"] + Pd["right"]) / 2
        rise = max(md[2] - m0[2], STEADY_RISE_MIN)
        pitch = np.radians(float(getattr(self.a, "tray_pitch", STEADY_PITCH_DEG)))
        u = np.array([v[0], v[1], 0.]) / np.linalg.norm(v[:2])    # handle line (towards the left hand), horizontal
        K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])

        def Rp(a):                                                  # -a about the handle line: the far side goes up
            return np.eye(3) - np.sin(a) * K + (1 - np.cos(a)) * K @ K
        keys = []
        nA = int(np.ceil(rise / .005))
        for j in range(1, nA + 1):
            keys.append((np.array([0, 0, rise * j / nA]), 0., 0., pitch * j / nA))
        dB = md - m0 - [0, 0, rise]
        nB = int(max(np.ceil(np.linalg.norm(dB) / .005), np.ceil(abs(yaw0) / np.radians(1)),
                     np.ceil(abs(q0[WAIST_YAW]) / np.radians(1)), 1))
        for j in range(1, nB + 1):
            f = j / nB
            keys.append((np.array([0, 0, rise]) + dB * f, -yaw0 * f, f, pitch))
        way, q = [], q0.copy()
        extra = 0.
        n = 0
        fore0 = last_tip = None
        tip_rate = 0.
        while True:
            if n < len(keys):
                dm, dyaw, fw, tip = keys[n]
            else:
                # Phase C: keep going straight up until both palms are above their elbows.
                if np.all(self.palm_above_elbow(q) >= STEADY_PALM_ABOVE):
                    break
                if fore0 is None:
                    fore0 = self.forearm_up(q)
                extra += .005
                if extra > STEADY_EXTRA_MAX + 1e-9:
                    raise Abort(f"손을 팔꿈치보다 {STEADY_PALM_ABOVE*100:.0f} cm 위로 올릴 경로 없음 "
                                f"(현재 {np.round(self.palm_above_elbow(q)*1000).astype(int).tolist()} mm)")
                # Hand stays in line with the forearm (wrist angle kept): the tray tips up as the forearm rises.
                dm, dyaw, fw = keys[-1][0] + [0, 0, extra], keys[-1][1], 1.
                tip = pitch + self.forearm_up(q) - fore0 + .005 * tip_rate
                tip_rate = (tip - last_tip) / .005 if last_tip is not None else 0.
                last_tip = tip
            n += 1
            prev = q.copy()
            q[WAIST_YAW] = q0[WAIST_YAW] * (1 - fw)
            c, sn = np.cos(dyaw), np.sin(dyaw)
            Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.]]) @ Rp(tip)
            for s in ARM:
                p, Rh = P0[s]
                q, ep, er = self.kin.ik(s, m0 + dm + Rz @ (p - m0), Rz @ Rh, q, rest=qd[ARM[s]], iters=100)
                if not np.isfinite([ep, er, *q]).all() or ep > .002 or er > .02:
                    raise Abort(f"{s} SteadyTray 기본 자세로 가는 경로 없음 (단계 {n}, {ep*1000:.1f} mm)")
            if np.max(np.abs(q[UPPER] - prev[UPPER])) > .10:
                raise Abort("SteadyTray 기본 자세 경로 관절값 불연속")
            for sample in self.joint_samples(prev, [q]):
                for s in ARM:
                    gap = self.body_gap(sample, s)
                    if not np.isfinite(gap) or gap < BODY_MIN:
                        raise Abort(f"{s} SteadyTray 자세 이동 중 몸통 여유 부족 ({gap*1000:.1f} mm)")
            way.append(q.copy())
        T = (rise + extra + float(np.linalg.norm(dB))) / STEADY_V + abs(yaw0) / STEADY_YAW_V
        saved_steps, saved_T, note = 0, 0., ""
        arms = getattr(self, "st_saved_arms", None)
        if arms is not None:
            try:
                follow, distance = carry_pose.retarget(self.kin, q, arms, self.body_gap, BODY_MIN,
                                                       self.palm_above_elbow, STEADY_PALM_ABOVE)
            except (ValueError, np.linalg.LinAlgError) as exc:
                note = f"저장 자세 적용 보류 ({exc}) · 기존 들기 경로 사용"
            else:
                way.extend(follow)
                saved_steps, saved_T = len(follow), max(1., distance / .015)
                q = way[-1]
                note = f"저장 자세 적용 · 양손 중심 이동 {distance*1000:.1f} mm"
        return way, dict(rise=rise + extra, shift=dB[:2], yaw=np.degrees(yaw0), T=T, pitch=np.degrees(pitch),
                         saved_steps=saved_steps, saved_T=saved_T, saved_note=note,
                         tip=np.degrees(tip),
                         above=self.palm_above_elbow(q),
                         dev=np.degrees(np.abs(q[12:29] - STEADY_DEFAULT)).max())

    def configure_carry_pose(self):
        a = self.a
        self.st_saved_arms = self.st_capture_key = None
        if self.from_grasp or a.st_ignore_pose:
            log("  SteadyTray 저장 자세 사용·기록 생략")
            return
        try:
            key = carry_pose.identity(a.st_policy, a.st_config, a.tray_pitch)
            if a.st_record_pose or not os.path.exists(carry_pose.POSE_FILE):
                self.st_capture_key = key
                log("  SteadyTray 전환 성공 후 2초간 안정되면 실측 자세 기록")
            else:
                self.st_saved_arms = carry_pose.load_pose(carry_pose.POSE_FILE, key, self.kin)
                log("  SteadyTray 저장 자세 읽음 · 현재 파지에 맞춰 경로 재검사")
        except (OSError, TypeError, ValueError) as exc:
            log(f"  저장 자세 사용 보류 ({exc}) · 기존 계획 유지")

    def load_steadytray(self):
        """Load + warm up the SteadyTray policy off the control path (torch import takes seconds on the Orin)."""
        def work():
            try:
                import steady_handoff
                steady_handoff.LOG = log                            # handoff messages into run.log too
                self.st_policy = steady_handoff.Policy(self.a.st_policy, self.a.st_config)
                log(f"  SteadyTray 정책 준비 완료 ({self.st_policy.type}, 물체 관측 {self.st_policy.obj_dim}차원)")
            except Exception as e:  # noqa: BLE001
                self.st_error = f"{type(e).__name__}: {e}"
                log(f"  ⚠ SteadyTray 정책 로드 실패: {self.st_error}")
        self.st_policy = self.st_error = None
        loader = threading.Thread(target=work, name="steady-load", daemon=True)
        loader.start()
        # Finish Torch initialization before measuring the approach or issuing a walk RPC.
        loader.join(timeout=60)
        if loader.is_alive() or self.st_policy is None:
            raise Abort(f"SteadyTray 시작 불가 ({self.st_error or '정책 로드 시간 초과'})")

        if getattr(self.a, "st_wbc", False) and self.live:
            from wbc_shadow.field import Stationary
            try:
                self.st_field = Stationary(self.st_policy, None)
            except Exception as exc:
                raise Abort(f"WBC 실기 모듈 준비 실패 ({exc})") from exc

    def plan_handoff_adjustment(self, invalid, target):
        """Move only redundant arm joints. Preserve both palm poses along the interpolation."""
        if invalid[:15].any() or not invalid[15:].any():
            return None
        q = self.rb.q_des.copy()
        candidate = q.copy()
        for side, idx in ARM.items():
            if not invalid[idx].any():
                continue
            # Project the correction into the arm's free direction at a fixed wrist pose.
            k = self.kin
            k._fk(q)
            mujoco.mj_comPos(k.m, k.d)
            J = np.empty((6, k.m.nv))
            mujoco.mj_jacBody(k.m, k.d, J[:3], J[3:], k.wrist[side])
            _, singular, vt = np.linalg.svd(J[:, idx])
            if singular[-1] < 1e-4:
                return None
            axis = vt[-1]
            correction = np.where(invalid[idx], self.st_policy.default0[idx] - q[idx], 0.)
            delta = axis * (axis @ correction)
            peak = np.max(np.abs(delta))
            if peak < np.radians(.1):
                return None
            candidate[idx] += delta * min(1., np.radians(1.5) / peak)
        delta = candidate - q
        # The offending joints must move toward both the nominal pose and the valid side.
        if (np.any(delta[invalid] * (target[invalid] - q[invalid]) >= 0)
                or np.any(delta[invalid] * (self.st_policy.default0[invalid] - q[invalid]) <= 0)):
            return None
        for start in (q, self.rb.q.copy()):
            palms = {side: self.kin.palm(side, start) for side in ARM}
            for f in np.linspace(0., 1., 9):
                sample = start + f * delta
                if (not np.isfinite(sample).all() or np.any(sample[15:] < self.kin.lo[15:])
                        or np.any(sample[15:] > self.kin.hi[15:])
                        or np.any(self.palm_above_elbow(sample) < STEADY_PALM_ABOVE)):
                    return None
                for side, (p0, r0) in palms.items():
                    p, r = self.kin.palm(side, sample)
                    gap = self.body_gap(sample, side)
                    if (not np.isfinite(gap) or gap < BODY_MIN or np.linalg.norm(p - p0) > .0005
                            or np.linalg.norm(r - r0) > .003):
                        return None
        return candidate

    def grasp_handoff(self, S, grips):
        """No lift, squeeze, integral update or posture trajectory before takeover."""
        if not self.live:
            log("  파지·회수 경로 계산 완료 · 들기와 정책 인계는 실행하지 않음")
            return
        self.rb.int_on = False
        self.guard()
        try:
            self.check_handles(grips, report=True)
        except HandleGripError:
            raise  # A verified weak grasp can still use the existing regrasp path.
        except Exception as exc:
            self.grasp_support_pending = True
            raise Abort(f"파지 직후 손 상태 수신 실패 ({exc})") from exc
        self.grasp_support_pending = True
        try:
            centre, yaw = tray_lift.tray_pose(S["handles"], TRAY_CENTRE_AHEAD, S["zt"] + S["tray_h"])
            self.post_spacing = np.linalg.norm(np.subtract(S["handles"]["left"]["axis"], S["handles"]["right"]["axis"]))
            self.check_tray(grips, centre, yaw, initial=True)
            log("▶ 책상 위 파지 자세에서 SteadyTray 추론 시작 · 별도 상승·자세 이동 없음")
            try:
                self.start_steadytray([], grips)
            finally:
                # Only the still-active Unitree controller may withdraw the hands.
                if self.engaged:
                    self.confirm_landing(grips, centre, yaw)
                    self.grasp_support_pending = False
        except Exception as exc:
            raise Abort(f"파지 직후 SteadyTray 인계 중단 ({exc})") from exc
        if not self.a.st_preview:
            raise Abort("파지 직후 SteadyTray 인계 미완료 · 책상 위 원위치 확인 후 손 회수")

    def start_steadytray(self, history, grips):
        """Transfer from a lifted carry pose or a tabletop grasp. Only the caller that
        actually lifted the tray may retrace a lift before takeover. After takeover
        no arm_sdk command may be replayed, even on interruption."""
        import steady_handoff

        def verify_hold():
            self.guard()
            try:
                self.check_handles(grips)
            except HandleGripError as exc:
                raise steady_handoff.NotStarted(str(exc)) from exc

        def adjust_pose(invalid, target, check):
            verify_hold()
            waypoint = self.plan_handoff_adjustment(invalid, target)
            if waypoint is None:
                log("  손 위치를 보존하는 팔 보정 경로 없음 · 기존 자세에서 재측정")
                return False

            def check_motion():
                check()
                if self.rb.legs_quiet_for() < .2 or np.linalg.norm(self.rb.gyro) > .25:
                    raise steady_handoff.NotStarted("팔 자세 보정 중 기립 흔들림")
                errors = np.linalg.norm(self.palm_offsets(), axis=1)
                if not np.isfinite(errors).all() or np.max(errors) > .015:
                    raise steady_handoff.NotStarted("팔 자세 보정 중 손 위치 추종 오차")

            log("  SteadyTray 양손 위치·방향 유지 · 팔 관절 자세 미세 보정")
            self.run_path([waypoint], T=.6, speed=.05, history=history, scale=1., on_tick=check_motion)
            check_motion()
            verify_hold()
            return True

        # q_des is the planned pose. I belongs only to the load-bearing arm servo.
        direct = self.from_grasp
        upper = self.rb.q_des[UPPER].copy()
        field = getattr(self, "st_field", None)
        if getattr(self.a, "st_wbc", False):
            if field is None or not direct:
                raise Abort("WBC 초기화 미완료")
            field.read_grip = lambda: self.check_handles(grips, read_timeout=.15)
        h = steady_handoff.Handoff(self.rb, self.kin, self.cam, self.st_policy,
                                   back_ly=1 if self.a.st_back_ly == "positive" else -1,
                                   adjust_pose=None if direct else adjust_pose, verify_hold=verify_hold,
                                   guard=getattr(self, "st_guard", None), **({"field": field} if field else {}),
                                   from_grasp=direct, preview=getattr(self.a, "st_preview", False),
                                   legs_only=getattr(self.a, "st_legs_only", False))
        if not direct and getattr(self, "st_capture_key", None) is not None:
            def verify_recording():
                self.check_handles(grips, read_timeout=.3)
                if h._check_stop():
                    raise Abort("정지 요청 중")

            h.recorder = carry_pose.Recorder(carry_pose.POSE_FILE, self.st_capture_key, verify_recording, log,
                                             kin=self.kin)
        self.st_preflight_trace = h.preflight_trace
        self.st_transition_trace = h.transition_trace
        self.st_guard_trace = h.guard_trace
        switched = []

        def on_switch():
            switched.append(True)
            history.clear()                                         # never replay arm_sdk motions after this
            self.engaged = False
            self.rb.close()                                         # arm_sdk thread off (nobody reads it now)

        try:
            verify_hold()
            why = h.run(upper, on_switch=on_switch)
        except steady_handoff.NotStarted as e:
            if direct:
                raise Abort(f"정책 전환 전 검사 실패 · {e}") from e
            log(f"  ⚠ SteadyTray 전환 안 함: {e} -> 트레이 내려놓기")
            return
        if not switched:
            if why in ("Ctrl-C", "SELECT"):
                raise KeyboardInterrupt
            if direct:
                if self.a.st_preview and why == "preview":
                    log("  파지 상태 정책 검사 통과 · 제어권 전환 없이 원위치 확인 후 손 회수")
                    return
                raise Abort(f"정책 전환 취소 · {why}")
            log(f"  ⚠ SteadyTray 전환 취소 ({why}) -> 트레이 내려놓기")
            return
        status = f"감쇠 송신 {h.damp_sent}/250" if h.damp_sent is not None else "감쇠 미송신"
        log(f"SteadyTray 종료 ({why}) · {status} · 손은 열지 않았습니다.")
        raise HandedOff(why)

    def steady_pose(self, S, grips):
        """12-21 user: after the grasp, take the SteadyTray default posture instead of a plain lift. No checks
        (the 10:59 camera height check stopped a normal lift). Squeeze a little, go up then slide/turn the tray to
        the default-posture hands, hold, then put it down along the same commanded path."""
        q0 = self.rb.q_des.copy()
        way, info = self.plan_steady_pose(q0)
        log(f"  SteadyTray 기본 자세 계획: 상승 {info['rise']*1000:.0f} mm, 수평 이동 "
            f"{np.round(info['shift']*1000).astype(int).tolist()} mm, 트레이 회전 {-info['yaw']:+.1f}°, "
            f"허리 {np.degrees(q0[WAIST_YAW]):+.1f}°→0, 먼 쪽 올림 {info['pitch']:.0f}°, "
            f"최종 트레이 먼 쪽 올림 {info['tip']:.0f}°, 손-팔꿈치 높이 좌우 {np.round(info['above']*1000).astype(int).tolist()} mm, 기본 관절각과 최대 차이 {info['dev']:.0f}°")
        T = info["T"]
        self.step("트레이를 든 채 SteadyTray 기본 자세로 (확인 없이 바로)")
        if self.live:                                               # a little firmer grip (thumb kept), no checks
            for s in ARM:
                cmd = self.hands.cmd[s].copy()
                limit = np.minimum(grips[s][0][2:] + 110, 1000)
                cmd[2:] += np.clip(limit - cmd[2:], 0, HANDLE_EXTRA_CLOSE)
                self.hands.set(s, cmd, speed=200)
            self.settle(.35)
        history = []
        self.rb.int_on = True
        try:
            split = len(way) - info["saved_steps"]
            self.run_path(way[:split], T=T, history=history, scale=1.0)
            if info["saved_note"]:
                log(f"  {info['saved_note']}")
            if info["saved_steps"]:
                self.check_handles(grips)
                T += info["saved_T"]
                self.run_path(way[split:], T=info["saved_T"], speed=.08, history=history, scale=1.)
            log("  SteadyTray 인계 자세 도착 (명령 기준)")
            if getattr(self.a, "steadytray", False) and self.live:
                self.start_steadytray(history, grips)               # returns only if the switch never started
            elif self.live and sys.stdin.isatty():
                input("    Enter = 트레이 내려놓기 > ")
            elif self.live:
                time.sleep(getattr(self.a, "hold", 3.0))
        finally:
            if history:                                             # always put the tray down before letting go
                log("▶ 양손으로 트레이를 원래 자리에 내려놓음")
                self.recovering = True                              # a fault must not stop the put-down half way
                try:
                    self.run_path(history[::-1] + [q0], T=T, scale=1.0)
                finally:
                    self.recovering = False
                self.settle(.5)
        if getattr(self.a, "steadytray", False) and self.live:
            raise Abort("SteadyTray 정책 전환 미완료 · 트레이 내려놓기 경로 완료")
        log("✅ 완료: SteadyTray 기본 자세로 들었다가 내려놓았습니다.")

    def handle_attempts(self):
        limit = 4 if self.a.lift and self.a.handles_only and self.a.no_walk else 2
        return min(limit, getattr(self.a, "max_attempts", 4))

    @staticmethod
    def validate_handle_reading(side, pos):
        if np.shape(pos) != (6,) or not np.isfinite(pos).all() or np.any((pos < 0) | (pos > 1000)):
            raise Abort(f"{side} 손가락 위치 측정값이 유효하지 않음")

    def check_handles(self, grips, report=False, *, read_timeout=None):
        if not self.live:
            return
        for s in ARM:
            ref, contacts = grips[s]
            if report:
                pos, current, _ = self.hands.status(s)
            else:
                pos = self.hands.get(s) if read_timeout is None else self.hands.get(s, timeout=read_timeout)
            self.validate_handle_reading(s, pos)
            self.validate_handle_reading(s, ref)
            if report:
                log(f"  {s} 파지 후 손가락 위치 변화 {(pos-ref).astype(int).tolist()}, 전류 {current.astype(int).tolist()}")
            if (contacts < 3
                    or pos[1] < 800 or not 100 <= pos[0] < 620
                    or not 150 < pos[2] < 950  # the index itself must curl around the post
                    or np.count_nonzero((pos[2:] > 150) & (pos[2:] < 950)) < 3
                    or np.max(np.abs(pos - ref)) > 150):
                raise HandleGripError(f"{s} 손잡이 파지 확인 실패 (접촉 {contacts}개, 위치 {pos.tolist()})")

    def check_tray(self, grips, centre, yaw, tolerance=0.012, report=True, initial=False, resting=None,
                   moving=False):
        self.guard()
        self.check_handles(grips, report=report)
        z, downhill, tag = self.vis.motion_surface(centre) if moving else self.vis.tray_surface(centre)
        self.guard()
        offsets = self.palm_offsets()
        errors = np.linalg.norm(offsets, axis=1)
        R = tray_lift.turn(yaw)[:2, :2]
        outward = [-SIGN[s] * (delta[:2] @ R[:, 1]) for s, delta in zip(ARM, offsets)]
        low = R.T @ downhill
        tilt = np.linalg.norm(downhill)
        if initial:
            self.tag_offset = None if tag is None else R.T @ (tag - centre[:2])
        if getattr(self.a, "keep_grip", False) or self.from_grasp:
            # Both tags come from this surface frame. Compare in tray axes so
            # the planned translation and yaw do not look like payload slip.
            payload = self.vis.payload
            if tag is None or payload is None or not np.isfinite([tag, payload]).all():
                raise Abort("물체 또는 트레이 태그 확인 실패")
            offset = R.T @ (payload - tag)
            if initial:
                try:
                    tray_lift.payload_clearance(R.T @ (payload-centre[:2]), self.payload_half, self.post_spacing)
                except tray_lift.LiftError as exc:
                    raise Abort(str(exc)) from exc
                self.payload_offset = offset.copy()
            slip = np.linalg.norm(offset-self.payload_offset)
            if slip > tray_lift.PAYLOAD_SLIP:
                raise Abort(f"트레이 대비 물체 태그 이동 {slip*1000:.1f} mm · 12 mm 초과")
        xy = "수평 위치는 양손 기준"
        if tag is not None and self.tag_offset is not None:
            delta = tag - R @ self.tag_offset - centre[:2]
            xy = f"트레이 태그 수평 오차 {np.round(delta*1000).tolist()} mm"
            if not np.isfinite(delta).all() or np.linalg.norm(delta) > tray_lift.TAG_TRACKING:
                raise Abort(xy)
        if not report and moving and (tilt >= 2.4 or abs(z-centre[2]) > tolerance or max(errors) > .015):
            report = True
            log(f"  상승 중 주의 · 진행 목표 {(centre[2]-resting[0])*1000:+.1f} mm" if resting is not None
                else "  상승 중 주의")
        if report:
            log(f"  트레이 높이 {z:.3f} m (목표 대비 {(z-centre[2])*1000:+.0f} mm), 기울기 {tilt:.3f} deg,"
                f" 낮은 쪽(앞/왼쪽) {low[0]:+.1f}/{low[1]:+.1f} deg,"
                f" 양손 위치 추종 오차 {np.round(errors*1000).tolist()} mm"
                f" (높이 {offsets[0][2]*1000:+.0f}/{offsets[1][2]*1000:+.0f} mm,"
                f" 바깥쪽 실제-목표 {outward[0]*1000:+.1f}/{outward[1]*1000:+.1f} mm), {xy}")
        if not np.isfinite([z, tilt, *errors]).all():
            raise Abort("트레이 높이, 기울기 또는 손 위치 측정값이 유효하지 않음")
        if report and resting is not None:
            # Diagnostic estimate at the middle of the far edge (350 mm tray).
            z0, low0 = resting
            front = z - z0 - .175 * np.tan(np.radians(low[0] - low0[0]))
            log(f"  들기 전 대비 중심 {(z-z0)*1000:+.0f} mm, 앞쪽 가장자리 추정 {front*1000:+.0f} mm")
        failures = []
        dz = z - centre[2]
        if abs(dz) > tolerance:
            failures.append(f"높이 오차 {abs(dz)*1000:.1f} > {tolerance*1000:.0f} mm"
                            f" (트레이 중심 기준 {centre[2]*1000:.1f} mm, 카메라 {z*1000:.1f} mm,"
                            f" 차이 {dz*1000:+.1f} mm, 허용치 초과 {(abs(dz)-tolerance)*1000:.2f} mm)")
        for side, error, delta in zip(ARM, errors, offsets):
            if error > 0.015:
                failures.append(f"{side} 손 오차 {error*1000:.1f} > 15 mm (실제-목표 앞/왼쪽/위 {np.round(delta*1000).tolist()} mm)")
        if tilt > 3.0 and self.tilt_guard:
            raise TrayTiltError(tilt, position_ok=not failures, front=low[0])
        if failures:
            raise TrayPositionError(", ".join(failures), height_error=dz if abs(dz) > tolerance else None)
        return z, low

    def confirm_landing(self, grips, centre, yaw):
        # Only after a completed rollback. Never advance the lift on a recheck.
        try:
            self.check_tray(grips, centre, yaw, tolerance=.007)
        except TrayTiltError as e:
            if not e.position_ok or e.tilt > 3.2:
                raise
            log(f"  내려놓은 뒤 기울기 {e.tilt:.3f}° · 팔 목표를 유지하고 2회 연속 3° 이내인지 재확인")
            for i in range(2):
                self.settle(.6)
                self.check_tray(grips, centre, yaw, tolerance=.007)
                log(f"  내려놓기 재검사 {i+1}/2 통과")

    @staticmethod
    def uneven_heights(offsets):
        return np.ptp(offsets[:, 2]) > .005 or np.max(np.abs(offsets[:, 2])) > .005

    def settle_grasp(self, grips):
        """Briefly resume the existing arm integrator with the grasp target fixed."""
        self.guard()
        self.check_handles(grips)
        start = np.linalg.norm(self.palm_offsets(), axis=1)
        # Keep a passive retry for a large displacement or a moving stance.
        if not np.isfinite(start).all() or max(start) > .025 or self.rb.legs_quiet_for() < .8:
            self.settle(1.)
            return
        log("  손가락과 양팔 목표 유지, 팔 위치 적분 보정 최대 0.5초")
        try:
            self.rb.int_on = True
            for _ in range(25):
                time.sleep(.02)
                self.guard()
                offsets = self.palm_offsets()
                errors = np.linalg.norm(offsets, axis=1)
                if (not np.isfinite(errors).all() or max(errors) > .025
                        or self.rb.legs_quiet_for() < .8
                        or (max(errors) <= .012 and not self.uneven_heights(offsets))):
                    break
        finally:
            # Do not keep integrating against the posts during camera or Enter waits.
            self.rb.int_on = False
        self.settle(.5)
        log(f"  보정 후 양손 실제-목표(앞/왼쪽/위) {np.round(self.palm_offsets()*1000).tolist()} mm")

    @property
    def tilt_guard(self):
        return bool(getattr(self.a, "tilt_guard", TRAY_TILT_GUARD) or (getattr(self.a, "lift", False) and self.simple_grasp))

    def require_level(self, low):
        tilt = np.linalg.norm(low)
        if self.tilt_guard and getattr(self.a, "keep_grip", False) and tilt > tray_lift.LEVEL_TARGET_DEG:
            raise Abort(f"수평 목표 미달 · 기울기 {tilt:.3f}° > {tray_lift.LEVEL_TARGET_DEG:g}°")

    def hold_tray(self, grips, leg, advance=False):
        tty = sys.stdin.isatty()
        if tty:
            log("  Enter = 다음 단계, Ctrl-C = 내려놓기" if advance else "  Enter = 트레이를 원래 자리로 내려놓기")
        end = time.monotonic() + self.a.hold
        while tty or time.monotonic() < end:
            self.guard()
            if tty and select.select([sys.stdin], [], [], 0.25)[0]:
                if not sys.stdin.readline() and (advance or getattr(self.a, "keep_grip", False)):
                    raise Abort("입력 종료")
                return
            if self.rb.legs_quiet_for() < 0.05:
                self.wait_legs()
            reading = self.check_tray(grips, leg.centre, leg.yaw, report=False)
            if not advance:
                self.require_level(reading[1])

    def seat_reference(self, grips, centre, yaw, baseline):
        return baseline

    def prepare_seating(self, handles, grips, legs, baseline, index_plan, move):
        """The legacy entry point uses the full planned seating leg."""
        return legs

    def lift_phase(self, handles, surface_z, grips, *, retained=False):
        centre, yaw = tray_lift.tray_pose(handles, TRAY_CENTRE_AHEAD, surface_z)
        keep = self.live and getattr(self.a, "keep_grip", False)
        if keep:
            self.post_spacing = np.linalg.norm(np.subtract(handles["left"]["axis"], handles["right"]["axis"]))
        if retained:
            if (not keep or self.tray_airborne or not self.gripping_handles
                    or not np.array_equal(self.rb.q_des, self.handle_exit[1])):
                raise Abort("기존 파지 자세 복귀 미확인")
            self.guard()
            self.settle(.6)
            _, baseline = self.check_tray(grips, centre, yaw, tolerance=.007)
            if self.uneven_heights(self.palm_offsets()) or (self.tilt_guard and np.linalg.norm(baseline) >= 2.4):
                raise Abort("재상승 전 양손 높이 또는 트레이 기울기 불안정")
            self.check_index_overlap(handles, [self.rb.q.copy()])
            log("  기존 파지와 물체 위치 재확인 · 상승 감속 및 앞쪽 보정 시점 조정")
        elif self.live:
            log("▶ 양손 파지와 트레이 들기 전 자세 확인")
            self.settle()
            try:
                measured_z, baseline = self.check_tray(grips, centre, yaw, initial=True)
                offsets = self.palm_offsets()
                if self.uneven_heights(offsets) and np.linalg.norm(baseline) < 2.4:
                    raise TrayPositionError(f"파지 후 좌우 높이 오차 {np.round(offsets[:, 2]*1000, 1).tolist()} mm,"
                                            " 양손 높이부터 안정화")
                centre[2] = measured_z
            except TrayPositionError as e:
                log(f"  상승 명령 전 1차 검사 실패 ({e}) → 손잡이를 잡은 채 한 번 더 측정")
                if e.height_error is None:
                    self.settle_grasp(grips)
                else:
                    self.settle(1.0)
                try:
                    centre[2], baseline = self.check_tray(grips, centre, yaw, initial=self.tag_offset is None)
                except TrayPositionError as repeated:
                    raise RegraspPositionError(f"상승 명령 전 2차 위치 검사 실패 · {repeated}",
                                               height_error=repeated.height_error) from repeated
            log(f"  들기 전 검사 통과 · 시험 들기 시작 높이 {centre[2]*1000:.1f} mm")
        if self.live:
            baseline = self.seat_reference(grips, centre, yaw, baseline)
        else:
            baseline = index_plan = None
        legs, gap = tray_lift.plan(self.kin, self.rb.q_des, centre, yaw, self.body_gap, BODY_MIN)
        goal = legs[-1].centre
        log(f"  SteadyTray 시작 자세까지 앞/왼쪽/위 {np.round((goal-centre)*1000).tolist()} mm,"
            f" 회전 {-np.degrees(yaw):+.1f} deg, 양손목과 몸통 최소 여유 {gap*100:.1f} cm")
        self.step(f"검지 옆면으로 판을 받친 뒤 {tray_lift.TEST_RISE*1000:g} mm까지 연속 상승,"
                  " 수평 확인 후 목표 높이까지 들기")
        self.guard()
        self.check_handles(grips)
        # Keep the exact issued commands per leg. Never shortcut a partial leg on Ctrl-C.
        reverse = []
        applied = np.zeros(2)
        speed_limit = .65 if retained else 1.
        self.ascent_rate = speed_limit

        def move(leg, previous_centre=None, *, previous_yaw=None):
            self.guard()
            self.check_handles(grips)
            if leg.outward:
                if getattr(self, "handle_entry", None):
                    self.check_index_overlap(handles, leg.way)
                log(f"  상승과 함께 왼손과 오른손을 각각 바깥으로 {leg.outward*1000:.1f} mm 이동"
                    f" (한 손당 총 {tray_lift.OUTWARD*1000:.1f} mm까지)")
            history = []
            reverse.append((leg, history))
            streaming = self.live and previous_centre is not None

            def observe(target, report, heading=leg.yaw):
                try:
                    return self.check_tray(grips, target, heading, resting=(centre[2], baseline),
                                           report=report, moving=streaming)
                except TrayTiltError as e:
                    if keep:
                        raise  # hard limit never starts a new attempt
                    # Always reverse first. Only a verified landing allows the
                    # caller to withdraw, remeasure, and use the single retry.
                    if (centre[2] < target[2] <= centre[2] + .014
                            and e.position_ok and e.tilt <= 3.2 and e.front >= 2.5):
                        raise RegraspPositionError(f"시험 들기 중 앞쪽 처짐 · {e}") from e
                    raise

            if streaming:
                delta = leg.centre - previous_centre
                last_rate = self.ascent_rate
                def monitor(progress):
                    nonlocal last_rate
                    target = tray_lift.interpolate(previous_centre, leg.centre, progress)
                    heading = leg.yaw if previous_yaw is None else previous_yaw + progress*(leg.yaw-previous_yaw)
                    z, low = observe(target, False, heading)
                    rise = target[2] - centre[2]
                    if (self.tilt_guard and keep and (delta[2] > 0 or i == 0)
                            and tray_lift.stalled_front(rise, z-centre[2], low, baseline)):
                        # Recheck at the same issued command before any further motion.
                        # observe still enforces tilt, grip, tag and position limits.
                        log("  판 받치기 또는 초기 상승 중 앞쪽 처짐 · 양팔 목표 고정 후 재측정")
                        z, low = observe(target, True, heading)
                        if tray_lift.stalled_front(rise, z-centre[2], low, baseline):
                            log("  앞쪽 상승 부족 2회 확인 · 추가 상승 없이 파지 유지 및 원래 높이 확인")
                            raise EarlySag(centre[2], low)
                        return .25
                    errors = self.palm_offsets()[:, 2]
                    rate = min(speed_limit, self.ascent_rate + .15, tray_lift.rise_rate(errors, target[2] - z, low))
                    if abs(rate - last_rate) >= .25:
                        log(f"  실시간 상승 속도 {rate*100:.0f}% · 양손 높이 오차"
                            f" {np.round(errors*1000, 1).tolist()} mm, 트레이 높이 오차 {(z-target[2])*1000:+.1f} mm,"
                            f" 기울기 {np.linalg.norm(low):.2f}°")
                        last_rate = rate
                    return rate
                # The probe points are now feedback checkpoints on the same
                # vertical ascent. Preserve the slower joint-speed limit.
                duration = max(delta[2] / .008, leg.seconds if leg.outward or previous_yaw is not None else 0.)
                if previous_yaw is not None:
                    # Preserve easing for seating, leveling and centering. The
                    # camera follows the issued waypoint, not elapsed time.
                    self.run_path(leg.way, T=duration, speed=.23, history=history,
                                  monitor=monitor, waypoint_progress=True)
                else:
                    self.run_path(leg.way, T=duration, speed=.23, history=history, monitor=monitor)
                return observe(leg.centre, True)
            self.run_path(leg.way, T=leg.seconds, speed=0.23, history=history, scale=1.0)
            if self.live:
                self.settle(1.2)
                return observe(leg.centre, True)

        if self.live:
            index_start = self.index_heights()
            # Index-to-cap gaps were planned at q_des. A high wrist at closure
            # needs less upward travel, not an additional one-sided boost.
            index_plan = self.index_heights(self.rb.q_des)
            index_bias = index_start - index_plan
            log(f"  파지 시 검지 옆면 실제-계획 높이 {np.round(index_bias*1000, 1).tolist()} mm")
        self.rb.int_on = True
        if keep:
            self.landed_pose = None
        self.tray_airborne = True
        try:
            for i, leg in enumerate(legs):
                self.lift_segment = i
                if i == 0:
                    log(f"  손가락은 감은 채 양팔만 {tray_lift.SEAT_RISE*1000:.0f} mm 올려 판 밑에 검지 걸기")
                    legs[:] = self.prepare_seating(handles, grips, legs, baseline, index_plan, move)
                    leg = legs[0]
                elif i < len(tray_lift.PROBES):
                    log(f"  연속 상승 중 확인 지점 +{tray_lift.PROBES[i]*1000:g} mm")
                    if self.live and np.linalg.norm(low) < 2.4:
                        correction = tray_lift.rise_step(low, baseline, applied, leg.outward)
                        if retained and low[0] >= 1. and applied[0] >= 0. and correction[0] >= 0.:
                            correction[0] = np.clip(2. - applied[0], 0., .75)
                        if np.linalg.norm(correction) > .05:
                            revised, gap = tray_lift.support_rise(
                                self.kin, self.rb.q_des, legs[i-1], legs[i:], self.body_gap, BODY_MIN, correction)
                            legs[i:] = revised
                            leg = legs[i]
                            if getattr(self, "handle_entry", None) and not leg.outward:
                                self.check_index_overlap(handles, leg.way)
                            applied += correction
                            log(f"  상승 중 앞/왼쪽 올림 {correction[0]:+.2f}/{correction[1]:+.2f}°"
                                f" (누적 {applied[0]:+.2f}/{applied[1]:+.2f}°, 몸통 여유 {gap*100:.1f} cm)")
                else:
                    log("▶", "트레이를 목표 높이까지 올림" if i == len(legs)-2 else "높이를 유지하며 골반 정면으로 정렬")
                try:
                    vertical = 0 < i < len(legs)-1
                    if keep and not vertical:
                        prev = legs[i-1] if i else leg
                        reading = move(leg, prev.centre, previous_yaw=prev.yaw)
                    else:
                        reading = move(leg, legs[i-1].centre if vertical else None)
                except TrayPositionError as e:
                    # The finally block must confirm landing before this can reach grasp_handles.
                    if 0 < i < len(tray_lift.PROBES) and e.height_error is not None and e.height_error < 0:
                        raise RegraspPositionError(
                            f"시험 들기 +{tray_lift.PROBES[i]*1000:g} mm로 이동 중 상승 부족 · {e}",
                            height_error=e.height_error) from e
                    raise
                if not self.live:
                    continue
                z, low = reading
                if (vertical and (i == len(tray_lift.PROBES)-1 or i == len(legs)-2)) or (keep and i == 0):
                    self.settle(.6)
                    z, low = self.check_tray(grips, leg.centre, leg.yaw, resting=(centre[2], baseline))
                if i == 0:
                    # A hand may still be catching up at first contact. Do not
                    # add one-sided motion until both tracking errors settle.
                    rise = self.index_heights() - index_plan
                    if (np.ptp(rise) >= .001 and min(rise) < tray_lift.INDEX_GAP
                            and np.max(np.abs(self.palm_offsets()[:, 2])) > .0025
                            and np.linalg.norm(low) < 2.5 and abs(z - centre[2]) <= .004):
                        log("  검지 상승량 차이와 팔 높이 오차가 있어 같은 목표에서 한 번 더 확인")
                        self.settle(.6)
                        z, low = self.check_tray(grips, leg.centre, leg.yaw, resting=(centre[2], baseline))
                        rise = self.index_heights() - index_plan
                    previous = None
                    for attempt in range(3):
                        if attempt:
                            rise = self.index_heights() - index_plan
                        log(f"  검지 이동량 {np.round((rise-index_bias)*1000, 1).tolist()} mm,"
                            f" 계획 파지점 기준 높이(왼손/오른손) {np.round(rise*1000, 1).tolist()} mm")
                        step = tray_lift.seat_step(rise, self.palm_offsets()[:, 2], low, z - centre[2])
                        if step is None or attempt == 2:
                            break
                        side, dz = step
                        if previous is not None:
                            prev_side, start_height, amount = previous
                            if prev_side != side or rise[tuple(ARM).index(side)] - start_height < .5 * amount:
                                break
                        revised, gap = tray_lift.seat_one(self.kin, self.rb.q_des, leg, legs[i+1:],
                                                          self.body_gap, BODY_MIN, side, dz)
                        log(f"  검지를 판에 걸기 위해 {side} 팔만 {dz*1000:.1f} mm 더 올림, 몸통 여유 {gap*100:.1f} cm")
                        previous = side, rise[tuple(ARM).index(side)], dz
                        z, low = (move(revised[0], leg.centre, previous_yaw=leg.yaw)
                                  if keep else move(revised[0]))
                        legs[i+1:] = revised[1:]
                # Carry small corrections into the next rise. Stop to correct
                # near the tilt limit, at first contact and at the end of a lift.
                if 0 < i < len(tray_lift.PROBES)-1 and np.linalg.norm(low) < 2.4:
                    continue
                # Use the resting plane for take-up only. Once clear of the
                # table, level the tray relative to gravity.
                reference = np.zeros(2) if keep and i >= len(tray_lift.PROBES)-1 else baseline
                first_low = low.copy()
                for _ in range(3):
                    lift = tray_lift.level_step(low, reference, applied)
                    if np.linalg.norm(lift) <= .05:
                        break
                    revised, gap = tray_lift.relevel(self.kin, self.rb.q_des, leg, legs[i+1:],
                                                     self.body_gap, BODY_MIN, lift)
                    log(f"  양손 수평 보정 앞/왼쪽 올림 {lift[0]:+.2f}/{lift[1]:+.2f} deg,"
                        f" 몸통 여유 {gap*100:.1f} cm")
                    _, low = (move(revised[0], leg.centre, previous_yaw=leg.yaw)
                              if keep else move(revised[0]))
                    legs[i+1:] = revised[1:]
                    applied += lift
                    if (self.tilt_guard and keep and i == 0 and low[0] >= 2.4 and low[0]-first_low[0] >= .4):
                        # Do not keep accumulating pitch if the tray tilts
                        # further in the wrong direction at first contact.
                        _, low = self.check_tray(grips, leg.centre, leg.yaw, resting=(centre[2], baseline))
                        if low[0] >= 2.4 and low[0]-first_low[0] >= .4:
                            raise EarlySag(centre[2], low)
                if self.tilt_guard and keep and np.linalg.norm(low) >= 2.4:
                    if i < len(tray_lift.PROBES) and leg.centre[2] - centre[2] <= .014 and low[0] >= 2.:
                        raise EarlySag(centre[2], low)
                    raise Abort("수평 보정 후 기울기 2.4° 이상 · 다음 구간 진행 보류")
                if i >= len(legs)-2:
                    self.require_level(low)
                if self.a.step and len(tray_lift.PROBES)-1 <= i < len(legs)-1:
                    self.hold_tray(grips, leg, advance=True)
            if self.live:
                self.settle(1.0)
                _, final_low = self.check_tray(grips, goal, 0.)
                self.require_level(final_low)
                log("✅ SteadyTray 시작 자세 유지 중 (정책과 보행은 시작하지 않음)")
                self.hold_tray(grips, legs[-1])
                if keep and sys.stdin.isatty():
                    self.release_requested = True
        except (Abort, tray_lift.LiftError) as e:
            log(f"  들기 도중 중단 사유 ({e})")
            raise
        finally:
            try:
                self.guard()
                self.check_handles(grips)
                log("▶ 양손으로 트레이를 원래 자리에 내려놓음")
                for leg, history in reversed(reverse):
                    if history:
                        self.check_handles(grips)
                        self.run_path(history[::-1], T=leg.seconds, speed=0.23, scale=1.0)
                if self.live:
                    self.settle(1.0)
                    self.confirm_landing(grips, centre, yaw)
                    if keep:
                        self.landed_pose = centre.copy(), yaw
                    log("  원래 높이와 파지 상태 확인 완료")
                self.tray_airborne = False
            except (Exception, KeyboardInterrupt) as e:
                raise Abort(f"트레이 내려놓기 미확인 ({e})") from e

    def await_support(self):
        # A failed return must not enter the ordinary recovery path (it opens both hands).
        self.rb.int_on = False
        if getattr(self, "handle_release_blocked", False):
            log("⛔ 손가락이 풀렸는지 확인할 수 없어 팔을 자동으로 빼지 않습니다. 비상정지를 준비하세요.")
        elif getattr(self, "handle_exit_blocked", False):
            log("⛔ 손잡이에서 손을 안전하게 뺄 수 없어 자동 복귀를 멈춥니다. 비상정지를 준비하세요.")
        else:
            log("⛔ 트레이 지지 필요. 손을 열거나 자동 복귀하지 않습니다. 비상정지를 준비하세요.")
        log("  Ctrl-C로는 팔 제어가 풀리지 않습니다. 손가락 자세를 유지한 채 팔 제어만 반납합니다.")
        log("  트레이가 외부에서 안정적으로 지지되고 팔 제어를 풀어도 될 때 SUPPORTED 입력 후 Enter")
        while True:
            try:
                if input("  지지 확인 후 SUPPORTED > ").strip().upper() == "SUPPORTED":
                    break
                log("  팔 제어 유지 중 · 지지 확인 후 SUPPORTED 입력과 Enter가 필요합니다.")
            except EOFError:
                log("  입력 없음. 외부 지지 후 Ctrl-C로 팔 제어 반납")
                try:
                    while True:
                        time.sleep(1)
                except KeyboardInterrupt:
                    break
            except KeyboardInterrupt:
                log("  Ctrl-C로 종료되지 않습니다. 팔 제어 유지 중입니다.")
        self.rb.disengage()
        self.engaged = False
        log("팔 제어 반납 완료 (손가락 자세 유지)")

    def open_for_withdrawal(self, sides, *, verify_only=False):
        # A blocked hand or lost position read must not be dragged through the cap.
        self.handle_release_blocked = self.live
        try:
            if not verify_only:
                self.hands.shape(list(sides), H_HANDLE, 1.0)
            if self.live:
                for s in sides:
                    pos = self.hands.get(s)
                    self.validate_handle_reading(s, pos)
                    if not verify_only and pos[0] <= HANDLE_THUMB + 100 and 150 < max(pos[2:]) <= 250:
                        log(f"  {s} 손가락 펴짐 대기 · 팔을 움직이지 않고 다시 확인")
                        self.settle(.5)
                        pos = self.hands.get(s)
                        self.validate_handle_reading(s, pos)
                    if pos[0] > HANDLE_THUMB + 100 or np.any(pos[2:] > 150):
                        raise Abort(f"{s} 손가락이 펴지지 않아 팔 회수 중단 (위치 {pos.tolist()})")
                self.guard()
        except Abort:
            raise
        except Exception as e:
            raise Abort(f"손잡이에서 손가락을 푸는 중 오류 ({e})") from e
        self.handle_release_blocked = self.gripping_handles = False

    def run_handle_exit(self, S, sides, moves):
        log("▶ 손 높이를 유지하며 손잡이 바깥쪽으로 이동")
        way, duration = moves[0]
        self.run_path(way, T=duration, scale=1.0)
        self.settle()
        self.open_for_withdrawal(sides, verify_only=True)
        actual = self.rb.q.copy()
        for s in sides:
            gap = self.handle_exit_gap(s, actual, S["handles"][s])
            log(f"  {s} 손과 손잡이 사이 추정 여유 {gap*1000:.1f} mm")
            if not np.isfinite(gap) or gap < EXIT_MARGIN:
                raise Abort(f"{s} 손이 판 밖으로 완전히 빠지지 않아 상승 중단")
        log("▶ 손잡이 바깥쪽 여유 확인 후 손을 위로 올림")
        for way, duration in moves[1:]:
            self.run_path(way, T=duration, scale=1.0)

    def release_handles(self, retry=False):
        # Never let finish() substitute go_home's vertical move for a failed exit.
        self.handle_exit_blocked = True
        self.guard()
        entry = getattr(self, "handle_entry", None)
        if entry:
            if self.gripping_handles or retry or len(entry) >= 3:
                self.open_for_withdrawal(ARM)
            self.rb.int_on = True
            if len(entry) >= 3:  # descent began, so reversing entry could lift under the cap
                S, grasp, stage, moves = self.handle_exit
                if not np.array_equal(self.rb.q_des, grasp):
                    moves = self.plan_handle_exit(S, self.rb.q_des, ARM, stage)
                self.run_handle_exit(S, ARM, moves)
                del entry[1:]
            # Only the high crossing and the original outside approach may be replayed.
            while entry:
                history, duration = entry[-1]
                if len(entry) == 1:
                    self.hands.shape(list(ARM), H_FLAT, .8)
                if history:
                    self.run_path(history[::-1], T=duration, scale=1.0)
                entry.pop()
        else:
            # During a push only the participating hand(s) can follow the tray.
            S, sides, start = self.push_grasp
            self.open_for_withdrawal(sides)
            self.rb.int_on = True
            d = np.mean([self.handle_frame(s, self.rb.q_des)[0][:2] -
                         self.handle_frame(s, start)[0][:2] for s in sides], axis=0)
            scene = self.shifted(S, d)
            self.run_handle_exit(scene, sides, self.plan_handle_exit(scene, self.rb.q_des, sides))
        self.handle_exit_blocked = False

    def go_home(self):
        for s in list(self.raised)[::-1]:
            try:
                p, R = self.kin.palm(s, self.rb.q_des)
                if p[2] < self.S["zt"] + 0.15:
                    yaw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))); pitch = float(np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1))))
                    self.cart({s: (p + self.bias_at(s, yaw, pitch) + [0, 0, self.S["zt"] + 0.17 - p[2]], yaw, pitch)}, speed=0.08)
            except Abort as e:
                log("  (올리기 생략:", e, ")")
            if abs(float(self.rb.q_des[WAIST_YAW])) > 0.01:          # torso still turned: back to straight
                qw = self.rb.q_des.copy(); qw[WAIST_YAW] = 0.0
                self.run_path([qw], speed=WAIST_SPEED)
            self.lower_arm(s)

    # ------------------------------------------------------------------ main
    def run(self):
        a = self.a
        if getattr(a, "steadytray", False):
            self.configure_carry_pose()
            self.load_steadytray()
        self.requested_left = a.place_left
        log(f"기록 폴더: {self.out}")
        if self.from_grasp:
            log("목표 · 손잡이 파지 후 별도 들기 없이 " +
                ("정책 출력 검사만 실행하고 손 회수" if a.st_preview else "SteadyTray 전신 정책으로 전환 · 이동 명령 0 고정"))
        elif getattr(a, "steadytray", False):
            log("목표: 양손으로 트레이를 들고 준비 상태 확인 후 SteadyTray 정책으로 전환")
        elif a.lift:
            log("목표: 양손으로 트레이를 들어 SteadyTray 시작 자세 유지 후 내려놓기")
        log(f"관절 상태 수신 OK. IMU roll/pitch {np.round(self.rb.roll_pitch_deg(), 1).tolist()} deg")
        S = self.S = self.vis.scene()
        self.report(S)
        need = ["handles", "tray_centre"] + ([] if a.handles_only else ["lid"])
        miss = [k for k in need if k not in S]
        if miss:
            raise Abort(f"인식 실패: {miss} (기록 폴더의 view_{self.vis.n:02d}.jpg 확인)")
        if self.from_grasp:
            self.check_lift_tags(S)
            self.check_tray_layout(S)
        def place_target(S):
            u = np.asarray(S["handles"]["left"]["axis"], float) - np.asarray(S["handles"]["right"]["axis"], float)
            S["place_target"] = np.asarray(S["tray_centre"], float) + a.place_left / 100.0 * u / np.linalg.norm(u)
        if not a.no_walk:
            S = self.S = self.auto_stance(S)
            if "lid" not in S and not a.handles_only:
                raise Abort("걸은 뒤 병 뚜껑 태그가 안 보임 (기록 폴더의 view 사진 확인)")
        else:
            self.check_tray_layout(S)
        if not a.handles_only:
            place_target(S)
        else:
            log("병은 현재 위치에 유지 · 양손 손잡이 단계부터 시작")
        tag_error = None
        if getattr(a, "keep_grip", False) or self.from_grasp:
            try:
                local, gap = self.check_lift_tags(S)
                log(f"  병 위치 앞/왼쪽 {np.round(local*1000,1).tolist()} mm · 테두리와 받침까지 최소 추정 여유 {gap*1000:.1f} mm")
            except Abort as exc:
                if self.live:
                    raise
                tag_error = exc
                log(f"  실기 시작 조건 미충족 ({exc}) · 손잡이 경로 계산만 계속")
            self.check_lift_start(S)
        do_bottle = not a.handles_only
        if do_bottle and S["bottle_axis"][1] > S["handles"]["right"]["axis"][1] - 0.02:
            log("병이 이미 손잡이 사이(트레이 위)에 있음 -> 병 단계 생략")
            do_bottle = False
        if do_bottle:
            log(f"병을 놓을 자리 ({S['place_target'][0]:.3f}, {S['place_target'][1]:.3f})")
        if not self.live:                                   # plan only: check every pose is reachable
            try:
                self.precheck(S, do_bottle)
            except NoPlace as ex:
                push = self.plan_push(S)
                log(f"  {ex} -> " + (f"실행하면 트레이를 앞뒤 {push[0][0]*100:+.0f} / 좌우 {push[0][1]*100:+.0f} cm 밀고 진행 (손 {push[1]})" if push else "밀어서도 해결 안 됨"))
                return
            if do_bottle:
                self.bottle_phase(S)
            self.handle_phase(self.S)
            if tag_error is not None:
                raise Abort(f"손잡이와 들기 경로 계산 통과 · 실기 시작 보류 ({tag_error})")
            log("계획 확인 완료: 모든 목표 자세 도달 가능")
            return
        push = None; checked = False
        if not a.no_walk:                                   # arms cannot do it from here: stand exactly right first, then decide
            try:
                self.precheck(S, do_bottle); checked = True
            except Abort as ex:
                th, dx, dy = self.stance_error(S)
                if abs(dx) <= STANCE_EXACT[0] and abs(dy) <= STANCE_EXACT[1] and abs(np.degrees(th)) <= STANCE_EXACT[2]:
                    log(f"  기준 위치 부근에서 팔 경로 검사 실패 · {ex}")
                else:
                    log(f"  팔 경로 검사 실패 ({ex}) · 보행으로 위치 조정이 가능한지 확인")
                    S = self.S = self.auto_stance(S, exact=True)
                    if getattr(a, "keep_grip", False):
                        self.check_lift_start(S)
                    if "lid" not in S and not a.handles_only:
                        raise Abort("걸은 뒤 병 뚜껑 태그가 안 보임 (기록 폴더의 view 사진 확인)")
                    place_target(S)
        try:
            if not checked:
                self.precheck(S, do_bottle)
        except NoPlace as ex:
            log(f"  {ex} -> 트레이를 양손으로 밀어서 옮길 자리를 찾음")
            push = self.plan_push(S)
            if push is None:
                raise Abort(f"{ex}. 손으로 트레이를 밀어서 해결할 방법도 없음 -> 트레이를 로봇 쪽 / 오른쪽으로 옮겨 주세요")
            log(f"  트레이를 앞뒤 {push[0][0]*100:+.0f} / 좌우 {push[0][1]*100:+.0f} cm 밀면 놓을 수 있음 (+ = 앞 / 왼쪽, 사용할 손 {push[1]})")
        if push is None and do_bottle and getattr(self, "place_gap", 1.0) < PUSH_IF_GAP:
            log(f"  손잡이 여유가 {self.place_gap*100:.1f} cm 로 작음 -> 트레이를 밀어서 넓힐 수 있는지 봄")
            push = self.plan_push(S)
            if push is not None:
                log(f"  트레이를 앞뒤 {push[0][0]*100:+.0f} / 좌우 {push[0][1]*100:+.0f} cm 밀고 놓음 (사용할 손 {push[1]})")
            else:
                log("  밀 방법 없음 -> 지금 자리 그대로 놓음")
        if a.handles_only and a.lift and a.no_walk:
            log(f"  손잡이 연속 시험 · 재파지 가능한 경우 팔을 내리지 않고 총 {self.handle_attempts()}회까지 시도")
        if getattr(a, "keep_grip", False):
            log("  양손 파지 유지 · 상승 실패 후 내려놓기가 확인되면 RELEASE 입력 전까지 자동 회수하지 않음")
        log("3초 뒤 로봇이 움직입니다. 비상정지 준비! (Ctrl-C = 취소)")
        time.sleep(3.0)
        self.step("팔 제어권 인수 (현재 자세 유지)")
        if getattr(a, "keep_grip", False) or self.from_grasp:
            self.verify_lift_scene(S)
            self.rb.start_publisher()
        self.rb.engage(); self.engaged = True
        self.guard()
        for k in range(2):
            if push is None:
                break
            self.push_tray(S, *push)
            self.gripping_handles = False
            self.step("트레이를 다시 측정")
            S = self.S = self.vis.scene()
            self.report(S)
            if any(key not in S for key in ("handles", "tray_centre")):
                raise Abort("트레이를 민 뒤 손잡이 인식 실패 (기록 폴더의 view 사진 확인)")
            u = np.asarray(S["handles"]["left"]["axis"], float) - np.asarray(S["handles"]["right"]["axis"], float)
            S["place_target"] = np.asarray(S["tray_centre"], float) + a.place_left / 100.0 * u / np.linalg.norm(u)
            push = None
            try:
                self.precheck(S, do_bottle)
            except NoPlace as ex:
                push = self.plan_push(S) if k == 0 else None
                if push is None:
                    raise Abort(f"트레이를 밀었는데도 {ex}")
        if do_bottle:
            self.bottle_phase(S)
        if getattr(self, "skip_handles", False):
            if a.lift:
                raise Abort("병 놓기 완료. 손잡이에 닿지 않아 트레이를 들 수 없음")
            log("✅ 완료: 병을 트레이에 놓았습니다. (손잡이 잡기는 손이 닿지 않아 생략)")
            self.finish()
            return
        self.handle_phase(self.S)                           # the scene after a walk-out is a new one
        if a.lift:
            self.finish()
            return
        log("✅ 완료: 병을 트레이 가운데에 놓고 양손으로 손잡이를 잡았습니다.")
        if sys.stdin.isatty():
            input("    Enter를 누르면 손을 놓고 시작 자세로 돌아갑니다 > ")
        else:
            time.sleep(a.hold)
        self.finish()

    def put_back(self):
        """Still holding the bottle after a failure: set it down where it was picked up."""
        pg = self.pick
        p, _ = self.kin.palm("right", self.rb.q_des)
        top = max(p[2] + self.bias["right"][2], pg[2] + 0.03)
        self.cart({"right": (np.r_[p[:2] + self.bias["right"][:2], top], BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.08)
        self.cart({"right": (np.r_[pg[:2], top], BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.08)
        self.cart({"right": (pg + [0, 0, 0.004], BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.05)
        self.hands.shape(["right"], H_OPEN, 1.0)
        self.holding = False
        f, n, t = hand_axes("right", BOTTLE_YAW, BOTTLE_PITCH)
        self.cart({"right": (pg - 0.07 * n + [0, 0, 0.02], BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.05)

    def wait_for_release(self):
        """A failed lift never silently turns into an open-hand or home command."""
        self.rb.int_on = False
        if getattr(self, "landed_pose", None) is None:
            self.await_support()
            return False
        centre, yaw = self.landed_pose
        log("▶ 내려놓기 확인 · 양손 파지와 팔 제어 유지 중. 손을 빼고 복귀하려면 RELEASE 입력")
        while True:
            try:
                self.guard()
                self.check_tray(self.retained_grip, centre, yaw, tolerance=.007, report=False)
                if not select.select([sys.stdin], [], [], .25)[0]:
                    continue
                line = sys.stdin.readline()
                if not line:
                    raise Abort("현장 입력 연결 끊김")
                if line.strip().upper() == "RELEASE":
                    self.confirm_landing(self.retained_grip, centre, yaw)
                    return True
            except KeyboardInterrupt:
                log("  파지 유지 중 · 내려놓기 확인 후 회수하려면 RELEASE 입력")
            except Exception as exc:
                log(f"  파지 유지 중 확인 실패 ({exc})")
                self.await_support()
                return False

    def finish(self):
        """Let go, back to the start posture, hand the arms back. Also used after a failure / Ctrl-C."""
        if not self.engaged:
            return
        if (getattr(self, "tray_airborne", False) or getattr(self, "grasp_support_pending", False)
                or getattr(self, "handle_release_blocked", False)
                or getattr(self, "handle_exit_blocked", False)):
            self.await_support()
            return
        if (self.live and getattr(self.a, "keep_grip", False) and self.gripping_handles
                and hasattr(self, "retained_grip") and not getattr(self, "release_requested", False)):
            if not self.wait_for_release():
                return
        if self.returning_right:
            # A generic go_home would repeat the unchecked sweep through the handles.
            log("  ⚠ 오른팔 회수 중단 -> 자동 복귀를 건너뛰고 팔 제어권 반납")
            self.rb.disengage(); self.engaged = False
            log("팔 제어 반납 완료")
            return
        self.recovering = True
        steps = []
        if self.gripping_handles or getattr(self, "handle_entry", None):
            steps.append(self.release_handles)
        else:
            self.rb.int_on = True
            if self.holding and self.pick is not None:
                steps.append(self.put_back)
            elif not self.holding:
                steps.append(lambda: self.hands.shape([s for s in self.raised], H_OPEN, 0.6))
        steps.append(self.go_home)
        for fn in steps:
            try:
                fn()
            except (Abort, Exception) as e:  # noqa: BLE001
                log("  복귀 중 문제:", e)
                if getattr(self, "handle_release_blocked", False) or getattr(self, "handle_exit_blocked", False):
                    self.await_support()
                    return
        if self.holding:
            log("  ⚠ 오른손이 병을 쥔 채입니다. 병을 받쳐 주세요 (손은 열지 않음).")
        self.rb.disengage(); self.engaged = False
        log("팔 제어 반납 완료")

    def shutdown(self):
        self.rb.close(); self.hands.stop(); self.cam.stop()
        if getattr(self, "st_guard", None) is not None:
            self.st_guard.close()
        field = getattr(self, "st_field", None)
        if field is not None:
            field.close()
            try:
                n = min(field.count, len(field.trace))
                indices = np.arange(field.count-n, field.count) % len(field.trace)
                np.savez(os.path.join(self.out, "steady_wbc.npz"), trace=field.trace[indices],
                         reason=field.reason, fault=field.ctrl.fault or "", count=field.count)
            except OSError as exc:
                log(f"  WBC 기록 저장 실패 ({exc})")
        # Keep disk IO off the control loop and out of the put-down path.
        for name, label in (("preflight", "전환 직전"), ("transition", "전환 중·이후"), ("guard", "WBC 검사")):
            trace = getattr(self, f"st_{name}_trace", None)
            if not trace:
                continue
            try:
                path = os.path.join(self.out, f"steady_{name}.npz")
                np.savez(path, **{k: np.stack([frame[k] for frame in trace]) for k in trace[0]})
                log(f"  SteadyTray {label} 관측·목표 {len(trace)}개 저장 · {path}")
            except (OSError, ValueError) as exc:
                log(f"  SteadyTray 전환 기록 저장 실패 ({exc})")


def grip_test(args):
    """Right hand only, arms untouched: close on a bottle held into the open hand, squeeze, print what the hand measures."""
    hands = Hands(True)
    try:
        hands.shape(["right"], H_OPEN, 1.0)
        t0 = hands.touch("right")
        hands.grip_report("right", "편 상태: ")
        input("    병을 로봇 오른손 손바닥(네 손가락과 엄지 사이)에 대고 Enter > ")
        res = hands.close_fingers(["right"], target=800, thumb_flex=550, push=120)["right"]
        log(f"  닿을 때까지 닫음: 손가락 위치 {res[0].astype(int).tolist()}, 걸린 손가락 {res[1]}개")
        if args.grip > 0:
            hands.squeeze("right", [2, 3, 4, 5, 0], args.grip)
        for k in range(8):
            hands.grip_report("right", f"전류 {args.grip} 으로 쥐는 중 ({k * 0.5:.1f}s): ")
            t1 = hands.touch("right")
            if k == 0 and t0 is not None and t1 is not None:
                log(f"  촉각 변화(엄지..새끼) {(t1 - t0).astype(int).tolist()}")
            time.sleep(0.5)
        input("    병을 당겨 보세요. Enter = 손을 폄 > ")
    except KeyboardInterrupt:
        pass
    finally:
        hands.shape(["right"], H_OPEN, 1.0)
        hands.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--plan", action="store_true", help="명령 없이 인식 + 경로 계산만")
    ap.add_argument("--step", action="store_true", help="단계마다 Enter 대기")
    ap.add_argument("--handles-only", action="store_true")
    ap.add_argument("--keep-grip", action="store_true", help="앞쪽 처짐 시 내려놓기 확인 후 같은 파지로 한 번 재시도")
    ap.add_argument("--max-attempts", type=int, choices=range(1, 5), default=4,
                    help="첫 파지 포함 시도 횟수 상한. 실행 모드의 기존 한도 안에서만 적용")
    ap.add_argument("--level-grasp", action="store_true",
                    help="들기용 손목 숙임 10°, 검지와 판 밑면 초기 간격 4.2 mm로 계획")
    ap.add_argument("--lift", action=argparse.BooleanOptionalAction, default=True,
                    help="트레이를 들어 SteadyTray 시작 자세 유지 후 내려놓기 (기본 켜짐)")
    ap.add_argument("--no-vis", action="store_true", help="손 위치 영상 보정 끄기")
    ap.add_argument("--speed", type=float, default=SPEED_SCALE, help="팔 이동 속도 배율 (기본 1.5, 1 = 예전 속도). 3 cm/s 미만 접촉 동작과 트레이 들기는 그대로")
    ap.add_argument("--careful-lift", action="store_true", help="예전 들기 방식 (카메라로 높이/기울기를 재면서 조금씩 들기). 기본은 손목 roll 고정, 양손이 팔꿈치보다 높아질 때까지 8~12 cm 수직 상승")
    ap.add_argument("--tray-pitch", type=float, default=STEADY_PITCH_DEG,
                    help="SteadyTray 자세로 들 때 손을 기울여 트레이 먼 쪽을 올리는 각도 [deg] (0 = 기울이지 않음)")
    ap.add_argument("--steadytray", action="store_true",
                    help="SteadyTray 자세로 든 뒤 바로 SteadyTray 정책으로 전환 (Unitree 보행 제어 해제, rt/lowcmd). "
                         "리모컨 SELECT 또는 Ctrl-C = 정지(전 관절 감쇠, 손은 계속 쥠). 행거에 건 상태에서만")
    ap.add_argument("--st-from-grasp", action="store_true",
                    help="병이 놓인 트레이의 양손 파지 직후 별도 들기 없이 전신 SteadyTray 인계. "
                         "--handles-only --steadytray 포함. 전환 후 이동 명령 0 고정. 행거와 현장 비상정지 필요")
    ap.add_argument("--st-wbc", action="store_true",
                    help="실험용 정지 전신 제어 · 가까운 손잡이 1.342 kg 전용. 파지 후 60 mm 상승과 복귀, 손 유지")
    ap.add_argument("--st-preview", action="store_true",
                    help="--st-from-grasp로 실제 손잡이를 잡아 정책 검사 후 회수. 전신 제어권 전환 없음")
    pose = ap.add_mutually_exclusive_group()
    pose.add_argument("--st-record-pose", action="store_true", help="저장된 자세를 쓰지 않고 정책 안정화 성공 시 새로 기록")
    pose.add_argument("--st-ignore-pose", action="store_true", help="이번에는 안정 자세 기록과 재사용을 모두 생략")
    ap.add_argument("--st-check-remote", action="store_true", help="구동 차단 상태에서 스틱 입력과 예상 속도만 표시 (수신 전용)")
    ap.add_argument("--st-back-ly", choices=("negative", "positive"), default="negative",
                    help="스틱을 몸쪽으로 당겼을 때 측정한 ly 부호 (기본 negative)")
    ap.add_argument("--st-legs-only", action="store_true",
                    help="SteadyTray 정책은 다리 12관절만 제어, 허리·팔은 손잡이를 잡은 지금 명령·게인 그대로 유지 "
                         "(허리가 트레이 무게를 정책 게인으로 못 버팀: 필요 17 Nm > 정책 한계 13.7 Nm)")
    ap.add_argument("--st-policy", default=os.path.join(HERE, "..", "..", "steadytray", "exported", "policy_9999.pt"))
    ap.add_argument("--st-config", default=os.path.join(HERE, "..", "..", "steadytray", "deploy", "configs", "g1_29dof_walk.yaml"))
    ap.add_argument("--tilt-guard", action="store_true", help="기울기 보호 켜기 (--careful-lift 경로용)")
    stance = ap.add_mutually_exclusive_group()
    stance.add_argument("--no-walk", action="store_true", help="서 있는 위치가 안 맞아도 걸어서 옮기지 않음")
    stance.add_argument("--auto-approach", action="store_true", help="파지 유지 시험에서 팔 인수 전 자동 접근 허용")
    ap.add_argument("--fsm", type=int, default=501, help="실행 전에 맞출 로봇 모드 (기본 501 = 허리 3축 보행 모드, 0 = 바꾸지 않음)")
    ap.add_argument("--place-left", type=float, default=PLACE_LEFT * 100, help="병을 트레이 가운데에서 왼쪽으로 몇 cm 에 놓을지 (음수 = 오른쪽)")
    ap.add_argument("--pitch", type=float, default=BOTTLE_PITCH, help="병을 잡을 때 손을 숙이는 각 [deg]. 작을수록 병의 더 아래를 잡지만 팔이 덜 닿음 (15 -> 8: 0.8 cm 아래, 5: 1.2 cm 아래)")
    ap.add_argument("--grip", type=int, default=GRIP_CURRENT, help="병을 쥐는 힘: 접촉 뒤 손가락 모터 전류 0..1000 (0 = 예전처럼 위치 명령만)")
    ap.add_argument("--grip-test", action="store_true", help="팔은 움직이지 않고 오른손만: 병을 손에 대 주면 쥐는 힘을 시험")
    ap.add_argument("--hold", type=float, default=20.0, help="터미널이 아닐 때 손잡이를 잡고 있는 시간 [s]")
    args = ap.parse_args()
    if args.st_wbc and (not args.st_from_grasp or not args.no_walk or args.plan or args.st_ignore_pose):
        ap.error("--st-wbc는 --st-from-grasp --no-walk 정지 시험 전용입니다")
    if args.st_preview and not args.st_from_grasp:
        ap.error("--st-preview는 --st-from-grasp와 함께 사용하세요")
    if args.st_from_grasp:
        if (args.st_record_pose or args.st_legs_only or args.careful_lift or args.keep_grip
                or args.grip_test or args.st_check_remote or args.no_vis or not args.lift or args.fsm != 501):
            ap.error("--st-from-grasp는 FSM 501, 영상 보정, 기본 양손 파지와 전신 정책을 사용합니다. "
                     "--no-lift, --careful-lift, --keep-grip, --st-legs-only, 자세 기록, 별도 시험은 함께 쓸 수 없습니다")
        if args.st_preview and args.plan:
            ap.error("--plan은 경로 계산 전용입니다. 실제 파지 후 정책 검사에는 --st-preview만 사용하세요")
        args.handles_only = args.steadytray = True
    if args.st_check_remote:
        import steady_handoff
        return steady_handoff.check_remote(args.iface, 1 if args.st_back_ly == "positive" else -1, args.st_config)
    if (args.st_record_pose or args.st_ignore_pose) and not args.steadytray:
        ap.error("저장 자세 옵션은 --steadytray와 함께 사용합니다")
    if args.st_record_pose and (args.plan or not args.lift or args.careful_lift or args.grip_test):
        ap.error("자세 기록은 SteadyTray 정책을 실제로 실행하는 기본 들기 경로에서만 가능합니다")
    if args.auto_approach and not args.keep_grip:
        ap.error("--auto-approach는 --keep-grip과 함께 사용합니다")
    if args.keep_grip and not (args.handles_only and (args.no_walk or args.auto_approach) and args.lift and args.fsm == 501
                               and not args.no_vis and not args.grip_test):
        ap.error("--keep-grip은 영상 보정을 켠 --handles-only 들기에서 --no-walk 또는 --auto-approach를 선택하세요")
    g = globals()
    g["BOTTLE_PITCH"] = float(args.pitch); g["BOTTLE_HC"] = float(grasp_height(args.pitch))
    try:
        if args.plan and not args.grip_test:
            return run_task(args)
        with live_session():
            if args.grip_test:
                return grip_test(args)
            return run_task(args)
    except Abort as e:
        log("⛔ 시작 중단:", e)
        sys.exit(2)


def run_task(args):
    task = Task(args)
    code = 0
    try:
        task.run()
    except Abort as e:
        log("⛔ 중단:", e); code = 2
        task.finish()
    except KeyboardInterrupt:
        log("⛔ 사용자 중단 (Ctrl-C)"); code = 130
        try:
            task.finish()
        except KeyboardInterrupt:
            task.rb.disengage()
    except HandedOff as e:
        code = 130 if str(e) == "Ctrl-C" else (0 if str(e) == "SELECT" else 2)
    finally:
        task.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
