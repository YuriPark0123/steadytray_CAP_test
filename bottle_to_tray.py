#!/home/unitree/miniforge3/envs/g1_deploy_real/bin/python
"""G1 + Revo2: 보라색 라벨 병(뚜껑 태그 ID0)을 오른손으로 집어 트레이(태그 ID1) 가운데에 놓고,
양손으로 트레이 손잡이를 잡는다.

  ./bottle_to_tray.py                # 실기 구동 (3초 카운트다운 후 움직임)
  ./bottle_to_tray.py --step         # 단계마다 Enter를 눌러야 진행
  ./bottle_to_tray.py --plan         # 모터/손 명령 없이 인식 + 경로 계산만
  ./bottle_to_tray.py --handles-only # 병 단계를 건너뛰고 손잡이만 잡기

정지: Ctrl-C  -> 손을 빼고 시작 자세로 돌아간 뒤 팔 제어를 반납한다.
전제: 로봇이 서 있을 것(시작할 때 FSM 501로 자동 전환, --fsm 으로 변경), 머리 D435i, Revo2 오른손 ttyUSB0(0x7F) / 왼손 ttyUSB1(0x7E).
"""
import argparse, asyncio, json, os, sys, threading, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kin import Kin, ARM, SIGN, UPPER, PALM_F, TIP_F, INDEX_TOP, HALF_SPAN, hand_axes, wrist_R, rot_between

# ----------------------------------------------------------------------------- task parameters (metres, degrees)
BOTTLE_YAW, BOTTLE_PITCH = -20.0, 15.0     # hand yaw (fingers forward-right) / pitch down while grasping the bottle
PLACE_YAW = -10.0
HANDLE_PITCH = 20.0
BOTTLE_HC = 0.072                          # palm centre above the table when grasping the bottle
BOTTLE_OFF_F = 0.030                       # bottle axis this far towards the fingertips from the palm centre
BOTTLE_STANDOFF = -0.004                   # palm surface to bottle side (negative = press in a little)
PRE_BACK = 0.10                            # pre-grasp distance along -palm normal
CARRY_CLEAR = 0.03                         # bottle bottom above the handle tops while carrying
PLACE_DROP = 0.004                         # release height above the tray floor
R_POST = 0.015                             # handle post radius
HANDLE_OFF_F = 0.022
PLACE_LEFT = 0.03                          # put the bottle this far left of the tray centre, along the line between the handles (--place-left, cm)
TRAY_CENTRE_AHEAD = 0.085                  # tray centre is this far beyond the line between the two handles
READY = dict(x=0.20, y=0.30, h=0.17, pitch=15.0)

KP = np.zeros(29); KD = np.zeros(29)
KP[12:15], KD[12:15] = 120.0, 3.0
for a in (15, 22):
    KP[a:a + 3], KD[a:a + 3] = 60.0, 1.5       # shoulder
    KP[a + 3], KD[a + 3] = 50.0, 1.2           # elbow
    KP[a + 4:a + 7], KD[a + 4:a + 7] = 30.0, 0.8   # wrist
GRAV_MAX = 10.0
KI, I_MAX = 2.0, 0.12                      # joint integrator (rad/s per rad, rad)
TILT_MAX_DEG, LEG_SPEED_MAX, TRACK_MAX = 5.0, 1.5, 0.35
LEG_EVENTS_MAX = 6                         # pauses for leg motion allowed per run before giving up

HAND_PORT = {"right": ("/dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if00-port0", 0x7F),
             "left": ("/dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0", 0x7E)}
# Revo2 normalised order: [thumb flex, thumb opposition, index, middle, ring, little], 0 = open, 1000 = closed
HAND_BIAS0 = (-0.020, 0.008, -0.010)       # real hand minus model along (palm normal, thumb side, fingers), measured 12-19; used when the camera cannot measure the hand
GRIP_CURRENT = 500                         # motor current that keeps squeezing the bottle after contact (0..1000; --grip)
H_OPEN = [0, 1000, 0, 0, 0, 0]             # fingers straight, thumb swung in front of the palm
H_FLAT = [0, 0, 0, 0, 0, 0]                # fingers straight, thumb beside the palm (pointing up)


class Abort(RuntimeError):
    pass


LOGF = None


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)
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
    def __init__(self, iface, kin, live):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        self.kin, self.live = kin, live
        self.q = np.zeros(29); self.dq = np.zeros(29); self.quat = np.array([1.0, 0, 0, 0]); self.t_state = 0.0
        self._have = threading.Event()
        ChannelFactoryInitialize(0, iface)
        self._sub = ChannelSubscriber("rt/lowstate", LowState_); self._sub.Init(self._on_state, 10)
        if not self._have.wait(3.0):
            raise RuntimeError("rt/lowstate 수신 없음: 네트워크 인터페이스/로봇 전원 확인")
        self.q_des = self.q.copy(); self.I = np.zeros(29); self.int_on = False
        self.weight = 0.0; self.fault = None; self.rp0 = None; self._stop = False
        if live:
            self._crc = CRC(); self._cmd = unitree_hg_msg_dds__LowCmd_()
            self._pub = ChannelPublisher("rt/arm_sdk", LowCmd_); self._pub.Init()
            self._thr = threading.Thread(target=self._loop, daemon=True); self._thr.start()

    def _on_state(self, msg):
        for i in range(29):
            self.q[i] = msg.motor_state[i].q; self.dq[i] = msg.motor_state[i].dq
        self.quat = np.array(msg.imu_state.quaternion, float)
        self.t_state = time.monotonic(); self._have.set()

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
        for k in range(99, -1, -1):
            self.weight = w0 * k / 100; time.sleep(seconds / 100)
        time.sleep(0.2)

    def close(self):
        self._stop = True


# ============================================================================= Revo2 hands
class Hands:
    def __init__(self, live):
        self.live = live; self.dev = {}; self.cmd = {}; self.squeezing = set()
        if not live:
            return
        from bc_stark_sdk import main_mod as lib
        self.lib = lib
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        for side, (port, sid) in HAND_PORT.items():
            self.dev[side] = (self._call(lambda p=port, s=sid, sd=side: self._open(p, s, sd), 40.0), sid)
            self.cmd[side] = self.get(side)
            log(f"Revo2 {side}: 현재 위치 {self.cmd[side].astype(int).tolist()}")

    def _call(self, make, timeout=3.0):
        async def run():
            r = make()
            return await r if hasattr(r, "__await__") else r
        return asyncio.run_coroutine_threadsafe(run(), self.loop).result(timeout)

    async def _open(self, port, sid, side, wait=25.0):
        lib = self.lib; t_end = self.loop.time() + wait
        while True:
            client = await lib.modbus_open(port, lib.Baudrate.Baud460800)
            try:
                info = await asyncio.wait_for(client.get_device_info(sid), 3.0)
                break
            except Exception as e:  # noqa: BLE001
                lib.modbus_close(client)
                if self.loop.time() > t_end:
                    raise RuntimeError(f"Revo2 {side} (0x{sid:02X}, {port}) 응답 없음: {e}")
                await asyncio.sleep(1.5)
        if side not in str(info.hand_type).lower():
            lib.modbus_close(client)
            raise RuntimeError(f"{port}: {side} 손이 아님 ({info.description})")
        await client.set_finger_unit_mode(sid, lib.FingerUnitMode.Normalized)
        return client

    def set(self, side, pos, speed=500):
        pos = np.clip(np.asarray(pos, float), 0, 1000)
        self.cmd[side] = pos
        if self.live:
            c, sid = self.dev[side]
            self._call(lambda: c.set_finger_positions_and_speeds(sid, [int(v) for v in pos], [int(speed)] * 6))
            self.squeezing.discard(side)                            # a position command ends the current squeeze

    def get(self, side):
        if not self.live:
            return np.asarray(self.cmd.get(side, np.zeros(6)), float)
        c, sid = self.dev[side]
        return np.asarray(list(self._call(lambda: c.get_finger_positions(sid))), float)

    def shape(self, sides, pos, seconds=0.8):
        for s in sides:
            self.set(s, pos)
        time.sleep(seconds if self.live else 0)

    def close_fingers(self, sides, target, thumb_flex, lag=150, push=90):
        """Close the four fingers step by step; a finger that stops following is held just past where it stopped.
        Then flex the thumb the same way. Returns {side: (measured positions, number of fingers stopped by contact)}."""
        out = {}
        if not self.live:
            return {s: (np.zeros(6), 4) for s in sides}
        cmd = {s: self.get(s) for s in sides}
        for s in sides:
            cmd[s][0], cmd[s][1] = 0, 1000
        for joints, goal, steps in ((range(2, 6), target, 14), ((0,), thumb_flex, 8)):
            start = {s: cmd[s].copy() for s in sides}; frozen = {s: set() for s in sides}
            for k in range(1, steps + 1):
                for s in sides:
                    for j in joints:
                        if j not in frozen[s]:
                            cmd[s][j] = start[s][j] + (goal - start[s][j]) * k / steps
                    self.set(s, cmd[s], speed=400)
                time.sleep(0.13)
                for s in sides:
                    meas = self.get(s)
                    for j in joints:
                        if j not in frozen[s] and cmd[s][j] - meas[j] > lag:
                            frozen[s].add(j); cmd[s][j] = meas[j] + push
                    if frozen[s]:
                        self.set(s, cmd[s], speed=400)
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
        if self.live:
            for side in list(self.squeezing):                       # never leave motors under a constant current when the program ends
                try:
                    self.set(side, np.clip(self.get(side) + [40, 0, 40, 40, 40, 40], 0, 1000))
                except Exception:  # noqa: BLE001
                    pass
            for c, _ in self.dev.values():
                try:
                    self._call(lambda c=c: self.lib.modbus_close(c))
                except Exception:  # noqa: BLE001
                    pass


# ============================================================================= camera + perception
class Camera:
    def __init__(self):
        import pyrealsense2 as rs
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.infrared, 1, 1280, 720, rs.format.y8, 30)
        for attempt in range(3):
            self.pipe = rs.pipeline()
            try:
                prof = self.pipe.start(cfg); self.pipe.wait_for_frames(6000); break
            except RuntimeError:
                try:
                    self.pipe.stop()
                except RuntimeError:
                    pass
                if attempt == 2:
                    raise
                time.sleep(1.0)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        i = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.K = (i.fx, i.fy, i.ppx, i.ppy)
        for _ in range(25):
            self.pipe.wait_for_frames(3000)
        uu, vv = np.meshgrid(np.arange(1280, dtype=np.float32), np.arange(720, dtype=np.float32))
        self.rx = (uu - i.ppx) / i.fx; self.ry = (vv - i.ppy) / i.fy

    def grab(self, n=5):
        for _ in range(4):
            self.pipe.wait_for_frames(1500)
        ds = []
        for _ in range(n):
            fr = self.pipe.wait_for_frames(1500)
            ds.append(np.asarray(fr.get_depth_frame().get_data()).astype(np.float32))
        ir = np.asarray(fr.get_infrared_frame(1).get_data()).copy()
        d = np.stack(ds); d[d == 0] = np.nan
        with np.errstate(all="ignore"):
            z = np.nanmedian(d, 0) * self.scale
        return z, ir

    def stop(self):
        try:
            self.pipe.stop()
        except RuntimeError:
            pass


class Vision:
    def __init__(self, cam, kin, rb, outdir):
        self.cam, self.kin, self.rb, self.out = cam, kin, rb, outdir
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5))
        self.n = 0

    def cloud(self):
        """Depth image -> points in L, levelled on the table plane. Returns PL(H,W,3), h(H,W) above table, info."""
        q = self.rb.q.copy()
        z, ir = self.cam.grab()
        pc, Rc = self.kin.camera(q)
        P = np.stack((self.cam.rx * z, self.cam.ry * z, z), -1)
        Pw = P @ Rc.T.astype(np.float32) + pc.astype(np.float32)
        valid = np.isfinite(z) & (z > 0.25) & (z < 1.6)
        up = self.kin.RLW.T @ np.array([0, 0, 1.0])
        sub = Pw[::4, ::4][valid[::4, ::4]]
        cand = sub[(sub[:, 0] > 0.15) & (sub[:, 0] < 0.62) & (np.abs(sub[:, 1]) < 0.5) & (sub[:, 2] > 0.5) & (sub[:, 2] < 0.95)]
        if len(cand) < 2000:
            raise Abort("책상 면이 보이지 않음")
        rng = np.random.default_rng(0); best = (0, None, None)
        for _ in range(250):
            a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
            nrm = np.cross(b - a, c - a); l = np.linalg.norm(nrm)
            if l < 1e-6:
                continue
            nrm = nrm / l * np.sign(nrm @ up)
            if nrm @ up < 0.96:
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
        PL = (Pw - pc.astype(np.float32)) @ M.T + (self.kin.RLW @ pc).astype(np.float32)
        zt = float(np.median(((inl - pc) @ Rcorr.T + pc) @ self.kin.RLW[2]))
        h = PL[..., 2] - zt
        h[~valid] = np.nan
        info = dict(zt=zt, tilt_deg=float(np.degrees(np.arccos(np.clip(nrm @ up, -1, 1)))), cam_xy=(self.kin.RLW @ pc)[:2], q=q)
        return PL, h, ir, info

    def tags(self, PL, h, ir):
        cs, ids, _ = self.det.detectMarkers(ir)
        out = {}
        if ids is None:
            return out
        for c, i in zip(cs, ids.ravel()):
            i = int(i); c = c[0]
            side = float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))
            if i not in (0, 1) or side < 22:
                continue
            mask = np.zeros(ir.shape, np.uint8); cv2.fillConvexPoly(mask, c.astype(np.int32), 1)
            sel = (mask > 0) & np.isfinite(h)
            if sel.sum() < 30:
                continue
            p = np.median(PL[sel], 0); hh = float(np.median(h[sel]))
            if (i == 0 and not 0.04 < hh < 0.35) or (i == 1 and not -0.02 < hh < 0.04):
                continue
            if i not in out or side > out[i]["side"]:
                out[i] = dict(p=p, h=hh, side=side, uv=c.mean(0))
        return out

    def caps(self, PL, h, exclude, prior=None, partial=False):
        """Handle top discs: clusters 9..25 cm above the table. Returns list of dict(c=xy, h_top) sorted left, right."""
        sel = np.isfinite(h) & (h > 0.09) & (h < 0.25) & (PL[..., 0] > 0.2) & (PL[..., 0] < 0.6) & (np.abs(PL[..., 1]) < 0.42)
        pts = PL[sel]
        for c, r in exclude:
            pts = pts[np.linalg.norm(pts[:, :2] - c, axis=1) > r]
        if len(pts) < 100:
            return []
        res = 0.004; x0, y0 = 0.2, -0.42
        ix = ((pts[:, 0] - x0) / res).astype(int); iy = ((pts[:, 1] - y0) / res).astype(int)
        grid = np.zeros((101, 211), np.uint8); np.add.at(grid, (ix, iy), 1)
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats((grid >= 2).astype(np.uint8), connectivity=8)
        found = []
        for k in range(1, nlab):
            if not 40 <= stats[k, cv2.CC_STAT_AREA] <= 700:
                continue
            p = pts[lab[ix, iy] == k]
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
        found.sort(key=lambda f: -f["n"])
        best = None
        for a in range(len(found)):
            for b in range(a + 1, len(found)):
                sep = np.linalg.norm(found[a]["c"] - found[b]["c"])
                if 0.22 < sep < 0.36 and best is None:
                    best = sorted((found[a], found[b]), key=lambda f: -f["c"][1])
        return best or []

    def scene(self):
        """Full scene measurement with both arms out of the way."""
        PL, h, ir, info = self.cloud()
        zt = info["zt"]; S = dict(zt=zt, tilt_deg=info["tilt_deg"])
        tags = self.tags(PL, h, ir)
        ok = np.isfinite(h)
        tab = PL[ok & (np.abs(h) < 0.012) & (np.abs(PL[..., 1]) < 0.25)]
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
            excl.append((lid[:2], 0.09))
        if 1 in tags:
            S["tray_tag"] = tags[1]["p"]; S["tray_h"] = max(0.0, tags[1]["h"])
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

    def measure_hand(self, side, PL, h, q, exclude):
        """Where the open hand really is, from the depth image: offset (L) of the real hand from the model."""
        p, R = self.kin.palm(side, q)
        f, n, t = R[:, 0], SIGN[side] * R[:, 1], R[:, 2]
        sel = np.isfinite(h) & (h > 0.025) & (np.linalg.norm(PL - (p + 0.03 * f).astype(np.float32), axis=-1) < 0.22)
        pts = PL[sel].astype(float)
        for c, r in exclude:
            pts = pts[np.linalg.norm(pts[:, :2] - c, axis=1) > r]
        rel = pts - p
        af, an, at = rel @ f, rel @ n, rel @ t
        keep = (np.abs(an) < 0.07) & (at > -0.08) & (at < 0.11) & (af > -0.10) & (af < 0.26)
        af, an, at = af[keep], an[keep], at[keep]
        if len(af) < 150:
            return None, f"점 {len(af)}개 (손이 화면에 없음)"
        # The hand is one unbroken blob along the finger direction. Walk forward from the palm until it ends, so that
        # things standing beyond the fingertips (a basket 8 cm behind the hand on 12-19) are not taken for the fingers.
        cnt, edges = np.histogram(af, bins=np.arange(-0.10, 0.2601, 0.005))
        i0 = 20                                                     # bin starting at af = 0
        thr = max(4.0, 0.04 * float(np.median(cnt[i0 - 8:i0 + 4])))
        if cnt[i0 - 3:i0 + 1].max() < thr:
            return None, "모델이 예상한 자리에 손이 안 보임"
        i = i0
        while i < len(cnt) - 1 and not (cnt[i] < thr and cnt[i + 1] < thr):
            i += 1
        m = af < edges[i]
        fmax = float(np.percentile(af[m], 99))
        tipc = m & (af > fmax - 0.035)
        mid = m & (af > fmax - 0.070) & (af < fmax - 0.025)         # middle of the fingers: the part that meets the object
        if tipc.sum() < 40 or mid.sum() < 40:
            return None, f"손가락 점 부족 ({int(tipc.sum())}/{int(mid.sum())})"
        # the camera looks at the palm side from above: the palm-side face of the fingers is the far end of the spread along the normal
        e = np.array([np.percentile(an[mid], 88), np.percentile(at[tipc], 95) - (INDEX_TOP - 0.003), fmax - (TIP_F - 0.004)])
        if np.max(np.abs(e)) > 0.06:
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
class Task:
    def __init__(self, args):
        self.a = args; self.live = not args.plan
        self.out = os.path.join(HERE, "logs", time.strftime("%m%d_%H%M%S")); os.makedirs(self.out, exist_ok=True)
        global LOGF
        LOGF = open(os.path.join(self.out, "run.log"), "a")
        log("실행 옵션:", " ".join(sys.argv[1:]) or "(없음)")
        self.kin = Kin()
        self.rb = Robot(args.iface, self.kin, self.live)
        time.sleep(0.3)
        self.ensure_fsm(args.fsm)
        self.kin.set_up(self.rb.up_W())
        self.hands = Hands(self.live)
        self.cam = Camera()
        self.vis = Vision(self.cam, self.kin, self.rb, self.out)
        self.home = self.rb.q.copy()
        self.bias = {"left": default_bias("left", 0, HANDLE_PITCH), "right": default_bias("right", BOTTLE_YAW, BOTTLE_PITCH)}
        self.rest = {}; self.raise_path = {}; self.raised = []
        self.holding = False; self.gripping_handles = False; self.engaged = False
        self.recovering = False; self.pick = None; self.place_yaw = PLACE_YAW; self.place_out = None; self.grip0 = np.zeros(6)

    # ------------------------------------------------------------------ helpers
    def ensure_fsm(self, target):
        """Put the robot in the locomotion mode this script was written for (default FSM 501, walk mode for the 3-DoF waist) before anything else."""
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        c = LocoClient(); c.SetTimeout(5.0); c.Init()

        def read():
            try:
                code, data = c.GetFsmId()
                return int(data) if code == 0 and data is not None else -1
            except Exception as e:  # noqa: BLE001
                log("FSM 조회 실패:", e)
                return -1
        cur = read()
        log(f"로봇 모드 FSM {cur}")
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

    def step(self, msg):
        log("▶", msg)
        if self.a.step and self.live:
            input("    Enter = 진행, Ctrl-C = 중단 > ")

    def guard(self):
        if self.rb.fault and not self.recovering:
            raise Abort(self.rb.fault)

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

    def run_path(self, qs, T=None, speed=0.6):
        """Joint-space min-jerk through waypoints qs (list of q29), from the current command."""
        pts = [self.rb.q_des.copy()] + [np.asarray(q, float) for q in qs]
        seg = np.array([np.max(np.abs(b - a)) for a, b in zip(pts[:-1], pts[1:])])
        cum = np.r_[0, np.cumsum(seg)]; total = cum[-1]
        if total < 1e-4:
            return
        T = max(T or 0, total / speed, 0.6)
        if not self.live:
            self.rb.q_des = pts[-1].copy(); self.rb.q[:] = pts[-1]
            return
        n = int(T * 100); t0 = time.monotonic()
        for i in range(1, n + 1):
            self.guard()
            if self.rb.legs_quiet_for() < 0.05:
                t0 += self.wait_legs()
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            u = s * total; k = min(int(np.searchsorted(cum, u, side="right")) - 1, len(seg) - 1)
            a = 0.0 if seg[k] < 1e-9 else (u - cum[k]) / seg[k]
            self.rb.q_des = pts[k] + a * (pts[k + 1] - pts[k])
            time.sleep(max(0.0, t0 + i * 0.01 - time.monotonic()))
        self.rb.q_des = pts[-1].copy()

    def plan_cart(self, targets, q_from=None):
        """targets {side: (p_true, yaw, pitch)} -> joint waypoints along straight palm lines (2.5 cm steps)."""
        q = (self.rb.q_des if q_from is None else q_from).copy()
        start = {s: self.kin.palm(s, q) for s in targets}
        goal = {s: (np.asarray(p, float) - self.bias[s], wrist_R(s, yaw, pitch)) for s, (p, yaw, pitch) in targets.items()}
        dist = max(np.linalg.norm(goal[s][0] - start[s][0]) for s in targets)
        ang = max(np.linalg.norm(cv2.Rodrigues(start[s][1].T @ goal[s][1])[0]) for s in targets)
        N = max(2, int(np.ceil(max(dist / 0.025, ang / 0.12))))
        way = []
        for j in range(1, N + 1):
            a = j / N
            for s in targets:
                p0, R0 = start[s]; p1, R1 = goal[s]
                R = R0 @ cv2.Rodrigues(a * cv2.Rodrigues(R0.T @ R1)[0])[0]
                q, ep, er = self.kin.ik(s, p0 + a * (p1 - p0), R, q, rest=self.rest.get(s), iters=60 if j < N else 200)
                if ep > 0.008 or er > 0.08:
                    raise Abort(f"{s} 손 목표에 닿지 않음 (오차 {ep*1000:.0f} mm, {np.degrees(er):.0f} deg) 목표 {np.round(p1, 3).tolist()}")
            way.append(q.copy())
        return way, dist

    def cart(self, targets, speed=0.10, T=None):
        way, dist = self.plan_cart(targets)
        self.run_path(way, T=max(T or 0, dist / speed))
        if self.live:
            time.sleep(0.25)

    def clearance(self, side, qa, qb, S):
        worst = 9.0
        for a in np.linspace(0, 1, 30):
            P = self.kin.hand_points(side, qa + a * (qb - qa))
            m = P[:, 0] > S["x_edge"] - 0.03
            if m.any():
                worst = min(worst, float((P[m, 2] - S["zt"]).min()))
        return worst

    def plan_raise(self, side, S):
        """Joint path from the hanging start posture to the ready pose above the table, clear of the table edge."""
        sg = -SIGN[side]; zt = S["zt"]; q0 = self.home
        qr, ep, _ = self.kin.ik(side, [READY["x"], sg * READY["y"], zt + READY["h"]], wrist_R(side, 0, READY["pitch"]), q0, iters=300)
        if ep > 0.005:
            raise Abort(f"{side} 준비 자세 IK 실패")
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

    def handle_palm(self, side, hd, zt):
        f, n, t = hand_axes(side, 0, HANDLE_PITCH)
        hc = (hd["h_puck"] + hd["h_top"] - 0.012) / 2
        return np.r_[hd["axis"], zt + hc] - (R_POST + 0.002) * n - HANDLE_OFF_F * np.array([1.0, 0, 0]), n

    # hand volume for handle clearance, wrist frame (x = fingers, y = palm normal * SIGN, z = thumb side):
    # palm/finger slab from the back of the hand (-3.5 cm) to the palm surface, wrist housing and forearm as cylinders
    _HAND_GRID = np.array([[fx, ny, tz] for fx in np.linspace(0.0, 0.26, 9) for ny in (-0.035, -0.012, 0.012)
                           for tz in (-0.042, 0.0, 0.043)])
    WRIST_R, FORE_R = 0.040, 0.040

    def handle_gap(self, side, q, S, thumb=True):
        """Smallest horizontal gap (m) between the REAL hand/wrist/forearm (model + current bias) and the surface of any
        handle post, counting only points at post height (table .. post top + 2 cm). 9 if none is there."""
        k = self.kin; k._fk(q)
        b = k.wrist[side]; sg = SIGN[side]
        R = k.d.xmat[b].reshape(3, 3); o = k.d.xpos[b]
        G = self._HAND_GRID * [1, sg, 1]
        pts = [(o + R @ v, 0.0) for v in G]
        if thumb:
            pts.append((o + R @ np.array([0.1365, sg * 0.104, 0.02]), 0.01))
        el = k.d.xpos[k.elbow[side]].copy()
        for a in np.linspace(0.0, 1.0, 6):                            # wrist housing .. forearm .. elbow
            pts.append((o + a * (el - o), self.WRIST_R if a < 0.2 else self.FORE_R))
        P = np.array([p for p, _ in pts]) @ k.RLW.T + self.bias[side]
        rad = np.array([r for _, r in pts])
        worst = 9.0
        for hd in S["handles"].values():
            z1 = S["zt"] + hd["h_top"] + 0.02
            m = (P[:, 2] + rad > S["zt"]) & (P[:, 2] - rad < z1)
            if m.any():
                d = np.linalg.norm(P[m, :2] - np.asarray(hd["axis"])[:2], axis=1) - R_POST - rad[m]
                worst = min(worst, float(d.min()))
        return worst

    def place_path_gap(self, yaw, out_vec, S, q0):
        """Simulate put-down + withdraw for this hand yaw and withdraw vector; return (min gap m, where)."""
        zt = S["zt"]; half = S["bottle_half"]
        lift = max(v["h_top"] for v in S["handles"].values()) + CARRY_CLEAR
        pp, n2, _, _ = self.bottle_palm(S["place_target"], zt, yaw, BOTTLE_HC + S.get("tray_h", 0.003) + PLACE_DROP, half)
        out = pp + out_vec
        legs = [("내려놓기", pp + [0, 0, 0.03], True), ("내려놓기", pp, True), ("손 빼기", out, True), ("들어올리기", out + [0, 0, lift], False)]
        q = q0; worst = (9.0, "")
        start = pp + [0, 0, lift]
        q, _, _ = self.kin.ik("right", start - self.bias["right"], wrist_R("right", yaw, BOTTLE_PITCH), q0, iters=300)
        for name, tgt, thumb in legs:
            way, _ = self.plan_cart({"right": (tgt, yaw, BOTTLE_PITCH)}, q_from=q)
            for qq in way:
                g = self.handle_gap("right", qq, S, thumb=thumb)
                if g < worst[0]:
                    worst = (g, name)
            q = way[-1]
        return worst

    def choose_place(self, S, ready_q, yaws):
        """Pick hand yaw + withdraw vector with the largest handle clearance among poses the arm reaches."""
        best = None; rows = []
        for yaw in yaws:
            _, n2, _, _ = self.bottle_palm(S["place_target"], S["zt"], yaw, BOTTLE_HC, S["bottle_half"])
            back = -n2 * np.array([1, 1, 0]); back /= np.linalg.norm(back)
            cands = []
            for d in (0.035, 0.025, 0.015):
                for rot in (0, 30, -30):
                    c, s_ = np.cos(np.radians(rot)), np.sin(np.radians(rot))
                    v = np.array([c * back[0] - s_ * back[1], s_ * back[0] + c * back[1], 0.0]) * d
                    cands.append((d, rot, v))
            for d, rot, v in cands:
                try:
                    g, where = self.place_path_gap(yaw, v, S, ready_q)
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
            log(f"  손잡이 여유 후보: yaw {yaw:+.0f} / 빼기 {d*100:.1f} cm 방향 {rot:+d} deg -> 최소 {g*100:.1f} cm ({where})")
        return best

    def precheck(self, S, do_bottle):
        """Before taking over the arms: are the grasp / place / handle poses within reach from where the robot stands?"""
        zt = S["zt"]; bad = []
        ready = {}
        for s in ("left", "right"):
            ready[s], _, _ = self.kin.ik(s, [READY["x"], -SIGN[s] * READY["y"], zt + READY["h"]], wrist_R(s, 0, READY["pitch"]), self.home, iters=300)
        todo = []
        if do_bottle:
            pg, n, _, _ = self.bottle_palm(S["bottle_axis"], zt, BOTTLE_YAW, BOTTLE_HC, S["bottle_half"])
            # hand yaw for putting the bottle down: the one that reaches best, also 3 cm to either side (room for the camera correction)
            best = None
            reach = []
            for yaw in (0.0, 10.0, PLACE_YAW, 20.0, 30.0, -20.0):
                pp, _, _, _ = self.bottle_palm(S["place_target"], zt, yaw, BOTTLE_HC + 0.007, S["bottle_half"])
                e = 0.0
                for dy, wgt in ((0.0, 1.0), (-0.03, 0.3), (0.03, 0.3)):
                    for dz in (0.0, 0.16):
                        _, ep, er = self.kin.ik("right", pp + [0, dy, dz] - self.bias["right"], wrist_R("right", yaw, BOTTLE_PITCH), ready["right"], rest=ready["right"][ARM["right"]], iters=300)
                        e = max(e, wgt * max(ep, er * 0.1))
                reach.append((e, yaw))
                if best is None or e < best[0] - 0.0005:
                    best = (e, yaw)
            self.place_yaw = best[1]
            log(f"병을 내려놓을 때 손 방향(도달 기준): yaw {self.place_yaw:+.0f} deg (IK 오차 {best[0]*1000:.0f} mm)")
            ok_yaws = [y for e, y in reach if e < 0.004]
            pick = self.choose_place(S, ready["right"], ok_yaws or [self.place_yaw])
            if pick is not None:
                _, self.place_yaw, self.place_out, g, where, d, rot = pick
                log(f"병을 내려놓을 때 손 방향(손잡이 여유 기준): yaw {self.place_yaw:+.0f} deg, 손 빼기 {d*100:.1f} cm 방향 {rot:+d} deg, "
                    f"손잡이까지 최소 {g*100:.1f} cm ({where})")
                if g < 0.01:
                    log("  ⚠ 손잡이 여유 1 cm 미만: 놓을 자리(--place-left)나 로봇 위치를 바꾸는 것이 좋음")
            pp, _, _, _ = self.bottle_palm(S["place_target"], zt, self.place_yaw, BOTTLE_HC + 0.007, S["bottle_half"])
            todo += [("병 접근", "right", pg - PRE_BACK * n, BOTTLE_YAW, BOTTLE_PITCH), ("병 잡기", "right", pg, BOTTLE_YAW, BOTTLE_PITCH),
                     ("트레이에 놓기", "right", pp, self.place_yaw, BOTTLE_PITCH)]
        for s in ("left", "right"):
            p, n = self.handle_palm(s, S["handles"][s], zt)
            todo += [(f"{s} 손잡이 접근", s, p - PRE_BACK * n, 0, HANDLE_PITCH), (f"{s} 손잡이 잡기", s, p, 0, HANDLE_PITCH)]
        for name, s, p, yaw, pitch in todo:
            _, ep, er = self.kin.ik(s, p - self.bias[s], wrist_R(s, yaw, pitch), ready[s], rest=ready[s][ARM[s]], iters=300)
            if ep > 0.006 or er > 0.08:
                bad.append(f"{name}({ep*1000:.0f} mm)")
        if bad:
            hx = [S["handles"][k]["axis"][0] for k in ("left", "right")]
            hint = f" (손잡이가 지금 앞으로 {hx[0]*100:.0f} / {hx[1]*100:.0f} cm 에 있음. 둘 다 37~38 cm 가 되게: 약 {max(0, np.mean(hx) - 0.375)*100:.0f} cm 더 가까이, 책상과 나란히)"
            raise Abort("현재 서 있는 위치에서 손이 닿지 않음: " + ", ".join(bad) + " -> 로봇을 책상 정면 가까이 다시 세워 주세요" + hint)
        log("도달 가능 확인: 모든 목표 자세 OK")

    # ------------------------------------------------------------------ phases
    def report(self, S):
        log(f"책상 높이 {S['zt']:.3f} m, 앞 모서리 x={S['x_edge']:.3f} m, 카메라 기울기 보정 {S['tilt_deg']:.1f} deg")
        if "lid" in S:
            log(f"병: 축 ({S['bottle_axis'][0]:.3f}, {S['bottle_axis'][1]:.3f}), 높이 {S['bottle_h']*100:.1f} cm, 반폭 {S['bottle_half']*100:.1f} cm")
        if "handles" in S:
            for k, v in S["handles"].items():
                log(f"손잡이 {k}: 축 ({v['axis'][0]:.3f}, {v['axis'][1]:.3f}), 받침 위 {v['h_puck']*100:.1f} cm, 꼭대기 {v['h_top']*100:.1f} cm")
            log(f"손잡이 간격 {S['handle_sep']*100:.1f} cm, 트레이 가운데 ({S['tray_centre'][0]:.3f}, {S['tray_centre'][1]:.3f})")

    def vis_correct(self, sides, reloc, exclude):
        if self.a.no_vis:
            return
        for s in sides:
            d, msg = self.vis.measure_hand(s, reloc["PL"], reloc["h"], reloc["info"]["q"], exclude)
            if d is None:
                log(f"  ⚠ {s} 손 영상 보정 불가: {msg} -> 기본 보정값 {[round(v * 1000) for v in HAND_BIAS0]} mm 사용")
            else:
                self.bias[s] = d
                log(f"  {s} 손 실제 위치 보정: {msg}")

    def check_grip(self, when):
        """Bottle still in the hand? With the fingers under a closing current, a bottle that slips out lets them run shut."""
        if not self.live:
            return
        pos, cur = self.hands.grip_report("right", f"{when} 확인: ")
        if np.sum(pos[2:6] - self.grip0[2:6] > 120) >= 2 or np.sum(pos[2:6] > 930) >= 3:
            self.holding = False
            raise Abort(f"{when} 병을 놓침 (손가락이 더 감김)")

    def bottle_phase(self, S):
        zt = S["zt"]; half = S["bottle_half"]
        self.step("오른팔을 책상 위 준비 자세로 올림")
        self.hands.shape(["right"], H_OPEN)
        self.raise_arm("right", S)
        pg, n, fh, f = self.bottle_palm(S["bottle_axis"], zt, BOTTLE_YAW, BOTTLE_HC, half)
        self.step("병 오른쪽 뒤 10 cm 지점으로 접근")
        self.cart({"right": (pg - PRE_BACK * n + [0, 0, 0.05], BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.10)
        self.cart({"right": (pg - PRE_BACK * n, BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.06)
        self.settle()
        axis = S["bottle_axis"]
        if self.live:
            r = self.vis.relocate(S, ["bottle"])
            if r["bottle"] is None:
                log("  ⚠ 병 태그가 안 보임 -> 처음 위치로 진행")
            else:
                axis = S["bottle_axis"] + r["bottle"]; zt = zt + r["dz"]
                log(f"  병 위치 재측정: 이동 {np.round(r['bottle'] * 1000).tolist()} mm")
            self.vis_correct(["right"], r, [(axis, 0.075)])
        pg, n, fh, f = self.bottle_palm(axis, zt, BOTTLE_YAW, BOTTLE_HC, half)
        self.step("손바닥을 병 옆면에 붙임")
        self.cart({"right": (pg, BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.04)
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
        self.cart({"right": (pg + [0, 0, lift], BOTTLE_YAW, BOTTLE_PITCH)}, speed=0.08)
        self.cart({"right": (pp + [0, 0, lift], yaw, BOTTLE_PITCH)}, speed=0.08)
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
                try:
                    self.cart({"right": (pp + np.r_[e, lift], yaw, BOTTLE_PITCH)}, speed=0.04)
                    pp = pp + np.r_[e, 0.0]
                except Abort as ex:
                    log(f"  ⚠ 보정한 위치는 팔이 닿지 않음 ({ex}) -> 지금 위치에 놓음")
                    break
        self.step("트레이에 내려놓음" + (f" (가운데에서 왼쪽 {self.a.place_left:.0f} cm)" if self.a.place_left else " (가운데)"))
        self.cart({"right": (pp + [0, 0, 0.03], yaw, BOTTLE_PITCH)}, speed=0.07)
        self.cart({"right": (pp, yaw, BOTTLE_PITCH)}, speed=0.03)
        self.rb.int_on = False
        cur = self.hands.cmd["right"].copy() if self.live else np.zeros(6)
        cur[0] = 0; self.hands.shape(["right"], cur, 0.5)
        self.hands.shape(["right"], H_OPEN, 0.9)
        self.holding = False; self.rb.int_on = True
        self.step("손을 옆으로 빼서 곧바로 위로 올린 뒤 준비 자세로 복귀")
        # Sideways off the bottle (out from under the lid disc), thumb folded away, then straight up above the handle tops.
        # Nothing is dragged backwards between the handles at table height any more (handle hit on 12-19 20:11).
        out = pp + (self.place_out if self.place_out is not None else -0.035 * n2)
        if self.live:
            log(f"  손 빼기 전 손잡이 여유(모델+보정): {self.handle_gap('right', self.rb.q_des, S)*100:.1f} cm")
        self.cart({"right": (out, yaw, BOTTLE_PITCH)}, speed=0.03)
        self.hands.shape(["right"], H_FLAT, 0.8)
        self.cart({"right": (out + [0, 0, lift], yaw, BOTTLE_PITCH)}, speed=0.08)
        zc = zt + BOTTLE_HC + lift                                  # hand underside 3 cm above the handle tops
        for back in ([0.27, -0.27, zc], [0.30, -0.24, zc], [0.27, -0.27, zt + 0.21], [0.30, -0.24, zt + 0.21]):
            try:
                self.cart({"right": (back, 0, BOTTLE_PITCH)}, speed=0.10)
                break
            except Abort:
                continue
        self.run_path([np.where(np.isin(np.arange(29), ARM["right"]), self.raise_path["right"][-1], self.rb.q_des)], speed=0.5)
        S["lid"] = np.r_[c, zt + S["bottle_h"]]

    def handle_phase(self, S):
        zt = S["zt"]
        self.bias = {s: default_bias(s, 0, HANDLE_PITCH) for s in ("left", "right")}
        for s in ("right", "left"):
            if s not in self.raised:
                self.step(f"{s} 팔을 책상 위 준비 자세로 올림")
                self.hands.shape([s], H_OPEN)
                self.raise_arm(s, S)
        self.hands.shape(["left", "right"], H_FLAT, 0.8)
        self.settle()
        if self.live:                                    # re-measure with the bottle on the tray, arms at ready
            r = self.vis.relocate(S, ["handles", "bottle"])
            if r["handles"] is not None:
                for k, d in zip(("left", "right"), r["handles"]):
                    S["handles"][k]["axis"] = S["handles"][k]["axis"] + d; S["handles"][k]["cap"] = S["handles"][k]["cap"] + d
                zt = zt + r["dz"]; S["zt"] = zt
                log(f"  손잡이 재측정: 이동 L {np.round(r['handles'][0]*1000).tolist()} R {np.round(r['handles'][1]*1000).tolist()} mm")
            if r.get("bottle") is not None:
                S["lid"] = np.r_[S["lid"][:2] + r["bottle"], S["lid"][2]]
                c = S["lid"][:2]
                log(f"  병 현재 위치 ({c[0]:.3f}, {c[1]:.3f}), 트레이 가운데에서 {np.linalg.norm(c - S['tray_centre'])*100:.1f} cm")
        tg, pre = {}, {}
        for s in ("left", "right"):
            p, n = self.handle_palm(s, S["handles"][s], zt)
            tg[s] = (p, n)
            pre[s] = (p - PRE_BACK * n, 0, HANDLE_PITCH)
        if "lid" in S:
            for s in ("left", "right"):
                if np.linalg.norm(pre[s][0][:2] - S["lid"][:2]) < 0.15:
                    raise Abort(f"병이 {s} 손 접근 경로에 있음 (병을 트레이 가운데로 옮긴 뒤 다시 실행)")
        self.step("양손을 손잡이 바깥쪽 10 cm 지점으로 이동")
        self.cart({s: (pre[s][0] + [0, 0, 0.05], 0, HANDLE_PITCH) for s in pre}, speed=0.10)
        self.cart(pre, speed=0.06)
        self.settle()
        if self.live:
            r = self.vis.relocate(S, ["handles"])
            excl = [(S["handles"][k]["axis"], 0.06) for k in ("left", "right")]
            if "lid" in S:
                excl.append((S["lid"][:2], 0.08))
            if r["handles"] is not None:
                for k, d in zip(("left", "right"), r["handles"]):
                    S["handles"][k]["axis"] = S["handles"][k]["axis"] + d
                zt = zt + r["dz"]
            self.vis_correct(["left", "right"], r, excl)
            for s in ("left", "right"):
                tg[s] = self.handle_palm(s, S["handles"][s], zt)
        self.step("양손을 손잡이 기둥에 붙임")
        self.hands.shape(["left", "right"], [0, 1000, 120, 120, 120, 120], 1.0)
        self.cart({s: (tg[s][0], 0, HANDLE_PITCH) for s in tg}, speed=0.035)
        self.step("양손으로 손잡이를 쥠")
        self.rb.int_on = False
        res = self.hands.close_fingers(["left", "right"], target=1000, thumb_flex=650)
        self.gripping_handles = True
        for s, (pos, n_contact) in res.items():
            log(f"  {s} 손가락 위치 {pos.astype(int).tolist()}, 기둥에 걸린 손가락 {n_contact}개")

    def release_handles(self):
        self.hands.shape(["left", "right"], [0, 1000, 120, 120, 120, 120], 0.5)
        self.hands.shape(["left", "right"], H_OPEN, 0.8)
        self.gripping_handles = False; self.rb.int_on = True
        tg = {}
        for s in ("left", "right"):
            p, R = self.kin.palm(s, self.rb.q_des)
            tg[s] = (p + self.bias[s] - 0.07 * SIGN[s] * R[:, 1], 0, HANDLE_PITCH)
        self.cart(tg, speed=0.05)

    def go_home(self):
        for s in list(self.raised)[::-1]:
            try:
                p, R = self.kin.palm(s, self.rb.q_des)
                if p[2] < self.S["zt"] + 0.15:
                    yaw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))); pitch = float(np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1))))
                    self.cart({s: (p + self.bias[s] + [0, 0, self.S["zt"] + 0.17 - p[2]], yaw, pitch)}, speed=0.08)
            except Abort as e:
                log("  (올리기 생략:", e, ")")
            self.lower_arm(s)

    # ------------------------------------------------------------------ main
    def run(self):
        a = self.a
        log(f"기록 폴더: {self.out}")
        log(f"관절 상태 수신 OK. IMU roll/pitch {np.round(self.rb.roll_pitch_deg(), 1).tolist()} deg")
        S = self.S = self.vis.scene()
        self.report(S)
        need = ["handles", "tray_centre"] + ([] if a.handles_only else ["lid"])
        miss = [k for k in need if k not in S]
        if miss:
            raise Abort(f"인식 실패: {miss} (기록 폴더의 view_01.jpg 확인)")
        u = np.asarray(S["handles"]["left"]["axis"], float) - np.asarray(S["handles"]["right"]["axis"], float)
        S["place_target"] = np.asarray(S["tray_centre"], float) + a.place_left / 100.0 * u / np.linalg.norm(u)
        log(f"병을 놓을 자리: ({S['place_target'][0]:.3f}, {S['place_target'][1]:.3f}) = 트레이 가운데에서 왼쪽으로 {a.place_left:.1f} cm")
        do_bottle = not a.handles_only
        if do_bottle and S["bottle_axis"][1] > S["handles"]["right"]["axis"][1] - 0.02:
            log("병이 이미 손잡이 사이(트레이 위)에 있음 -> 병 단계 생략")
            do_bottle = False
        if not self.live:                                   # plan only: check every pose is reachable
            self.precheck(S, do_bottle)
            if do_bottle:
                self.bottle_phase(S)
            self.handle_phase(S)
            log("계획 확인 완료: 모든 목표 자세 도달 가능")
            return
        self.precheck(S, do_bottle)
        log("3초 뒤 로봇이 움직입니다. 비상정지 준비! (Ctrl-C = 취소)")
        time.sleep(3.0)
        self.step("팔 제어권 인수 (현재 자세 유지)")
        self.rb.engage(); self.engaged = True
        self.guard()
        if do_bottle:
            self.bottle_phase(S)
        self.handle_phase(S)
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

    def finish(self):
        """Let go, back to the start posture, hand the arms back. Also used after a failure / Ctrl-C."""
        if not self.engaged:
            return
        self.recovering = True; self.rb.int_on = True
        steps = []
        if self.gripping_handles:
            steps.append(self.release_handles)
        elif self.holding and self.pick is not None:
            steps.append(self.put_back)
        elif not self.holding:
            steps.append(lambda: self.hands.shape([s for s in self.raised], H_OPEN, 0.6))
        steps.append(self.go_home)
        for fn in steps:
            try:
                fn()
            except (Abort, Exception) as e:  # noqa: BLE001
                log("  복귀 중 문제:", e)
        if self.holding:
            log("  ⚠ 오른손이 병을 쥔 채입니다. 병을 받쳐 주세요 (손은 열지 않음).")
        self.rb.disengage(); self.engaged = False
        log("팔 제어 반납 완료")

    def shutdown(self):
        self.rb.close(); self.hands.stop(); self.cam.stop()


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
    ap.add_argument("--no-vis", action="store_true", help="손 위치 영상 보정 끄기")
    ap.add_argument("--fsm", type=int, default=501, help="실행 전에 맞출 로봇 모드 (기본 501 = 허리 3축 보행 모드, 0 = 바꾸지 않음)")
    ap.add_argument("--place-left", type=float, default=PLACE_LEFT * 100, help="병을 트레이 가운데에서 왼쪽으로 몇 cm 에 놓을지 (음수 = 오른쪽)")
    ap.add_argument("--grip", type=int, default=GRIP_CURRENT, help="병을 쥐는 힘: 접촉 뒤 손가락 모터 전류 0..1000 (0 = 예전처럼 위치 명령만)")
    ap.add_argument("--grip-test", action="store_true", help="팔은 움직이지 않고 오른손만: 병을 손에 대 주면 쥐는 힘을 시험")
    ap.add_argument("--hold", type=float, default=20.0, help="터미널이 아닐 때 손잡이를 잡고 있는 시간 [s]")
    args = ap.parse_args()
    if args.grip_test:
        return grip_test(args)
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
    finally:
        task.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
