"""Run the REAL deployment script (deploy/deploy_real/deploy_real.py) against MuJoCo as a fake G1.

Only the Unitree SDK transport is replaced (stub unitree_sdk2py backed by a real-time MuJoCo
simulation at 500 Hz). Everything else is the code that will run on the robot: the state machine
(START -> default pose -> A), remote-controller parsing, observation building, policy inference,
joint-limit check, and the AprilTag path via --tag_source udp (a fake PC2 bridge streams the
MuJoCo object pose at 30 Hz with 50 ms delay, using the tag_bridge.py message format).

Scripted session (wall-clock seconds):
  0.0  zero torque, robot hanging (pelvis/tray/cup pinned = gantry)
  1.0  START  -> move to default pose (2 s)
  3.5  tray + cup placed (unpinned)
  4.0  A pressed while tag NOT visible   -> must be ignored
  5.0  tag becomes visible
  5.5  A pressed -> policy starts, gantry released
  6.5-12.5  left stick forward (0.5 m/s)
  14.0-18.0 stick forward again, tag lost 15.0-16.5 -> velocity must be forced to zero
  19.0 SELECT -> damping + exit

Usage (repo root): MUJOCO_GL=egl python deploy/real_world/hil_mujoco_test.py
"""
import json, os, runpy, socket, struct, sys, threading, time, types
from collections import deque
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, "deploy"))
sys.path.insert(0, os.path.join(REPO, "deploy", "deploy_real"))
sys.path.insert(0, os.path.join(REPO, "deploy", "deploy_mujoco"))
import mujoco
from scripts.config import Config
from deploy_mujoco import get_object_pose

PORT = 9871
NUM_MOTORS_MSG = 35
cfg = Config("deploy/configs/g1_29dof_walk.yaml")
N = cfg.num_actions

# ---------------------------------------------------------------- MuJoCo "robot"
m = mujoco.MjModel.from_xml_path(cfg.xml_path)
d = mujoco.MjData(m)
m.opt.timestep = cfg.simulation_dt
mujoco.mj_forward(m, d)
lock = threading.Lock()
jnt_free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
free_adr = {m.body(m.jnt_bodyid[j]).name: (m.jnt_qposadr[j], m.jnt_dofadr[j]) for j in jnt_free}
init_qpos = d.qpos.copy()
pinned = {"pelvis": True, "plate": True, "object": True}
pelvis_id, plate_id, obj_id = m.body("pelvis").id, m.body("plate").id, m.body("object").id

cmd_lock = threading.Lock()
motor_cmd = {"q": np.zeros(N), "dq": np.zeros(N), "kp": np.zeros(N), "kd": np.zeros(N), "tau": np.zeros(N)}

# ---------------------------------------------------------------- scripted remote / tag
T0 = None
def now():
    return time.time() - T0

def remote_state(t):
    keys = 0; ly = 0.0
    if 1.0 <= t < 1.3: keys |= 1 << 2          # start
    if 4.0 <= t < 4.3: keys |= 1 << 8          # A (tag not visible -> must be ignored)
    if 5.5 <= t < 5.8: keys |= 1 << 8          # A
    if 6.5 <= t < 12.5 or 14.0 <= t < 18.0: ly = 1.0
    if t >= 19.0: keys |= 1 << 3               # select
    data = bytearray(40)
    struct.pack_into("H", data, 2, keys)
    struct.pack_into("f", data, 20, ly)
    return bytes(data)

def tag_visible(t):
    return t >= 5.0 and not (15.0 <= t < 16.5)

# ---------------------------------------------------------------- stub unitree_sdk2py
class _Obj(types.SimpleNamespace):
    pass

def _lowcmd():
    return _Obj(mode_pr=0, mode_machine=0, crc=0,
                motor_cmd=[_Obj(mode=0, q=0.0, qd=0.0, kp=0.0, kd=0.0, tau=0.0) for _ in range(NUM_MOTORS_MSG)])

def _lowstate():
    return _Obj(tick=0, mode_machine=5, wireless_remote=bytes(40),
                motor_state=[_Obj(q=0.0, dq=0.0) for _ in range(NUM_MOTORS_MSG)],
                imu_state=_Obj(quaternion=[1.0, 0, 0, 0], gyroscope=[0.0, 0, 0]))

handlers = []
class ChannelPublisher:
    def __init__(self, topic, typ): pass
    def Init(self): pass
    def Write(self, cmd):
        with cmd_lock:
            for i in range(N):
                c = cmd.motor_cmd[i]
                motor_cmd["q"][i], motor_cmd["dq"][i] = c.q, c.qd
                motor_cmd["kp"][i], motor_cmd["kd"][i], motor_cmd["tau"][i] = c.kp, c.kd, c.tau

class ChannelSubscriber:
    def __init__(self, topic, typ): pass
    def Init(self, handler, depth): handlers.append(handler)

class CRC:
    def Crc(self, cmd): return 0

def _mod(name, **attrs):
    mod = types.ModuleType(name); mod.__dict__.update(attrs); sys.modules[name] = mod; return mod

_mod("unitree_sdk2py"); _mod("unitree_sdk2py.core"); _mod("unitree_sdk2py.idl"); _mod("unitree_sdk2py.utils")
_mod("unitree_sdk2py.core.channel", ChannelPublisher=ChannelPublisher, ChannelSubscriber=ChannelSubscriber,
     ChannelFactoryInitialize=lambda *a, **k: None)
_mod("unitree_sdk2py.idl.default", unitree_hg_msg_dds__LowCmd_=_lowcmd, unitree_hg_msg_dds__LowState_=_lowstate)
for p in ("unitree_hg", "unitree_go"):
    _mod(f"unitree_sdk2py.idl.{p}"); _mod(f"unitree_sdk2py.idl.{p}.msg")
    _mod(f"unitree_sdk2py.idl.{p}.msg.dds_", LowCmd_=object, LowState_=object)
_mod("unitree_sdk2py.utils.crc", CRC=CRC)

# ---------------------------------------------------------------- threads
log = {"t": [], "pelvis_z": [], "obj_tilt": [], "x": [], "vx": []}
stop = threading.Event()

def physics():
    global T0
    tick = 0
    while not handlers:  # scenario clock starts when deploy_real subscribes to lowstate
        time.sleep(0.01)
    T0 = time.time()
    while not stop.is_set():
        target = now()
        while d.time < target and not stop.is_set():
            with cmd_lock:
                q, dq, kp, kd, tau = (motor_cmd[k].copy() for k in ("q", "dq", "kp", "kd", "tau"))
            with lock:
                qj = d.qpos[7:7 + N]; dqj = d.qvel[6:6 + N]
                d.ctrl[:] = kp * (q - qj) + kd * (dq - dqj) + tau
                mujoco.mj_step(m, d)
                for name, on in pinned.items():
                    if on:
                        qa, va = free_adr[name]
                        d.qpos[qa:qa + 7] = init_qpos[qa:qa + 7]; d.qvel[va:va + 6] = 0
                if pinned["pelvis"]:
                    mujoco.mj_forward(m, d)
                st = _lowstate(); tick += 1; st.tick = tick
                for i in range(N):
                    st.motor_state[i].q = float(d.qpos[7 + i]); st.motor_state[i].dq = float(d.qvel[6 + i])
                st.imu_state.quaternion = d.qpos[3:7].tolist(); st.imu_state.gyroscope = d.qvel[3:6].tolist()
                st.wireless_remote = remote_state(d.time)
                if tick % 10 == 0:
                    log["t"].append(d.time); log["pelvis_z"].append(float(d.xpos[pelvis_id][2]))
                    log["obj_tilt"].append(float(np.degrees(np.arccos(np.clip(d.xmat[obj_id][8], -1, 1)))))
                    log["x"].append(float(d.xpos[pelvis_id][0])); log["vx"].append(float(d.qvel[0]))
            for h in handlers:
                h(st)
            # scripted gantry / placement
            t = d.time
            if t >= 3.5: pinned["plate"] = pinned["object"] = False
            if t >= 5.5: pinned["pelvis"] = False
        time.sleep(0.0005)

def fake_bridge():
    """Mimics tag_bridge.py serve on PC2: 30 Hz camera, 50 ms delay, sends at 100 Hz."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    pending = deque(); last_obs, last_q, last_det_t = np.zeros(7), np.zeros(4), None
    next_frame = 0.0
    while T0 is None:
        time.sleep(0.01)
    while not stop.is_set():
        t = now()
        if t >= next_frame:
            next_frame += 1 / 30
            with lock:
                o = get_object_pose(d, m)
            pending.append((t, o, tag_visible(t)))
        while pending and pending[0][0] <= t - 0.05:
            ft, o, vis = pending.popleft()
            if vis:
                last_obs, last_q, last_det_t = o, o[3:], ft
        detected = last_det_t is not None and tag_visible(t - 0.05)
        age = 1e9 if last_det_t is None else t - last_det_t
        msg = {"obs": list(map(float, last_obs)), "quat": list(map(float, last_q)), "detected": bool(detected),
               "age": age, "latency": {"n": 1, "p50_ms": 50.0, "p95_ms": 55.0, "max_ms": 60.0, "source": "fake"}}
        sock.sendto(json.dumps(msg).encode(), ("127.0.0.1", PORT))
        time.sleep(0.01)

import torch  # deploy_mujoco import already set interop threads; make the second call a no-op
torch.set_num_interop_threads = lambda n: None

threading.Thread(target=physics, daemon=True).start()
threading.Thread(target=fake_bridge, daemon=True).start()

sys.argv = ["deploy_real.py", "--net", "lo", "--policy", "exported/policy_9999.pt",
            "--config", "deploy/configs/g1_29dof_walk.yaml", "--tag_source", "udp", "--tag_port", str(PORT)]
runpy.run_path("deploy/deploy_real/deploy_real.py", run_name="__main__")
stop.set(); time.sleep(0.1)

# ---------------------------------------------------------------- report
t = np.array(log["t"]); z = np.array(log["pelvis_z"]); tilt = np.array(log["obj_tilt"])
x = np.array(log["x"]); vx = np.array(log["vx"])
def seg(a, b): return (t >= a) & (t < b)
res = {
    "robot_upright": bool(z[t > 5.5].min() > 0.6),
    "cup_upright": bool(tilt[t > 5.5].max() < 45),
    "cup_tilt_mean_deg": float(tilt[t > 6].mean()),
    "cup_tilt_max_time_s": float(t[t > 6][tilt[t > 6].argmax()]), "cup_tilt_max_after_6s_deg": float(tilt[t > 6].max()),
    "fwd_distance_6.5_12.5_m": float(x[seg(12.4, 12.5)].mean() - x[seg(6.5, 6.6)].mean()),
    "mean_vx_tag_visible_14.5_15": float(vx[seg(14.5, 15.0)].mean()),
    "mean_vx_tag_lost_16_16.5": float(vx[seg(16.0, 16.5)].mean()),
    "mean_vx_tag_back_17.3_18": float(vx[seg(17.3, 18.0)].mean()),
}
print("HIL_RESULT " + json.dumps(res))
