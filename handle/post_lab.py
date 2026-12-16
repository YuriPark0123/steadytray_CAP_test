"""Two-hand post-handle grasp lab: two kinematic (mocap) Revo2 hands grasp the post-handle tray (handle/README.md),
lift it and shake it like walking. Used to choose the Revo2 finger targets for the handle grasp.

    python handle/post_lab.py                 # one nominal trial, prints metrics
    python handle/post_lab.py --sweep         # finger-target sweep x placement errors -> handle/results/post_sweep.json
    python handle/post_lab.py --params '{"close":[1.2,0.7,1.2,1.2,1.2,1.2]}' --video out.mp4

Geometry (mm, from handle/README.md and make_post_stl.py). Simplifications: base top flat at 40 (real: 10 deg ramp
rising towards the wrist), cap flat (real: 12 deg up outward), tray rim ignored, object = tray mass.
Hand frames (measured from the official URDFs): palm normal = base +x, fingers = base +z, thumb side = base +y (right)
or -y (left). README: post axis at (x, z) = (21.5, 68) mm in the hand base frame, hand axis 78.5 mm above the tray top,
grasp target 10 mm towards the robot and 3 mm up from nominal, hands wait 45 mm outside with fingers 30 % pre-curled,
thumb closes first, then the four fingers (~2.6 s).
Revo2 DoF order everywhere: (thumb_metacarpal, thumb_proximal, index, middle, ring, pinky), radians.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, json, argparse, itertools, xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cap_pnp"))
import build_scene as B

FINGERS = ["thumb_metacarpal", "thumb_proximal", "index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal"]
MM = 1e-3
TRAY = dict(x=0.470, y=0.350, t=0.005, mass=0.64)
POST = dict(x=-0.075, y=0.1482, r=0.014, h=0.130)
BASE = dict(r=0.040, c=(-0.024, 0.014), top=0.040)
CAP = dict(r=0.026, c=(0.022, 0.0), z0=0.117, t=0.008)
HAND_AXIS = 0.0785                  # hand axis above the tray top
POST_IN_HAND = np.array([0.0215, 0.0, 0.068])
TARGET_SHIFT = np.array([-0.010, 0.0, 0.003])    # README: 10 mm towards the robot, 3 mm up
DESK_TOP = 0.70
PRE = [0.0, 0.0, 0.42, 0.42, 0.42, 0.42]


def hand_R(side):
    """Hand base orientation for the grasp: palm normal towards the tray centre, thumb up, fingers forward."""
    n = np.array([0, -1.0, 0]) if side == "left" else np.array([0, 1.0, 0])
    t = np.array([0, 0, 1.0]); f = np.array([1.0, 0, 0])
    return np.column_stack([n, t if side == "right" else -t, f])


def build(friction=0.8, extra_mass=0.15):
    root = ET.Element("mujoco", model="post_lab")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast", cone="elliptic", impratio="10")
    asset = ET.SubElement(root, "asset")
    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", pos="0 0 2", dir="0 0 -1", directional="true")
    ET.SubElement(wb, "geom", name="desk", type="box", pos=f"0 0 {DESK_TOP / 2}", size=f"0.30 0.12 {DESK_TOP / 2}",
                  rgba="0.55 0.42 0.3 1", contype="1", conaffinity="3")
    tb = ET.SubElement(wb, "body", name="tray", pos=f"0 0 {DESK_TOP + TRAY['t'] / 2 + 0.0005}")
    ET.SubElement(tb, "freejoint")
    con = dict(contype="1", conaffinity="3", condim="4", friction=f"{friction} 0.02 0.001", solref="0.004 1", solimp="0.95 0.99 0.001")
    ET.SubElement(tb, "geom", name="plate", type="box", size=f"{TRAY['x'] / 2} {TRAY['y'] / 2} {TRAY['t'] / 2}",
                  mass=str(TRAY["mass"]), rgba="0.8 0.65 0.45 1", **con)
    ET.SubElement(tb, "geom", name="payload", type="cylinder", size="0.03 0.035", pos=f"0.04 0 {TRAY['t'] / 2 + 0.035}",
                  mass=str(extra_mass), rgba="0.9 0.9 0.9 1", **con)
    top = TRAY["t"] / 2
    for side, s in (("left", 1.0), ("right", -1.0)):
        px, py = POST["x"], s * POST["y"]
        pre = dict(rgba="1 0.55 0.1 1", mass="0.13" if side == "left" else "0.13")
        ET.SubElement(tb, "geom", name=f"{side}_post", type="cylinder", size=f"{POST['r']} {POST['h'] / 2}",
                      pos=f"{px} {py} {top + POST['h'] / 2}", **pre, **con)
        bx, by = px + BASE["c"][0], py + s * BASE["c"][1]
        ET.SubElement(tb, "geom", name=f"{side}_base", type="cylinder", size=f"{BASE['r']} {BASE['top'] / 2}",
                      pos=f"{bx} {by} {top + BASE['top'] / 2}", rgba="1 0.55 0.1 1", mass="0.001", **con)
        ET.SubElement(tb, "geom", name=f"{side}_cap", type="cylinder", size=f"{CAP['r']} {CAP['t'] / 2}",
                      pos=f"{px + CAP['c'][0]} {py} {top + CAP['z0'] + CAP['t'] / 2}", rgba="1 0.55 0.1 1", mass="0.001", **con)
    eq = ET.SubElement(root, "equality")
    act = ET.SubElement(root, "actuator")
    for side in ("left", "right"):
        meshes, hbody = B.revo2_body(side)
        for me in meshes:
            asset.append(me)
        ET.SubElement(wb, "body", name=f"{side}_mocap", mocap="true", pos="0 0 1.5")
        holder = ET.SubElement(wb, "body", name=f"{side}_root", pos="0 0 1.5")
        ET.SubElement(holder, "freejoint", name=f"{side}_free")
        ET.SubElement(holder, "inertial", pos="0 0 0", mass="1.0", diaginertia="0.002 0.002 0.002")
        holder.append(hbody)
        ET.SubElement(eq, "weld", body1=f"{side}_mocap", body2=f"{side}_root", solref="0.01 1")
        for f in ("index", "middle", "ring", "pinky"):
            ET.SubElement(eq, "joint", joint1=f"{side}_{f}_distal_joint", joint2=f"{side}_{f}_proximal_joint",
                          polycoef="0 1.155 0 0 0", solref="0.005 1")
        ET.SubElement(eq, "joint", joint1=f"{side}_thumb_distal_joint", joint2=f"{side}_thumb_proximal_joint",
                      polycoef="0 1 0 0 0", solref="0.005 1")
        for a in FINGERS:
            ET.SubElement(act, "position", name=f"{side}_{a}", joint=f"{side}_{a}_joint", kp="4", kv="0.06",
                          ctrlrange="0 1.57" if a == "thumb_metacarpal" else ("0 1.03" if "thumb" in a else "0 1.41"),
                          forcerange="-1.5 1.5")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Lab:
    def __init__(self, friction=0.8, extra_mass=0.15, render=False):
        self.m = build(friction, extra_mass); self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.tb = self.m.body("tray").id
        self.R = {s: hand_R(s) for s in ("left", "right")}
        self.r = mujoco.Renderer(self.m, 480, 640) if render else None
        self.frames = []

    def post_world(self, side):
        s = 1.0 if side == "left" else -1.0
        Rt = self.d.xmat[self.tb].reshape(3, 3)
        return self.d.xpos[self.tb] + Rt @ np.array([POST["x"], s * POST["y"], TRAY["t"] / 2])

    def grasp_base(self, side, err=(0, 0, 0)):
        """Hand base position for the README grasp target (+ placement error in world x/z)."""
        axis = self.post_world(side) + [0, 0, HAND_AXIS]
        return axis - self.R[side] @ POST_IN_HAND + TARGET_SHIFT + np.asarray(err)

    def set_hands(self, pos):
        for i, s in enumerate(("left", "right")):
            self.d.mocap_pos[i] = pos[s]
            self.d.mocap_quat[i] = Rot.from_matrix(self.R[s]).as_quat(scalar_first=True)

    def step(self, t):
        for _ in range(int(round(t / 0.002))):
            mujoco.mj_step(self.m, self.d)
            if self.r is not None and int(round(self.d.time / 0.002)) % 20 == 0:
                c = mujoco.MjvCamera(); c.lookat[:] = self.d.xpos[self.tb] + [-0.05, 0, 0.06]
                c.distance = 0.9; c.azimuth = 200; c.elevation = -25
                self.r.update_scene(self.d, c); self.frames.append(self.r.render())

    def move(self, p0, p1, t):
        n = max(1, int(t / 0.01))
        for i in range(1, n + 1):
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.set_hands({k: p0[k] + s * (p1[k] - p0[k]) for k in p0}); self.step(0.01)

    def fingers(self, q0, q1, t, which=range(6)):
        n = max(1, int(t / 0.01)); q0 = np.asarray(q0, float); q1 = np.asarray(q1, float)
        for i in range(1, n + 1):
            q = q0.copy(); q[list(which)] = (q0 + i / n * (q1 - q0))[list(which)]
            self.d.ctrl[:6] = q; self.d.ctrl[6:] = q; self.step(0.01)

    def rel(self):
        """Tray pose relative to the mid-point of the two hand bases: (position, rotation)."""
        mid = 0.5 * (self.d.xpos[self.m.body("left_root").id] + self.d.xpos[self.m.body("right_root").id])
        return self.d.xpos[self.tb] - mid, self.d.xmat[self.tb].reshape(3, 3).copy()


def trial(p, render=False):
    """p: close (6 final finger targets), err (world x/z placement error, m), friction, mass, thumb_first (bool)."""
    L = Lab(p.get("friction", 0.8), p.get("mass", 0.15), render)
    L.step(0.3)
    close = np.asarray(p["close"], float)
    err = p.get("err", (0, 0, 0))
    goal = {s: L.grasp_base(s, err) for s in ("left", "right")}
    outward = {s: -L.R[s][:, 0] for s in ("left", "right")}
    wait = {s: goal[s] + outward[s] * 0.045 for s in goal}
    L.d.ctrl[:6] = PRE; L.d.ctrl[6:] = PRE
    L.set_hands(wait); L.step(0.6)
    tray0 = L.d.xpos[L.tb].copy()
    L.move(wait, goal, 1.0); L.step(0.2)
    pushed = float(np.linalg.norm(L.d.xpos[L.tb] - tray0))
    if p.get("thumb_first", True):
        L.fingers(PRE, close, 1.0, which=[0, 1]); L.step(0.1)
        L.fingers([close[0], close[1]] + PRE[2:], close, 1.3, which=[2, 3, 4, 5])
    else:
        L.fingers(PRE, close, 2.3)
    L.step(0.2)
    rel0, R0 = L.rel()
    lift = {s: goal[s] + [0, 0, 0.04] for s in goal}
    L.move(goal, lift, 0.8); L.step(0.3)
    # walking-like shake: vertical +-15 mm at 1.8 Hz, fore-aft +-20 mm at 0.9 Hz, 4 s (scaled by p['shake']);
    # p['lateral'] adds a sideways (world y) shake amplitude in metres
    worst_dp, worst_rot = 0.0, 0.0
    T, n = 4.0, 400
    for i in range(n):
        t = (i + 1) * T / n
        k = p.get("shake", 1.0)   # 1 = walking-like; 2 = harsh (vertical +-30 mm at 1.8 Hz ~ 0.4 g, +-40 mm fore-aft)
        off = np.array([0.020 * k * np.sin(2 * np.pi * 0.9 * t), p.get("lateral", 0.0) * np.sin(2 * np.pi * 1.2 * t),
                        0.015 * k * np.sin(2 * np.pi * 1.8 * t)])
        L.set_hands({s: lift[s] + off for s in lift}); L.step(T / n)
        rel, R = L.rel()
        worst_dp = max(worst_dp, float(np.linalg.norm(rel - rel0)))
        worst_rot = max(worst_rot, float(np.degrees(Rot.from_matrix(R0.T @ R).magnitude())))
    L.step(0.5)
    rel, R = L.rel()
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    held = bool(L.d.xpos[L.tb][2] > DESK_TOP + 0.03)
    res = dict(held=held, pushed_mm=pushed / MM, max_slip_mm=worst_dp / MM, max_rot_deg=worst_rot, final_tilt_deg=tilt,
               ok=bool(held and pushed < 0.010 and worst_dp < 0.015 and worst_rot < 6.0))
    return (res, L.frames) if render else res


def _job(j):
    try:
        return trial(j)
    except Exception as e:  # noqa: BLE001
        return dict(ok=False, error=str(e))


ERRORS = [(0, 0, 0), (0.005, 0, 0), (-0.005, 0, 0), (0, 0, 0.003), (0, 0, -0.003)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--params", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    a = ap.parse_args()
    if a.sweep:
        from multiprocessing import Pool
        cands = [dict(close=[tm, tp, f, f, f, f]) for tm, tp, f in itertools.product([0.8, 1.2, 1.57], [0.4, 0.7, 1.0], [1.0, 1.2, 1.41])]
        jobs = [dict(c, err=e, friction=mu) for c in cands for e in ERRORS for mu in (0.8, 0.5)]
        with Pool(a.workers) as pool:
            res = pool.map(_job, jobs, chunksize=1)
        table = []
        k = len(ERRORS) * 2
        for ci, c in enumerate(cands):
            rs = res[ci * k:(ci + 1) * k]
            table.append(dict(close=c["close"], n_ok=sum(r.get("ok", False) for r in rs), n=k,
                              max_slip_mm=max(r.get("max_slip_mm", 999) for r in rs),
                              max_rot_deg=max(r.get("max_rot_deg", 999) for r in rs),
                              max_pushed_mm=max(r.get("pushed_mm", 999) for r in rs),
                              errors=[r.get("error") for r in rs if r.get("error")][:1]))
        table.sort(key=lambda t: (-t["n_ok"], t["max_slip_mm"], t["max_rot_deg"]))
        os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
        json.dump(table, open(os.path.join(HERE, "results", "post_sweep.json"), "w"), indent=1)
        for t in table:
            print(f"{t['n_ok']:2d}/{t['n']}  close={t['close']}  slip<={t['max_slip_mm']:.1f}mm  rot<={t['max_rot_deg']:.1f}deg  "
                  f"pushed<={t['max_pushed_mm']:.1f}mm {t['errors']}")
    else:
        p = dict(close=[1.2, 0.7, 1.2, 1.2, 1.2, 1.2])
        if a.params:
            p.update(json.loads(a.params))
        out = trial(p, render=bool(a.video))
        if a.video:
            res, frames = out
            import imageio.v2 as iio
            iio.mimsave(a.video, frames, fps=25); print("video", a.video, len(frames), "frames")
        else:
            res = out
        print(json.dumps(res))
