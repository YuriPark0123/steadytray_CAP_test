"""Hand-only grasp lab: a kinematic (mocap) Revo2 right hand + desk + the task object.

Used to choose the side-grasp geometry (object position in the palm frame) and the finger closing sequence
quickly, without the arm. The chosen numbers go into grasp_config.py and are used unchanged by the full robot.

    python cap_pnp/hand_lab.py --sweep           # grid search, prints success table
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, argparse, itertools, json, xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_scene as B

FINGERS = ["thumb_metacarpal", "thumb_proximal", "index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal"]


def build(obj=None):
    obj = obj or B.OBJ
    root = ET.Element("mujoco", model="hand_lab")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast", cone="elliptic", impratio="10")
    asset = ET.SubElement(root, "asset")
    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", pos="0 0 2", dir="0 0 -1", directional="true")
    ET.SubElement(wb, "geom", name="desk", type="box", pos="0 0 0.35", size="0.4 0.4 0.35", rgba="0.55 0.42 0.3 1",
                  contype="1", conaffinity="3", friction="0.8 0.005 0.0001")
    o = ET.SubElement(wb, "body", name="object", pos=f"0 0 {0.70 + obj['half_h'] + 0.0005}")
    ET.SubElement(o, "freejoint")
    ET.SubElement(o, "geom", name="object_geom", type="cylinder", size=f"{obj['radius']} {obj['half_h']}",
                  mass=str(obj["mass"]), rgba="0.95 0.75 0.2 1", contype="1", conaffinity="3", condim="4",
                  friction="1.0 0.02 0.001", solref="0.004 1", solimp="0.95 0.99 0.001")
    meshes, hbody = B.revo2_body("right")
    for me in meshes:
        asset.append(me)
    mocap = ET.SubElement(wb, "body", name="hand_mocap", mocap="true", pos="0 0 1.2")
    holder = ET.SubElement(wb, "body", name="hand_root", pos="0 0 1.2")
    ET.SubElement(holder, "freejoint", name="hand_free")
    ET.SubElement(holder, "inertial", pos="0 0 0", mass="1.0", diaginertia="0.002 0.002 0.002")
    holder.append(hbody)
    ET.SubElement(hbody, "site", name="right_palm", pos="0.014 0.0 0.065", size="0.006")
    eq = ET.SubElement(root, "equality")
    ET.SubElement(eq, "weld", body1="hand_mocap", body2="hand_root", solref="0.01 1")
    for f in ("index", "middle", "ring", "pinky"):
        ET.SubElement(eq, "joint", joint1=f"right_{f}_distal_joint", joint2=f"right_{f}_proximal_joint", polycoef="0 1.155 0 0 0", solref="0.005 1")
    ET.SubElement(eq, "joint", joint1="right_thumb_distal_joint", joint2="right_thumb_proximal_joint", polycoef="0 1 0 0 0", solref="0.005 1")
    act = ET.SubElement(root, "actuator")
    for a in FINGERS:
        ET.SubElement(act, "position", name=f"rv2_{a}", joint=f"right_{a}_joint", kp="4", kv="0.06",
                      ctrlrange="0 1.57" if a == "thumb_metacarpal" else ("0 1.03" if "thumb" in a else "0 1.41"), forcerange="-1.5 1.5")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return m


class Lab:
    PALM = np.array([0.014, 0.0, 0.065])   # palm site in hand-base frame (palm surface at the finger roots)

    def __init__(self, obj=None, render=False):
        self.m = build(obj); self.d = mujoco.MjData(self.m); self.obj = obj or B.OBJ
        mujoco.mj_forward(self.m, self.d)
        self.hand_geoms = {g for g in range(self.m.ngeom) if self.m.geom_contype[g] == 2}
        self.ob = self.m.body("object").id
        self.r = mujoco.Renderer(self.m, 300, 300) if render else None
        self.frames = []

    def set_palm(self, pos, R):
        """Place the palm site at pos with orientation R (columns: palm normal, thumb side, finger direction)."""
        hb = pos - R @ self.PALM
        self.d.mocap_pos[0] = hb; self.d.mocap_quat[0] = Rot.from_matrix(R).as_quat(scalar_first=True)

    def step(self, t):
        for _ in range(int(t / 0.002)):
            mujoco.mj_step(self.m, self.d)
            if self.r is not None and self.d.time % 0.05 < 0.002:
                c = mujoco.MjvCamera(); c.lookat[:] = self.d.xpos[self.ob]; c.distance = 0.4; c.azimuth = 200; c.elevation = -30
                self.r.update_scene(self.d, c); self.frames.append(self.r.render())

    def move(self, p0, p1, R, t):
        n = int(t / 0.01)
        for i in range(1, n + 1):
            s = i / n; s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.set_palm(p0 + s * (p1 - p0), R); self.step(0.01)

    def hand(self, q0, q1, t):
        n = int(t / 0.01)
        for i in range(1, n + 1):
            self.d.ctrl[:] = np.asarray(q0) + i / n * (np.asarray(q1) - np.asarray(q0)); self.step(0.01)

    def top_contact(self, top):
        """True if any hand contact on the object is on its top face (=> not a side grasp)."""
        for c in self.d.contact[:self.d.ncon]:
            hg = c.geom1 in self.hand_geoms or c.geom2 in self.hand_geoms
            ob = self.ob in (self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2])
            if hg and ob and c.pos[2] > top - 0.004:
                return True
        return False

    def contacts(self):
        out = set()
        for c in self.d.contact[:self.d.ncon]:
            for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if ga in self.hand_geoms and self.m.geom_bodyid[gb] == self.ob:
                    out.add(self.m.body(self.m.geom_bodyid[ga]).name.replace("right_", "").replace("_link", ""))
        return out


def grasp_frame(approach_xy):
    a = np.array([approach_xy[0], approach_xy[1], 0.0]); a /= np.linalg.norm(a)
    z = np.array([0, 0, 1.0])
    return np.column_stack([a, z, np.cross(a, z)])


def trial(params, render=False, obj=None):
    obj = params.get("obj", obj)
    """params: off = object centre in palm frame (x: along normal, y: thumb side/up, z: along fingers),
    pre/st1/st2: hand targets for approach / first closing stage / second stage. Returns metrics dict."""
    L = Lab(obj, render)
    L.step(0.2)
    oc = L.d.xpos[L.ob].copy()
    R = grasp_frame((0.5, 0.866))
    R = Rot.from_rotvec(R[:, 0] * np.radians(params.get("roll", 0.0))).as_matrix() @ R
    off = np.asarray(params["off"])
    palm = oc - R @ off
    L.d.ctrl[:] = params["pre"]
    L.set_palm(palm - R[:, 0] * 0.10, R); L.step(0.6)
    L.move(palm - R[:, 0] * 0.10, palm, R, 0.8); L.step(0.2)
    moved_app = float(np.linalg.norm(L.d.xpos[L.ob] - oc))
    L.hand(params["pre"], params["st1"], params.get("t1", 0.7)); L.step(0.15)
    c1 = sorted(L.contacts())
    L.hand(params["st1"], params["st2"], params.get("t2", 0.7)); L.step(0.3)
    c2 = sorted(L.contacts())
    top = L.d.xpos[L.ob][2] + L.obj["half_h"]
    on_top = L.top_contact(top)
    L.move(palm, palm + [0, 0, 0.15], R, 1.0); L.step(0.5)
    # shake: +-3 cm sideways at ~2 Hz (walking-like disturbance, not part of the task but a robustness check)
    p = palm + [0, 0, 0.15]
    L.move(p, p + R[:, 2] * 0.03, R, 0.25); L.move(p + R[:, 2] * 0.03, p - R[:, 2] * 0.03, R, 0.5); L.move(p - R[:, 2] * 0.03, p, R, 0.25)
    L.step(0.3)
    oz = L.d.xpos[L.ob][2] - oc[2]
    tilt = float(np.degrees(np.arccos(np.clip(L.d.xmat[L.ob].reshape(3, 3)[2, 2], -1, 1))))
    res = dict(lift=float(oz), tilt=tilt, moved_app=moved_app, c1=c1, c2=c2, held=sorted(L.contacts()), on_top=on_top,
               ok=bool(oz > 0.13 and tilt < params.get("tilt_max", 20) and not on_top and moved_app < 0.01))
    return (res, L.frames) if render else res


def _job(j):
    return trial(j[2])


def default_params():
    return dict(off=[0.040, 0.0, 0.0], pre=[0, 0, 0, 0, 0, 0], st1=[0, 0, 1.0, 1.0, 1.0, 1.0], st2=[1.4, 0.6, 1.0, 1.0, 1.0, 1.0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--params", type=str, default=None, help="json dict overriding default_params()")
    ap.add_argument("--video", type=str, default=None)
    args = ap.parse_args()
    if args.robust:
        # every candidate is scored under perception errors: object offset +-1 cm along palm normal / finger direction
        from multiprocessing import Pool
        PERT = [(0, 0, 0), (0.01, 0, 0), (-0.01, 0, 0), (0, 0, 0.01), (0, 0, -0.01), (0, 0.005, 0), (0, -0.005, 0)]
        cands = []
        for gx, gy, gz, f1, th, t2 in itertools.product([0.034, 0.040], [-0.035, -0.025, -0.015], [-0.025, -0.01, 0.005],
                                                        [0.8, 0.9, 1.0], [(1.5, 0.7), (1.57, 0.85), (1.4, 0.6)], [0.7]):
            cands.append(dict(off=[gx, gy, gz], pre=[0, 0, 0, 0, 0, 0], st1=[0, 0, f1, f1, f1, f1],
                              st2=[th[0], th[1], f1, f1, f1, f1], t2=t2))
        jobs = [(ci, pi, dict(c, off=list(np.add(c["off"], p)))) for ci, c in enumerate(cands) for pi, p in enumerate(PERT)]
        with Pool(24) as pool:
            res = pool.map(_job, jobs, chunksize=4)
        agg = {}
        for (ci, pi, _), r in zip(jobs, res):
            agg.setdefault(ci, []).append(r)
        table = []
        for ci, rs in agg.items():
            table.append(dict(params=cands[ci], n_ok=sum(r["ok"] for r in rs), nominal_ok=rs[0]["ok"],
                              min_lift=min(r["lift"] for r in rs), max_tilt=max(r["tilt"] for r in rs)))
        table.sort(key=lambda t: (-t["n_ok"], -t["min_lift"], t["max_tilt"]))
        os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
        json.dump(table, open(os.path.join(HERE, "results", "hand_lab_robust.json"), "w"), indent=1)
        for t in table[:12]:
            print(t["n_ok"], f"/{len(PERT)}", round(t["min_lift"], 3), round(t["max_tilt"], 1), t["params"]["off"], t["params"]["st2"])
    elif args.sweep:
        rows = []
        for gx, gy, gz, f1, th in itertools.product([0.034, 0.038], [0.0, 0.02, -0.02], [-0.02, 0.0, 0.02, 0.035],
                                                  [0.9, 1.2], [(1.2, 0.5), (1.5, 0.7), (1.0, 0.9)]):
            p = dict(off=[gx, gy, gz], pre=[0, 0, 0, 0, 0, 0], st1=[0, 0, f1, f1, f1, f1], st2=[th[0], th[1], f1, f1, f1, f1])
            r = trial(p); rows.append((p, r))
            print(json.dumps(dict(off=p["off"], f=f1, th=th, **{k: r[k] for k in ("ok", "lift", "tilt", "c2")})), flush=True)
    else:
        p = default_params()
        if args.params:
            p.update(json.loads(args.params))
        out = trial(p, render=bool(args.video))
        r = out[0] if args.video else out
        print(json.dumps(r))
        if args.video:
            import imageio.v2 as iio
            iio.mimsave(args.video, out[1], fps=20)


def place_trial(params, strategy, render=False):
    """Grasp (params as in trial), lift 10 cm, set the object down 3 mm into the desk, release with `strategy`,
    then check the object stands upright, free of the hand. Strategies (all start with fingers + thumb flexion open):
      A: retreat along -palm normal 8 cm
      B: retreat -normal 8 cm while rising 2 cm
      C: swing thumb opposition 1.5 -> 0.6 while retreating -normal
      D: slide 3 cm towards the wrist (-finger direction) first, then retreat -normal
      E: D + rise 2 cm"""
    L = Lab(params.get("obj"), render); L.step(0.2)
    oc = L.d.xpos[L.ob].copy()
    R = grasp_frame((0.5, 0.866)); R = Rot.from_rotvec(R[:, 0] * np.radians(params.get("roll", 0.0))).as_matrix() @ R
    palm = oc - R @ np.asarray(params["off"])
    L.d.ctrl[:] = params["pre"]; L.set_palm(palm - R[:, 0] * 0.10, R); L.step(0.6)
    L.move(palm - R[:, 0] * 0.10, palm, R, 0.8); L.step(0.2)
    L.hand(params["pre"], params["st1"], 0.7); L.step(0.15); L.hand(params["st1"], params["st2"], 0.7); L.step(0.3)
    up = palm + [0, 0, 0.10]; L.move(palm, up, R, 1.0); L.step(0.3)
    # set down: object bottom 3 mm into the desk (desk compliance + hand compliance absorb it)
    held_dz = L.d.xpos[L.ob][2] - oc[2] - 0.10
    down = palm + [0, 0, -held_dz - 0.003]
    L.move(up, down, R, 1.0); L.step(0.3)
    a, f = R[:, 0], R[:, 2]
    if strategy == "S":
        # simple reverse of the grasp: thumb flexion open, fingers open, back off along -normal, then thumb open
        q = list(params["st2"]); L.hand(q, [q[0], 0] + q[2:], 0.4); L.hand([q[0], 0] + q[2:], [q[0], 0, 0, 0, 0, 0], 0.6)
        L.step(0.1); L.move(down, down - a * 0.10, R, 1.0); L.hand([q[0], 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 0.5)
    elif strategy in ("H", "I"):
        q = list(params["st2"]); q1 = [q[0], 0] + q[2:]; q2 = [q[0], 0, 0, 0, 0, 0]
        L.hand(q, q1, 0.4); L.hand(q1, q2, 0.6); L.step(0.1)
        p1 = down - a * 0.015; L.move(down, p1, R, 0.4)
        p2 = p1 - f * (0.04 if strategy == "H" else 0.06); L.move(p1, p2, R, 0.6)
        L.hand(q2, [0, 0, 0, 0, 0, 0], 0.5)
        L.move(p2, p2 - a * 0.07, R, 0.8)
    elif strategy in ("F", "G"):
        # thumb out first while the fingers still hold the object down on the surface
        q = list(params["st2"]); q1 = [q[0], 0] + q[2:]; q2 = [0, 0] + q[2:]
        L.hand(q, q1, 0.4); L.hand(q1, q2, 0.6); L.step(0.1)
        L.hand(q2, [0, 0, 0, 0, 0, 0], 0.6); L.step(0.2)
        L.move(down, down - a * 0.08 + ([0, 0, 0.02] if strategy == "G" else 0), R, 1.0)
    else:
        rel = [params["st2"][0], 0, 0, 0, 0, 0]
        L.hand(params["st2"], rel, 0.6); L.step(0.2)
    if strategy == "A":
        L.move(down, down - a * 0.08, R, 1.0)
    elif strategy == "B":
        L.move(down, down - a * 0.08 + [0, 0, 0.02], R, 1.0)
    elif strategy == "C":
        n = 100
        for i in range(1, n + 1):
            s = i / n; L.d.ctrl[0] = 1.5 - 0.9 * s; L.set_palm(down - a * 0.08 * s, R); L.step(0.01)
    elif strategy in ("D", "E"):
        mid = down - f * 0.03
        L.move(down, mid, R, 0.6)
        L.move(mid, mid - a * 0.08 + ([0, 0, 0.02] if strategy == "E" else 0), R, 1.0)
    L.hand(list(L.d.ctrl), [0, 0, 0, 0, 0, 0], 0.5); L.step(0.5)
    tilt = float(np.degrees(np.arccos(np.clip(L.d.xmat[L.ob].reshape(3, 3)[2, 2], -1, 1))))
    dz = float(L.d.xpos[L.ob][2] - oc[2]); free = len(L.contacts()) == 0
    shift = float(np.linalg.norm(L.d.xpos[L.ob][:2] - (oc[:2])))
    return dict(ok=bool(tilt < 8 and abs(dz) < 0.005 and free), tilt=round(tilt, 1), dz=round(dz, 4), free=free,
                xy_shift_from_pick=round(shift, 3))
