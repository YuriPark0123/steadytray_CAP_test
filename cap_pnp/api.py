"""Code-as-Policy robot API: the only functions the LLM-written program may call.

The API is backend-agnostic. It talks to a `robot` object that provides
    camera_frame() -> perception.CameraFrame
    q_des, home_q, ik(pos, R, q0, iters) -> (q, pos_err, rot_err), palm_pose(q) -> (pos, R)
    move_palm(pos, R, duration) -> (pos_err, rot_err), move_joints(q, duration), set_hand(q6, duration)
    tactile() -> {finger: bool}       (Revo2 Touch fingertip/phalanx contact)
    step(seconds)
robot.G1Revo2Sim implements it in MuJoCo; real_robot.G1Revo2Real is the hardware counterpart.
Every call is appended to `api.trace` so a run can be replayed / audited.
"""
from dataclasses import dataclass, field
import time
import numpy as np

import task_config as C
import grasp_config as G
from perception import TagDetector, object_from_tag, tray_from_tag, obstacles_from_depth, measure_object

HAND_POSTURES = {"open": G.OPEN, "pre_grasp": G.PRE, "wrap": G.WRAP, "squeeze": G.SQUEEZE,
                 "handle_open": G.HANDLE_OPEN, "handle_thumb": G.HANDLE_THUMB, "handle_grip": G.HANDLE_GRIP}
READY_BOTH = {"right": np.array([0.22, -0.28, 0.92]), "left": np.array([0.22, 0.28, 0.92])}
NAMES = {"can": C.TAG_OBJECT_ID, "tray": C.TAG_TRAY_ID}
READY_PALM = np.array([0.20, -0.24, 0.90])      # palm in front of the chest, above desk height
HOME_VIA_PALM = np.array([0.05, -0.26, 0.85])
# walking (stock locomotion): where objects should end up relative to the pelvis, and safety limits
# when walking, go to the nominal layout (reachable AND inside the head camera's view)
CAN_STANCE = (0.42, -0.22)                         # can centre
TRAY_STANCE = (0.45, -0.13)                        # tray free corner closest to the right hand
MIN_DESK_CLEAR = 0.20                              # desk front edge must stay >= this far in front of the pelvis
MAX_WALK = 0.30                                    # metres per walk() call   # hand pulled back beside the hip before lowering the arm


class TaskFailure(Exception):
    pass


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return np.round(v, 4).tolist()
    return v


@dataclass
class Pose:
    pos: np.ndarray
    R: np.ndarray
    q: object = None        # optional joint configuration checked by a planner (move_palm then moves in joint space)

    def __repr__(self):
        return f"Pose(pos={np.round(self.pos, 3).tolist()})"


@dataclass
class GraspPlan:
    pregrasp: Pose
    grasp: Pose
    lift: Pose
    approach_deg: float
    ik_err: float
    obj_pos: np.ndarray = None      # object centre the plan was made for (refine_grasp corrects against a new look)
    waist_yaw: float = None         # torso yaw that keeps the object in the head camera's view


@dataclass
class PlacePlan:
    above: Pose
    place: Pose
    retreat: Pose
    spot: np.ndarray
    transit: Pose = None     # 8 cm higher than `above` (carry over the handle posts)
    q_transit: object = None # checked joint configurations for transit / above (handle tray), see approach_place()
    q_above: object = None


@dataclass
class TrayGraspPlan:
    """Per-hand palm Poses ({'left': Pose, 'right': Pose}) for gripping the two post handles."""
    clear: dict        # high and wide outside the posts (fingers flexed pass beside the caps)
    out: dict          # same, at hand-centre height
    pre: dict          # waiting point 45 mm outside each post
    grasp: dict        # post in the palm (README target: 10 mm back, 3 mm up)
    ik_err: float


@dataclass
class RobotAPI:
    robot: object
    trace: list = field(default_factory=list)
    held: dict = field(default_factory=dict)       # name -> (object centre, object axis) in the palm frame (measured)
    _det: TagDetector = field(default_factory=TagDetector)
    holding: bool = False                           # True between set_hand('squeeze') and release_object()
    holding_tray: bool = False                      # True while both hands grip the tray handles
    _tray_in_hands: object = None                   # tray pose in the frame of the two palms (set by grip_handles)
    _last: dict = field(default_factory=dict)       # last detection per name (planning scene)
    obstacles: list = field(default_factory=list)   # last detect_obstacles() result
    max_speed_holding: float = 0.25                 # m/s palm speed limit while carrying an object
    det_noise: float = 0.0                          # simulation robustness tests only: extra position noise (m, std)
    rng: object = None
    epoch: int = 0                                  # +1 after every walk(): older detections are stale
    desk_edge: object = None                        # x of the desk front edge (robot frame), from depth
    desk_z: object = None
    _probing: bool = False

    # ------------------------------------------------------------------ bookkeeping
    def _log(self, fn, args, out):
        e = dict(t=round(time.time(), 3), fn=fn, args=args, out=out)
        if hasattr(self.robot, "debug_state"):          # simulation only: ground truth for analysis, never used by the policy
            e["gt"] = self.robot.debug_state()
        self.trace.append(e)

    def log(self, msg):
        """Print a message into the run trace."""
        print("[policy]", msg); self._log("log", msg, None)

    def fail(self, reason):
        """Abort the task with a reason."""
        if not self._probing:
            self._log("fail", reason, None)
        raise TaskFailure(reason)

    def _fresh(self, info, what):
        if info is not None and info.get("_epoch", self.epoch) != self.epoch:
            self.fail(f"{what} was detected before the last walk(): call detect() again")

    # ------------------------------------------------------------------ perception
    def detect(self, name):
        """Detect 'can' or 'tray' with the head camera. Returns a dict or None if not visible.
        can : {'pos': centre xyz, 'top': top-face centre, 'radius', 'height', 'tilt_deg'}
        tray: {'pos': top-surface centre xyz, 'yaw', 'half_size': (hx, hy), 'surface_z'}"""
        frame = self.robot.camera_frame()
        obs = self._det.detect(frame)
        tid = NAMES[name]
        if name == "tray" and self.holding_tray and self._tray_in_hands is not None:
            # tray carried close to the camera: its tag is seen very obliquely (sim: 2-3 cm height and several degrees
            # tilt error) or not at all. Use the tray pose from the measured arm joints; if the can standing on it is
            # visible (its tag is seen from above), its axis gives the tray normal.
            return self._tray_from_hands(obs)
        if tid not in obs:
            self._log("detect", name, None); return None
        if name == "can":
            info = object_from_tag(obs[tid])
            # real camera: measure the object's size from depth while it stands free (not in the hand)
            if frame.depth is not None and not self.holding and info["tilt_deg"] < 15:
                m = measure_object(frame, obs[tid])
                if m is not None:
                    C.OBJECT["radius"], C.OBJECT["half_h"] = m["radius"], m["height"] / 2
                    info = object_from_tag(obs[tid]); info["measured"] = True
                    if m["edge_x"] is not None:
                        # edge not visible = the desk runs under the camera's view: treat as too close to walk on
                        self.desk_edge = m["edge_x"] if m["edge_visible"] else min(m["edge_x"], MIN_DESK_CLEAR)
                    self.desk_z = float(info["pos"][2] - C.OBJECT["half_h"])
            elif frame.depth is None and hasattr(self.robot, "desk_edge_x"):     # simulation
                self.desk_edge = self.robot.desk_edge_x(); self.desk_z = float(info["pos"][2] - C.OBJECT["half_h"])
        else:
            excl = None
            if frame.depth is not None:                      # ignore the hand (and a held object) above the tray
                excl = (self.robot.palm_pose(self.robot.q_des)[0], 0.15)
            info = tray_from_tag(obs[tid], frame, exclude=excl)
            if info.get("measured"):                         # depth footprint jitters a few cm: median of 5 frames
                more = [info]
                for _ in range(4):
                    f2 = self.robot.camera_frame(); o2 = self._det.detect(f2)
                    if tid in o2:
                        i2 = tray_from_tag(o2[tid], f2, exclude=excl)
                        if i2.get("measured") and abs(np.angle(np.exp(1j * (i2["yaw"] - info["yaw"])))) < 0.3:
                            more.append(i2)
                info["pos"] = np.median([m["pos"] for m in more], 0)
                info["yaw"] = float(np.median([m["yaw"] for m in more]))
                info["half_size"] = np.median([m["half_size"] for m in more], 0)
                info["surface_z"] = float(info["pos"][2]); info["n_frames"] = len(more)
                info["blocked"] = np.concatenate([m["blocked"] for m in more])[::len(more)]
            info.pop("mask", None)
        info["_epoch"] = self.epoch
        if self.det_noise > 0:
            info["pos"] = info["pos"] + self.rng.normal(0, self.det_noise, 3)
            if name == "tray":
                dyaw = self.rng.normal(0, np.radians(2.0)); c, s_ = np.cos(dyaw), np.sin(dyaw)
                Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
                info["yaw"] += dyaw; info["surface_z"] = info["pos"][2]
                if "R" in info:
                    info["R"] = Rz @ info["R"]
                if "handles" in info:
                    info["handles"] = {sd: info["pos"] + info["R"] @ np.array([C.HANDLE_X, sg * C.HANDLE_Y, C.HANDLE_AXIS_H])
                                       for sd, sg in (("left", 1), ("right", -1))}
        self._log("detect", name, _jsonable({k: (len(v) if k == "blocked" else v) for k, v in info.items() if k != "R"}))
        self._last[name] = info
        return info

    def detect_obstacles(self):
        """Everything on the desk that is not the desk, the tray (model from its tag), the can (model from its tag)
        or the robot's arms, seen in the head camera's depth image. Returns a list of {'centre', 'half', 'on'}
        boxes (world axes, metres); 'on' is 'desk' or 'tray'. Pass it to the planners as obstacles=..."""
        frame = self.robot.camera_frame(depth=True)
        obs_tags = self._det.detect(frame)
        tray = tray_from_tag(obs_tags[C.TAG_TRAY_ID]) if C.TAG_TRAY_ID in obs_tags else self._last.get("tray")
        if self.holding_tray and self._tray_in_hands is not None:
            tray = self._tray_from_hands(obs_tags)
        can = None
        if C.TAG_OBJECT_ID in obs_tags:
            can = object_from_tag(obs_tags[C.TAG_OBJECT_ID])
            # size the object from depth first (as detect() does): masking it with the default can model left the top
            # of a 20 cm bottle / the rim of a r >= 4.4 cm cylinder as an "obstacle" on the object (every grasp blocked)
            if not self.holding and can["tilt_deg"] < 15:
                m = measure_object(frame, obs_tags[C.TAG_OBJECT_ID])
                if m is not None:
                    C.OBJECT["radius"], C.OBJECT["half_h"] = m["radius"], m["height"] / 2
                    can = object_from_tag(obs_tags[C.TAG_OBJECT_ID])
        caps = self.robot.arm_capsules() if hasattr(self.robot, "arm_capsules") else ()
        out = obstacles_from_depth(frame, tray, can, caps)
        self.obstacles = out
        self._log("detect_obstacles", None, [dict(centre=np.round(o["centre"], 3).tolist(), half=np.round(o["half"], 3).tolist(),
                                                   on=o["on"]) for o in out])
        return out

    def _planning_scene(self, tray=None, obstacles=None, held=None):
        """Put the perceived geometry into the robot's planning scene (used by every clearance check):
        obstacle boxes (+1 cm on top), the tray rim and post handles from the tray tag + CAD, the held object."""
        if not hasattr(self.robot, "set_planning_scene"):
            return False
        boxes, cyls = [], []
        for o in (obstacles or []):
            c = o["centre"] + [0, 0, 0.005]; h = o["half"] + [0.0, 0.0, 0.005]
            boxes.append((c, np.eye(3), h, "clutter"))
        tray = tray if tray is not None else self._last.get("tray")
        if tray is not None and C.TRAY_VARIANT != "flat":
            Rt = tray["R"]; P = tray["pos"]; hx, hy = tray["half_size"]; ox, oy = C.TRAY["outer"]; rh = C.TRAY["rim_h"]
            for sg in (1, -1):
                boxes.append((P + Rt @ [sg * (hx + ox) / 2, 0, rh / 2], Rt, np.array([(ox - hx) / 2, oy, rh / 2]), "rim"))
                boxes.append((P + Rt @ [0, sg * (hy + oy) / 2, rh / 2], Rt, np.array([ox, (oy - hy) / 2, rh / 2]), "rim"))
            H = C.HANDLE; top = H["plinth"] + 2 * H["slot_half"] + H["cap_t"] + H["boss_t"]
            for sg in (1, -1):
                a = np.array([C.HANDLE_X, sg * C.HANDLE_Y, 0.0])
                cyls.append((P + Rt @ (a + [0, 0, top / 2]), Rt, H["post_r"], top / 2, "handle"))
                cyls.append((P + Rt @ (a + [H["cap_c"][0], 0, H["plinth"] + 2 * H["slot_half"] + H["cap_t"] / 2]), Rt,
                             H["cap_r"], H["cap_t"] / 2 + 0.004, "handle"))
                bh = H["plinth"] + np.tan(np.radians(H["ramp_deg"])) * 0.064
                cyls.append((P + Rt @ (a + [H["base_c"][0], sg * H["base_c"][1], bh / 2]), Rt, H["base_r"], bh / 2, "handle"))
        hp = None
        if held is not None and held in self.held:
            off, ax = self.held[held]                      # palm frame (= hand-base axes, origin at the palm site)
            z = ax / np.linalg.norm(ax); x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x)
            hp = (np.array([0.014, 0.0, 0.065]) + off, np.column_stack([x, np.cross(z, x), z]), C.OBJECT["radius"], C.OBJECT["half_h"])
        self.robot.set_planning_scene(boxes, cyls, hp)
        return True

    def _sees(self, point, q):
        """The head camera sees `point` for joint vector q: inside the image and not hidden behind an arm."""
        uv, inside = self.robot.in_view(point, q, margin=50)
        if not inside:
            return False
        from perception import capsule_mask
        cam = self.robot.camera_pose(q)[0]
        ray = cam + np.outer(np.linspace(0.05, 0.9, 40), point - cam)       # stop short of the tag (hand is beside it)
        return not any(capsule_mask(ray, a, b, r * 0.6).any() for a, b, r in self.robot.arm_capsules(q))

    def refine_grasp(self, plan):
        """Look at the object again (from the pregrasp pose, it is in view) and shift the grasp and lift poses by
        how much it is off from where the plan assumed. Returns the corrected GraspPlan."""
        obj = self.detect("can")
        if obj is None or plan.obj_pos is None:
            self._log("refine_grasp", None, dict(seen=False)); return plan
        dlt = obj["pos"] - plan.obj_pos
        new = GraspPlan(plan.pregrasp, Pose(plan.grasp.pos + dlt, plan.grasp.R), Pose(plan.lift.pos + dlt, plan.lift.R),
                        plan.approach_deg, plan.ik_err, obj_pos=obj["pos"], waist_yaw=plan.waist_yaw)
        self._log("refine_grasp", None, dict(seen=True, correction_mm=np.round(dlt * 1000, 1).tolist(),
                                             tilt_deg=round(obj["tilt_deg"], 1)))
        if obj["tilt_deg"] > 15:
            self.fail(f"the can tipped ({obj['tilt_deg']:.0f} deg)")
        return new

    INSPECT_PALM = np.array([0.42, -0.16, 0.93])    # held object in view of the head camera, above the handle posts

    def inspect_held(self, name="can"):
        """Bring the held object in front of the head camera (slowly, above the desk clutter), measure where it sits
        in the hand and how it is tilted, and store that for plan_place (register_held). Returns
        {'seen', 'offset_err_mm' (vs the nominal grasp), 'tilt_deg'}."""
        p, R = self.robot.palm_pose(self.robot.q_des)
        self.move_palm(Pose(np.array([p[0], p[1], self.INSPECT_PALM[2]]), R), duration=1.2)
        # The tag is on the top face. Kept at the grasp orientation, a can that hangs ~25 deg in the hand shows the
        # camera the back of its tag (view angle ~115 deg, never detected). Turn the palm so that the object axis
        # assumed at the grasp points partly towards the camera, then try tilted variants until the tag is seen.
        # The IK also turns the waist, and the head camera turns with it: predict (FK) where the tag lands in the
        # image and at which angle it is seen for every candidate, and try the best predicted views first.
        info = None
        for pos, Rv in self._inspect_plan(R, name)[:4]:
            self.move_palm(Pose(pos, Rv), duration=1.5)
            self.robot.step(0.3)
            info = self.detect(name)
            if info is not None:
                break
        # measured palm (joint encoders), not the commanded one: under the object's weight the wrist sags several
        # degrees, which was put into the in-hand tilt and made the planned correction ~10 deg short
        pp, Rp = self.robot.palm_pose()
        axis_nom = R.T @ np.array([0, 0, 1.0])          # object axis in the palm frame if it sat as planned
        if info is None:
            off = G.offset(C.OBJECT["radius"]); self.held[name] = (off, axis_nom)
            out = dict(seen=False, offset_err_mm=None, tilt_deg=None)
        else:
            off = Rp.T @ (info["pos"] - pp); ax = Rp.T @ info["axis"]; self.held[name] = (off, ax)
            # tilt in the hand (vs the planned grasp), not in the world: the palm is turned for the view
            tilt_hand = np.degrees(np.arccos(np.clip(ax @ axis_nom, -1, 1)))
            out = dict(seen=True, offset_err_mm=round(float(np.linalg.norm(off - G.offset(C.OBJECT["radius"]))) * 1000, 1),
                       tilt_deg=round(float(tilt_hand), 1))
        # back to the grasp orientation: plan_place starts from the current palm orientation
        self.move_palm(Pose(self.INSPECT_PALM, R), duration=1.5)
        self._log("inspect_held", name, out)
        return out

    def _inspect_views(self, R, aim=0.6, tilt_deg=25.0):
        """Palm orientations for reading the held object's top tag at INSPECT_PALM: the object axis (vertical at
        the grasp, palm orientation R) turned `aim` of the way towards the head camera, then that view tilted by
        +-tilt_deg about the horizontal axis across the view and about the view direction's horizontal part."""
        from scipy.spatial.transform import Rotation as Rot
        cam = self.robot.camera_pose()[0] if hasattr(self.robot, "camera_pose") else np.array([0.03, 0.02, 1.27])
        top = self.INSPECT_PALM + [0, 0, 0.06]
        v = (cam - top) / np.linalg.norm(cam - top)
        z = np.array([0, 0, 1.0]); ax = np.cross(z, v); ang = np.arctan2(np.linalg.norm(ax), z @ v)
        ax = ax / max(np.linalg.norm(ax), 1e-9)
        R0 = Rot.from_rotvec(ax * ang * aim).as_matrix() @ R
        h = np.array([v[0], v[1], 0.0]); h /= max(np.linalg.norm(h), 1e-9)
        views = [R0]
        for a in (ax, h):
            for sg in (1, -1):
                views.append(Rot.from_rotvec(a * np.radians(sg * tilt_deg)).as_matrix() @ R0)
        return views

    INSPECT_ALT = ([0.0, 0.0, 0.0], [0.0, 0.05, 0.0], [-0.03, 0.08, 0.02])   # offsets of INSPECT_PALM to try

    def _inspect_plan(self, R, name="can"):
        """(pos, R) candidates for inspect_held, best predicted tag view first. The object is assumed to sit as
        planned at the grasp (axis vertical at palm orientation R); its real tilt (often ~25 deg) is unknown, so
        views are ranked by the predicted angle between tag normal and camera ray among those inside the image."""
        if not hasattr(self.robot, "in_view"):
            return [(self.INSPECT_PALM, Rv) for Rv in self._inspect_views(R)]
        axis_p = R.T @ np.array([0, 0, 1.0])
        top_p = G.offset(C.OBJECT["radius"]) + axis_p * C.OBJECT["half_h"]
        q0 = self.robot.q_des.copy(); out = []
        for d in self.INSPECT_ALT:
            pos = self.INSPECT_PALM + np.array(d)
            for Rv in self._inspect_views(R):
                q, ep, er = self.robot.ik(pos, Rv, q0=q0, iters=200)
                if ep > 0.01:
                    continue
                pp, Rq = self.robot.palm_pose(q)
                tag = pp + Rq @ top_p; n = Rq @ axis_p
                _, inside = self.robot.in_view(tag, q, margin=60)
                if not inside:
                    continue
                cam = self.robot.camera_pose(q)[0]
                ang = np.degrees(np.arccos(np.clip(n @ (cam - tag) / np.linalg.norm(cam - tag), -1, 1)))
                out.append((ang, pos, Rv))
        out.sort(key=lambda o: o[0])
        return [(p_, R_) for _, p_, R_ in out] or [(self.INSPECT_PALM, R)]

    def _path_clear(self, q_from, q_to, need=0.01, n=8, side="right", ignore=()):
        return min(self.robot.clearance(q_from + s_ * (q_to - q_from), side=side, ignore=ignore)
                   for s_ in np.linspace(0, 1, n)) >= need

    # ------------------------------------------------------------------ planning
    def plan_side_grasp(self, obj, approach_deg=None, obstacles=None):
        """Side power grasp for a detected can. approach_deg = horizontal direction the palm moves in
        (0 = straight ahead, 90 = towards the robot's left). None = choose the most reachable in [30, 100]."""
        self._fresh(obj, "the can")
        cands = [approach_deg] if approach_deg is not None else [60, 75, 45, 90, 30, 100]
        scene = self._planning_scene(obstacles=obstacles)
        best = None; blocked = []
        q_now = self.robot.q_des.copy()
        top = obj["pos"] + obj.get("axis", np.array([0, 0, 1.0])) * C.OBJECT["half_h"]
        # The head camera is fixed to the torso and the right arm needs the torso turned left to reach a can beside
        # the tray, so the can usually leaves the image for the last 10 cm. Prefer an approach that still sees it at
        # the pregrasp (refine_grasp() then corrects the grasp); otherwise go blind and check with inspect_held().
        options = []
        # An object right behind the can can block the pregrasp 10 cm back (clutter eval s100 ep 5): if every
        # backoff of an angle collides it is blocked, otherwise the longest clear backoff is used.
        backoffs = [b for b in (G.PREGRASP_BACKOFF, 0.07, 0.05) if b <= G.PREGRASP_BACKOFF]
        for deg in cands:
            a = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
            p, R = G.palm_target(obj["pos"], a, obj["radius"])
            found = False; reach = False
            for bi, bo in enumerate(backoffs):
                pre = p - R[:, 0] * bo
                errs, qs = [], []
                q = q_now
                for tgt in (pre, p, p + [0, 0, 0.10]):
                    q, ep, er = self.robot.ik(tgt, R, q0=q, iters=300)
                    errs.append(ep + 0.05 * er); qs.append(q)
                e = max(errs)
                if e > 0.01:
                    continue
                reach = True
                if scene and not (self._path_clear(q_now, qs[0], 0.01) and min(self.robot.clearance(qq) for qq in qs) >= 0.008):
                    continue
                sees = self._sees(top, qs[0]) if hasattr(self.robot, "in_view") else False
                options.append((not sees, cands.index(deg), bi, e, deg, pre, p, R, qs[0], sees))
                found = True; break
            if reach and not found:
                blocked.append(deg)
        if options:
            _, _, _, e, deg, pre, p, R, qpre, sees = min(options, key=lambda o: (o[0], o[1], o[2]))
            best = GraspPlan(Pose(pre, R, q=qpre if scene else None), Pose(p, R), Pose(p + [0, 0, 0.10], R), float(deg), float(e),
                             obj_pos=np.array(obj["pos"]), waist_yaw=None)
            best.sees_at_pregrasp = bool(sees)
        if best is None:
            self._log("plan_side_grasp", dict(approach_deg=approach_deg), dict(blocked=blocked))
            self.fail(f"no side grasp that is reachable and clear of obstacles (blocked: {blocked})")
        self._log("plan_side_grasp", dict(approach_deg=approach_deg), dict(approach_deg=best.approach_deg, ik_err=best.ik_err,
                                                                          sees_at_pregrasp=getattr(best, "sees_at_pregrasp", None)))
        if best.ik_err > 0.02:
            self.fail(f"can at {np.round(obj['pos'], 3).tolist()} is out of reach (ik err {best.ik_err:.3f} m)")
        return best

    # Score cut of plan_place: ~ IK error at the place pose + IK error 8 cm above it. (A cut of 0.03 once let through
    # place poses 2-3 cm out of reach; the guarded descent then stalled in the air and the object was dropped.
    # The place pose is now checked on its own, PLACE_MAX_EP, with the waist allowed to lean to WAIST_PITCH_MAX.)
    PLACE_MAX_SCORE = 0.02
    PLACE_MAX_EP = 0.006       # IK error allowed at the place pose and 1 cm below it

    PLACE_TIP_MARGIN = 6.0     # deg below the tipping angle atan(radius / half height) at release

    def _safe_place_tilt(self):
        return float(np.degrees(np.arctan2(C.OBJECT["radius"], C.OBJECT["half_h"]))) - self.PLACE_TIP_MARGIN

    def plan_place(self, tray, name="can", spot=None, clearance=-0.003, obstacles=None):
        """Plan placing the held object upright on the tray. spot = (x, y) in world or None for the most reachable
        free point inside the tray (>= 5 cm from its edges). Uses the measured object offset in the palm.
        The lowest point of the (possibly tilted) object bottom is planned 3 mm INTO the tray surface (the arm is
        compliant and stops on contact); release_object() then presses further before opening."""
        self._fresh(tray, "the tray")
        if name not in self.held:
            self.fail(f"plan_place: not holding {name}")
        off, axis_p = self.held[name]
        R0 = self.robot.palm_pose(self.robot.q_des)[1]
        axis = R0 @ axis_p
        # re-orient the palm so the held object stands (more) upright: rotation taking its axis towards +z.
        # Try the full correction first, then smaller fractions if the wrist cannot reach it.
        from scipy.spatial.transform import Rotation as Rot
        v = np.cross(axis, [0, 0, 1.0]); sv = np.linalg.norm(v); ang = np.arctan2(sv, axis[2])
        R_opts = []
        for frac in (1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.0):
            Rc = Rot.from_rotvec(v / sv * ang * frac).as_matrix() if sv > 1e-6 else np.eye(3)
            R_opts.append((frac, Rc @ R0))
        hx, hy = tray["half_size"]; m = 0.03 + C.OBJECT["radius"]
        c, s = np.cos(tray["yaw"]), np.sin(tray["yaw"])
        Rt = np.array([[c, -s], [s, c]])
        if C.PLACE_ZONE is not None:          # tray with handles: object zone between/in front of the posts
            (ux0, ux1), (vy0, vy1) = C.PLACE_ZONE
        else:
            ux0, ux1, vy0, vy1 = -(hx - m), hx - m, -(hy - m), hy - m
        zone_c = Rt @ np.array([(ux0 + ux1) / 2, (vy0 + vy1) / 2]) + tray["pos"][:2]
        if spot is None:
            grid = [Rt @ np.array([u, v]) + tray["pos"][:2] for u in np.linspace(ux0, ux1, 7)
                    for v in np.linspace(vy0, vy1, 7)]
            # keep away from the tag (it must stay visible for the tray pose)
            tag = tray.get("tag_xy")
            if tag is None:
                tag = Rt @ np.array(C.TRAY_TAG_OFFSET) + tray["pos"][:2]
            grid = [g for g in grid if np.linalg.norm(g - tag) > 0.07]
            # and from perceived objects: footprint (radius + 2 cm) outside every obstacle box
            for o in (obstacles or []):
                lo, hi = o["centre"][:2] - o["half"][:2], o["centre"][:2] + o["half"][:2]
                grid = [g for g in grid if np.linalg.norm(g - np.clip(g, lo, hi)) > C.OBJECT["radius"] + 0.02]
            blocked = tray.get("blocked")
            if blocked is not None and len(blocked):         # objects already standing on the tray (depth footprint)
                grid = [g for g in grid if np.min(np.linalg.norm(blocked - g, axis=1)) > C.OBJECT["radius"] + 0.025]
            if not grid:
                self.fail("no free spot on the tray (obstacles)")
        else:
            grid = [np.asarray(spot, float)]
        best = None
        cand = []
        verify = "handles" in tray and self._planning_scene(tray, obstacles, held=name)
        for frac, Rf in R_opts:
            tilt = np.arccos(np.clip((Rf @ axis_p)[2], -1, 1))
            # height of the centre above the lowest bottom-rim point for an object tilted by `tilt`
            h_low = C.OBJECT["half_h"] * np.cos(tilt) + C.OBJECT["radius"] * np.sin(tilt)
            # palm yaw about the vertical may change for placing (rotation about world z keeps the tilt)
            for dyaw in (0, 15, -15, 30, -30, 45):
                cz, sz = np.cos(np.radians(dyaw)), np.sin(np.radians(dyaw))
                R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]]) @ Rf
                for g in grid:
                    obj_c = np.array([g[0], g[1], tray["surface_z"] + h_low + clearance])
                    palm = obj_c - R @ off
                    # chained in execution order (high transit point -> above -> place) so the arm configuration
                    # checked below is the one the motion will actually reach (the IK is redundant with the waist)
                    qt, _, _ = self.robot.ik(palm + [0, 0, 0.16], R, q0=self.robot.q_des, iters=150)
                    q2, ep2, _ = self.robot.ik(palm + [0, 0, 0.08], R, q0=qt, iters=150)
                    q, ep, er = self.robot.ik(palm, R, q0=q2, iters=150)
                    if ep > self.PLACE_MAX_EP:          # the place pose itself must be reached (it used to be
                        ep += 0.05                      # 2-3 cm short, hidden in the summed score)
                    elif ep + ep2 < 0.02:               # and 1 cm lower (press onto the tray on release)
                        _, ep_low, _ = self.robot.ik(palm - [0, 0, 0.01], R, q0=q, iters=100)
                        if ep_low > self.PLACE_MAX_EP:
                            ep += 0.05
                    # prefer reachable spots close to the tray centre, then small palm rotations
                    score = ep + ep2 + 0.002 * np.linalg.norm(g - zone_c) + 0.00002 * abs(dyaw)
                    score += self._handle_clearance_penalty(tray, q) + self._handle_clearance_penalty(tray, q2)
                    if "handles" in tray and hasattr(self.robot, "clearance") and score < 0.05:
                        # geometric check (forearm/hand meshes vs tray, rim and posts); 2.5 cm at the place pose
                        # because release_object() still presses the hand 2 cm down
                        for qq, need in ((q, 0.025), (q2, 0.015)):
                            c = self.robot.clearance(qq)
                            if c < need:
                                score += 0.05 + (need - c)
                    cand.append((score, g, palm, R, frac, float(np.degrees(tilt)), qt, q2, q))
                    if best is None or score < best[0]:
                        best = cand[-1][:6]
                if best[0] < 0.006 and best[4] == frac and not verify:
                    break
            if best[0] < 0.006 and not verify:
                break
        if verify:
            # the arm is redundant (waist + 7 joints): re-check the best candidates on a kinematic dry run of the
            # actual motion (transit 16 cm above -> above -> place), which ends in the configuration really reached
            # The plan carries the checked joint configurations (approach_place() moves there in joint space), so the
            # configuration that is checked is the one that is reached (Cartesian moves of a redundant arm drift).
            best = None; qplan = None
            q_now = self.robot.q_des.copy()
            # An object released with its axis tilted beyond atan(r / half height) falls over (in-hand slip leaves
            # ~15 deg for a 20 cm bottle, ~25 deg for the can, ~38 deg for r 4 cm x 16 cm): first try the candidates
            # whose remaining tilt is below that minus a margin, then the rest (as before).
            safe = self._safe_place_tilt()
            ok_c = sorted([c for c in cand if c[5] <= safe and c[0] <= self.PLACE_MAX_SCORE], key=lambda c: c[0])
            rest = sorted([c for c in cand if not (c[5] <= safe) and c[0] <= self.PLACE_MAX_SCORE], key=lambda c: c[0])
            for c_ in ok_c[:15] + rest[:15]:
                qt, q2, qf = c_[6], c_[7], c_[8]
                worst = min(self.robot.clearance(q_now + s_ * (qt - q_now)) for s_ in np.linspace(0, 1, 11))
                worst = min(worst, min(self.robot.clearance(qt + s_ * (q2 - qt)) for s_ in np.linspace(0, 1, 6)))
                pt = self.robot.palm_pose(qt)[0]
                if getattr(self, "debug_place", False):
                    print("cand", np.round(c_[1], 3), "path_min", round(worst, 4), "final", round(self.robot.clearance(qf), 4))
                if worst >= 0.01 and self.robot.clearance(qf) >= 0.02 and pt[2] > c_[2][2] + 0.12:
                    best, qplan = c_[:6], (qt, q2); break
            if best is None:
                if getattr(self, "debug_place", False):
                    for c_ in sorted(cand, key=lambda c: c[0])[:8]:
                        print("top cand", np.round(c_[1], 3), "score", round(c_[0], 4), "frac", c_[4],
                              "clr place", round(self.robot.clearance(c_[8]), 4), "above", round(self.robot.clearance(c_[7]), 4),
                              "pen", round(self._handle_clearance_penalty(tray, c_[8]), 3))
                self.fail("no place spot on the tray that the hand reaches without touching a handle or the rim")
        score, g, palm, R, frac, tilt_deg = best
        if score > self.PLACE_MAX_SCORE:
            self.fail(f"no reachable place spot on the tray (best ik err {score:.3f})")
        a = R[:, 0]
        plan = PlacePlan(Pose(palm + [0, 0, 0.08], R), Pose(palm, R), Pose(palm - a * 0.08 + [0, 0, 0.02], R), np.asarray(g),
                         transit=Pose(palm + [0, 0, 0.16], R),
                         q_transit=None if not verify else qplan[0], q_above=None if not verify else qplan[1])
        self._log("plan_place", dict(spot=spot), dict(spot=np.round(g, 3).tolist(), upright_correction=frac,

                                                      planned_tilt_deg=round(tilt_deg, 1),
                                                      safe_tilt_deg=round(self._safe_place_tilt(), 1)))
        if tilt_deg > self._safe_place_tilt():
            self.log(f"plan_place: no reachable spot with the object upright enough (planned tilt {tilt_deg:.0f} deg > "
                     f"{self._safe_place_tilt():.0f}): it may fall over when released")
        return plan

    HAND_BODIES = ("right_wrist_yaw_link", "right_hand_base_link", "right_index_proximal_link", "right_pinky_proximal_link")

    def _handle_clearance_penalty(self, tray, q, clear=0.075):
        """Large penalty if the right hand (FK of q, plus where release_object() will move it: 4 cm down, 4 cm towards
        the wrist, 7 cm back) comes within `clear` (horizontal) of a post handle below 4 cm above its top, or over
        the tray rim (the wrist can hook the rim and lift the tray)."""
        if "handles" not in tray or not hasattr(self.robot, "body_positions"):
            return 0.0
        pts = self.robot.body_positions(self.HAND_BODIES, q)
        Rp = self.robot.palm_pose(q)[1]; a, f = Rp[:, 0], Rp[:, 2]
        dn = np.array([0, 0, -0.02])
        sweep = [np.zeros(3), dn, dn - f * 0.04, dn - f * 0.04 - a * 0.035]
        pts = np.array([p + d for p in pts for d in sweep])
        Rt = tray["R"]; top = C.HANDLE["plinth"] + 2 * C.HANDLE["slot_half"] + C.HANDLE["cap_t"] + C.HANDLE["boss_t"] - C.HANDLE_AXIS_H
        hx, hy = tray["half_size"]
        pen = 0.0
        for p in pts:
            loc = Rt.T @ (p - tray["pos"])
            if loc[2] < C.TRAY["rim_h"] + 0.005 and (abs(loc[0]) > hx - 0.01 or abs(loc[1]) > hy - 0.01):
                pen += 0.05
            for sd in ("left", "right"):
                ax = tray["handles"][sd]
                for c in (ax, ax + Rt[:, 0] * C.HANDLE["cap_c"][0]):
                    dh = np.linalg.norm((p - c)[:2])
                    if dh < clear and p[2] < c[2] + top + 0.04:
                        pen += 0.05 + (clear - dh)
        return pen

    # ------------------------------------------------------------------ walking
    def walk(self, dx, dy=0.0):
        """Walk dx metres forward and dy metres to the left (robot frame) with the stock locomotion controller.
        Afterwards every earlier detection is stale: call detect() again. Forward walking is limited so the desk
        front edge stays >= MIN_DESK_CLEAR in front of the pelvis (needs a detect('can') first)."""
        dx, dy = float(np.clip(dx, -MAX_WALK, MAX_WALK)), float(np.clip(dy, -MAX_WALK, MAX_WALK))
        if dx > 0:
            if self.desk_edge is None:
                self.fail("desk edge unknown: detect('can') before walking forward")
            allowed = self.desk_edge - MIN_DESK_CLEAR
            if allowed < 0.01:
                if abs(dy) < 0.01:
                    self.fail(f"cannot walk closer: the desk edge is {self.desk_edge:.2f} m in front of the robot")
                dx = 0.0
            dx = min(dx, max(0.0, allowed))
        if not self.holding:
            self.go_ready()
        if dx > 0 and self.desk_z is not None:
            pz = self.robot.palm_pose(self.robot.q_des)[0][2]
            if pz < self.desk_z + 0.05:
                self.fail("hand is not above the desk height: lift it before walking forward")
        speed = 0.10 if self.holding else 0.15
        self.robot.walk(dx, dy, speed=speed, carry=("object",) if self.holding else ())
        self.epoch += 1
        if self.desk_edge is not None:
            self.desk_edge -= dx                        # dead reckoning until the next detect('can')
        self._log("walk", dict(dx=round(dx, 3), dy=round(dy, 3)), dict(epoch=self.epoch))
        return dx, dy

    def _reachable(self, name, info):
        self._probing = True
        try:
            if name == "can":
                self.plan_side_grasp(info)
            else:
                self.plan_place(info, "can")
            return True
        except TaskFailure:
            return False
        finally:
            self._probing = False

    def _stance_error(self, name, info):
        if name == "can":
            return info["pos"][0] - CAN_STANCE[0], info["pos"][1] - CAN_STANCE[1]
        hx, hy = info["half_size"]; m = 0.06 + C.OBJECT["radius"]
        c, s = np.cos(info["yaw"]), np.sin(info["yaw"])
        corners = [info["pos"][:2] + np.array([[c, -s], [s, c]]) @ np.array([u * (hx - m), v * (hy - m)])
                   for u in (-1, 1) for v in (-1, 1)]
        g = min(corners, key=lambda p: (p[0] - TRAY_STANCE[0]) ** 2 + (p[1] - TRAY_STANCE[1]) ** 2)
        return g[0] - TRAY_STANCE[0], g[1] - TRAY_STANCE[1]

    def approach(self, name="can", tries=3):
        """Make 'can' (to grasp it) or 'tray' (to place the held can) reachable for the right arm, walking only if
        needed. Returns a FRESH detection of that object (use it instead of the old one)."""
        info = None
        stepped_back = False
        for k in range(tries + 1):
            info = self.detect(name)
            if info is None and not stepped_back:       # too close / off to the side: step back to widen the view
                stepped_back = True
                self.log(f"{name} not visible: stepping back 0.10 m to look again")
                self.walk(-0.10, 0.0); continue
            if info is None:
                self.fail(f"{name} not visible")
            if (name == "tray" and not self.held) or self._reachable(name, info):
                if name == "can" or self.held:
                    self._log("approach", name, dict(walked=k > 0)); return info
            dx, dy = self._stance_error(name, info)
            if abs(dx) < 0.02 and abs(dy) < 0.02:
                break
            self.log(f"{name} out of reach at {np.round(info['pos'][:2], 3).tolist()}: walking dx={dx:+.2f} dy={dy:+.2f}")
            self.walk(dx, dy)
        info = self.detect(name)
        if info is None:
            self.fail(f"{name} not visible after walking")
        self._log("approach", name, dict(walked=True)); return info

    # ------------------------------------------------------------------ motion
    def go_ready(self):
        """Raise the right hand in front of the chest (joint-space, clears the desk edge)."""
        R = G.side_grasp_frame((0.5, 0.866))
        q, ep, _ = self.robot.ik(READY_PALM, R, q0=self.robot.home_q, iters=400)
        self.robot.move_joints(q, 1.5); self._log("go_ready", None, None)

    def go_home(self):
        """Back to the ready pose, pull the hand back towards the body (clear of the desk edge), then lower the arm.
        With the handle tray the hand first rises above the posts and moves back in a straight line (a joint-space
        move from above the tray can sweep the hand through a post)."""
        if C.TRAY_VARIANT != "flat":
            p, R = self.robot.palm_pose(self.robot.q_des)
            z = max(p[2], 0.95)
            self.robot.move_palm(np.array([p[0], p[1], z]), R, 0.8, settle=0.1)
            self.robot.move_palm(np.array([READY_PALM[0], READY_PALM[1], z]), R, 1.2, settle=0.1)
        self.go_ready()
        R = G.side_grasp_frame((0.5, 0.866))
        q, ep, _ = self.robot.ik(HOME_VIA_PALM, R, q0=self.robot.q_des, iters=400)
        self.robot.move_joints(q, 1.0)
        self.robot.move_joints(self.robot.home_q, 1.5); self._log("go_home", None, None)

    def move_palm(self, pose, duration=1.5):
        """Straight-line (min-jerk) palm motion to a Pose. Returns True if reached within 1 cm.
        While an object is held the motion is limited to <= 0.25 m/s average."""
        if self.holding:
            dist = float(np.linalg.norm(pose.pos - self.robot.palm_pose(self.robot.q_des)[0]))
            duration = max(duration, dist / self.max_speed_holding)
        if pose.q is not None:          # planner-checked configuration: joint-space move (same arm posture as checked)
            self.robot.move_joints(pose.q, duration); self.robot.step(0.2)
            ep = float(np.linalg.norm(self.robot.palm_pose(self.robot.q_des)[0] - pose.pos))
        else:
            ep, er = self.robot.move_palm(pose.pos, pose.R, duration)
        ok = bool(ep < 0.01)
        self._log("move_palm", dict(pos=np.round(pose.pos, 3).tolist(), duration=duration), dict(ok=ok, err=round(ep, 4)))
        return ok

    def approach_place(self, plan, duration=2.5):
        """Bring the held object above its place spot: high transit point, then 8 cm above the spot.
        Uses the joint configurations checked by plan_place() (clear of handles and rim) when it has them,
        otherwise straight-line palm moves. Returns True when above the spot."""
        if plan.q_transit is not None:
            self.robot.move_joints(plan.q_transit, duration); self.robot.move_joints(plan.q_above, 1.2)
            self.robot.step(0.3)
            ok = bool(np.linalg.norm(self.robot.palm_pose(self.robot.q_des)[0] - plan.above.pos) < 0.01)
        else:
            if plan.transit is not None:
                self.move_palm(plan.transit, duration=1.8)
            ok = self.move_palm(plan.above, duration=1.0)
        drop = float(plan.above.pos[2] - plan.place.pos[2]) if plan.place is not None else 0.08
        up = self._upright_held(drop=drop) if ok else None
        self._log("approach_place", None, dict(ok=ok, upright=up)); return ok

    def _upright_held(self, name="can", iters=3, tol=3.0, drop=0.08):
        """Closed loop 8 cm above the place spot: measure the held object's axis with the camera and turn the palm
        about the object centre until it stands within `tol` deg (or the arm cannot turn further). The planned
        correction alone is ~10 deg off: under the object's weight the wrist sags away from its commanded pose and
        the object keeps slipping in the hand during the transport. Returns the measured tilts (deg)."""
        from scipy.spatial.transform import Rotation as Rot
        hist = []
        for _ in range(iters + 1):
            info = self.detect(name)
            if info is not None:                       # camera: the object's axis as it really is
                ax, c, src = np.asarray(info["axis"], float), np.asarray(info["pos"], float), "cam"
            elif name in self.held:                    # not in view (torso turned / leaning): measured palm + in-hand pose
                off, axis_p = self.held[name]; pm, Ra = self.robot.palm_pose()
                ax, c, src = Ra @ axis_p, pm + Ra @ off, "enc"
            else:
                hist.append(None); break
            tilt = float(np.degrees(np.arccos(np.clip(ax[2] / np.linalg.norm(ax), -1, 1)))); hist.append((src, round(tilt, 1)))
            if tilt <= tol or len(hist) > iters:
                break
            v = np.cross(ax, [0, 0, 1.0]); sv = np.linalg.norm(v)
            if sv < 1e-6:
                break
            p, R = self.robot.palm_pose(self.robot.q_des)
            moved = False
            for frac in (1.0, 0.8, 0.6, 0.4, 0.2):
                Rc = Rot.from_rotvec(v / sv * np.arctan2(sv, ax[2]) * frac).as_matrix()
                p2, R2 = c + Rc @ (p - c), Rc @ R
                q, ep, er = self.robot.ik(p2, R2, q0=self.robot.q_des, iters=200)
                clear = self.robot.clearance(q) if hasattr(self.robot, "clearance") else 1.0
                # the turned palm must still reach the place height (+1 cm press), else lower_until_contact stops short
                _, ep_low, _ = self.robot.ik(p2 - [0, 0, drop + 0.01], R2, q0=q, iters=150)
                if ep < 0.01 and er < 0.05 and clear >= 0.01 and ep_low <= self.PLACE_MAX_EP:
                    self.robot.move_palm(p2, R2, 1.0); self.robot.step(0.3); moved = True; break
            if not moved:
                break
        return hist

    def move_palm_relative(self, dx=0.0, dy=0.0, dz=0.0, duration=1.0):
        """Move the palm by (dx, dy, dz) metres in the world frame, keeping its orientation."""
        p, R = self.robot.palm_pose(self.robot.q_des)
        return self.move_palm(Pose(p + [dx, dy, dz], R), duration)

    def lower_until_contact(self, max_dist=0.12):
        """Lower the palm (and the held object) slowly until it is blocked by a surface, detected from the arm's
        joint encoders (the measured palm lags the command). Returns True on contact."""
        ok, d = self.robot.move_palm_guarded([0, 0, -1.0], max_dist=max_dist)
        self._log("lower_until_contact", dict(max_dist=max_dist), dict(contact=ok, travelled=round(d, 4),
                                                                      stop=getattr(self.robot, "guard_stop", None)))
        return ok

    def set_hand(self, posture, duration=0.7, side="right"):
        """Hand posture: 'open', 'pre_grasp' (thumb opposed, fingers open), 'wrap' (fingers closed around the
        object), 'squeeze' (thumb flexed onto the object), and for the tray handles 'handle_open' (fingers ~30 %
        flexed, thumb up), 'handle_thumb' (thumb wrapped), 'handle_grip' (all closed).
        side = 'right', 'left' or 'both'."""
        if posture not in HAND_POSTURES:
            self.fail(f"unknown hand posture {posture!r}; use release_object() to let go")
        if side not in ("right", "left", "both"):
            self.fail(f"unknown side {side!r}")
        q = HAND_POSTURES[posture]
        self.robot.set_hands(right=q if side in ("right", "both") else None, left=q if side in ("left", "both") else None,
                             duration=duration)
        self._log("set_hand", dict(posture=posture, side=side), None)
        if side == "right":
            self.holding = posture == "squeeze"

    def release_object(self, name="can"):
        """Let go of an object that rests on a surface and back the hand away from it (validated sequence,
        hand lab strategy H + robot tests): press the hand 2 cm down (the supported object slips up in the grip,
        unhooking the thumb) -> thumb flexion open -> fingers open -> hand 2 cm further down (sliding along the
        object) -> palm 1.5 cm off the object -> slide 4 cm towards the wrist so the opposed thumb clears the object
        -> thumb opposition open -> back off 7 cm.
        Swinging the thumb back while it still touches the object lifts and tips it, hence this order."""
        q = list(G.SQUEEZE)
        p, R = self.robot.palm_pose(self.robot.q_des)
        a, f = R[:, 0], R[:, 2]
        p = p - np.array([0, 0, 0.02]); self.robot.move_palm(p, R, 0.5, settle=0.1)
        self.robot.set_hand([q[0], 0.0] + q[2:], 0.4)
        self.robot.set_hand([q[0], 0, 0, 0, 0, 0], 0.6); self.robot.step(0.1)
        if C.TRAY_VARIANT == "flat":   # (handle tray: skipped, the wrist would come down onto the back rim)
            p = p - np.array([0, 0, 0.02]); self.robot.move_palm(p, R, 0.5, settle=0.1)
        p1 = p - a * 0.015; self.robot.move_palm(p1, R, 0.5, settle=0.1)
        p2 = p1 - f * 0.04; self.robot.move_palm(p2, R, 0.7, settle=0.1)
        self.robot.set_hand(G.OPEN, 0.5)
        if C.TRAY_VARIANT == "flat":
            self.robot.move_palm(p2 - a * 0.07, R, 0.9, settle=0.2)
        else:   # tray with handles: backing off sideways can hit a post, so clear the can by 2 cm and go up
            p3 = p2 - a * 0.02; self.robot.move_palm(p3, R, 0.4, settle=0.1)
            self.robot.move_palm(p3 + [0, 0, 0.10], R, 0.9, settle=0.2)
        self.held.pop(name, None); self.holding = False
        self._log("release_object", name, dict(touching=any(self.robot.tactile().values())))

    def wait(self, seconds):
        self.robot.step(seconds)

    # ------------------------------------------------------------------ tray handles (both hands)
    def plan_tray_grasp(self, tray, obstacles=None):
        """Plan gripping both post handles of a detected tray (tray['handles']). Returns a TrayGraspPlan whose
        fields are {'left': Pose, 'right': Pose}: clear -> out -> pre -> grasp. Fails if out of reach."""
        if "handles" not in tray:
            self.fail("this tray has no handles")
        Rt = tray["R"]
        P = {}
        for sd in ("left", "right"):
            p, R = G.handle_palm_target(tray["handles"][sd], Rt, sd)
            n = R[:, 0]
            P[sd] = dict(grasp=Pose(p, R), pre=Pose(p - n * G.HANDLE_PRE_OUT, R), out=Pose(p - n * G.HANDLE_CLEAR_OUT, R),
                         clear=Pose(p - n * G.HANDLE_CLEAR_OUT + [0, 0, G.HANDLE_CLEAR_UP], R))
        worst = 0.0; q = self.robot.q_des
        scene = self._planning_scene(tray, obstacles)
        blocked = []
        for k in ("clear", "out", "pre", "grasp"):
            q, ep, er = self.robot.ik_dual({sd: (P[sd][k].pos, P[sd][k].R) for sd in P}, q0=q, iters=300, waist=True)
            worst = max(worst, max(ep.values()) + 0.05 * max(er.values()))
            if scene:      # the hands must touch the posts and pass over the rim: check the other obstacles only
                for sd in ("left", "right"):
                    if self.robot.clearance(q, side=sd, ignore=("handle", "rim"), with_held=False) < 0.01:
                        blocked.append((sd, k))
        if blocked:
            self._log("plan_tray_grasp", None, dict(blocked=blocked))
            self.fail(f"tray handles blocked by obstacles: {blocked}")
        plan = TrayGraspPlan(*[{sd: P[sd][k] for sd in P} for k in ("clear", "out", "pre", "grasp")], ik_err=float(worst))
        self._log("plan_tray_grasp", None, dict(ik_err=round(worst, 4)))
        if worst > 0.02:
            self.fail(f"tray handles out of reach (ik err {worst:.3f} m)")
        return plan

    def safe_retract(self):
        """End of a real run (not a program call): hands open, both palms straight up to >= 0.95 m (clear of the tray
        rim, the posts and the can), then the two-hand ready pose and the start posture. Only when the tray is NOT
        held: with the tray in the hands the operator has to take it first."""
        if self.holding_tray:
            raise TaskFailure("safe_retract: the tray is in the hands")
        self.set_hand("open", 0.8, side="both")
        tg = {}
        for sd in ("left", "right"):
            p, R = self.robot.palm_pose(self.robot.q_des, sd)
            tg[sd] = (np.array([p[0], p[1], max(p[2], 0.95)]), R)
        self.robot.move_palms(tg, 1.5, waist=True)
        self.go_ready_both()
        self.robot.move_joints(self.robot.home_q, 2.0)
        self._log("safe_retract", None, None)

    def go_ready_both(self):
        """Raise both hands in front of the chest (joint space, clears the desk edge), palms facing each other."""
        R = {sd: G.handle_frame(np.eye(3), sd) for sd in READY_BOTH}
        q, ep, _ = self.robot.ik_dual({sd: (READY_BOTH[sd], R[sd]) for sd in R}, q0=self.robot.home_q, iters=400)
        self.robot.move_joints(q, 2.0); self._log("go_ready_both", None, None)

    def move_palms(self, left=None, right=None, duration=1.5):
        """Synchronous straight-line motion of both palms to Poses. Returns True if both end within 1 cm.
        While the tray is held the motion is limited to <= 0.15 m/s average."""
        tg = {sd: (p.pos, p.R) for sd, p in (("left", left), ("right", right)) if p is not None}
        if self.holding_tray:
            dist = max(np.linalg.norm(tg[sd][0] - self.robot.palm_pose(self.robot.q_des, sd)[0]) for sd in tg)
            duration = max(duration, dist / 0.15)
        ep, er = self.robot.move_palms(tg, duration, waist=True)
        ok = bool(max(ep.values()) < 0.01)
        self._log("move_palms", {sd: np.round(tg[sd][0], 3).tolist() for sd in tg}, dict(ok=ok, err={k: round(v, 4) for k, v in ep.items()}))
        return ok

    def move_palms_relative(self, dx=0.0, dy=0.0, dz=0.0, duration=1.5):
        """Move both palms by the same (dx, dy, dz) in the world frame (e.g. lift the tray), keeping orientations."""
        cur = {sd: self.robot.palm_pose(self.robot.q_des, sd) for sd in ("left", "right")}
        return self.move_palms(**{sd: Pose(cur[sd][0] + [dx, dy, dz], cur[sd][1]) for sd in cur}, duration=duration)

    def grip_handles(self, plan):
        """Validated handle grip (handle/README.md): both hands descend wide outside the posts, come in to 45 mm,
        flex the fingers ~30 %, slide in until the posts are in the palms, close the thumbs, then the fingers.
        Returns handles_grasped()."""
        self.set_hand("open", 0.5, side="both")
        for k, dur in (("clear", 1.8), ("out", 1.0), ("pre", 1.0)):
            p = getattr(plan, k)
            if not self.move_palms(left=p["left"], right=p["right"], duration=dur):
                self._log("grip_handles", k, "not reached"); return False
        self.set_hand("handle_open", 0.5, side="both")
        self.move_palms(left=plan.grasp["left"], right=plan.grasp["right"], duration=1.2)
        self.set_hand("handle_thumb", G.T_HANDLE_THUMB, side="both")
        self.set_hand("handle_grip", G.T_HANDLE_GRIP, side="both")
        self.robot.step(0.3)
        ok = self.handles_grasped()
        if ok:
            # remember where the tray is relative to the hands (kinematic tray estimate while it is carried)
            tray = self.detect("tray")
            if tray is not None:
                F = self._hands_frame(measured=True)
                self._tray_in_hands = (F[1].T @ (tray["pos"] - F[0]), F[1].T @ tray["R"])
            self.holding_tray = True
        self._log("grip_handles", None, dict(ok=ok))
        return ok

    def _hands_frame(self, measured=False):
        """Frame of the two palms (origin midway, y from right to left palm). measured=True uses the joint encoders
        (includes the arms' sag under load), otherwise the commanded joints."""
        q = None if measured else self.robot.q_des
        pl, Rl = self.robot.palm_pose(q, "left"); pr, Rr = self.robot.palm_pose(q, "right")
        y = pl - pr; y /= np.linalg.norm(y); x = Rr[:, 2] - y * np.dot(Rr[:, 2], y); x /= np.linalg.norm(x)
        return (pl + pr) / 2, np.column_stack([x, y, np.cross(x, y)])

    def _tray_from_hands(self, obs):
        c, Rt = self.tray_pose_in_hands()
        src = "hands"
        if C.TAG_OBJECT_ID in obs:
            n = object_from_tag(obs[C.TAG_OBJECT_ID])["axis"]
            x = Rt[:, 0] - n * np.dot(Rt[:, 0], n); x /= np.linalg.norm(x)
            Rt = np.column_stack([x, np.cross(n, x), n]); src = "hands+can_axis"
        info = dict(pos=c, yaw=float(np.arctan2(Rt[1, 0], Rt[0, 0])), R=Rt, normal=Rt[:, 2].copy(),
                    tilt_deg=float(np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))),
                    half_size=np.array(C.TRAY["half"][:2]), surface_z=float(c[2]), source=src,
                    handles={sd: c + Rt @ np.array([C.HANDLE_X, sg * C.HANDLE_Y, C.HANDLE_AXIS_H]) for sd, sg in (("left", 1), ("right", -1))})
        self._log("detect", "tray", _jsonable({k: v for k, v in info.items() if k != "R"}))
        self._last["tray"] = info
        return info

    def handles_grasped(self):
        """True if, on both hands, the thumb and at least two other fingers touch (tactile)."""
        res = {}
        for sd in ("left", "right"):
            t = self.robot.tactile(sd)
            res[sd] = bool(t["thumb"] and sum(t[f] for f in ("index", "middle", "ring", "pinky")) >= 2)
        ok = all(res.values()); self._log("handles_grasped", None, res); return ok

    def tray_pose_in_hands(self):
        """Tray centre and rotation estimated from the measured arm joints (valid after grip_handles)."""
        if self._tray_in_hands is None:
            self.fail("tray pose in the hands unknown: call grip_handles() first")
        c, F = self._hands_frame(measured=True)
        return c + F @ self._tray_in_hands[0], F @ self._tray_in_hands[1]

    def lift_tray(self, height=0.04, duration=1.5):
        """Lift the gripped tray straight up by `height` metres, closed loop on the head camera: the tray pivots
        forward in the grip (its centre of mass is in front of the posts) and the loaded arms sag, so after each
        step the hands are rotated together to level the tray and the missing height is commanded again.
        Returns True if the tray came up by >= half the height and both hands still grip."""
        if not self.holding_tray:
            self.fail("lift_tray: the handles are not gripped")
        before = self.detect("tray")
        self.move_palms_relative(dz=height, duration=duration); self.robot.step(0.5)
        cmd, rose, tilt = height, None, None
        for _ in range(4):
            after = self.detect("tray")
            if before is None or after is None:
                break
            rose, tilt = float(after["pos"][2] - before["pos"][2]), after["tilt_deg"]
            if tilt > 2.0:
                self._rotate_hands_to_level(after["normal"])
                after = self.detect("tray")
                if after is None:
                    break
                rose, tilt = float(after["pos"][2] - before["pos"][2]), after["tilt_deg"]
            if rose > 0.8 * height or cmd >= 2.5 * height:
                break
            extra = height - rose; cmd += extra
            self.move_palms_relative(dz=extra, duration=1.0); self.robot.step(0.5)
        ok = self.handles_grasped() and (rose is None or rose > 0.5 * height)
        self._log("lift_tray", dict(height=height), dict(ok=ok, rose=None if rose is None else round(rose, 4),
                                                         commanded=round(cmd, 4), tilt=None if tilt is None else round(tilt, 2)))
        return ok

    def _rotate_hands_to_level(self, normal, max_deg=15.0):
        """Rotate both palms together (about their midpoint) by the rotation that takes the measured tray normal to
        vertical."""
        from scipy.spatial.transform import Rotation as Rot
        v = np.cross(normal, [0, 0, 1.0]); sv = np.linalg.norm(v)
        if sv < 1e-4:
            return
        ang = min(np.arcsin(min(1.0, sv)), np.radians(max_deg))
        Rc = Rot.from_rotvec(v / sv * ang).as_matrix()
        c, _ = self._hands_frame()
        tg = {}
        for sd in ("left", "right"):
            p, R = self.robot.palm_pose(self.robot.q_des, sd)
            tg[sd] = Pose(c + Rc @ (p - c), Rc @ R)
        self.move_palms(left=tg["left"], right=tg["right"], duration=1.0); self.robot.step(0.5)

    def level_tray(self, iters=2):
        """Rotate both hands together so the tray (camera: tag normal) is level. Returns the remaining tilt in
        degrees (None if the tray tag is not visible)."""
        tilt = None
        for _ in range(iters):
            tray = self.detect("tray")
            if tray is None:
                break
            tilt = tray["tilt_deg"]
            if tilt < 1.0:
                break
            self._rotate_hands_to_level(tray["normal"])
        after = self.detect("tray")
        rem = None if after is None else float(after["tilt_deg"])
        self._log("level_tray", None, dict(before=tilt, after=None if rem is None else round(rem, 2)))
        return rem

    def carry_tray_target(self):
        """Tray-centre position of the SteadyTray walking policy's carry pose (world)."""
        pz = self.robot.body_pose("pelvis")[0][2] if hasattr(self.robot, "body_pose") else 0.784
        return np.array([G.CARRY_TRAY_IN_PELVIS[0], G.CARRY_TRAY_IN_PELVIS[1], pz + G.CARRY_TRAY_IN_PELVIS[2]])

    def move_tray_to(self, pos, duration=2.5):
        """Translate the gripped tray so its centre reaches `pos` (world), keeping the hand orientations.
        Uses the kinematic tray estimate (arm joints), so it does not need the camera."""
        # closed loop on the measured joints: the loaded arms sag, so re-command the remaining offset
        for it in range(4):
            c, _ = self.tray_pose_in_hands()
            d = np.asarray(pos, float) - c
            if np.linalg.norm(d) < 0.01:
                break
            self.move_palms_relative(*d, duration=duration if it == 0 else 1.0); self.robot.step(0.5)
        c, _ = self.tray_pose_in_hands()
        ok = bool(np.linalg.norm(np.asarray(pos, float) - c) < 0.015)
        self._log("move_tray_to", dict(pos=np.round(pos, 3).tolist()), dict(ok=ok))
        return ok

    # ------------------------------------------------------------------ sensing
    def tactile(self):
        """Revo2 Touch contact per finger: {'thumb','index','middle','ring','pinky','palm': bool}."""
        t = self.robot.tactile(); self._log("tactile", None, t); return t

    def is_grasped(self):
        """True if the thumb and at least two other fingers are in contact (tactile)."""
        t = self.robot.tactile()
        ok = bool(t["thumb"] and sum(t[f] for f in ("index", "middle", "ring", "pinky")) >= 2)
        self._log("is_grasped", None, ok); return ok

    def register_held(self, name="can"):
        """Measure where the held object sits in the hand (head camera on its top tag); falls back to the
        nominal grasp offset if the tag is not visible. Needed by plan_place."""
        info = self.detect(name)
        p, R = self.robot.palm_pose(self.robot.q_des)
        if info is not None and info["tilt_deg"] < 40:
            off = R.T @ (info["pos"] - p); ax = R.T @ info["axis"]; src = "vision"
        else:
            off = G.offset(C.OBJECT["radius"]); ax = R.T @ np.array([0, 0, 1.0]); src = "nominal"
        self.held[name] = (off, ax)
        self._log("register_held", name, dict(offset=np.round(off, 4).tolist(), source=src,
                                              tilt_deg=None if info is None else round(info["tilt_deg"], 1)))
        return off

    def release_held(self, name="can"):
        self.held.pop(name, None)

    def on_tray(self, name="can", tray=None):
        """Vision check: the object is upright and its centre is inside the tray footprint."""
        if tray is not None and tray.get("_epoch", self.epoch) != self.epoch:
            tray = None                                     # stale after walking: look again
        tray = tray or self.detect("tray")
        obj = self.detect(name)
        if obj is None or tray is None:
            self._log("on_tray", name, None); return False
        c, s = np.cos(-tray["yaw"]), np.sin(-tray["yaw"])
        loc = np.array([[c, -s], [s, c]]) @ (obj["pos"][:2] - tray["pos"][:2])
        inside = bool(abs(loc[0]) < tray["half_size"][0] and abs(loc[1]) < tray["half_size"][1])
        upright = bool(obj["tilt_deg"] < 10)
        # tray pose from the arm joints (carried, tag not visible) is less exact in height than the tag
        tol = 0.02 if tray.get("source", "tag") == "tag" else 0.035
        on_surface = bool(abs(obj["pos"][2] - C.OBJECT["half_h"] - tray["surface_z"]) < tol)
        ok = inside and upright and on_surface
        self._log("on_tray", name, dict(ok=ok, inside=inside, upright=upright, on_surface=on_surface)); return ok

    # ------------------------------------------------------------------ namespace for the program
    def namespace(self):
        fns = ["detect", "detect_obstacles", "plan_side_grasp", "plan_place", "go_ready", "go_home", "move_palm", "move_palm_relative",
               "set_hand", "release_object", "lower_until_contact", "approach_place", "refine_grasp", "inspect_held", "wait", "tactile", "is_grasped", "register_held", "release_held", "on_tray", "log", "fail",
               "plan_tray_grasp", "go_ready_both", "move_palms", "move_palms_relative", "grip_handles", "handles_grasped",
               "tray_pose_in_hands", "lift_tray", "level_tray", "carry_tray_target", "move_tray_to", "walk", "approach"]
        ns = {f: getattr(self, f) for f in fns}
        ns.update(np=np, Pose=Pose)
        return ns
