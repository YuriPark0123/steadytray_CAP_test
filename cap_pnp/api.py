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
from perception import TagDetector, object_from_tag, tray_from_tag, measure_object

HAND_POSTURES = {"open": G.OPEN, "pre_grasp": G.PRE, "wrap": G.WRAP, "squeeze": G.SQUEEZE}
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


@dataclass
class Pose:
    pos: np.ndarray
    R: np.ndarray

    def __repr__(self):
        return f"Pose(pos={np.round(self.pos, 3).tolist()})"


@dataclass
class GraspPlan:
    pregrasp: Pose
    grasp: Pose
    lift: Pose
    approach_deg: float
    ik_err: float


@dataclass
class PlacePlan:
    above: Pose
    place: Pose
    retreat: Pose
    spot: np.ndarray


@dataclass
class RobotAPI:
    robot: object
    trace: list = field(default_factory=list)
    held: dict = field(default_factory=dict)       # name -> (object centre, object axis) in the palm frame (measured)
    _det: TagDetector = field(default_factory=TagDetector)
    holding: bool = False                           # True between set_hand('squeeze') and release_object()
    max_speed_holding: float = 0.25                 # m/s palm speed limit while carrying an object
    det_noise: float = 0.0                          # simulation robustness tests only: extra position noise (m, std)
    rng: object = None
    epoch: int = 0                                  # +1 after every walk(): older detections are stale
    desk_edge: object = None                        # x of the desk front edge (robot frame), from depth
    desk_z: object = None
    _probing: bool = False
    _size_locked: bool = False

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
    def _observe(self):
        frame = self.robot.camera_frame()
        if getattr(self, "level_desk", False):
            from perception import pitch_correction, apply_pitch
            if not hasattr(self, "_pitch"):
                tags = self._det.detect(frame)
                if C.TAG_OBJECT_ID not in tags:
                    return tags, frame
                if self.holding or self.held:
                    self.fail("cannot calibrate while holding")
                angles = []
                for i in range(3):
                    if i:
                        frame = self.robot.camera_frame()
                        tags = self._det.detect(frame)
                    if C.TAG_OBJECT_ID not in tags:
                        self.fail("lost can during mount calibration")
                    a = pitch_correction(frame, tags[C.TAG_OBJECT_ID], 2*C.OBJECT["half_h"])
                    if a is None or not abs(a) <= np.deg2rad(2.0):
                        self.fail("verify level desk, can height and camera mount")
                    angles.append(a)
                if np.ptp(angles) > np.deg2rad(.25):
                    self.fail("unstable mount correction")
                self._pitch = float(np.median(angles))
                self._log("level_desk", None, dict(correction_deg=np.degrees(self._pitch)))
            frame = apply_pitch(frame, self._pitch)
        return self._det.detect(frame), frame

    def detect(self, name):
        """Detect 'can' or 'tray' with the head camera. Returns a dict or None if not visible.
        can : {'pos': centre xyz, 'top': top-face centre, 'radius', 'height', 'tilt_deg'}
        tray: {'pos': top-surface centre xyz, 'yaw', 'half_size': (hx, hy), 'surface_z'}"""
        obs, frame = self._observe()
        tid = NAMES[name]
        if tid not in obs:
            self._log("detect", name, None); return None
        if name == "can":
            info = object_from_tag(obs[tid])
            # real camera: measure the object's size from depth while it stands free (not in the hand)
            if frame.depth is not None and not self.holding and not self._size_locked and info["tilt_deg"] < 15:
                # An unsuccessful size measurement cannot validate a previous desk edge.
                self.desk_edge, self.desk_z = None, None
                m = measure_object(frame, obs[tid])
                if m is not None:
                    C.OBJECT["radius"], C.OBJECT["half_h"] = m["radius"], m["height"] / 2
                    info = object_from_tag(obs[tid]); info["measured"] = True
                    if m["edge_x"] is not None:
                        # edge not visible = the desk runs under the camera's view: treat as too close to walk on
                        self.desk_edge = m["edge_x"] if m["edge_visible"] else min(m["edge_x"], MIN_DESK_CLEAR)
                    self.desk_z = float(info["pos"][2] - C.OBJECT["half_h"])
            elif not self.holding and frame.depth is None and hasattr(self.robot, "desk_edge_x"):     # simulation
                self.desk_edge = self.robot.desk_edge_x(); self.desk_z = float(info["pos"][2] - C.OBJECT["half_h"])
        else:
            excl = None
            if frame.depth is not None:                      # ignore the hand (and a held object) above the tray
                excl = (self.robot.palm_pose(self.robot.q_des)[0], 0.15)
            info = tray_from_tag(obs[tid], frame, exclude=excl)
            if info.get("measured"):                         # median of 3 to 5 frames when available
                more = [info]
                for _ in range(4):
                    o2, f2 = self._observe()
                    if tid in o2:
                        i2 = tray_from_tag(o2[tid], f2, exclude=excl)
                        if i2.get("measured") and abs(np.angle(np.exp(1j * (i2["yaw"] - info["yaw"])))) < 0.3:
                            more.append(i2)
                            if len(more) == 3 and not any(m["cut_by_image_edge"] for m in more):
                                # Keep the longer window for unstable or partial observations.
                                if (np.max(np.ptp([m["pos"] for m in more], axis=0)) < .003
                                        and np.max(np.ptp([m["half_size"] for m in more], axis=0)) < .003
                                        and np.ptp([m["yaw"] for m in more]) < .015):
                                    break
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
                info["yaw"] += self.rng.normal(0, np.radians(2.0)); info["surface_z"] = info["pos"][2]
        self._log("detect", name, {k: (len(v) if k == "blocked" else np.round(v, 4).tolist()) if isinstance(v, np.ndarray)
                                   else v for k, v in info.items()})
        return info

    # ------------------------------------------------------------------ planning
    def refresh_grasp(self, can, plan):
        """Refresh before the hand occludes the top tag. Preserve can dimensions."""
        self._fresh(can, "the can")
        if self.holding or any(self.robot.tactile().values()):
            self.fail("unexpected contact before final approach")
        self._size_locked = True
        try:
            for _ in range(2):
                latest = self.detect("can")
                if latest is not None:
                    break
        finally:
            self._size_locked = False
        if latest is None or not latest["tilt_deg"] <= 15:
            self.fail("cannot confirm upright can before reaching")
        delta = latest["pos"] - can["pos"]
        distance = float(np.linalg.norm(delta))
        if not distance <= .025:
            self.fail("can moved outside local correction range")
        self._log("refresh_grasp", None, dict(change_mm=round(distance*1000, 2)))
        if distance < .003:
            return plan
        check = self.plan_side_grasp(latest, approach_deg=plan.approach_deg)
        if check.ik_err >= .01:
            self.fail("corrected grasp out of reach")
        return check

    def plan_side_grasp(self, obj, approach_deg=None):
        """Side power grasp for a detected can. approach_deg = horizontal direction the palm moves in
        (0 = straight ahead, 90 = towards the robot's left). None = choose the most reachable in [30, 100]."""
        self._fresh(obj, "the can")
        cands = [approach_deg] if approach_deg is not None else [60, 45, 75, 30, 90, 100]
        best = None
        for deg in cands:
            a = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
            p, R = G.palm_target(obj["pos"], a, obj["radius"])
            pre = p - R[:, 0] * G.PREGRASP_BACKOFF
            errs = []
            q = self.robot.q_des
            for tgt in (pre, p, p + [0, 0, 0.10]):
                q, ep, er = self.robot.ik(tgt, R, q0=q, iters=300)
                errs.append(ep + 0.05 * er)
            e = max(errs)
            if best is None or e < best.ik_err:
                best = GraspPlan(Pose(pre, R), Pose(p, R), Pose(p + [0, 0, 0.10], R), float(deg), float(e))
            if e < 0.005:
                break
        self._log("plan_side_grasp", dict(approach_deg=approach_deg), dict(approach_deg=best.approach_deg, ik_err=best.ik_err))
        if best.ik_err > 0.02:
            self.fail(f"can at {np.round(obj['pos'], 3).tolist()} is out of reach (ik err {best.ik_err:.3f} m)")
        return best

    def plan_place(self, tray, name="can", spot=None, clearance=-0.003):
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
        for frac in (1.0, 0.75, 0.5, 0.25, 0.0):
            Rc = Rot.from_rotvec(v / sv * ang * frac).as_matrix() if sv > 1e-6 else np.eye(3)
            R_opts.append((frac, Rc @ R0))
        hx, hy = tray["half_size"]; m = 0.03 + C.OBJECT["radius"]
        c, s = np.cos(tray["yaw"]), np.sin(tray["yaw"])
        Rt = np.array([[c, -s], [s, c]])
        if spot is None:
            grid = [Rt @ np.array([u, v]) + tray["pos"][:2] for u in np.linspace(-(hx - m), hx - m, 5)
                    for v in np.linspace(-(hy - m), hy - m, 7)]
            # keep away from the tag (it must stay visible for the tray pose)
            tag = tray.get("tag_xy")
            if tag is None:
                tag = Rt @ np.array(C.TRAY_TAG_OFFSET) + tray["pos"][:2]
            grid = [g for g in grid if np.linalg.norm(g - tag) > 0.07]
            blocked = tray.get("blocked")
            if blocked is not None and len(blocked):         # objects already standing on the tray (depth)
                grid = [g for g in grid if np.min(np.linalg.norm(blocked - g, axis=1)) > C.OBJECT["radius"] + 0.025]
            if not grid:
                self.fail("no free spot on the tray")
            # Try the inner area on the right first. The object can settle towards
            # the robot during release, especially with a partially hidden top tag.
            target = tray["pos"][:2] + Rt @ np.array([-.025, -.08])
            grid.sort(key=lambda g: np.linalg.norm(g - target))
        else:
            grid = [np.asarray(spot, float)]
        best = None
        for frac, Rf in R_opts:
            tilt = np.arccos(np.clip((Rf @ axis_p)[2], -1, 1))
            # height of the centre above the lowest bottom-rim point for an object tilted by `tilt`
            h_low = C.OBJECT["half_h"] * np.cos(tilt) + C.OBJECT["radius"] * np.sin(tilt)
            # palm yaw about the vertical may change for placing (rotation about world z keeps the tilt)
            for g in grid:
                for dyaw in (0, 15, -15, 30, -30):
                    cz, sz = np.cos(np.radians(dyaw)), np.sin(np.radians(dyaw))
                    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]]) @ Rf
                    obj_c = np.array([g[0], g[1], tray["surface_z"] + h_low + clearance])
                    palm = obj_c - R @ off
                    q, ep, er = self.robot.ik(palm, R, q0=self.robot.q_des, iters=200)
                    q2, ep2, _ = self.robot.ik(palm + [0, 0, 0.08], R, q0=q, iters=200)
                    # prefer reachable spots close to the tray centre, then small palm rotations
                    score = ep + ep2 + 0.002 * np.linalg.norm(g - tray["pos"][:2]) + 0.00002 * abs(dyaw)
                    if best is None or score < best[0]:
                        best = (score, g, palm, R, frac, float(np.degrees(tilt)))
                    if score < .006:
                        break
                if best[0] < 0.006 and best[4] == frac:
                    break
            if best[0] < 0.006:
                break
        score, g, palm, R, frac, tilt_deg = best
        if score > 0.02:
            self.fail(f"no reachable place spot on the tray (best ik err {score:.3f})")
        a = R[:, 0]
        plan = PlacePlan(Pose(palm + [0, 0, 0.08], R), Pose(palm, R), Pose(palm - a * 0.08 + [0, 0, 0.02], R), np.asarray(g))
        self._log("plan_place", dict(spot=spot), dict(spot=np.round(g, 3).tolist(), upright_correction=frac,
                                                      planned_tilt_deg=round(tilt_deg, 1)))
        return plan

    # ------------------------------------------------------------------ walking
    def walk(self, dx, dy=0.0):
        """Walk dx metres forward and dy metres to the left (robot frame) with the stock locomotion controller.
        Afterwards every earlier detection is stale: call detect() again. Forward walking is limited so the desk
        front edge stays >= MIN_DESK_CLEAR in front of the pelvis (needs a detect('can') first)."""
        if not np.isfinite([dx, dy]).all():
            self.fail("invalid walk request")
        dx, dy = float(np.clip(dx, -MAX_WALK, MAX_WALK)), float(np.clip(dy, -MAX_WALK, MAX_WALK))
        if hasattr(self.robot, "allow_walk"):
            if not self.robot.allow_walk:
                self.fail("base motion disabled")
            scale = min(1., .12 / max(1e-6, np.hypot(dx, dy)))
            dx, dy = dx*scale, dy*scale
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
        if hasattr(self.robot, "allow_walk"):
            if self.holding and not self.is_grasped():
                self.fail("lost grasp before walking")
            if not self.holding and any(self.robot.tactile().values()):
                self.fail("unexpected contact before walking")
        self.robot.walk(dx, dy, speed=speed, carry=("object",) if self.holding else ())
        self.epoch += 1
        if self.desk_edge is not None:
            self.desk_edge -= dx                        # dead reckoning until the next detect('can')
        self._log("walk", dict(dx=round(dx, 3), dy=round(dy, 3)), dict(epoch=self.epoch))
        if hasattr(self.robot, "allow_walk") and self.holding and not self.is_grasped():
            self.fail("lost grasp during walk")
        return dx, dy

    def _probe_plan(self, name, info):
        previous, self._probing = self._probing, True
        try:
            return self.plan_side_grasp(info) if name == "can" else self.plan_place(info, "can")
        except TaskFailure:
            return None
        finally:
            self._probing = previous

    def _reachable(self, name, info):
        return self._probe_plan(name, info) is not None

    def _stance_error(self, name, info):
        if name == "can":
            return info["pos"][0] - CAN_STANCE[0], info["pos"][1] - CAN_STANCE[1]
        hx, hy = info["half_size"]; m = 0.06 + C.OBJECT["radius"]
        c, s = np.cos(info["yaw"]), np.sin(info["yaw"])
        corners = [info["pos"][:2] + np.array([[c, -s], [s, c]]) @ np.array([u * (hx - m), v * (hy - m)])
                   for u in (-1, 1) for v in (-1, 1)]
        g = min(corners, key=lambda p: (p[0] - TRAY_STANCE[0]) ** 2 + (p[1] - TRAY_STANCE[1]) ** 2)
        return g[0] - TRAY_STANCE[0], g[1] - TRAY_STANCE[1]

    def approach(self, name="can", tries=3, *, with_plan=False):
        """Make 'can' (to grasp it) or 'tray' (to place the held can) reachable for the right arm, walking only if
        needed. Optionally return the IK plan from that exact observation to avoid a second solve."""
        for k in range(tries + 1):
            info = self.detect(name)
            if info is None:
                # A single dropped frame must not trigger a blind base command.
                self.robot.step(.06)
                info = self.detect(name)
            if info is None and hasattr(self.robot, "look_for_tags") and not getattr(self.robot, "dry_run", True):
                # do not give up on one view: turn the waist (yaw only) to find the tag, then look again
                try:
                    tid = 0 if name == "can" else 1
                    self._log("search_view", name, dict(waist_offset_deg=self.robot.look_for_tags(ids=(tid,))))
                    self.go_ready()
                    info = self.detect(name)
                except RuntimeError as e:
                    self._log("search_view", name, str(e)[:200])
            if info is None and name == "can" and getattr(self, "search_walk", False):
                from field_pick import recover_view
                info = recover_view(self)
            if info is None:
                self.fail(f"{name} not visible after stationary recheck")
            if not np.isfinite(info["pos"]).all() or (name == "can" and not 0 <= info["tilt_deg"] <= 15):
                self.fail("invalid pose for approach")
            if name == "tray" and not self.held and not with_plan:
                return info
            plan = self._probe_plan(name, info)
            if plan is not None:
                self._log("approach", name, dict(walked=k > 0))
                return (info, plan) if with_plan else info
            if k == tries:
                break
            dx, dy = self._stance_error(name, info)
            if abs(dx) < 0.02 and abs(dy) < 0.02:
                break
            self.log(f"{name} out of reach at {np.round(info['pos'][:2], 3).tolist()}: walking dx={dx:+.2f} dy={dy:+.2f}")
            self.walk(dx, dy)
        self.fail(f"{name} out of reach after bounded approach")

    # ------------------------------------------------------------------ motion
    def _shifted(self, p, R):
        """Fixed arm waypoints were tuned for the stock palm site; keep the same arm posture when the palm site
        is moved along the fingers (scene_real.xml)."""
        return np.asarray(p) + R[:, 2] * getattr(self.robot, "palm_shift", 0.0)

    def go_ready(self):
        """Raise the right hand in front of the chest (joint-space, clears the desk edge)."""
        R = G.side_grasp_frame((0.5, 0.866))
        q, ep, _ = self.robot.ik(self._shifted(READY_PALM, R), R, q0=self.robot.home_q, iters=400)
        self.robot.move_joints(q, 1.5); self._log("go_ready", None, None)

    def go_home(self):
        """Back to the ready pose, pull the hand back towards the body (clear of the desk edge), then lower the arm."""
        self.go_ready()
        R = G.side_grasp_frame((0.5, 0.866))
        q, ep, _ = self.robot.ik(self._shifted(HOME_VIA_PALM, R), R, q0=self.robot.q_des, iters=400)
        self.robot.move_joints(q, 1.0)
        self.robot.move_joints(self.robot.home_q, 1.5); self._log("go_home", None, None)

    def move_palm(self, pose, duration=1.5, *, guard=None):
        """Straight-line (min-jerk) palm motion to a Pose. Returns True if reached within 1 cm.
        While an object is held the motion is limited to <= 0.25 m/s average."""
        if self.holding:
            dist = float(np.linalg.norm(pose.pos - self.robot.palm_pose(self.robot.q_des)[0]))
            duration = max(duration, dist / self.max_speed_holding)
        ep, er = self.robot.move_palm(pose.pos, pose.R, duration, **({"guard": guard} if guard else {}))
        ok = bool(ep < float(__import__("os").environ.get("CAP_POSE_TOL", "0.01")))
        out = dict(ok=ok, err=round(ep, 4))
        if getattr(self.robot, "last_palm_err", None) is not None:
            out["err_xyz_mm"] = np.round(np.asarray(self.robot.last_palm_err) * 1000, 1).tolist()
        self._log("move_palm", dict(pos=np.round(pose.pos, 3).tolist(), duration=duration), out)
        return ok

    def move_palm_relative(self, dx=0.0, dy=0.0, dz=0.0, duration=1.0):
        """Move the palm by (dx, dy, dz) metres in the world frame, keeping its orientation."""
        p, R = self.robot.palm_pose(self.robot.q_des)
        return self.move_palm(Pose(p + [dx, dy, dz], R), duration)

    def lower_until_contact(self, max_dist=0.12):
        """Lower the palm (and the held object) slowly until it is blocked by a surface, detected from the arm's
        joint encoders (the measured palm lags the command). Returns True on contact."""
        ok, d = self.robot.move_palm_guarded([0, 0, -1.0], max_dist=max_dist)
        self._log("lower_until_contact", dict(max_dist=max_dist), dict(contact=ok, travelled=round(d, 4)))
        return ok

    def set_hand(self, posture, duration=0.7):
        """Hand posture: 'open', 'pre_grasp' (thumb opposed, fingers open), 'wrap' (fingers closed around the
        object), 'squeeze' (thumb flexed onto the object)."""
        if posture not in HAND_POSTURES:
            self.fail(f"unknown hand posture {posture!r}; use release_object() to let go")
        self.robot.set_hand(HAND_POSTURES[posture], duration); self._log("set_hand", posture, None)
        self.holding = posture == "squeeze"

    def release_object(self, name="can"):
        """Release after support contact (MuJoCo tests). Press the hand 5 mm down (the supported object slips up in the grip,
        unhooking the thumb) -> thumb flexion open -> fingers open -> hand 2 cm further down (sliding along the
        object) -> palm 1.5 cm off the object -> slide 4 cm towards the wrist so the opposed thumb clears the object
        -> thumb opposition open -> back off 7 cm.
        Swinging the thumb back while it still touches the object lifts and tips it, hence this order."""
        q = list(getattr(self.robot, "hand_des", G.SQUEEZE))
        p, R = self.robot.palm_pose(self.robot.q_des)
        a, f = R[:, 0], R[:, 2]
        p = p - np.array([0, 0, 0.005]); self.robot.move_palm(p, R, 0.5, settle=0.1)
        self.robot.set_hand([q[0], 0.0] + q[2:], 0.4)
        self.robot.set_hand([q[0], 0, 0, 0, 0, 0], 0.6); self.robot.step(0.1)
        p = p - np.array([0, 0, 0.02]); self.robot.move_palm(p, R, 0.5, settle=0.1)
        p1 = p - a * 0.015; self.robot.move_palm(p1, R, 0.5, settle=0.1)
        p2 = p1 - f * 0.04; self.robot.move_palm(p2, R, 0.7, settle=0.1)
        self.robot.set_hand(G.OPEN, 0.5)
        self.robot.move_palm(p2 - a * 0.07, R, 0.9, settle=0.2)
        self.held.pop(name, None); self.holding = False
        self._log("release_object", name, dict(touching=any(self.robot.tactile().values())))

    def wait(self, seconds):
        self.robot.step(seconds)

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
        return self._register_from_detection(name, self.detect(name))

    def _register_from_detection(self, name, info):
        p, R = self.robot.palm_pose(None if hasattr(self.robot, "hand") else self.robot.q_des)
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
        # A tray rim or the desk below it must not redefine the known can size.
        self._size_locked = True
        try:
            obj = self.detect(name)
        finally:
            self._size_locked = False
        if obj is None or tray is None:
            self._log("on_tray", name, None); return False
        c, s = np.cos(-tray["yaw"]), np.sin(-tray["yaw"])
        loc = np.array([[c, -s], [s, c]]) @ (obj["pos"][:2] - tray["pos"][:2])
        inside = bool(np.all(np.abs(loc) + C.OBJECT["radius"] < tray["half_size"]))
        upright = bool(obj["tilt_deg"] < 10)
        on_surface = bool(abs(obj["pos"][2] - C.OBJECT["half_h"] - tray["surface_z"]) < 0.02)
        ok = inside and upright and on_surface
        self._log("on_tray", name, dict(ok=ok, inside=inside, upright=upright, on_surface=on_surface)); return ok

    # ------------------------------------------------------------------ namespace for the program
    def guarded_pick(self):
        from field_pick import guarded_pick
        return guarded_pick(self)

    def namespace(self):
        fns = ["guarded_pick", "detect", "refresh_grasp", "plan_side_grasp", "plan_place", "go_ready", "go_home", "move_palm", "move_palm_relative",
               "set_hand", "release_object", "lower_until_contact", "wait", "tactile", "is_grasped", "register_held", "release_held", "on_tray", "log", "fail",
               "walk", "approach"]
        ns = {f: getattr(self, f) for f in fns}
        ns.update(np=np, Pose=Pose)
        return ns
