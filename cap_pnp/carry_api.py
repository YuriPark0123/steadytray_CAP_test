"""CaP API for the full chain: RobotAPI plus feedback-controlled picking and tray handling.

    pick_can()        grasp, adjust or retry, then verify the lift
    align_to_tray()   walk (stock locomotion) until the tray is centred in front of the robot at carry distance
    grasp_handles()   CaP acquires both handles while the tray stays down
    lift_tray()       check grip, start SteadyTray and blend into the carry pose
    grasp_tray()      legacy wrapper for grasp_handles() and lift_tray()
    carry_walk(...)   velocity command to the policy while it balances the tray
"""
from dataclasses import replace

import numpy as np

import carry_config as K          # must precede api (switches task_config to the handle tray)
import task_config as C
from api import RobotAPI, TaskFailure, HOME_VIA_PALM, MIN_DESK_CLEAR
from perception import cloud, tray_from_tag
from approach_vision import front_edge, post_pair
import grasp_config as G
import grasp_feedback


# where the place spot should be relative to the pelvis: the right arm sets the can down and backs off within its
# range, the forearm passes ~4 cm left of the right handle, and the tray tag stays in the head camera's view
PLACE_STANCE = (0.39, -0.04)


def base_supported(r):
    """A floating backend proves support from feet and IMU. Legacy scenes use the weld."""
    if hasattr(r, "standing_support"):
        return bool(r.standing_support())
    return bool(r.d.eq_active[r.weld])


class CarryAPI(RobotAPI):
    vision_servo: bool = True      # False: the hand approach uses the simulator's tray pose instead of the camera

    def pick_can(self):
        return grasp_feedback.pick_can(self)

    def _recover_view(self):
        """Simulated search from an empty-hand stance, never during a grasp or transport."""
        r = self.robot
        if self.holding or self.held or r.mode != "cap" or r.desk_contacts or getattr(self, "_handle_grip", None):
            self.fail("view search requires an empty hand and clear desk")
        r.step(.1)
        if self.detect("can") is not None:
            return
        # The tray is a landmark for stance only. It cannot supply the can pose.
        # Two forward observations may be needed in addition to lateral corrections.
        for attempt in range(4):
            tray = self.detect("tray")
            frame = r.camera_frame()
            landmark = tray["pos"][:2] if tray is not None else post_pair(cloud(frame))
            offset = None if landmark is None else landmark - np.asarray(C.TRAY_XY)
            if offset is not None and not np.isfinite(offset).all():
                self.fail("invalid tray landmark")
            edge = front_edge(frame)
            if offset is not None and abs(offset[1]) >= .02:
                cue = "tray_tag" if tray is not None else "depth_posts"
                dx, dy = 0., float(np.clip(offset[1], -.10, .10))
            elif (offset is not None and offset[0] > .30) or (edge is not None and edge > .60):
                if edge is None or edge < MIN_DESK_CLEAR + .12:
                    self.fail("cannot search forward without desk clearance")
                self.desk_edge, self.desk_z = edge, C.DESK["h"]
                dx, dy, cue = .12, 0., "distant_tray" if offset is not None else "distant_desk"
            elif offset is not None and not attempt:
                dx, dy, cue = -.10, 0., "widen_view"
            else:
                break
            if r.desk_contacts or any(r.tactile().values()):
                self.fail("contact during camera search")
            self._log("view_search", cue, dict(dx=dx, dy=dy))
            previous = r.caption
            r.caption = "search: " + cue
            try:
                self.walk(dx, dy)
            finally:
                r.caption = previous
            if r.desk_contacts or any(r.tactile().values()):
                self.fail("contact after camera search")
            first = self.detect("can")
            if first is not None:
                r.step(.08)
                second = self.detect("can")
                if second is not None and np.linalg.norm(first["pos"] - second["pos"]) <= .01:
                    self._log("view_recovered", cue, dict(epoch=self.epoch, pos=second["pos"].tolist()))
                    return
        self.fail("can not consistently visible after bounded search")

    def _approach_can(self, tries):
        """Bounded visual approach in the simulator. A walk invalidates every previous pose."""
        r = self.robot
        if self.holding or self.held or r.mode != "cap" or getattr(self, "_handle_grip", None):
            self.fail("approach requires an empty hand")
        searched = False
        for step in range(tries + 1):
            info = self.detect("can")
            if info is None and not searched:
                searched = True
                self._recover_view()
                info = self.detect("can")
            if info is None or not np.isfinite(info["pos"]).all() or not info["tilt_deg"] <= 15:
                self.fail("can not visible and upright")
            if r.desk_contacts or any(r.tactile().values()):
                self.fail("contact before can approach")
            dx, dy = self._stance_error("can", info)
            # Avoid stretching at the edge of the workspace even when IK technically converges.
            if dx <= .035 and abs(dy) <= .07 and self._reachable("can", info):
                self._log("approach", "can", dict(walked=searched or step > 0, steps=step))
                return info
            if step == tries:
                break
            # Do not request a millimetre-scale advance for a lateral correction.
            if abs(dx) < .01:
                dx = 0.
            if abs(dy) < .005:
                dy = 0.
            if dx > 0:
                self.desk_edge = front_edge(r.camera_frame())
                if self.desk_edge is None:
                    self.fail("cannot advance without desk clearance")
                dx = min(dx, max(0., self.desk_edge - MIN_DESK_CLEAR))
            dist = float(np.hypot(dx, dy))
            if dist < .01:
                break
            scale = min(1., .12 / dist)
            self._log("approach_walk", step+1, dict(can_xy=info["pos"][:2].tolist(),
                      dx=float(dx*scale), dy=float(dy*scale), desk_edge=self.desk_edge))
            previous = r.caption
            r.caption = "approach: walk"
            try:
                self.walk(dx*scale, dy*scale)
            finally:
                r.caption = previous
        self.fail("cannot reach can within walk limit and desk clearance")

    def lower_until_contact(self, max_dist=0.12):
        if self.holding and not self.is_grasped():
            self.fail("lost can during transfer")
        return super().lower_until_contact(max_dist)

    def _observe(self):
        obs, frame = super()._observe()
        # Depth locates the tag. Known dimensions and tag offsets are more reliable
        # than fitting a rectangle to a tray partially cropped by the camera.
        for tag in obs.values():
            tag.pos -= tag.R[:, 2] * K.TAG_THICKNESS
        if C.TAG_TRAY_ID in obs:
            t = tray_from_tag(obs[C.TAG_TRAY_ID])
            # Evaluation only. Ground truth is never fed back to the visual servo.
            top, yaw = self.robot.tray_pose_gt()
            self.robot.pose_errors.append([*(t["pos"] - top), t["yaw"] - yaw])
        return obs, replace(frame, depth=None)

    def detect(self, name):
        info = super().detect(name)
        if info is not None and name == "tray":       # never place an object on the handles / where the hands go
            kp = K.keepout_points(info["pos"], info["yaw"])
            old = info.get("blocked")
            info["blocked"] = kp if old is None or not len(old) else np.vstack([old, kp])
        return info

    # objects go near the tray centre: clear of the rim and the handles, and inside the region the carrying policy
    # was trained on (object 0..7 cm ahead of the tray centre, +-8 cm sideways)
    def _spots(self, tray):
        c, s = np.cos(tray["yaw"]), np.sin(tray["yaw"]); Rt = np.array([[c, -s], [s, c]])
        loc = [(0.03, 0.02), (0.03, 0.0), (0.05, 0.02), (0.05, 0.0), (0.03, -0.03)]
        return [Rt @ np.array(l) + tray["pos"][:2] for l in loc]

    @staticmethod
    def _clear_spot(tray, spot):
        p = np.asarray(spot, float)
        if p.shape != (2,) or not np.isfinite(p).all():
            return False
        c, s = np.cos(tray["yaw"]), np.sin(tray["yaw"])
        local = np.array([[c, s], [-s, c]]) @ (p - tray["pos"][:2])
        radius = C.OBJECT["radius"]
        return (np.all(np.abs(local) + radius + K.RIM < tray["half_size"]) and
                np.linalg.norm(p - tray["tag_xy"]) > radius + 0.04 and
                np.min(np.linalg.norm(tray["blocked"] - p, axis=1)) > radius + 0.025)

    def plan_place(self, tray, name="can", spot=None, clearance=-0.003):
        if spot is not None:
            self._fresh(tray, "the tray")
            if not self._clear_spot(tray, spot):
                self.fail("place spot overlaps a rim, handle or tag")
            return super().plan_place(tray, name, spot, clearance)
        probing, self._probing, last = self._probing, True, None
        try:
            for sp in self._spots(tray):
                if not self._clear_spot(tray, sp):
                    continue
                try:
                    plan = super().plan_place(tray, name, sp, clearance); break
                except TaskFailure as e:
                    last = e
            else:
                plan = None
        finally:
            self._probing = probing
        if plan is None:
            self.fail(f"no reachable spot near the tray centre ({last})")
        return plan

    def _stance_error(self, name, info):
        if name != "tray":
            return super()._stance_error(name, info)
        g = self._spots(info)[0]
        return g[0] - PLACE_STANCE[0], g[1] - PLACE_STANCE[1]

    def release_object(self, name="can"):
        """Release for the rimmed tray. RobotAPI.release_object presses the hand 4 cm down first; here the forearm
        would land on the tray's near rim (3 cm high), lever the tray and drag the can along. Instead: thumb flexion
        open, fingers open, slide the thumb clear before rotating it back, retreat and rise."""
        r = self.robot
        opt = r.m.opt; n = opt.noslip_iterations; opt.noslip_iterations = 0     # no-slip pass makes opening fingers stick
        try:
            q = list(G.SQUEEZE)
            p, R = r.palm_pose(r.q_des); a = R[:, 0]
            r.set_hand([q[0], 0.0] + q[2:], 0.4)
            r.set_hand([q[0], 0, 0, 0, 0, 0], 0.6)
            r.move_palm(p - a * 0.014 - R[:, 2] * 0.025, R, 0.6, settle=0.1)
            r.set_hand(G.OPEN, 0.6); r.step(0.2)
            r.move_palm(p - a * 0.06, R, 0.9, settle=0.1)
            r.move_palm(p - a * 0.06 + [0, 0, 0.16], R, 1.0, settle=0.2)      # above the handle caps
        finally:
            opt.noslip_iterations = n
        self.held.pop(name, None); self.holding = False
        self._log("release_object", name, dict(touching=any(r.tactile().values())))

    def go_ready(self):
        r = self.robot
        R = G.side_grasp_frame((0.5, 0.866))
        q, _, _ = r.ik(self._shifted(HOME_VIA_PALM + np.array([0, 0, 0.05]), R), R, q0=r.home_q, iters=400)
        r.move_joints(q, 1.0)
        super().go_ready()

    def go_home(self):
        """Like RobotAPI.go_home, but the first pose is 8 cm higher: after placing, the usual ready pose is where
        the right handle (13 cm tall) stands."""
        r = self.robot; R = G.side_grasp_frame((0.5, 0.866))
        q, _, _ = r.ik(np.array([0.20, -0.24, 0.98]), R, q0=r.home_q, iters=400); r.move_joints(q, 1.5)
        q, _, _ = r.ik(self._shifted(HOME_VIA_PALM + np.array([0, 0, 0.05]), R), R, q0=r.q_des, iters=400); r.move_joints(q, 1.0)
        r.move_joints(r.home_q, 1.5); self._log("go_home", None, None)

    def approach(self, name="can", tries=None):
        """For the tray: always stand where the place spot is in front of the right shoulder, so the forearm comes
        in between the handles (reachable is not enough: the right handle is in the way from other stances)."""
        if name == "can":
            return self._approach_can(5 if tries is None else tries)
        if tries is None:
            tries = 3
        if name != "tray" or not self.held:
            return super().approach(name, tries)
        for _ in range(tries + 1):
            info = self.detect("tray")
            for _retry in range(2):
                if info is not None:
                    break
                self.robot.step(.08)
                if not self.is_grasped():
                    self.fail("lost can while checking tray visibility")
                info = self.detect("tray")
            if info is None:
                self.fail("tray not visible")
            dx, dy = self._stance_error("tray", info)
            if abs(dx) < 0.03 and abs(dy) < 0.03:
                self._log("approach", name, None); return info
            self.log(f"tray place spot off by dx={dx:+.2f} dy={dy:+.2f}: walking")
            cap_z = info["surface_z"] + K.PC + K.SLOT_H + K.CAP_T
            safe_z = cap_z + max(C.OBJECT["half_h"], 0.045) + 0.020
            z = self.robot.palm_pose(self.robot.q_des)[0][2]
            if z < safe_z:
                if not self.move_palm_relative(dz=safe_z - z):
                    self.fail("cannot clear the handle caps")
            self.walk(dx, dy)
        self.fail("could not line up with the tray place spot")

    # ------------------------------------------------------------------ carry stage
    def align_to_tray(self, tol=0.015, tries=3):
        """Walk until the tray centre is straight ahead at carry distance. Returns a fresh tray detection."""
        if self.holding:
            self.fail("align_to_tray: release the object first")
        for _ in range(tries + 1):
            tray = self.detect("tray")
            if tray is None:
                self.fail("tray not visible")
            dx, dy = float(tray["pos"][0] - K.CARRY_TRAY_X), float(tray["pos"][1])
            if abs(dx) < tol and abs(dy) < tol:
                if abs(np.degrees(tray["yaw"])) > 5:
                    self.fail(f"tray is rotated {np.degrees(tray['yaw']):.0f} deg: cannot reach both handles")
                self.robot.move_joints(self.robot.home_q, 1.0)
                self._log("align_to_tray", None, dict(dx=round(dx, 3), dy=round(dy, 3))); return tray
            self.log(f"tray centre at {np.round(tray['pos'][:2], 3).tolist()}: walking dx={dx:+.3f} dy={dy:+.3f}")
            self.adjust_stance(*np.clip([dx, dy], -0.3, 0.3))
        self.fail("could not line up with the tray")

    def adjust_stance(self, dx, dy):
        """Relative motion in the empty-handed CaP phase only. Keep arms beside the body."""
        r = self.robot
        if (r.mode != "cap" or not base_supported(r) or self.holding or self.held or
                getattr(self, "_handle_grip", None) or any(r.post_contacts()) or r.desk_contacts or
                not np.isfinite([dx, dy]).all() or max(abs(dx),abs(dy)) > .3):
            self.fail("unsafe stance change")
        if dx > 0 and (self.desk_edge is None or not self.desk_edge - dx >= MIN_DESK_CLEAR):
            self.fail("insufficient desk clearance to align")
        r.move_joints(r.home_q, 1.0)
        r.walk(float(dx), float(dy), speed=0.10)
        self.epoch += 1
        if self.desk_edge is not None:
            self.desk_edge -= dx

    def _tray_pose(self):
        if self.vision_servo:
            obs, _ = self._observe()
            if C.TAG_TRAY_ID in obs:
                t = tray_from_tag(obs[C.TAG_TRAY_ID], None)
                self._tray_last = (np.asarray(t["pos"], float), float(t["yaw"])); self._tray_seen += 1
            else:
                self._tray_miss += 1
            if self._tray_last is None or self._tray_miss > 2:
                self.fail("lost the tray tag during grasp")
            return self._tray_last
        return self.robot.tray_pose_gt()

    def _approach_path(self, top, yaw, raised=False):
        """Try wider or more retracted paths when the rim, a cap or the desk blocks a link."""
        r = self.robot
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])

        def targets(out, up, back):
            poses = r.wrist_targets(top, yaw, out=out, up=up)
            return {side: (p - fwd * back, R) for side, (p, R) in poses.items()}

        for extra, back in ((0.0, 0.13), (0.01, 0.15), (0.02, 0.16)):
            width = K.WAIT_OUT + extra
            path, errors = [], []
            if raised:
                poses = [targets(width + 0.06, 0.10, 0.04), targets(width, 0.05, 0), targets(width, 0.02, 0)]
                q = r.q_des
            else:
                poses = [targets(width + 0.16, 0.12, back)]
                q = None
            for pose in poses:
                q, err = r.wrist_ik(pose, q0=q)
                path.append(q)
                errors.append(round(err, 5))
            blocked = r.approach_obstacle(path, top, yaw)
            self._log("grasp_tray_ik", dict(width=width), dict(errors=errors, obstacle=blocked))
            if blocked is None and max(errors) <= 0.010:
                return path, width
        self.fail("no reachable collision-free path to the handle waiting poses")

    def _check_handles(self):
        """Require sustained bilateral contact before enabling the walking controller."""
        r = self.robot
        for attempt in range(4):
            r.step(0.22 if not attempt else 0.04)
            counts = [r.post_contacts()]
            for _ in range(2):
                r.step(0.04)
                counts.append(r.post_contacts())
            contacts = [min(side) for side in zip(*counts)]
            self._log("handle_support", attempt, dict(min_contacts=contacts))
            if min(contacts) >= 2:
                return contacts
            if attempt == 3 or min(contacts) == 0 or r.desk_contacts:
                self.fail(f"insufficient bilateral post contact: {contacts}")
            # Four fingers already command full flexion. Nudge only the thumb on
            # a partially supported post, keeping the wrist and other hand still.
            for side, target, count in zip(("left", "right"), (r.hand_des_l, r.hand_des), contacts):
                if count == 1:
                    self._log("adjust_handle", side, dict(thumb_delta_rad=0.04))
                    for _ in range(5):
                        target[1] += 0.008
                        r.step(0.02)

    def grasp_tray(self):
        """Grasp both tray handles and lift the tray. The robot must stand lined up (align_to_tray()).
        From here on the SteadyTray policy balances the robot; use carry_walk() to move."""
        self.grasp_handles()
        return self.lift_tray()

    def grasp_handles(self):
        """CaP ends with both hands closed. Keep the pelvis supported and the tray down."""
        r = self.robot
        if r.mode != "cap" or getattr(self, "_handle_grip", None) is not None:
            self.fail("grasp_handles: not ready for a new grasp")
        self._tray_seen = self._tray_miss = 0
        self._tray_last = None
        vis = self.vision_servo
        if self.holding:
            self.fail("grasp_handles: release the can first")
        # Keep the base held until the fingers close around both posts.
        r.caption = "hands to the handles"
        top, yaw = self._tray_pose()
        if np.linalg.norm(top[:2] - [K.CARRY_TRAY_X, 0]) > 0.025 or abs(np.degrees(yaw)) > 5:
            self.fail("grasp_handles: call align_to_tray() first")
        lift, _ = self._approach_path(top, yaw)
        r.hand_des[:] = r.hand_des_l[:] = K.HANDLE_PRE
        r.move_joints(lift[0], 2.0)
        # Recompute IK with the measured floating-base pose after raising the arms.
        path, width = self._approach_path(top, yaw, raised=True)
        for q, duration in zip(path, (1.5, 1.2, 0.8)):
            r.move_joints(q, duration)
        top, yaw = self._tray_pose()
        for _ in range(50):
            err = r.servo_wrists(r.wrist_targets(top, yaw, out=width, up=0.02))
            r.step(0.02)
        if err > 0.015:
            self.fail(f"hands cannot reach the handles (off by {err * 100:.1f} cm)")
        r.caption = "grasping the handles"
        r.m.opt.noslip_iterations = 0
        for i in range(120):
            if i % 10 == 0:
                top, yaw = self._tray_pose()
            out = width * (1 - np.clip((i - 30) / 60, 0, 1))
            err = r.servo_wrists(r.wrist_targets(top, yaw, out=out), gain=0.16)
            r.step(0.02)
        if err > 0.010:
            self.fail(f"wrist missed handle by {1000 * err:.1f} mm")
        r.set_hands(K.HANDLE_CLOSE, 1.0, which=[0, 1]); r.step(0.1)
        r.set_hands(K.HANDLE_CLOSE, 1.3, which=[2, 3, 4, 5])
        contacts = self._check_handles()
        self._handle_grip = dict(contacts=contacts, wrist_error_mm=round(err * 1000, 2))
        self._log("grasp_handles", dict(vision=vis, seen=self._tray_seen, missed=self._tray_miss),
                  self._handle_grip.copy())
        return True

    def handoff_observation(self):
        """Live guard at the boundary. Never trust a planned or cached contact alone."""
        r = self.robot
        state = r.state()
        return dict(handles_verified=getattr(self, "_handle_grip", None) is not None,
                    post_contacts=state["post_contacts"], can_on_tray=state["can_on_tray"],
                    tray_tilt_deg=state["tray_tilt"], can_tilt_deg=state["obj_tilt"],
                    desk_clear=not r.desk_contacts, controller=r.mode,
                    base_supported=base_supported(r))

    def check_handoff(self):
        obs = self.handoff_observation()
        if not (obs["controller"] == "cap" and obs["base_supported"] and obs["handles_verified"]
                and min(obs["post_contacts"]) >= 2 and obs["can_on_tray"] and obs["desk_clear"]
                and obs["tray_tilt_deg"] < 25 and obs["can_tilt_deg"] < 30):
            self.fail(f"cannot hand off tray: {obs}")
        return obs

    def lift_tray(self):
        """Start the frozen SteadyTray controller only after a verified bilateral grasp."""
        r = self.robot
        obs = self.check_handoff()
        grip = self._handle_grip
        self._handle_grip = None
        self._log("policy_handoff", dict(source="cap", target="steadytray"), obs)
        r.start_policy()
        r.cmd[0] = K.LIFT_VX
        # Lift: arm targets blend from the scripted pose to the policy's carry pose
        r.caption = "lifting the tray"
        z0 = r.state()["tray_z"]
        n = int(K.T_LIFT / 0.02)
        for i in range(n):
            r.arm_w = (i + 1) / n; r.step(0.02)
        r.cmd[:] = 0
        r.step(1.0)
        s = r.state()
        lift = dict(lifted_cm=round((s["tray_z"] - z0) * 100, 1), tray_tilt=s["tray_tilt"])
        self._log("lift_tray", "steadytray", lift)
        # Preserve the combined event for existing sweep reports.
        self._log("grasp_tray", dict(vision=self.vision_servo, seen=self._tray_seen, missed=self._tray_miss),
                  dict(**grip, **lift))
        if s["tray_z"] - z0 < 0.02 or min(s["post_contacts"]) == 0:
            self.fail("the tray was not lifted")
        if not s["can_on_tray"] or not all(row.stable() for row in r.log):
            self.fail("lost balance, grip or can during lift")
        self.walk_start = len(r.log)
        return True

    def carry_walk(self, vx=0.0, vy=0.0, yaw_rate=0.0, seconds=2.0):
        """Walk while carrying the tray: forward speed vx (m/s), sideways vy (m/s, left +), turn rate (rad/s, left +)
        for `seconds`, then stop. Returns False on loss of balance, either grip or the can."""
        r = self.robot
        if r.mode != "policy" or not hasattr(self, "walk_start"):
            self.fail("carry_walk: call grasp_tray() first")
        vx, vy, yaw_rate = float(np.clip(vx, -0.5, 0.8)), float(np.clip(vy, -0.3, 0.3)), float(np.clip(yaw_rate, -0.8, 0.8))
        r.caption = f"carry: vx={vx:+.1f} vy={vy:+.1f} yaw={yaw_rate:+.1f}"
        if not np.isfinite([vx, vy, yaw_rate, seconds]).all() or seconds <= 0:
            self.fail("invalid velocity or duration")
        start = len(r.log)
        r.cmd[:] = (vx, vy, yaw_rate)
        try:
            r.step(float(seconds))
        finally:
            r.cmd[:] = 0
        r.step(0.5)
        s = r.state()
        up = all(row.stable() for row in r.log[start:])
        self._log("carry_walk", dict(vx=vx, vy=vy, yaw_rate=yaw_rate, seconds=seconds), dict(carry_ok=up, **s))
        return up

    def namespace(self):
        ns = super().namespace()
        ns.update(pick_can=self.pick_can, align_to_tray=self.align_to_tray, grasp_tray=self.grasp_tray, carry_walk=self.carry_walk)
        return ns
