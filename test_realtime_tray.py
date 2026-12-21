"""Exercise the new session with the real IK and a simulated joint follower."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import bottle_to_tray as base
import realtime_tray as rt
import test_handle_entry
import test_lift
import tray_lift as lift


class LowerOutsideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_handle_entry.HandleEntryTest.setUpClass()

    def setUp(self):
        case = test_handle_entry.HandleEntryTest()
        case.setUp()
        self.S = case.S
        self.t = case.t
        self.t.a = rt.arguments([])
        self.start = self.t.rb.q_des.copy()
        self.moves = self.t.plan_handle_entry(self.S, self.S["zt"])

    def test_drop_outside_then_cross_level_and_finish_level(self):
        t = self.t
        self.assertEqual(len(self.moves), 6)
        for side in base.ARM:
            poses = [t.handle_frame(side, way[-1])[0] for way, _ in self.moves]
            self.assertGreater(poses[0][2] - poses[1][2], .025)
            self.assertLess(np.linalg.norm(poses[0][:2] - poses[1][:2]), .001)
            self.assertGreater(base.SIGN[side]*(poses[2][1] - poses[1][1]), .040)
            for i in (2, 5):
                for q in t.joint_samples(self.moves[i-1][0][-1], self.moves[i][0]):
                    p, R = t.handle_frame(side, q)
                    self.assertAlmostEqual(p[2], poses[i-1][2], delta=.002)
                    if i == 2:
                        tip = p + R @ [base.TIP_F, 0., -base.HALF_SPAN]
                        self.assertGreater(tip[2] - self.S["zt"] - self.S["tray_h"], .033)
        t.enter_handles(self.moves)
        t.hands.close_fingers.assert_called_once()
        t.release_handles()
        np.testing.assert_allclose(t.rb.q_des, self.start)

    def test_missed_drop_blocks_crossing_before_fingers_close(self):
        t = self.t
        t.live = True
        t.settle = Mock()
        t.hands.get.return_value = np.array(base.H_HANDLE)
        def stalled(way, **kw):
            t.rb.q_des = way[-1].copy()
            t.rb.q = self.moves[0][0][-1].copy()
        t.run_path = Mock(side_effect=stalled)
        with self.assertRaisesRegex(base.HandleGripError, "안쪽 이동 보류"):
            t.enter_handles(self.moves)
        self.assertEqual(t.run_path.call_count, 2)
        t.hands.close_fingers.assert_not_called()

    def test_measured_entry_passes_with_joint_follower(self):
        t = self.t
        t.live = True
        t.settle = Mock()
        t.hands.get.return_value = np.array(base.H_HANDLE)
        def follow(way, **kw):
            t.rb.q_des = way[-1].copy()
            t.rb.q = t.rb.q_des.copy()
        t.run_path = Mock(side_effect=follow)
        t.enter_handles(self.moves)
        self.assertEqual(t.run_path.call_count, 6)
        t.hands.close_fingers.assert_called_once()

    def test_return_after_crossing_goes_out_before_up(self):
        t = self.t
        with patch.object(t, "verify_outer_entry", side_effect=[None, base.Abort("정지")]):
            with self.assertRaisesRegex(base.Abort, "정지"):
                t.enter_handles(self.moves)
        q = t.rb.q_des.copy()
        with patch.object(t, "run_path", wraps=t.run_path) as run:
            t.release_handles()
        for side in base.ARM:
            start = t.handle_frame(side, q)[0]
            out = t.handle_frame(side, run.call_args_list[0].args[0][-1])[0]
            self.assertAlmostEqual(out[2], start[2], delta=.002)
            self.assertGreater(-base.SIGN[side]*(out[1] - start[1]), 0.)
        np.testing.assert_allclose(t.rb.q_des, self.start)

    def test_no_high_crossing_fallback_when_wall_blocks_drop(self):
        with patch.object(base, "RIM_HEIGHT", .12):
            with self.assertRaises(base.Abort):
                self.t.plan_handle_entry(self.S, self.S["zt"])
        np.testing.assert_array_equal(self.t.rb.q_des, self.start)

    def test_cap_collision_detected_on_extended_index(self):
        p, R = self.t.handle_frame("left", self.moves[-1][0][-1])
        c, yaw = lift.tray_pose(self.S["handles"], base.TRAY_CENTRE_AHEAD, self.S["zt"] + self.S["tray_h"])
        with self.assertRaisesRegex(base.Abort, "검지와 윗판"):
            self.t.check_entry_fingers(self.S, "left", p + [0, 0, .011], R, c, yaw)


class ViewTest(unittest.TestCase):
    def test_level_check_read_only_and_reports_a_single_peak(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            rt.arguments(["--live", "--check-level"])
        with patch.object(rt, "RealtimeTask") as task, contextlib.redirect_stdout(io.StringIO()):
            t = task.return_value
            t.live = False
            t.rb.t_state = rt.time.monotonic()
            t.vis.scene.return_value = dict(zt=.73, handles=dict(
                left=dict(axis=[.36,.15]), right=dict(axis=[.36,-.15])))
            good = (.73, np.array([1., 0.]), np.zeros(2))
            t.vis.payload = np.zeros(2)
            t.vis.tray_surface.return_value = good
            t.vis.motion_surface.side_effect = [good]*29+[(.73, np.array([3.117,0.]), np.zeros(2))]
            self.assertEqual(rt.main(["--check-level"]), 2)
            self.assertTrue(task.call_args.args[0].plan)
            t.run.assert_not_called()
            t.shutdown.assert_called_once()
            self.assertEqual(t.event.call_count, 35)

    def check_images(self, ids):
        cam = Mock()
        left, right = object(), object()
        cam.grab.return_value = None, left
        cam.pair = left, right, None
        square = np.array([[[0., 0.], [30., 0.], [30., 30.], [0., 30.]]])
        with patch.object(base, "Camera", return_value=cam), patch.object(base, "Vision") as vis, \
                patch.object(rt, "RealtimeTask") as task, patch.object(base, "Robot") as robot, \
                patch.object(base, "Hands") as hands, contextlib.redirect_stdout(io.StringIO()):
            vis.return_value.det.detectMarkers.side_effect = [
                ([square] * len(tags), np.asarray(tags) if tags else None, []) for tags in ids]
            code = rt.main(["--check-view"])
            task.assert_not_called()
            robot.assert_not_called()
            hands.assert_not_called()
            cam.stop.assert_called_once()
            return code

    def test_stereo_fallback_and_no_control(self):
        self.assertEqual(self.check_images([[0], [1]] * 5), 0)
        self.assertEqual(self.check_images([[0, 1], []] * 5), 0)

    def test_occlusion_and_mismatched_frames_fail(self):
        self.assertEqual(self.check_images([[0], []] * 5), 2)
        self.assertEqual(self.check_images([[0], [1]] * 4 + [[], [0, 1]]), 2)
        self.assertEqual(self.check_images([[0], [], [], [1]] * 3), 2)

    def test_check_cannot_enable_motion(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            rt.main(["--live", "--check-view"])


class RealtimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_lift.LiftTest.setUpClass()

    def setUp(self):
        # Use the same physical model and measured joint fixture as test_lift.
        case = test_lift.LiftTest()
        case.setUp()
        t = self.task = rt.RealtimeTask.__new__(rt.RealtimeTask)
        t.__dict__.update(vars(case.t))
        del t.hold_tray
        t.handle_exit = (None, case.q.copy())
        t.check_index_overlap = Mock()  # recorded fixture has no cap geometry
        t.fresh_prompt = Mock()
        t.loco = Mock()
        t.loco.GetFsmId.return_value = 0, 501
        t.a = rt.arguments(["--live"])
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        t.trace = Path(self.dir.name)/"feedback.jsonl"
        t.phase, t.attempt, t.latest, t.last_report = "APPROACH", 0, {}, 0.
        t.command = lambda timeout=0: {"LEVEL":"DOWN", "REST":"RELEASE"}.get(t.phase, "")
        t.rb.t_state = 0.
        t.rb.q_des = case.q.copy()
        self.start = case.q.copy()
        self.c, self.handles, self.grips = case.c, case.handles, case.grips
        self.clock = 0.
        self.bad = set()
        self.samples = {}
        self.disturbance = {}
        self.active = []
        self.peaks = {}
        self.last = {}
        def camera(c):
            t.vis.payload = c[:2].copy()
            tilt = .4
            if t.phase == "LIFT" and t.tray_airborne:
                self.active.append(t.attempt)
                self.peaks[t.attempt] = max(self.peaks.get(t.attempt,0.),c[2]-self.c[2])
                self.last[t.attempt] = c.copy()
                if t.attempt in self.bad:
                    tilt = 2.65
                if self.samples.get(t.attempt):
                    tilt = self.samples[t.attempt].pop(0)
            if t.phase in self.disturbance:
                tilt = self.disturbance[t.phase](t, tilt)
            return c[2], np.array([tilt,0.]), c[:2]
        t.vis.tray_surface.side_effect = camera

    def follow(self, seconds):
        self.clock += seconds
        self.task.rb.t_state = self.clock
        self.task.rb.q = self.task.rb.q_des.copy()

    def run_session(self, *, from_entry=False):
        with patch.object(rt.time,"monotonic",side_effect=lambda:self.clock), \
             patch.object(rt.time,"sleep",side_effect=self.follow), contextlib.redirect_stdout(io.StringIO()):
            if from_entry:
                self.task.refresh_handles = Mock()
                self.task.plan_handle_entry = Mock()
                self.task.enter_handles = Mock(return_value=self.grips)
                self.task.release_handles = Mock()
                self.task.grasp_handles(dict(handles=self.handles, zt=self.c[2], tray_h=0.))
                self.task.enter_handles.assert_called_once()
                self.task.release_handles.assert_not_called()
            else:
                self.task.lift_phase(self.handles,self.c[2],self.grips)
        return [json.loads(line) for line in self.task.trace.read_text().splitlines()]

    def assert_retained(self):
        self.assertFalse(self.task.tray_airborne)
        self.assertTrue(self.task.gripping_handles)
        self.task.hands.shape.assert_not_called()
        self.task.hands.close_fingers.assert_not_called()
        self.task.rb.disengage.assert_not_called()
        np.testing.assert_array_equal(self.task.rb.q_des, self.start)

    def test_same_grip_after_two_soft_landings_and_full_alignment(self):
        self.bad = {1,2}
        events = self.run_session(from_entry=True)
        self.assertEqual(set(self.active),{1,2,3})
        self.assertTrue(self.task.reached_level)
        self.assertTrue(all(e["speed_limit"] <= .25 for e in events
                            if "speed_limit" in e and e["attempt"] > 1))
        # Two verifications (3 each), three half-path checks and continuations,
        # one measured midpoint and two outward travel checks.
        self.assertEqual(self.task.check_index_overlap.call_count, 6+3*(1+len(lift.PROBES))+1+2)
        goal = self.task.kin.RLW @ self.task.kin.m.body("pelvis").pos + lift.CARRY
        np.testing.assert_allclose(self.last[3], goal)
        self.assertTrue(any(e["phase"] == "LEVEL" for e in events))
        self.assertTrue(self.task.release_requested)
        self.assert_retained()

    def test_091737_hard_stops_keep_same_grip_and_adjust_first_two_mm(self):
        self.samples = {1:[2.404, 3.177], 2:[2.101,2.162,2.210,1.799,1.719,3.117]}
        self.disturbance["LIFT"] = lambda t, a: a if t.tray_airborne else 2.1
        commands = iter(["RECHECK", "RETRY", "RECHECK", "RETRY", "RELEASE"])
        self.task.command = lambda timeout=0: next(commands) if self.task.phase == "REST" else ""
        events = self.run_session(from_entry=True)
        self.assertEqual([e["pitch_deg"] for e in events if "pitch_deg" in e], [1., 1.25])
        self.assertEqual(self.peaks, {1:0.,2:0.})
        self.assertEqual(self.task.loco.GetFsmId.call_count, 2)
        self.assertTrue(any("추가 상승 잠금" in e["message"] for e in events))
        self.assertFalse(self.task.reached_level)
        self.assert_retained()

    def test_midpoint_adjusts_higher_index_and_retraces_both_segments(self):
        original = self.task.index_heights
        def measure(q=None):
            result = original(q)
            if q is None and self.task.stage == "SEAT_2" and not getattr(self, "injected", False):
                self.injected = True
                return result + [.0007, -.0008]
            return result
        self.task.index_heights = measure
        events = self.run_session()
        self.assertEqual([e["remaining_mm"] for e in events if "remaining_mm" in e], [[1.3,2.]])
        self.assertTrue(self.task.reached_level)
        self.assert_retained()

    def test_midpoint_invalid_reading_cannot_continue(self):
        with patch.object(lift, "remaining_seat", side_effect=lift.LiftError("중간 측정")):
            with self.assertRaisesRegex(lift.LiftError, "중간 측정"):
                self.run_session()
        self.assertEqual(self.peaks, {1:0.})
        self.assert_retained()

    def test_symmetric_travel_and_tracking_limits(self):
        for direction in (1,-1):
            lead = np.array([.001, -.0005])*direction
            dz = lift.remaining_seat(lead, [0,0], [0,0], [1.,0.], 0.)
            self.assertEqual(max(dz), .002)
            self.assertLess(dz[np.argmax(lead)], .002)
            self.assertGreaterEqual(min(dz), .00125)
        for bad in (.0026, np.nan):
            with self.assertRaises(lift.LiftError):
                lift.remaining_seat([0.,bad], [0,0], [0,0], [1.,0.], 0.)
        np.testing.assert_array_equal(lift.remaining_seat(
            [.001,0.], [0,0], [0,0], [1.,.6], 0.), [.002,.002])

    def test_091737_seating_and_exit_with_recorded_outside_joints(self):
        # raw_04 and rounded offsets from 1221_091737. No contact or load model.
        t = self.task
        t.kin = base.Kin()
        roll,pitch = np.radians([.3,2.2])
        t.kin.set_up([-np.sin(pitch),np.cos(pitch)*np.sin(roll),np.cos(pitch)*np.cos(roll)])
        q = np.array([-.35294,-.04050,.02519,.60315,-.28345,.04014,-.35369,.03897,-.02408,
                      .60011,-.29498,-.01051,-.00060,-.00828,-.03173,-.01635,.52202,-.01896,.10104,
                      -.51084,.25894,-.03508,-.07633,-.56001,-.02930,.25404,.51816,.21768,
                      .13928])
        t.live = False
        t.rb.q_des, t.rb.q = q.copy(), q.copy()
        t.a = rt.arguments(["--plan", "--no-walk"])
        t.home, t.rest, t.raise_path = q.copy(), {}, {}
        t.bias_h = dict(left=np.array([-.021,-.022,-.028]), right=np.array([-.035,-.020,-.037]))
        S = dict(zt=.7269, x_edge=.2875, tray_h=0., lid=np.array([.49,-.02,.853]), handles={
            "left":dict(axis=np.array([.3689,.1437]),cap=np.array([.3842,.1347]),h_top=.12783,h_puck=.047),
            "right":dict(axis=np.array([.3802,-.1603]),cap=np.array([.3929,-.1586]),h_top=.13139,h_puck=.047)})
        del t.check_index_overlap
        c,yaw = lift.tray_pose(S["handles"],base.TRAY_CENTRE_AHEAD,S["zt"])
        with contextlib.redirect_stdout(io.StringIO()):
            for side in base.ARM:
                t.plan_raise(side,S)
            t.enter_handles(t.plan_handle_entry(S,S["zt"]))
            start = t.rb.q_des.copy()
            for pitch in (.75,1.,1.25):
                half = lift.seat_half(t.kin,start,c,yaw,t.body_gap,base.BODY_MIN,pitch)
                t.check_index_overlap(S["handles"], half.way)
                for travel in ([.002,.002],[.00125,.002],[.002,.00125]):
                    path,gap = lift.plan(t.kin,half.way[-1],c,yaw,t.body_gap,base.BODY_MIN,
                                         seated_pitch=pitch,remaining=travel)
                    self.assertGreaterEqual(gap,base.BODY_MIN)
                    for leg in path[:len(lift.PROBES)]:
                        t.check_index_overlap(S["handles"],leg.way)
                    for side in base.ARM:
                        p,R = t.kin.palm(side,start)
                        end,final = t.kin.palm(side,path[0].way[-1])
                        angle = np.degrees(np.arccos(np.clip((np.trace(final@R.T)-1)/2,-1,1)))
                        self.assertAlmostEqual(angle,lift.FRONT_UP_DEG,delta=.1)
                        self.assertLessEqual(end[2]-p[2],lift.SEAT_RISE+.0005)
            t.release_handles()
        np.testing.assert_array_equal(t.rb.q_des,q)

    def test_021234_no_acceleration_after_warning_or_auto_restart_after_limit(self):
        # Recorded transient at zero commanded tray rise in 1221_021145.
        self.samples[1] = [2.536, 1.93, 1.86, 3.095]
        events = self.run_session()
        rates = [e["speed_limit"] for e in events if e["phase"]=="LIFT" and "speed_limit" in e]
        self.assertLessEqual(rates[-1], .40)
        self.assertEqual(rates[-1],rates[-2])
        self.assertEqual(self.task.attempt, 1)
        self.assertFalse(any(e["phase"]=="LEVEL" for e in events))
        self.assertTrue(any("3.095" in e["message"] for e in events))
        self.assert_retained()

    def test_manual_restart_requires_two_checks_and_one_hard_stop_only(self):
        self.samples = {1:[3.095],2:[3.761]}
        commands = iter(["RETRY","RECHECK","RETRY","RECHECK","RETRY","RELEASE"])
        self.task.command = lambda timeout=0: next(commands) if self.task.phase == "REST" else ""
        self.run_session()
        self.assertEqual(set(self.active),{1,2})
        self.assertEqual(self.task.loco.GetFsmId.call_count, 2)
        self.assert_retained()

    def test_failed_landing_never_retries(self):
        self.bad = {1}
        self.task.confirm_landing = Mock(side_effect=base.Abort("태그 없음"))
        with self.assertRaisesRegex(base.Abort, "내려놓기 미확인"):
            self.run_session()
        self.assertTrue(self.task.tray_airborne)
        self.assertEqual(self.task.attempt, 1)
        self.task.hands.shape.assert_not_called()
        self.task.rb.disengage.assert_not_called()

    def test_budget_cannot_be_reset_by_terminal(self):
        self.task.a.lifts = 1
        self.bad = {1}
        commands = iter(["RECHECK","RETRY","RELEASE"])
        self.task.command = lambda timeout=0: next(commands) if self.task.phase=="REST" else ""
        self.run_session()
        self.assertEqual(set(self.active),{1})
        self.task.loco.GetFsmId.assert_not_called()
        self.assert_retained()

    def test_down_reverses_partial_leg_no_release_while_aloft(self):
        cmd = iter(["RELEASE", "", "", "DOWN"])
        self.task.command = lambda timeout=0: "RELEASE" if self.task.phase == "REST" else next(cmd)
        self.run_session()
        self.assertEqual(len(self.active), 2)
        self.assertFalse(self.task.reached_level)
        self.assert_retained()

    def test_down_during_verify_prevents_auto_retry(self):
        self.bad = {1}
        self.task.command = lambda timeout=0: {"VERIFY":"DOWN", "REST":"RELEASE"}.get(self.task.phase, "")
        self.run_session()
        self.assertEqual(set(self.active), {1})
        self.assert_retained()

    def test_lost_stance_prevents_retained_retry(self):
        self.bad = {1}
        self.task.loco.GetFsmId.return_value = 0, 1
        with self.assertRaisesRegex(base.Abort, "기립 모드"):
            self.run_session()
        self.assertEqual(set(self.active), {1})
        self.assert_retained()

    def test_level_loss_lands_before_centering_again(self):
        self.disturbance["LEVEL"] = lambda t, tilt: 1.2 if t.attempt == 1 else tilt
        events = self.run_session()
        self.assertEqual(set(self.active), {1, 2})
        self.assertTrue(any("수평 목표 이탈" in e["message"] for e in events))
        self.assertTrue(self.task.reached_level)
        self.assert_retained()

    def test_payload_slip_during_verify_preserves_initial_reference(self):
        self.bad = {1}
        def slip(t, tilt):
            t.vis.payload[0] += .013
            return tilt
        self.disturbance["VERIFY"] = slip
        with self.assertRaisesRegex(base.Abort, "물체 태그 이동"):
            self.run_session()
        self.assertEqual(set(self.active), {1})
        self.assert_retained()

    def test_unstable_landing_does_not_trigger_ascent(self):
        self.bad = {1}
        self.disturbance["VERIFY"] = lambda t, tilt: 2.5
        events = self.run_session()
        self.assertEqual(set(self.active), {1})
        self.assertTrue(any("3회 연속 확인 실패" in e["message"] for e in events))
        self.assert_retained()

    def test_unsuccessful_release_is_not_reported_as_success(self):
        with patch.object(rt, "RealtimeTask") as task, contextlib.redirect_stdout(io.StringIO()):
            task.return_value.reached_level = False
            self.assertEqual(rt.run(rt.arguments(["--live"])), 2)
            task.return_value.shutdown.assert_called_once()

    def test_interrupted_recovery_enters_support_wait_before_shutdown(self):
        with patch.object(rt, "RealtimeTask") as task, contextlib.redirect_stdout(io.StringIO()):
            t = task.return_value
            t.engaged = True
            t.run.side_effect = base.Abort("파지 중단")
            t.finish.side_effect = KeyboardInterrupt
            self.assertEqual(rt.run(rt.arguments(["--live"])), 2)
            self.assertEqual([call[0] for call in t.method_calls],
                             ["run", "finish", "await_support", "shutdown"])

    def test_default_never_publishes(self):
        with patch.object(rt, "run") as run, patch.object(base, "live_session") as lock:
            rt.main([])
            options = run.call_args.args[0]
            self.assertTrue(options.plan and options.handles_only and options.keep_grip)
            self.assertTrue(options.auto_approach)
            lock.assert_not_called()
        with patch.object(rt.sys.stdin, "isatty", return_value=False), patch.object(rt, "run") as run:
            with self.assertRaises(base.Abort):
                rt.main(["--live"])
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
