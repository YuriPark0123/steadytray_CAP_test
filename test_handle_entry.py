"""Regression for the opposed-thumb approach. All joints and hands are offline."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import bottle_to_tray as B


class HandleEntryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = B.Kin()
        roll, pitch = np.radians([.1, 2.6])
        cls.kin.set_up([-np.sin(pitch), np.cos(pitch)*np.sin(roll), np.cos(pitch)*np.cos(roll)])

    def setUp(self):
        # 1220_200231, scene_06 and the two cap measurements from raw_10/11.
        self.S = dict(zt=.73181, tray_h=.00393, lid=np.array([.440, .101, .856]), handles={
            'left': dict(axis=[.31683, .20396], cap=[.33233, .19956], h_puck=.047, h_top=.12909),
            'right': dict(axis=[.3388, -.10373], cap=[.3488, -.10363], h_puck=.047, h_top=.13025)})
        q = np.array([-.358, -.047, .029, .605, -.276, .047, -.363, .041, -.027, .614, -.297, -.025,
                      .00008, -.00829, -.03346, .224, .608, .125, .267, -.563, -.024, -.311,
                      .191, -.383, .081, -.053, .389, .182, -.041])
        t = self.t = B.Task.__new__(B.Task)
        t.kin, t.live = self.kin, False
        t.a = SimpleNamespace(step=False, lift=True, handles_only=False, no_walk=False,
                              careful_lift=True, tilt_guard=True, no_vis=False)
        t.rb = SimpleNamespace(q_des=q.copy(), q=q.copy(), fault=None)
        t.hands = Mock()
        t.gripping_handles = False
        t.rest = dict(left=[1.037, .609, .522, -.420, -.847, -.09, -.41],
                      right=[1.025, -.568, -.519, -.453, .811, -.054, .41])
        t.bias_h = dict(left=np.array([-.017, .001, -.017]), right=np.array([-.027, -.013, -.030]))
        # Approximate the new camera pose by lifting both measured hands first.
        targets = {s: (self.kin.palm(s, q)[0] + t.bias_at(s, 0, 20) + [0, 0, B.HANDLE_LOOK], 0, 20)
                   for s in B.ARM}
        t.run_path(t.plan_cart(targets)[0])

    def test_path_and_release(self):
        t = self.t
        start = t.rb.q_des.copy()
        moves = t.plan_handle_entry(self.S, self.S['zt'])
        np.testing.assert_array_equal(t.rb.q_des, start)
        for s in B.ARM:
            points = [self.kin.palm(s, way[-1])[0] for way, _ in moves]
            self.assertGreater(points[1][2] - points[2][2], .025)
            self.assertGreater(points[-1][0] - points[2][0], .035)
            _, R = self.kin.palm(s, moves[-1][0][-1])
            self.assertAlmostEqual(np.degrees(np.arcsin(-R[2, 0])), 12., delta=.3)
            for p in points[2:4]:
                self.assertAlmostEqual((points[-1] - p) @ R[:, 2], 0., delta=.002)
            for sample in t.joint_samples(start, [q for way, _ in moves for q in way]):
                self.assertGreaterEqual(t.body_gap(sample, s), B.BODY_MIN)
        posture = []
        t.hands.shape.side_effect = lambda sides, pos, sec: posture.append((pos, t.rb.q_des.copy()))
        t.enter_handles(moves)
        self.assertEqual(posture[0][0], B.H_HANDLE)
        np.testing.assert_allclose(posture[0][1], moves[0][0][-1])
        self.assertEqual(t.hands.close_fingers.call_args.kwargs['thumb_start'], B.HANDLE_THUMB)
        self.assertNotIn('push', t.hands.close_fingers.call_args.kwargs)
        t.hands.squeeze.assert_not_called()
        t.release_handles()
        np.testing.assert_allclose(t.rb.q_des, start)
        self.assertEqual(posture[-1][0], B.H_FLAT)
        np.testing.assert_allclose(posture[-1][1], moves[0][0][-1])
        self.assertFalse(t.gripping_handles)

    def test_stuck_thumb_before_crossing(self):
        t = self.t
        t.live = True
        t.run_path = Mock()
        t.hands.get.side_effect = [np.array(B.H_HANDLE), np.array([622, 73, 771, 768, 679, 468])]
        with self.assertRaisesRegex(B.Abort, 'right 엄지'):
            t.enter_handles([([t.rb.q_des], 1.)]*5)
        t.run_path.assert_called_once()
        t.hands.close_fingers.assert_not_called()

    def check_level_exit(self, start, calls, sides):
        t = self.t
        lateral, ascent = [call.args[0] for call in calls[:2]]
        for s in sides:
            p, _ = t.handle_frame(s, start)
            for q in t.joint_samples(start, lateral):
                self.assertAlmostEqual(t.handle_frame(s, q)[0][2], p[2], delta=.002)
            out = t.handle_frame(s, lateral[-1])[0]
            self.assertGreater(-B.SIGN[s] * (out[1] - p[1]), .020)
            for q in t.joint_samples(lateral[-1], ascent):
                self.assertGreaterEqual(t.handle_exit_gap(s, q, self.S["handles"][s]), B.EXIT_MARGIN)
            self.assertGreater(t.handle_frame(s, ascent[-1])[0][2], out[2] + .020)

    def test_level_exit_before_rising_with_and_without_lift(self):
        t = self.t
        for lift in (True, False):
            t.a.lift = lift
            moves = t.plan_handle_entry(self.S, self.S['zt'])
            t.enter_handles(moves)
            start = t.rb.q_des.copy()
            with patch.object(t, "run_path", wraps=t.run_path) as run:
                t.release_handles()
            self.check_level_exit(start, run.call_args_list, B.ARM)

    def test_partial_entry_also_slides_out_before_rising(self):
        t = self.t
        moves = t.plan_handle_entry(self.S, self.S['zt'])
        t.enter_handles(moves[:3] + [(moves[3][0][:1], .5)])
        t.gripping_handles = False
        start = t.rb.q_des.copy()
        with patch.object(t, "run_path", wraps=t.run_path) as run:
            t.release_handles()
        self.check_level_exit(start, run.call_args_list, B.ARM)

    def test_one_hand_still_under_cap_blocks_ascent_and_home(self):
        t = self.t
        t.enter_handles(t.plan_handle_entry(self.S, self.S['zt']))
        start = t.rb.q_des.copy()
        original = t.run_path
        def stalled_right(way, **kw):
            original(way, **kw)
            t.rb.q[B.ARM["right"]] = start[B.ARM["right"]]
        t.run_path = Mock(side_effect=stalled_right)
        t.engaged, t.returning_right = True, False
        t.go_home, t.await_support = Mock(), Mock()
        t.finish()
        t.run_path.assert_called_once()
        t.await_support.assert_called_once()
        t.go_home.assert_not_called()

    def test_push_exit_only_moves_participating_hand(self):
        t = self.t
        self.S["tray_centre"] = np.array([.42, .05])
        p = t.push_poses("left", self.S["handles"]["left"], self.S["zt"])[0]
        t.cart({"left": (p, 0, B.HANDLE_PITCH)})
        t.push_grasp = self.S, ("left",), t.rb.q_des.copy()
        t.gripping_handles = True
        t.cart({"left": (p + [.010, 0, .004], 0, B.HANDLE_PITCH)})
        start = t.rb.q_des.copy()
        with patch.object(t, "run_path", wraps=t.run_path) as run:
            t.release_handles()
        self.check_level_exit(start, run.call_args_list, ["left"])
        np.testing.assert_allclose(start[B.ARM["right"]], t.rb.q_des[B.ARM["right"]])
        self.assertEqual(t.hands.shape.call_args.args[0], ["left"])

    def prepare_retry(self):
        t = self.t
        t.live, t.engaged, t.recovering, t.tray_airborne = True, True, False, False
        t.returning_right = False
        t.rb.legs_quiet_for = lambda: 10
        t.settle = Mock()
        t.vis, t.vis_correct, t.hold_tray = Mock(), Mock(), Mock()
        t.vis.tray_surface.side_effect = lambda c: (c[2], np.zeros(2), None)
        t.vis.motion_surface.side_effect = lambda c: t.vis.tray_surface(c)
        start = t.rb.q_des.copy()
        def relocate(scene, want):
            # Both observations must be taken outside the caps.
            np.testing.assert_allclose(t.rb.q_des, start)
            self.assertFalse(t.gripping_handles)
            return dict(handles=[np.array([.001, 0.])]*2, dz=.001)
        t.vis.relocate.side_effect = relocate
        t.plan_handle_entry = Mock(wraps=t.plan_handle_entry)
        def path(way, T, speed=None, history=None, monitor=None, *, waypoint_progress=False, scale=None):
            if history is not None:
                history.append(t.rb.q_des.copy())
                history.extend(way[:-1])
            t.rb.q = t.rb.q_des = way[-1].copy()
        t.run_path = Mock(side_effect=path)
        # Actual failed and good readings from the evening runs.
        self.good = {s: (np.array([439, 988, 680, 736, 676, 571]), 4) for s in B.ARM}
        self.bad = dict(self.good, right=(np.array([560, 999, 140, 335, 288, 999]), 3))
        t.hands.close_fingers.side_effect = [self.bad, self.good]
        def get(s):
            if not t.gripping_handles or getattr(t, "handle_release_blocked", False):
                return np.array(B.H_HANDLE)
            return (self.bad if t.hands.close_fingers.call_count == 1 else self.good)[s][0]
        t.hands.get.side_effect = get
        t.hands.status.side_effect = lambda s: (get(s), np.zeros(6), [])
        return t

    def test_retry_after_index_caught_then_lift(self):
        t = self.prepare_retry()
        z0 = self.S['zt']
        t.grasp_handles(self.S)
        self.assertEqual(t.vis.relocate.call_count, 2)
        self.assertEqual(t.vis_correct.call_count, 2)
        self.assertEqual(t.plan_handle_entry.call_count, 2)
        self.assertAlmostEqual(t.plan_handle_entry.call_args.args[1], z0 + .002)
        self.assertEqual(t.hands.close_fingers.call_count, 2)
        self.assertIn(B.H_FLAT, [call.args[1] for call in t.hands.shape.call_args_list])
        t.hold_tray.assert_called_once()
        self.assertFalse(t.tray_airborne)
        self.check_level_exit(t.run_path.call_args_list[4].args[0][-1],
                              t.run_path.call_args_list[5:], B.ARM)

    def test_221426_waits_before_closing_on_unequal_wrist_height(self):
        t = self.prepare_retry()
        moves = t.plan_handle_entry(self.S, self.S['zt'])
        t.palm_offsets = Mock(side_effect=[np.array([[0, 0, .002], [0, 0, -.006]]), np.zeros((2, 3))])
        def settle(*args):
            t.hands.close_fingers.assert_not_called()
        t.settle.side_effect = settle
        t.enter_handles(moves)
        t.settle.assert_called_with(.6)
        self.assertEqual(t.palm_offsets.call_count, 2)
        t.hands.close_fingers.assert_called_once()

    def test_high_right_wrist_reenters_before_closing(self):
        t = self.prepare_height_retry()
        t.hands.close_fingers.side_effect = [self.good]
        high = np.array([[0, 0, .002], [.004, -.002, .008]])
        def offsets():
            if t.vis.relocate.call_count == 1 and t.run_path.call_count == 5:
                return high
            return np.zeros((2, 3))
        t.palm_offsets = offsets
        frame = t.handle_frame
        def measured(side, q):
            p, R = frame(side, q)
            if side == "right" and t.run_path.call_count == 5 and np.array_equal(q, t.rb.q):
                p = p + [0., 0., .008]
            return p, R
        t.handle_frame = measured
        t.grasp_handles(self.S)
        self.assertEqual(t.vis.relocate.call_count, 2)
        t.hands.close_fingers.assert_called_once()
        t.hold_tray.assert_called_once()

    def test_level_grasp_pitch(self):
        t = self.t
        t.a.level_grasp = True
        moves = t.plan_handle_entry(self.S, self.S['zt'])
        for s in B.ARM:
            _, R = t.handle_frame(s, moves[-1][0][-1])
            self.assertAlmostEqual(np.degrees(np.arcsin(-R[2, 0])), 10., delta=.3)

    def test_retry_after_persistent_prelift_hand_offset(self):
        t = self.prepare_retry()
        self.bad = self.good
        t.hands.close_fingers.side_effect = [self.good, self.good]
        offset = np.array([[.010, -.018, .016], [0., 0., -.001]])
        def offsets():
            if t.gripping_handles and t.hands.close_fingers.call_count == 1:
                return offset
            return np.zeros((2, 3))
        t.palm_offsets = offsets
        t.grasp_handles(self.S)
        self.assertEqual(t.hands.close_fingers.call_count, 2)
        t.hold_tray.assert_called_once()

    def test_no_reentry_if_arm_offset_persists_after_release(self):
        t = self.prepare_retry()
        t.palm_offsets = lambda: np.array([[.010, -.018, .016], [0., 0., -.001]])
        with self.assertRaisesRegex(B.Abort, '재진입 중단'):
            t.grasp_handles(self.S)
        t.hands.close_fingers.assert_called_once()
        t.vis.relocate.assert_called_once()

    def prepare_height_retry(self):
        t = self.prepare_retry()
        self.bad = self.good
        t.hands.close_fingers.side_effect = [self.good, self.good]
        return t

    def keep_trial(self, *, both=False, lost=False, hard=False):
        t = self.prepare_height_retry()
        t.a.handles_only = t.a.no_walk = t.a.keep_grip = True
        t.payload_half = .032
        t.a.max_attempts = 4
        t.release_handles = Mock(side_effect=AssertionError('grip was released'))
        t.hands.close_fingers.side_effect = [self.good]
        attempts = []
        def surface(c):
            t.vis.payload = c[:2].copy()
            if not t.tray_airborne:
                attempts.append(c[2])
            height = c[2]-attempts[0]
            tilt = .5 if height >= .0249 else 1.2
            if height >= .0049 and (both or len(attempts)==1):
                tilt = 3.05 if hard else 2.61
            if lost and height == 0 and len(attempts)==1 and t.vis.tray_surface.call_count > 4:
                return c[2]+.012, np.zeros(2), c[:2]
            return c[2], np.array([tilt, 0.]), c[:2]
        t.vis.tray_surface.side_effect = surface
        return t, attempts

    def test_013344_sag_retries_from_confirmed_landing_without_opening(self):
        t, attempts = self.keep_trial()
        with patch.object(t, 'confirm_landing', wraps=t.confirm_landing) as land:
            t.grasp_handles(self.S)
        self.assertEqual(land.call_count, 2)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], attempts[1])
        t.hands.close_fingers.assert_called_once()
        t.release_handles.assert_not_called()
        t.vis.relocate.assert_called_once()
        t.hold_tray.assert_called_once()
        leg = t.hold_tray.call_args.args[1]
        self.assertAlmostEqual(leg.yaw, 0.)
        np.testing.assert_allclose(leg.centre, t.kin.RLW @ t.kin.m.body('pelvis').pos+B.tray_lift.CARRY)

    def test_retained_grip_retry_once_only_and_never_on_hard_failure(self):
        for kw,count in [(dict(both=True), 2), (dict(hard=True), 1), (dict(lost=True), 1)]:
            with self.subTest(kw=kw):
                self.setUp()
                t, attempts = self.keep_trial(**kw)
                with self.assertRaises(B.Abort):
                    t.grasp_handles(self.S)
                self.assertEqual(len(attempts), count)
                self.assertEqual(t.tray_airborne, kw.get("lost", False))
                t.release_handles.assert_not_called()
                t.hold_tray.assert_not_called()

    def test_hidden_tray_and_missing_dimensions_block_start(self):
        with self.assertRaisesRegex(B.Abort, "트레이 태그 1.*병 크기"):
            B.Task.check_lift_tags(dict(lid=[.4447,-.064,.861], tray_centre=[.5238,-.0624]))

    def test_020245_already_loaded_tray_uses_floor_and_post_clearance(self):
        scene = dict(zt=.728, bottle_half=.0264, lid=np.array([.4307,-.0315,.8556]),
                     tray_tag=np.array([.6146,.1053,.7323]), handles={
                         'left':dict(axis=[.4422,.1256]), 'right':dict(axis=[.4105,-.1798])})
        local,gap = B.Task.check_lift_tags(scene)
        self.assertAlmostEqual(local[0],-.0802,delta=.0002)
        self.assertAlmostEqual(gap,.0328,delta=.0002)
        with self.assertRaisesRegex(B.Abort, '테두리'):
            B.Task.check_lift_tags(dict(scene,bottle_half=.04))
        with self.assertRaisesRegex(B.Abort, '받침'):
            B.Task.check_lift_tags(dict(scene,lid=np.array([.4422,.113,.8556])))

    def test_auto_approach_keeps_arm_commands_off_and_checks_fresh_scene(self):
        t = self.t
        t.a.keep_grip = t.a.handles_only = t.live = True
        t.engaged = t.holding = t.tray_airborne = False
        t.raised = []
        t.legs_still = Mock(return_value=True)
        t.loco = Mock()
        t.loco.GetFsmId.return_value = 0,501
        t.rb.t_state = B.time.monotonic()
        t.walk_pulse = Mock()
        t.rb.start_publisher = Mock()
        t.vis = Mock()
        S = dict(self.S, x_edge=.32, bottle_half=.032, edge_observed=True, tray_tag=np.array([.48,.15,.735]),
                 tray_centre=np.array([.44,.05]))
        t.vis.scene.return_value = dict(S,x_edge=.24)
        with patch.object(B.time, 'sleep'), self.assertRaisesRegex(B.Abort, '책상 여유'):
            t.auto_stance(S)
        t.vis.scene.assert_called_once()
        t.gripping_handles = True
        with self.assertRaisesRegex(B.Abort, '시작 자세'):
            t.auto_stance(S)
        t.gripping_handles = False
        t.loco.GetFsmId.return_value = 0,1
        with self.assertRaisesRegex(B.Abort, '기립 모드'):
            t.auto_stance(S)
        t.walk_pulse.assert_not_called()
        t.rb.start_publisher.assert_not_called()

    def test_approach_plan_preserves_edge_and_relative_payload_offset(self):
        t = self.t
        t.a.keep_grip = True
        t.walk_pulse = Mock()
        S = dict(self.S,x_edge=.27,edge_observed=True,tray_centre=np.array([.44,.05]))
        t.stance_error = Mock(return_value=(.1,.06,-.02))
        with self.assertRaisesRegex(B.Abort, '책상 여유'):
            t.auto_stance(S)
        t.stance_error.return_value = (.1,.04,-.02)
        moved = t.auto_stance(S)
        self.assertAlmostEqual(moved['x_edge'], B.EDGE_MIN)
        self.assertAlmostEqual(np.linalg.norm(moved['lid'][:2]-moved['tray_centre']),
                               np.linalg.norm(S['lid'][:2]-S['tray_centre']))
        t.walk_pulse.assert_not_called()

    def test_recheck_before_publishing_rejects_movement_and_hidden_tags(self):
        t = self.t
        t.check_lift_start = Mock()
        scene = dict(self.S, x_edge=.32, bottle_half=.032, tray_tag=np.array([.48, .15, .735]),
                     tray_centre=np.array([.44, .05]))
        t.vis = Mock()
        for change, reason in [({"x_edge": .45}, "책상 모서리"),
                               ({"lid": scene["lid"] + [.02, 0., 0.]}, "물체 태그"),
                               ({"tray_tag": None}, "트레이 태그")]:
            current = dict(scene, **change)
            if current["tray_tag"] is None:
                del current["tray_tag"]
            t.vis.scene.return_value = current
            with self.assertRaisesRegex(B.Abort, reason):
                t.verify_lift_scene(scene)
            t.check_lift_start.assert_not_called()
        t.vis.scene.return_value = scene
        t.verify_lift_scene(scene)
        t.check_lift_start.assert_called_once_with(scene)

    def test_damped_robot_cannot_engage(self):
        t = self.prepare_height_retry()
        t.loco = Mock()
        t.loco.GetFsmId.return_value = 0, 1
        t.rb.engage = Mock()
        with self.assertRaisesRegex(B.Abort, '기립 모드'):
            t.check_lift_start(self.S)
        t.rb.engage.assert_not_called()
        t.hands.shape.assert_not_called()

    def test_213919_height_error_logs_and_regrasps_before_lifting(self):
        t = self.prepare_height_retry()
        # A diagnostic depth frame must never move the height limit to match the reading.
        reference = self.S["zt"] + .001 + self.S["tray_h"]
        relocate = t.vis.relocate.side_effect
        def depth_frame(scene, want):
            result = relocate(scene, want)
            x, y = np.meshgrid(np.linspace(.36, .48, 50), np.linspace(.0, .10, 50))
            result["PL"] = np.stack([x, y, np.full_like(x, reference - .004)], axis=-1)
            return result
        t.vis.relocate.side_effect = depth_frame
        def surface(c):
            if t.hands.close_fingers.call_count == 1:
                self.assertAlmostEqual(c[2], reference)
                self.assertFalse(t.tray_airborne)
                return c[2] - .0132, np.array([1.5, -.7]), None
            return c[2], np.zeros(2), None
        t.vis.tray_surface.side_effect = surface
        with patch.object(B, "log") as output:
            t.grasp_handles(self.S)
        lines = "\n".join(str(call.args[0]) for call in output.call_args_list)
        for label in ("들기 전 높이 기준", "파지 전 카메라로 본", "기준 대비 -4.0 mm", "상승 명령 전 2차", "차이 -13.2 mm",
                      "허용치 초과 1.20 mm", "자동 재파지 결정", "손잡이 파지 시도 2/2"):
            self.assertIn(label, lines)
        self.assertEqual(t.vis.relocate.call_count, 2)
        self.assertEqual(t.hands.close_fingers.call_count, 2)
        self.check_level_exit(t.run_path.call_args_list[4].args[0][-1], t.run_path.call_args_list[5:], B.ARM)
        t.hold_tray.assert_called_once()

    def test_persistent_height_error_stops_after_one_regrasp(self):
        t = self.prepare_height_retry()
        t.vis.tray_surface.side_effect = lambda c: (c[2] - .018, np.zeros(2), None)
        with self.assertRaisesRegex(B.Abort, '재시도 실패.*높이 오차.*1회 사용 완료'):
            t.grasp_handles(self.S)
        self.assertEqual(t.vis.relocate.call_count, 2)
        self.assertEqual(t.vis.tray_surface.call_count, 4)
        t.hold_tray.assert_not_called()

    def test_stationary_lift_continues_after_caught_index_and_forward_tilt(self):
        t = self.prepare_retry()
        t.a.handles_only = t.a.no_walk = True
        t.hands.close_fingers.side_effect = [self.bad, self.good, self.good]
        t.finish, t.go_home, t.rb.disengage = Mock(), Mock(), Mock()
        second = []
        def surface(c):
            if t.hands.close_fingers.call_count == 2:
                second.append(c[2])
                if len(second) == 3:
                    return c[2], np.array([3.08, 0.]), None
            return c[2], np.zeros(2), None
        t.vis.tray_surface.side_effect = surface
        t.grasp_handles(self.S)
        self.assertGreater(second[-2], second[0])
        self.assertAlmostEqual(second[-1], second[0])
        self.assertEqual(t.vis.relocate.call_count, 3)
        self.assertEqual(t.plan_handle_entry.call_count, 3)
        t.hold_tray.assert_called_once()
        t.finish.assert_not_called()
        t.go_home.assert_not_called()
        t.rb.disengage.assert_not_called()

    def test_stationary_lift_stops_after_four_failed_attempts(self):
        t = self.prepare_retry()
        t.a.handles_only = t.a.no_walk = True
        t.hands.close_fingers.side_effect = [self.bad]*4
        with self.assertRaisesRegex(B.Abort, '자동 재파지 3회 사용 완료'):
            t.grasp_handles(self.S)
        self.assertEqual(t.vis.relocate.call_count, 4)
        self.assertEqual(t.hands.close_fingers.call_count, 4)
        t.hold_tray.assert_not_called()

    def test_low_wrist_realigns_before_closing_with_remaining_attempts(self):
        t = self.prepare_height_retry()
        t.a.handles_only = t.a.no_walk = True
        t.a.max_attempts = 3
        t.hands.close_fingers.side_effect = [self.good]
        def offsets():
            if t.run_path.call_count == 5:
                return np.array([[-.006, .008, -.014], [-.002, -.006, -.009]])
            return np.zeros((2, 3))
        t.palm_offsets = offsets
        t.grasp_handles(self.S)
        self.assertEqual(t.vis.relocate.call_count, 2)
        t.hands.close_fingers.assert_called_once()
        t.hold_tray.assert_called_once()

    def test_remaining_attempt_limit_does_not_expand_other_modes(self):
        t = self.prepare_retry()
        t.a.max_attempts = 3
        self.assertEqual(t.handle_attempts(), 2)
        t.a.handles_only = t.a.no_walk = True
        t.hands.close_fingers.side_effect = [self.bad]*3
        with self.assertRaisesRegex(B.Abort, '자동 재파지 2회 사용 완료'):
            t.grasp_handles(self.S)
        self.assertEqual(t.vis.relocate.call_count, 3)
        self.assertEqual(t.hands.close_fingers.call_count, 3)

    def test_failed_trial_retries_only_after_landing_check(self):
        t = self.prepare_height_retry()
        readings = []
        def surface(c):
            if t.hands.close_fingers.call_count == 1:
                readings.append(float(c[2]))
                return readings[0], np.zeros(2), None
            return c[2], np.zeros(2), None
        t.vis.tray_surface.side_effect = surface
        t.grasp_handles(self.S)
        self.assertAlmostEqual(readings[-2] - readings[0], .014)
        self.assertAlmostEqual(readings[-1], readings[0])
        self.assertEqual(t.hands.close_fingers.call_count, 2)
        t.hold_tray.assert_called_once()

    def test_failed_trial_with_unconfirmed_landing_cannot_retry(self):
        t = self.prepare_height_retry()
        def surface(c):
            if t.vis.tray_surface.call_count >= 3:
                return c[2] - .0132, np.zeros(2), None
            return c[2], np.zeros(2), None
        t.vis.tray_surface.side_effect = surface
        with self.assertRaisesRegex(B.Abort, '내려놓기 미확인.*자동 재파지 대상 아님'):
            t.grasp_handles(self.S)
        t.vis.relocate.assert_called_once()
        self.assertTrue(t.tray_airborne)
        t.hands.close_fingers.assert_called_once()
        t.hold_tray.assert_not_called()

    def test_no_retry_on_tilt_with_height_error(self):
        t = self.prepare_height_retry()
        t.vis.tray_surface.side_effect = lambda c: (c[2] - .0132, np.array([3.01, 0.]), None)
        with self.assertRaisesRegex(B.Abort, '기울기.*자동 재파지 대상 아님'):
            t.grasp_handles(self.S)
        t.vis.relocate.assert_called_once()
        t.hold_tray.assert_not_called()

    def test_220055_forward_tilt_reverses_then_regrasps_once(self):
        t = self.prepare_height_retry()
        attempts = []
        def surface(c):
            if t.hands.close_fingers.call_count == 1:
                attempts.append(c[2])
                if len(attempts) == 5:
                    return c[2] - .004, np.array([3.101, 0.]), None
            return c[2], np.zeros(2), None
        t.vis.tray_surface.side_effect = surface
        t.grasp_handles(self.S)
        self.assertAlmostEqual(attempts[-2] - attempts[0], .010)
        self.assertAlmostEqual(attempts[-1], attempts[0])
        self.assertEqual(t.vis.relocate.call_count, 2)
        self.assertEqual(t.hands.close_fingers.call_count, 2)
        t.hold_tray.assert_called_once()

    def test_early_tilt_cannot_retry_when_landing_is_unconfirmed(self):
        t = self.prepare_height_retry()
        t.a.handles_only = t.a.no_walk = True
        def surface(c):
            angle = 0. if t.vis.tray_surface.call_count < 5 else 3.101
            return c[2], np.array([angle, 0.]), None
        t.vis.tray_surface.side_effect = surface
        with self.assertRaisesRegex(B.Abort, '내려놓기 미확인'):
            t.grasp_handles(self.S)
        t.vis.relocate.assert_called_once()
        self.assertTrue(t.tray_airborne)
        t.hands.close_fingers.assert_called_once()
        t.hold_tray.assert_not_called()

    def test_retry_once_only_even_if_empty_grip_again(self):
        t = self.prepare_retry()
        t.a.lift = False
        self.bad['right'] = np.array([619, 999, 999, 999, 1000, 999]), 0
        t.hands.close_fingers.side_effect = [self.bad, self.bad]
        with self.assertRaisesRegex(B.Abort, '재시도 실패'):
            t.grasp_handles(self.S)
        self.assertEqual(t.hands.close_fingers.call_count, 2)
        t.hold_tray.assert_not_called()

    def test_partial_open_wait_without_resending(self):
        t = self.prepare_retry()
        t.hands.get.side_effect = [np.array([140, 1000, 0, 0, 0, 192]), np.array(B.H_HANDLE)]
        t.open_for_withdrawal(['right'])
        t.settle.assert_called_once_with(.5)
        t.hands.shape.assert_called_once()
        t.run_path.assert_not_called()
        self.assertFalse(t.handle_release_blocked)

    def test_stuck_finger_does_not_drag_arm_back(self):
        t = self.prepare_retry()
        original = t.hands.get.side_effect
        t.hands.get.side_effect = lambda s: (self.bad['right'][0] if getattr(t, 'handle_release_blocked', False)
                                             else original(s))
        with self.assertRaisesRegex(B.Abort, '펴지지 않아'):
            t.grasp_handles(self.S)
        self.assertEqual(t.run_path.call_count, 5)
        t.await_support = Mock()
        t.finish()
        t.await_support.assert_called_once()
        t.vis.relocate.assert_called_once()

    def test_finger_caught_during_sideways_exit_blocks_rise(self):
        t = self.prepare_retry()
        original = t.hands.get.side_effect
        def get(side):
            if t.run_path.call_count == 6 and side == "left":
                return np.array([140, 1000, 380, 0, 0, 0])
            return original(side)
        t.hands.get.side_effect = get
        with self.assertRaisesRegex(B.Abort, "left 손가락이 펴지지 않아"):
            t.grasp_handles(self.S)
        self.assertEqual(t.run_path.call_count, 6)
        t.vis.relocate.assert_called_once()
        self.assertTrue(t.handle_exit_blocked)

    def test_retry_needs_fresh_caps(self):
        t = self.prepare_retry()
        t.vis.relocate.side_effect = [dict(handles=None)]*3
        with self.assertRaisesRegex(B.Abort, '손잡이 위치'):
            t.grasp_handles(self.S)
        t.hands.close_fingers.assert_called_once()

    def test_failed_release_read_never_starts_retreat(self):
        t = self.prepare_retry()
        t.gripping_handles = True
        t.handle_entry = [([t.rb.q_des.copy()], 1.)]
        t.hands.get.side_effect = TimeoutError("serial timeout")
        t.go_home, t.await_support = Mock(), Mock()
        t.finish()
        t.await_support.assert_called_once()
        t.go_home.assert_not_called()
        t.run_path.assert_not_called()

    def test_no_retry_for_fault(self):
        t = self.prepare_retry()
        t.lift_phase = Mock(side_effect=B.Abort('lowstate 끊김'))
        with self.assertRaisesRegex(B.Abort, 'lowstate'):
            t.grasp_handles(self.S)
        t.hands.close_fingers.assert_called_once()

    def test_no_retry_for_unconfirmed_landing(self):
        t = self.prepare_retry()
        def airborne(*args):
            t.tray_airborne = True
            raise B.HandleGripError('파지 실패')
        t.lift_phase = airborne
        with self.assertRaises(B.HandleGripError):
            t.grasp_handles(self.S)
        t.vis.relocate.assert_called_once()

    def test_thumb_obstruction_retries_from_outside(self):
        t = self.prepare_retry()
        t.a.lift = False
        initial = t.hands.get.side_effect
        def get(side):
            if t.hands.get.call_count == 2:
                return np.array([622, 73, 0, 0, 0, 0])
            return initial(side)
        t.hands.get.side_effect = get
        t.hands.close_fingers.side_effect = [self.good]
        self.bad = self.good
        t.grasp_handles(self.S)
        self.assertEqual(t.vis.relocate.call_count, 2)
        t.hands.close_fingers.assert_called_once()

    def test_reject_spurious_rim_bias(self):
        t = self.t
        t.vis, t.bias, t.a.no_vis = Mock(), {}, False
        t.vis.measure_hand.side_effect = [(np.zeros(3), 'ok'), (np.array([0., .046, 0.]), 'rim')]
        previous = t.bias_h['right'].copy()
        t.vis_correct(list(B.ARM), dict(PL=None, h=None, info=dict(q=None)), [])
        np.testing.assert_array_equal(t.bias_h['right'], previous)

    def test_no_unsafe_fallback(self):
        self.t.body_gap = lambda q, s: .025
        with self.assertRaisesRegex(B.Abort, '몸통'):
            self.t.plan_handle_entry(self.S, self.S['zt'])
        self.t.hands.shape.assert_not_called()

    def test_grasp_only_preserves_original_pitch(self):
        self.t.a.lift = False
        moves = self.t.plan_handle_entry(self.S, self.S['zt'])
        for side in B.ARM:
            _, R = self.kin.palm(side, moves[-1][0][-1])
            self.assertAlmostEqual(np.degrees(np.arcsin(-R[2, 0])), 20., delta=.3)

    def test_index_edges_below_caps_without_pinching(self):
        t = self.t
        moves = t.plan_handle_entry(self.S, self.S['zt'])
        grip = moves[-1][0][-1]
        c, yaw = B.tray_lift.tray_pose(self.S['handles'], B.TRAY_CENTRE_AHEAD, self.S['zt'] + self.S['tray_h'])
        legs, _ = B.tray_lift.plan(t.kin, grip, c, yaw, t.body_gap, B.BODY_MIN)
        for side in B.ARM:
            p, R = t.kin.palm(side, grip)
            n, up, f = t.bias_h[side]
            palm = p + R @ [f, B.SIGN[side]*n, up]
            handle = self.S['handles'][side]
            post = handle['axis'] - palm[:2]
            forward = R[:2, 0] / np.linalg.norm(R[:2, 0])
            self.assertAlmostEqual(post @ forward, .013, delta=.001)
            self.assertAlmostEqual(post @ (B.SIGN[side] * R[:2, 1]), .017, delta=.001)
            gap = B.tray_lift.index_gap(side, palm, R, handle, self.S['zt'], yaw)
            self.assertAlmostEqual(gap, .005, delta=.001)
            off = dict(handle, cap=np.array(handle['cap']) + [.06, 0])
            with self.assertRaisesRegex(B.tray_lift.LiftError, '검지'):
                B.tray_lift.index_gap(side, palm, R, off, self.S['zt'], yaw)
            p, R = t.kin.palm(side, legs[0].way[-1])
            palm = p + R @ [f, B.SIGN[side]*n, up]
            gap = B.tray_lift.index_gap(side, palm, R, handle, self.S['zt'], yaw)
            self.assertAlmostEqual(gap, 0., delta=.0015)

    def test_evening_lift_with_front_sag(self):
        # 1220_203155, scene_06 plus cap shifts from raw_10/11. The grasp
        # joints and the signed direction of the 3.1-degree tilt were not saved.
        t = self.t
        r, p = np.radians([.3, 2.3])
        t.kin = B.Kin()
        t.kin.set_up([-np.sin(p), np.cos(p)*np.sin(r), np.cos(p)*np.cos(r)])
        t.rb.q_des = np.array([-.346, -.020, .018, .612, -.289, .027, -.367, .017, -.015, .619,
                               -.295, -.022, -.0001, -.0004, -.0372, .214, .688, .171, .230, -.636,
                               .063, -.341, .200, -.423, .110, -.251, .446, .342, -.155])
        t.bias_h = dict(left=np.array([-.016, 0., -.026]), right=np.array([-.018, -.013, -.032]))
        scene = dict(zt=.7323, tray_h=.00276, lid=np.array([.453, .110, .856]), handles={
            'left': dict(axis=[.32406, .21655], cap=[.33896, .21455], h_puck=.047, h_top=.12960),
            'right': dict(axis=[.34564, -.09260], cap=[.35394, -.08680], h_puck=.047, h_top=.12927)})
        start = t.plan_handle_entry(scene, scene['zt'])[-1][0][-1]
        for side in B.ARM:
            _, R = t.kin.palm(side, start)
            self.assertAlmostEqual(np.degrees(np.arcsin(-R[2, 0])), 12., delta=.3)
        c, yaw = B.tray_lift.tray_pose(scene['handles'], B.TRAY_CENTRE_AHEAD, .728)
        legs, _ = B.tray_lift.plan(t.kin, start, c, yaw, t.body_gap, B.BODY_MIN)
        first = legs[0]
        _, gap = B.tray_lift.relevel(t.kin, first.way[-1], first, legs[1:], t.body_gap,
                                     B.BODY_MIN, [1., 0.])
        self.assertGreaterEqual(gap, B.BODY_MIN)

    def test_214714_spread_survives_repeated_pitch_corrections(self):
        # Approximate raw_03 and both cap shifts. Relative forces are not recorded.
        t, L = self.t, B.tray_lift
        r, p = np.radians([.1, 2.4])
        t.kin = B.Kin()
        t.kin.set_up([-np.sin(p), np.cos(p)*np.sin(r), np.cos(p)*np.cos(r)])
        t.rb.q_des = np.array([-.3565, -.0279, .0198, .6029, -.2786, .0238, -.3705, .0187, -.0121,
                               .6150, -.294, -.0236, -.00044, .001, -.0359, -.023, .5893, .0504,
                               .2143, -.5509, .2151, -.155, -.1194, -.498, .0288, .1789, .4896, .2903, .0323])
        t.bias_h = dict(left=np.array([-.029, -.007, -.030]), right=np.array([-.027, -.022, -.034]))
        scene = dict(zt=.7342, tray_h=.0037, lid=np.array([.490, .023, .858]), handles={
            'left': dict(axis=[.3647, .1801], cap=[.3789, .1721], h_puck=.047, h_top=.12756),
            'right': dict(axis=[.387, -.127], cap=[.3989, -.1216], h_puck=.047, h_top=.12861)})
        start = t.plan_handle_entry(scene, scene['zt'])[-1][0][-1]
        c, yaw = L.tray_pose(scene['handles'], B.TRAY_CENTRE_AHEAD, .7283)
        legs, _ = L.plan(t.kin, start, c, yaw, t.body_gap, B.BODY_MIN)
        for i, pitch in [(0, .66), (0, .35), (0, .37), (1, .62)]:
            q = legs[i].way[-1]
            legs[i:], gap = L.relevel(t.kin, q, legs[i], legs[i+1:], t.body_gap, B.BODY_MIN, [pitch, 0.])
            self.assertGreaterEqual(gap, B.BODY_MIN)
            self.assertEqual(legs[i].outward, 0.)
            self.assertAlmostEqual(sum(l.outward for l in legs[i+1:]), .002 - i*.001)
            t.check_index_overlap(scene['handles'], legs[i+1].way)
        for s in B.ARM:
            before = t.kin.palm(s, legs[0].way[-1])[0]
            for leg in legs[2:-2]:
                offset = t.kin.palm(s, leg.way[-1])[0] - before
                self.assertAlmostEqual(-B.SIGN[s] * (offset @ L.turn(yaw)[:, 1]), .002, delta=.0002)

    def test_thumb_stays_flexed_while_closing(self):
        h = B.Hands.__new__(B.Hands)
        h.live = True
        state = np.array(B.H_HANDLE, dtype=float)
        history = []
        h.get = lambda side: state.copy()
        def command(side, pos, speed):
            state[:] = pos
            history.append(pos.copy())
        h.set = command
        with patch.object(B.time, 'sleep'):
            h.close_fingers(['right'], 1000, 650, thumb_start=B.HANDLE_THUMB)
        self.assertTrue(all(pos[0] >= B.HANDLE_THUMB and pos[1] == 1000 for pos in history))
        self.assertEqual(history[-1][0], 650)
