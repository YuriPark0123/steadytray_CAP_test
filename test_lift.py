"""Offline SteadyTray lift regression. No DDS, camera or serial connection."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import bottle_to_tray as B
import tray_lift as L

# These tests check the tray tilt stops, which are off by default since 12-21 (--tilt-guard turns them on).
B.TRAY_TILT_GUARD = True


class LiftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = B.Kin()
        r, p = np.radians([.2, 2.5])
        cls.kin.set_up([-np.sin(p), np.cos(p)*np.sin(r), np.cos(p)*np.cos(r)])

    def setUp(self):
        # 1220_134823, scene_05. Grasp joints approximated by IK from raw_10
        # and the logged hand corrections. No measured lift was available.
        self.handles = dict(left=dict(axis=[.3664, .2296]), right=dict(axis=[.391, -.081]))
        self.c, self.a = L.tray_pose(self.handles, B.TRAY_CENTRE_AHEAD, .733)
        self.q = np.array([-.37, -.034, .025, .603, -.27, .04, -.36, .033, -.021, .613, -.307, -.019,
                           -.0002, -.0031, -.038, .0623, .4335, -.0143, .0973, -.4228, .189, -.0455,
                           -.1332, .0311, .2833, .0921, .1225, .3641, -.3449])
        t = self.t = B.Task.__new__(B.Task)
        t.payload_half = .032
        t.kin = self.kin
        t.bias_h = {s: np.array(B.HAND_BIAS0) for s in B.ARM}
        t.live = True  # exercise the control loop with an ideal follower
        t.engaged = t.gripping_handles = True
        t.recovering = t.returning_right = t.tray_airborne = False
        t.a = SimpleNamespace(step=False, hold=0)
        t.rb = SimpleNamespace(q=self.q.copy(), q_des=self.q.copy(), fault=None, int_on=False,
                               legs_quiet_for=lambda: 10, disengage=Mock())
        t.vis, t.hands = Mock(), Mock()
        t.vis.tray_surface.side_effect = lambda c: (c[2], np.zeros(2), None)
        t.vis.motion_surface.side_effect = lambda c: t.vis.tray_surface(c)
        self.grips = {s: (np.array([380, 990, 730, 743, 666, 451]), 4) for s in B.ARM}
        t.hands.get.side_effect = lambda s: self.grips[s][0]
        t.hands.status.side_effect = lambda s: (self.grips[s][0], np.zeros(6), [])
        t.hold_tray = Mock()
        self.trace = []

    def follow(self, seconds):
        self.t.rb.q = self.t.rb.q_des.copy()
        self.trace.append(self.t.rb.q)

    def run_lift(self, follow=None):
        with patch.object(B.time, 'sleep', side_effect=follow or self.follow):
            self.t.lift_phase(self.handles, self.c[2], self.grips)

    def test_defaults(self):
        for flags, enabled in [([], True), (['--handles-only'], True), (['--plan'], True),
                               (['--no-lift'], False)]:
            with patch.object(B.sys, 'argv', ['test'] + flags), patch.object(B, 'Task') as task, patch.object(B, 'live_session'):
                with self.assertRaises(SystemExit) as ex:
                    B.main()
                self.assertEqual(ex.exception.code, 0)
                self.assertEqual(task.call_args.args[0].lift, enabled)

    def test_ease_out_then_hold_spacing(self):
        legs, gap = L.plan(self.kin, self.q, self.c, self.a, self.t.body_gap, B.BODY_MIN)
        self.assertGreaterEqual(gap, B.BODY_MIN)
        np.testing.assert_allclose([l.centre[2] - self.c[2] for l in legs[:-2]], [0., .0025, .005, .010, .014, .018, .025])
        np.testing.assert_allclose(legs[-2].centre[:2], self.c[:2])
        np.testing.assert_allclose(legs[-1].centre - self.kin.RLW @ self.kin.m.body('pelvis').pos, L.CARRY)
        left, right = (self.kin.palm(s, self.q)[0] for s in B.ARM)
        np.testing.assert_allclose([l.outward for l in legs], [0, .001, .001, 0, 0, 0, 0, 0, 0])
        start = self.q
        lateral = L.turn(self.a)[:, 1]
        expected_width = np.linalg.norm(left-right)
        for i, leg in enumerate(legs):
            for q in self.t.joint_samples(start, leg.way):
                np.testing.assert_array_equal(q[:15], self.q[:15])
                l, r = (self.kin.palm(s, q)[0] for s in B.ARM)
                self.assertGreaterEqual(np.linalg.norm(l-r), expected_width - .0005)
                self.assertLessEqual(np.linalg.norm(l-r), expected_width + 2*leg.outward + .0005)
            if i in (1, 2):
                for s in B.ARM:
                    delta = self.kin.palm(s, leg.way[-1])[0] - self.kin.palm(s, start)[0]
                    self.assertAlmostEqual(-B.SIGN[s] * (delta @ lateral), .001, delta=.0001)
                    self.assertAlmostEqual(delta[2], .0025, delta=.0002)
            start = leg.way[-1]
            expected_width += 2*leg.outward
        pivot = (left + right) / 2
        angle = np.radians(1.5)
        pitch = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]])
        for s in B.ARM:
            p, R = self.kin.palm(s, self.q)
            _, first = self.kin.palm(s, legs[0].way[-1])
            self.assertGreater(first[2, 0], R[2, 0] + .019)
            end, orient = self.kin.palm(s, legs[-1].way[-1])
            expected = legs[-1].centre + [0, 0, .004] + L.turn(-self.a) @ (pivot-self.c) + pitch @ L.turn(-self.a) @ (p-pivot)
            expected[1] -= B.SIGN[s] * .002
            np.testing.assert_allclose(end, expected, atol=.001)
            np.testing.assert_allclose(orient, pitch @ L.turn(-self.a) @ R, atol=.005)

    def test_bad_grip_or_clearance_prevents_motion(self):
        self.grips['left'] = self.grips['left'][0], 2
        with self.assertRaisesRegex(B.Abort, '파지'):
            self.run_lift()
        self.grips['left'] = self.grips['left'][0], 4
        self.t.body_gap = lambda q, s: .025 if s == 'left' else .06
        with self.assertRaisesRegex(L.LiftError, '몸통'):
            self.run_lift()
        np.testing.assert_array_equal(self.t.rb.q_des, self.q)
        self.assertFalse(self.t.tray_airborne)

    def test_212049_initially_high_index_does_not_get_an_extra_boost(self):
        # Both arms reach their planned contact poses. Unequal travel alone
        # does not imply a remaining gap under the left cap.
        t = self.t
        t.bias_h = dict(left=np.array([-.023, -.005, -.041]), right=np.array([-.019, -.025, -.026]))
        for s, dz in zip(B.ARM, [.003, -.001]):
            p, R = self.kin.palm(s, self.q)
            t.rb.q = self.kin.ik(s, p + [0., 0., dz], R, t.rb.q)[0]
        commands = []
        def surface(c):
            commands.append((c[2], t.rb.q_des.copy(), t.index_heights()))
            return c[2], L.turn(self.a)[:2, :2] @ [2.1, -.1], None
        t.vis.tray_surface.side_effect = surface
        def follow(seconds):
            if t.tray_airborne:
                self.follow(seconds)
        with patch.object(L, 'seat_one', wraps=L.seat_one) as seat:
            self.run_lift(follow)
        seat.assert_not_called()
        self.assertAlmostEqual(commands[2][0] - self.c[2], .0025)
        travel = commands[1][2] - commands[0][2]
        self.assertGreater(travel[1] - travel[0], .003)
        np.testing.assert_allclose(t.rb.q_des, self.q)
        t.hands.set.assert_not_called()

    def test_seat_limits_and_direction(self):
        self.assertEqual(L.seat_step([.001, .005], [0, 0], [2.1, -.1], .001), ('left', .002))
        self.assertEqual(L.seat_step([.005, .001], [0, 0], [2.1, .1], .001), ('right', .002))
        for rise, tracking, tilt, z in [
                ([.001, .005], [-.004, 0], [2.1, 0], 0),
                ([.001, .005], [0, 0], [2.6, 0], 0),
                ([.001, .005], [0, 0], [2.1, -.8], 0),
                ([.001, .005], [0, 0], [2.1, 0], .006),
                ([.0045, .005], [0, 0], [2.1, 0], 0)]:
            self.assertIsNone(L.seat_step(rise, tracking, tilt, z))

    def test_221436_travel_is_not_height_above_planned_grasp(self):
        # Wrist offsets +4/-8 mm are a proxy here. Real index orientation
        # at closure was not saved. The shorter move ends higher.
        t = self.t
        t.index_heights = Mock(side_effect=[np.array([.004, -.008]), np.zeros(2),
                                            np.array([.0041, .0014]), np.array([.0041, .0034])])
        t.vis.tray_surface.side_effect = lambda c: (c[2], L.turn(self.a)[:2, :2] @ [1.8, .3], None)
        with patch.object(L, 'seat_one', wraps=L.seat_one) as seat:
            self.run_lift()
        seat.assert_called_once()
        self.assertEqual(seat.call_args.args[-2], 'right')
        self.assertAlmostEqual(seat.call_args.args[-1], .002)
        t.hold_tray.assert_called_once()

    def test_221431_preload_balances_vertical_errors_below_15_mm(self):
        t = self.t
        for s, dz in zip(B.ARM, [.004, -.008]):
            p, R = self.kin.palm(s, self.q)
            t.rb.q = self.kin.ik(s, p + [0, 0, dz], R, t.rb.q)[0]
        readings = []
        def surface(c):
            readings.append((t.tray_airborne, t.palm_offsets()[:, 2].copy()))
            return c[2], np.zeros(2), None
        def follow(seconds):
            if not t.tray_airborne:
                np.testing.assert_array_equal(t.rb.q_des, self.q)
            if t.rb.int_on:
                self.follow(seconds)
        t.vis.tray_surface.side_effect = surface
        self.run_lift(follow)
        self.assertGreater(np.ptp(readings[0][1]), .011)
        self.assertFalse(readings[1][0])
        np.testing.assert_allclose(readings[1][1], 0., atol=.0001)
        t.hold_tray.assert_called_once()

    def test_221439_no_roll_command_for_small_sign_change(self):
        change = L.rise_step(np.array([1.6, .4]), np.array([1.7, -.3]), np.array([.75, 0.]), .001)
        np.testing.assert_allclose(change, [.75, 0.])
        change = L.rise_step(np.array([1.6, .8]), np.array([1.7, -.3]), np.array([.75, 0.]), .001)
        self.assertGreater(change[1], 0.)

    def test_no_repeated_raise_if_index_does_not_move(self):
        self.t.index_heights = Mock(side_effect=[np.zeros(2), np.zeros(2), np.array([.001, .005]), np.array([.0012, .005])])
        with patch.object(L, 'seat_one', wraps=L.seat_one) as correction:
            self.run_lift()
        correction.assert_called_once()
        np.testing.assert_allclose(self.t.rb.q_des, self.q)

    def test_precision_on_small_tilt_excess(self):
        self.t.vis.tray_surface.side_effect = lambda c: (c[2], np.array([3.012, 0.]), None)
        with self.assertRaisesRegex(B.Abort, '측정 3.012°'):
            self.run_lift()
        self.assertFalse(self.t.tray_airborne)

    def test_level_step_bias_deadband_and_limits(self):
        zero = np.zeros(2)
        base = np.array([1.7, 0.])
        for low in (base, base + [.2, 0.], base / 2, np.array([0., -.4])):
            np.testing.assert_array_equal(L.level_step(low, base, zero), zero)
        np.testing.assert_allclose(L.level_step(np.array([2.9, 0.]), base, zero), [.9, 0.])
        np.testing.assert_allclose(L.level_step(np.array([1.7, 1.]), base, zero), [0., .75])
        np.testing.assert_allclose(L.level_step(np.array([-2., 0.]), base, [-1.8, 0.]), [-.2, 0.])
        np.testing.assert_allclose(L.level_step(np.array([0., -2.]), zero, [0., -.7]), [0., -.3])
        self.assertAlmostEqual(np.linalg.norm(L.level_step(np.array([2., 2.]), zero, zero)), 1.)

    def test_220033_pitch_during_rise_before_front_sags(self):
        # 1220_215945 angles through +2.5 mm, then ideal tracking.
        poses = []
        def surface(c):
            poses.append(self.t.rb.q_des.copy())
            angles = [[1.4, -.6], [1.4, -.3], [1.5, -.2]]
            low = angles[len(poses)-1] if len(poses) <= 3 else [0., 0.]
            return c[2], L.turn(self.a)[:2, :2] @ low, None
        self.t.vis.tray_surface.side_effect = surface
        self.run_lift()
        for i in (2, 3):
            for s in B.ARM:
                p0, R0 = self.kin.palm(s, poses[i-1])
                p, R = self.kin.palm(s, poses[i])
                delta = L.turn(-self.a) @ R @ R0.T @ L.turn(self.a)
                self.assertAlmostEqual(np.degrees(delta[2, 0]), .75, delta=.06)
                self.assertAlmostEqual(-B.SIGN[s]*((p-p0) @ L.turn(self.a)[:, 1]), .001, delta=.0001)
                self.assertAlmostEqual(p[2] - p0[2], .0025, delta=.0005)
        np.testing.assert_allclose(self.t.rb.q_des, self.q)
        self.t.hands.squeeze.assert_not_called()
        self.t.hold_tray.assert_called_once()

    def test_front_support_shares_pitch_limit(self):
        for low, applied in [([-.8, 0], 0), ([.9, 0], 0), ([1.7, 2], 0), ([1.9, 0], 1.5), ([2., 0], -.3)]:
            self.assertEqual(L.support_step(low, applied), 0.)
        self.assertAlmostEqual(L.support_step([1.6, 0], 1.3), .2)
        self.assertAlmostEqual(L.level_step(np.array([2.7, 0]), np.zeros(2), np.array([1.5, 0]))[0], .5)

    def test_220033_wait_for_tracking_before_seating_left(self):
        t = self.t
        poses = []
        def surface(c):
            poses.append(t.rb.q_des.copy())
            return c[2], L.turn(self.a)[:2, :2] @ [.7, -.3], None
        t.vis.tray_surface.side_effect = surface
        t.index_heights = Mock(side_effect=[np.zeros(2), np.zeros(2), np.array([.0021, .0055]),
                                            np.array([.0031, .0055]), np.array([.005, .0055])])
        def offsets():
            return np.array([[0., 0., -.002], [0., 0., -.003]]) if len(poses) == 2 else np.zeros((2, 3))
        t.palm_offsets = offsets
        with patch.object(L, "seat_one", wraps=L.seat_one) as seat:
            self.run_lift()
        np.testing.assert_array_equal(poses[1], poses[2])
        seat.assert_called_once()
        self.assertEqual(seat.call_args.args[-2], 'left')
        self.assertAlmostEqual(seat.call_args.args[-1], .0019)

    def test_correct_pitch_and_roll_before_continuing(self):
        # A nose-down, left-down plane at the first stop.
        readings = []
        def surface(c):
            readings.append((c.copy(), self.t.rb.q_des.copy()))
            if len(readings) == 2:
                return c[2], L.turn(self.a)[:2, :2] @ [1.6, 1.2], None
            return c[2], np.zeros(2), None
        self.t.vis.tray_surface.side_effect = surface
        self.run_lift()
        self.t.hold_tray.assert_called_once()
        np.testing.assert_array_equal(readings[1][0], readings[2][0])
        self.assertAlmostEqual(readings[3][0][2] - self.c[2], .0025)
        for index, yaw in ((2, self.a), (3, self.a), (-2, 0.)):
            c, q = readings[index]
            # Relative rotations must stay with the tray through final yaw.
            dz = []
            for s in B.ARM:
                p0, R0 = self.kin.palm(s, readings[1][1])
                p, R = self.kin.palm(s, q)
                delta = L.turn(-yaw) @ R @ R0.T @ L.turn(self.a)
                np.testing.assert_allclose(np.degrees(delta[2, :2]), [.8, .6], atol=.12)
                dz.append(p[2] - p0[2] - (c[2] - readings[1][0][2]))
            self.assertGreater(dz[0], dz[1])
            # Never add height while rotating to correct the sag.
            self.assertAlmostEqual(np.mean(dz), 0., delta=.0005)
        np.testing.assert_allclose(self.t.rb.q_des, self.q)

    def test_204943_recheck_before_next_rise(self):
        # Feed the 1220_204716 slopes at the new, smaller rise increments.
        readings = []
        def surface(c):
            readings.append((c[2], self.t.rb.q_des.copy()))
            samples = [(.728, 1.2, -.6), (.7314, .9, -.6), (.732, 2.5, -.5)]
            if len(readings) <= len(samples):
                z, front, left = samples[len(readings)-1]
                return z, L.turn(self.a)[:2, :2] @ [front, left], None
            return c[2], np.zeros(2), None
        self.t.vis.tray_surface.side_effect = surface
        self.run_lift()
        np.testing.assert_allclose([z for z, q in readings[:5]], [.733, .728, .7305, .7305, .733])
        for side in B.ARM:
            p1, _ = self.kin.palm(side, readings[1][1])
            p2, R2 = self.kin.palm(side, readings[2][1])
            p3, R3 = self.kin.palm(side, readings[3][1])
            self.assertAlmostEqual(p2[2] - p1[2], .0025, delta=.0005)
            self.assertAlmostEqual(p3[2] - p2[2], 0., delta=.0005)
            self.assertGreater(R3[2, 0], R2[2, 0] + .012)
        np.testing.assert_allclose(self.t.rb.q_des, self.q)

    def test_tilt_limit_on_recheck_reverses_correction(self):
        self.t.vis.tray_surface.side_effect = [
            (.733, np.array([1.7, 0.]), None), (.743, np.array([2.6, 0.]), None),
            (.743, np.array([2.2, 2.2]), None), (.733, np.array([1.9, 0.]), None)]
        with self.assertRaisesRegex(B.Abort, '3° 초과.*3.111°'):
            self.run_lift()
        np.testing.assert_allclose(self.t.rb.q_des, self.q)
        self.assertFalse(self.t.tray_airborne)
        self.t.hold_tray.assert_not_called()

    def test_finger_shift_during_lift_blocks_next_rise(self):
        def status(side):
            pos = self.grips[side][0].copy()
            if side == 'left' and self.t.tray_airborne:
                pos[2] += 151
            return pos, np.zeros(6), []
        self.t.hands.status.side_effect = status
        with self.assertRaisesRegex(B.Abort, 'left 손잡이 파지'):
            self.run_lift()
        self.t.hold_tray.assert_not_called()
        self.t.hands.shape.assert_not_called()

    def test_blocked_correction_returns_without_continuing(self):
        def surface(c):
            if self.t.vis.tray_surface.call_count == 2:
                self.t.body_gap = lambda q, s: .020
                return c[2], np.array([2., 0.]), None
            return c[2], np.zeros(2), None
        self.t.vis.tray_surface.side_effect = surface
        with self.assertRaisesRegex(L.LiftError, '몸통'):
            self.run_lift()
        self.assertEqual(self.t.vis.tray_surface.call_count, 3)
        np.testing.assert_allclose(self.t.rb.q_des, self.q)

    def test_no_second_take_up_after_wrist_lag(self):
        def surface(c):
            rise = c[2] - self.c[2]
            return c[2] - (.008 if .001 < rise < .030 else 0), np.zeros(2), None
        self.t.vis.tray_surface.side_effect = surface
        with patch.object(L, 'relevel', wraps=L.relevel) as relevel:
            self.run_lift()
            relevel.assert_not_called()
        self.t.hands.set.assert_not_called()
        self.t.hands.squeeze.assert_not_called()
        np.testing.assert_allclose(self.t.rb.q_des, self.q)

    def test_index_required_even_if_three_other_fingers_grip(self):
        for pos in (90, 980):
            self.grips['right'][0][2] = pos
            with self.assertRaisesRegex(B.Abort, 'right 손잡이 파지'):
                self.run_lift()
            np.testing.assert_allclose(self.t.rb.q_des, self.q)

    def test_round_trip(self):
        self.run_lift()
        self.t.hold_tray.assert_called_once()
        self.assertFalse(self.t.tray_airborne)
        np.testing.assert_allclose(self.t.rb.q_des, self.q)

    def test_keep_grip_checks_payload_and_interpolated_yaw_during_centering(self):
        for error in ('none', 'slip', 'missing', 'tilt'):
            with self.subTest(error=error):
                self.setUp()
                t = self.t
                t.a.keep_grip = True
                goal = t.kin.RLW @ t.kin.m.body('pelvis').pos + L.CARRY
                samples = []
                def surface(c):
                    u = (c[1]-self.c[1])/(goal[1]-self.c[1])
                    rotation = L.turn(self.a*(1-u))[:2,:2]
                    t.vis.payload = c[:2] + rotation @ [.018, -.015]
                    angle = 0.
                    if 0.01 < u < .99:
                        samples.append(u)
                        if error == 'slip':
                            t.vis.payload += [.014,0.]
                        if error == 'missing':
                            t.vis.payload = None
                        if error == 'tilt':
                            angle = 3.01
                    return c[2], np.array([angle, 0.]), c[:2] + rotation @ [.095, .065]
                t.vis.tray_surface.side_effect = surface
                if error == 'none':
                    self.run_timed_lift()
                    t.hold_tray.assert_called_once()
                    self.assertGreater(len(samples), 5)
                else:
                    with self.assertRaises(B.Abort):
                        self.run_timed_lift()
                    t.hold_tray.assert_not_called()
                    self.assertEqual(len(samples), 1)
                self.assertFalse(t.tray_airborne)
                np.testing.assert_allclose(t.rb.q_des, self.q)

    def test_keep_grip_does_not_center_with_unresolved_resting_tilt(self):
        t = self.t
        t.a.keep_grip = True
        def surface(c):
            np.testing.assert_allclose(c[:2], self.c[:2])
            t.vis.payload = c[:2].copy()
            return c[2], np.array([1.5, 0.]), c[:2]
        t.vis.tray_surface.side_effect = surface
        with self.assertRaisesRegex(B.Abort, "수평 목표 미달"):
            self.run_timed_lift()
        t.hold_tray.assert_not_called()
        self.assertFalse(t.tray_airborne)
        np.testing.assert_allclose(t.rb.q_des, self.q)

    def test_keep_grip_rejects_initial_payload_away_from_tray(self):
        self.t.a.keep_grip = True
        self.t.vis.payload = self.c[:2]+[.09,0]
        self.t.vis.tray_surface.side_effect = lambda c: (c[2],np.zeros(2),c[:2])
        with self.assertRaisesRegex(B.Abort, "물체 태그"):
            self.run_lift()
        self.assertFalse(self.t.tray_airborne)
        self.t.hold_tray.assert_not_called()

    def test_021234_recheck_while_seating_never_advances_or_masks_limit(self):
        for angle, error in [(2.55, B.EarlySag), (3.095, B.TrayTiltError)]:
            with self.subTest(angle=angle):
                self.setUp()
                t = self.t
                t.a.keep_grip = True
                commands = []
                def sample(c):
                    t.vis.payload = c[:2].copy()
                    low = [2., -.6]
                    if t.tray_airborne and len(commands) < 2:
                        commands.append(t.rb.q_des.copy())
                        low = [2.5 if len(commands) == 1 else angle, -.25]
                    return c[2], L.turn(self.a)[:2,:2] @ low, c[:2]
                t.vis.tray_surface.side_effect = sample
                with self.assertRaises(error):
                    self.run_timed_lift()
                self.assertEqual(len(commands), 2)
                np.testing.assert_array_equal(*commands)
                self.assertFalse(t.tray_airborne)
                np.testing.assert_allclose(t.rb.q_des, self.q)
                t.hands.shape.assert_not_called()

    def test_020805_two_sag_samples_reverse_before_limit_with_grip_intact(self):
        t = self.t
        t.a.keep_grip = True
        samples = iter([(2.6,-.8),(2.4,-.7),(3.6,-.9)])
        seen = []
        def surface(c):
            t.vis.payload = c[:2].copy()
            if c[2]-self.c[2] >= .004:
                low = next(samples)
                seen.append(low)
                return self.c[2]+.002, L.turn(self.a)[:2,:2] @ low, c[:2]
            return c[2], L.turn(self.a)[:2,:2] @ [1.8,-.7], c[:2]
        t.vis.tray_surface.side_effect = surface
        with self.assertRaises(B.EarlySag):
            self.run_timed_lift()
        self.assertEqual(len(seen), 2)
        self.assertFalse(t.tray_airborne)
        np.testing.assert_allclose(t.rb.q_des, self.q)
        t.hands.shape.assert_not_called()

    def test_keep_grip_finish_only_releases_after_command_and_landing(self):
        t = self.t
        t.holding = False
        t.a.keep_grip = True
        t.retained_grip = self.grips
        t.landed_pose = self.c.copy(), self.a
        t.check_tray, t.confirm_landing = Mock(), Mock()
        t.go_home, t.release_handles = Mock(), Mock()
        lines = iter(["\n", "RELEASE\n"])
        def read():
            t.go_home.assert_not_called()
            t.release_handles.assert_not_called()
            t.rb.disengage.assert_not_called()
            return next(lines)
        with patch.object(B.select, "select", return_value=([1],[],[])), patch.object(B.sys, "stdin") as stdin:
            stdin.readline.side_effect = read
            t.finish()
        self.assertEqual(t.check_tray.call_count, 2)
        t.confirm_landing.assert_called_once()
        t.release_handles.assert_called_once()
        t.go_home.assert_called_once()
        t.rb.disengage.assert_called_once()

    def test_keep_grip_finish_cannot_release_if_landing_lost(self):
        t = self.t
        t.a.keep_grip = True
        t.retained_grip = self.grips
        t.landed_pose = self.c.copy(), self.a
        t.check_tray = Mock(side_effect=B.Abort("기울기 확인 실패"))
        t.await_support, t.go_home, t.release_handles = Mock(), Mock(), Mock()
        t.finish()
        t.await_support.assert_called_once()
        t.go_home.assert_not_called()
        t.release_handles.assert_not_called()
        t.rb.disengage.assert_not_called()

    def run_timed_lift(self):
        clock = [0.]
        def advance(seconds):
            clock[0] += seconds
            self.follow(seconds)
        with patch.object(B.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(B.time, "sleep", side_effect=advance):
            self.t.lift_phase(self.handles, self.c[2], self.grips)

    def test_continuous_vertical_rise_with_sensor_checks(self):
        t = self.t
        steady, moving = [], []
        def sample(c, readings):
            readings.append(c[2] - self.c[2])
            return c[2], np.zeros(2), None
        t.vis.tray_surface.side_effect = lambda c: sample(c, steady)
        t.vis.motion_surface.side_effect = lambda c: sample(c, moving)
        self.run_timed_lift()
        rises = np.array(moving)
        self.assertGreater(len(rises), 50)
        self.assertTrue(np.all(np.diff(rises) >= 0.))
        self.assertLess(max(np.diff(rises)), .0015)
        self.assertFalse(any(0. < h < .0249 for h in steady))
        self.assertTrue(any(abs(h - .025) < 1e-6 for h in steady))
        self.assertGreater(max(rises), .05)
        t.hold_tray.assert_called_once()
        np.testing.assert_array_equal(t.rb.q_des, self.q)

    def test_222707_slower_wrist_limits_speed_without_raising_target(self):
        self.assertEqual(L.rise_rate([-.008, -.006], .009, [ .5, -.3]), .25)
        self.assertAlmostEqual(L.rise_rate([0., 0.], .009, [0., 0.]), .25)
        self.assertAlmostEqual(L.rise_rate([-.004, 0.], 0., [0., 0.]), .625)
        self.assertEqual(L.rise_rate([0., 0.], .001, [0., 0.]), 1.)
        with self.assertRaises(L.LiftError):
            L.rise_rate([np.nan, 0.], .001, [0., 0.])
        samples = []
        def surface(c):
            h = c[2] - self.c[2]
            samples.append(h)
            return c[2] - (.009 if .010 <= h < .018 else 0.), np.zeros(2), None
        self.t.vis.motion_surface.side_effect = surface
        self.run_timed_lift()
        self.assertGreater(len([s for s in samples if .010 <= s < .018]), 30)
        self.assertLess(max(samples), .07)
        self.t.hold_tray.assert_called_once()
        np.testing.assert_array_equal(self.t.rb.q_des, self.q)

    def test_mid_segment_tilt_reverses_only_sent_commands(self):
        t = self.t
        seen = []
        def sample(c):
            seen.append(c[2] - self.c[2])
            return c[2], np.array([3.4 if seen[-1] > .007 else 0., 0.]), None
        t.vis.motion_surface.side_effect = sample
        with self.assertRaisesRegex(B.TrayTiltError, '3.400'):
            self.run_timed_lift()
        self.assertLess(max(seen), .009)
        self.assertFalse(t.tray_airborne)
        t.hold_tray.assert_not_called()
        np.testing.assert_allclose(t.rb.q_des, self.q, atol=1e-9)

    def test_221440_moving_breach_logs_direction_and_height(self):
        t = self.t
        def motion(c):
            angle = 3.59 if c[2] - self.c[2] > .003 else 0.
            return c[2], L.turn(self.a)[:2, :2] @ [angle, 0.], None
        t.vis.motion_surface.side_effect = motion
        with patch.object(B, "log") as output, self.assertRaisesRegex(B.TrayTiltError, "3.590"):
            self.run_timed_lift()
        lines = [str(call.args[0]) for call in output.call_args_list]
        self.assertTrue(any("상승 중 주의" in line and "진행 목표 +3." in line for line in lines))
        self.assertTrue(any("3.590 deg" in line and "낮은 쪽(앞/왼쪽) +3.6" in line for line in lines))
        np.testing.assert_allclose(t.rb.q_des, self.q)
        self.assertFalse(t.tray_airborne)

    def test_follow_low_side_and_front_while_raising_both_hands(self):
        t = self.t
        poses = []
        def sample(c):
            poses.append(t.rb.q_des.copy())
            low = [1.2, .8] if len(poses) == 2 else [0., 0.]
            return c[2], L.turn(self.a)[:2, :2] @ low, None
        t.vis.motion_surface.side_effect = sample
        with patch.object(L, 'relevel', wraps=L.relevel) as stationary:
            self.run_lift()
        stationary.assert_not_called()
        dz = []
        for side in B.ARM:
            p, R = self.kin.palm(side, poses[1])
            up, new_R = self.kin.palm(side, poses[2])
            dz.append(up[2] - p[2])
            relative = L.turn(-self.a) @ new_R @ R.T @ L.turn(self.a)
            self.assertGreater(relative[2, 0], .008)
        self.assertGreater(dz[0], dz[1])
        self.assertGreater(dz[1], 0.)
        self.assertAlmostEqual(np.mean(dz), .005, delta=.0003)

    def test_loss_of_motion_frames_stops_and_rechecks_landing(self):
        t = self.t
        t.vis.motion_surface.side_effect = B.Abort('영상 수신 실패')
        with self.assertRaisesRegex(B.Abort, '영상 수신 실패'):
            self.run_timed_lift()
        t.vis.motion_surface.assert_called_once()
        self.assertFalse(t.tray_airborne)
        t.hold_tray.assert_not_called()
        np.testing.assert_array_equal(t.rb.q_des, self.q)

    def test_partial_interrupt(self):
        def interrupt(seconds):
            self.follow(seconds)
            if len(self.trace) == 80:
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_lift(interrupt)
        self.t.hold_tray.assert_not_called()
        self.assertFalse(self.t.tray_airborne)
        np.testing.assert_allclose(self.t.rb.q_des, self.q)

    def test_tray_stays_on_table(self):
        self.t.vis.tray_surface.side_effect = lambda c: (self.c[2], np.zeros(2), None)
        with self.assertRaisesRegex(B.Abort, '높이 오차'):
            self.run_lift()
        self.assertEqual(self.t.vis.tray_surface.call_count, 7)
        self.t.hold_tray.assert_not_called()
        np.testing.assert_allclose(self.t.rb.q_des, self.q)

    def test_initial_position_settles_before_lift(self):
        # 20:16:46 measured 720 mm instead of 733 mm. Do not move until
        # a fresh check passes with the original limits.
        def surface(c):
            if self.t.vis.tray_surface.call_count == 1:
                return .720, np.array([1.5, 0.]), None
            if self.t.vis.tray_surface.call_count == 2:
                np.testing.assert_array_equal(self.t.rb.q_des, self.q)
            return c[2], np.array([1.5, 0.]), None
        self.t.vis.tray_surface.side_effect = surface
        self.run_lift()
        self.t.hold_tray.assert_called_once()

    def test_persistent_initial_error_does_not_lift(self):
        self.t.vis.tray_surface.side_effect = lambda c: (.720, np.array([1.5, 0.]), None)
        self.t.rb.q[22] += .06
        with self.assertRaisesRegex(B.TrayPositionError, '높이 오차.*right 손 오차'):
            self.run_lift(follow=lambda _: None)
        self.assertEqual(self.t.vis.tray_surface.call_count, 2)
        np.testing.assert_array_equal(self.t.rb.q_des, self.q)
        self.assertFalse(self.t.tray_airborne)

    def displace_left(self, delta=(.007, -.022, .006)):
        # 1220_211014: reproduce the logged offset at the palm. Actual joint
        # angles during closure weren't saved, so keep the orientation fixed.
        p, R = self.kin.palm('left', self.q)
        q, ep, _ = self.kin.ik('left', p + delta, R, self.q)
        self.assertLess(ep, .0005)
        self.t.rb.q = q

    def test_211253_integrator_resumes_before_first_rise(self):
        self.displace_left()
        t = self.t
        pulses = []
        def follow(seconds):
            if t.tray_airborne:
                self.assertGreaterEqual(t.vis.tray_surface.call_count, 2)
                return self.follow(seconds)
            np.testing.assert_array_equal(t.rb.q_des, self.q)
            if t.rb.int_on:
                pulses.append(seconds)
                # Simulate a compliant follower only when compensation is enabled.
                t.rb.q += B.KI * seconds * (t.rb.q_des - t.rb.q)
        def surface(c):
            if t.vis.tray_surface.call_count <= 2:
                self.assertFalse(t.rb.int_on)
                return .725, np.array([2.4, -.9]), None
            return c[2], np.zeros(2), None
        t.vis.tray_surface.side_effect = surface
        self.run_lift(follow)
        self.assertGreater(sum(pulses), 0)
        self.assertLessEqual(sum(pulses), .501)
        t.hold_tray.assert_called_once()
        t.hands.set.assert_not_called()
        np.testing.assert_allclose(t.rb.q_des, self.q)

    def test_stalled_grasp_still_enforces_15_mm(self):
        self.displace_left()
        with self.assertRaisesRegex(B.TrayPositionError, 'left 손 오차 .* > 15 mm'):
            self.run_lift(follow=lambda _: None)
        self.assertFalse(self.t.rb.int_on)
        self.assertFalse(self.t.tray_airborne)
        self.t.hold_tray.assert_not_called()
        np.testing.assert_array_equal(self.t.rb.q_des, self.q)

    def test_no_integral_retry_for_large_displacement(self):
        self.displace_left((0., -.031, 0.))
        with self.assertRaises(B.TrayPositionError):
            self.run_lift(follow=lambda _: self.assertFalse(self.t.rb.int_on))
        self.assertFalse(self.t.tray_airborne)

    def test_pre_lift_correction_interrupt_freezes_integrator(self):
        self.displace_left()
        def interrupt(seconds):
            if self.t.rb.int_on:
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_lift(interrupt)
        self.assertFalse(self.t.rb.int_on)
        self.assertFalse(self.t.tray_airborne)
        np.testing.assert_array_equal(self.t.rb.q_des, self.q)

    def test_recheck_tilt_aborts_before_lift(self):
        self.displace_left()
        self.t.vis.tray_surface.side_effect = [
            (.725, np.array([2.4, -.9]), None), (.725, np.array([3.1, 0.]), None)]
        with self.assertRaisesRegex(B.Abort, '기울기'):
            self.run_lift(follow=lambda _: None)
        self.assertFalse(self.t.tray_airborne)
        self.assertFalse(self.t.rb.int_on)

    def test_initial_tilt_does_not_retry(self):
        self.t.vis.tray_surface.side_effect = lambda c: (.733, np.array([3.1, 0.]), None)
        with self.assertRaisesRegex(B.Abort, '기울기'):
            self.run_lift()
        self.t.vis.tray_surface.assert_called_once()

    def test_fault_never_opens_in_air(self):
        def fault(seconds):
            self.follow(seconds)
            if len(self.trace) == 80:
                self.t.rb.fault = 'lowstate 끊김'
        with self.assertRaisesRegex(B.Abort, 'lowstate'):
            self.run_lift(fault)
        self.assertTrue(self.t.tray_airborne)
        with patch('builtins.input', side_effect=['', 'SUPPORTED']) as answer:
            self.t.finish()
        self.assertEqual(answer.call_count, 2)
        self.t.hands.shape.assert_not_called()
        self.t.rb.disengage.assert_called_once()

    def test_no_release_if_landing_unconfirmed(self):
        self.t.vis.tray_surface.side_effect = [(h, np.zeros(2), None) for h in
                                               (.733, .733, .7355, .738, .743, .747, .751, .758, .758, .794, .794, .794, .794, .750)]
        with self.assertRaisesRegex(B.Abort, '미확인'):
            self.run_lift()
        self.assertTrue(self.t.tray_airborne)
        self.t.hands.shape.assert_not_called()

    def test_214834_recheck_landing_without_overriding_lift_abort(self):
        t = self.t
        # Reproduce the two different reasons for stopping and waiting.
        t.vis.tray_surface.side_effect = [
            (.733, np.array([angle, 0.]), None) for angle in (0., 4.323, 3.042, 2.85, 2.65)]
        with self.assertRaisesRegex(B.TrayTiltError, '4.323'):
            self.run_lift()
        self.assertFalse(t.tray_airborne)
        self.assertEqual(t.vis.tray_surface.call_count, 5)
        np.testing.assert_array_equal(t.rb.q_des, self.q)
        t.hands.shape.assert_not_called()
        t.hold_tray.assert_not_called()

    def test_landing_recheck_needs_two_good_readings(self):
        t = self.t
        for angles, height in [([3.042, 2.9, 3.01], .733), ([3.25], .733), ([3.042], .745)]:
            t.vis.tray_surface.side_effect = [(height, np.array([a, 0.]), None) for a in angles]
            with patch.object(t, "settle"), self.assertRaises(B.TrayTiltError):
                t.confirm_landing(self.grips, self.c, self.a)
        t.hands.shape.assert_not_called()

    def test_supported_requires_explicit_confirmation_after_interrupt(self):
        t = self.t
        t.tray_airborne = True
        with patch("builtins.input", side_effect=[KeyboardInterrupt(), "", "support", " supported "]) as answer:
            t.finish()
        self.assertEqual(answer.call_count, 4)
        t.rb.disengage.assert_called_once()
        t.hands.shape.assert_not_called()
        self.assertFalse(t.engaged)

    def test_one_arm_lags(self):
        self.t.tray_airborne = True
        self.t.rb.q[15] += .15
        with self.assertRaisesRegex(B.Abort, '상대 위치'):
            self.t.guard()

    def test_tag_rotates_with_tray(self):
        ref = np.array([.10, .16])
        self.t.vis.tray_surface.side_effect = [
            (.733, np.zeros(2), self.c[:2] + L.turn(self.a)[:2, :2] @ ref),
            (.733, np.zeros(2), self.c[:2] + ref),
            (.733, np.zeros(2), self.c[:2] + ref + [.04, 0.]),
        ]
        self.t.check_tray(self.grips, self.c, self.a, initial=True)
        self.t.check_tray(self.grips, self.c, 0.)
        with self.assertRaisesRegex(B.Abort, '태그'):
            self.t.check_tray(self.grips, self.c, 0.)

    def test_depth_plane(self):
        x, y = np.mgrid[-.1:.1:.002, -.1:.1:.002]
        p = np.stack((x, y, x*np.tan(np.radians(2))), -1) + self.c
        p[:20, :, 2] += .12
        p[50:60] = np.nan
        height, low = L.surface(p, self.c)
        self.assertAlmostEqual(height, self.c[2])
        np.testing.assert_allclose(low, [-2., 0.], atol=1e-8)
        angle = np.radians(1.5)
        height, low = L.surface(p, self.c, [np.sin(angle), 0., np.cos(angle)])
        self.assertAlmostEqual(height, self.c[2])
        np.testing.assert_allclose(low, [-3.5, 0.], atol=1e-8)
        with self.assertRaises(L.LiftError):
            L.surface(p[0:30], self.c)
        with self.assertRaises(L.LiftError):
            L.surface(p, self.c, [0., 0., -1.])


if __name__ == '__main__':
    unittest.main()
