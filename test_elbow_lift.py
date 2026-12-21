"""Offline G1 SteadyTray-posture carry and handle closing tests. No DDS or serial clients."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

import bottle_to_tray as B


class ElbowLiftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = B.Kin()
        r, p = np.radians([-.1, 2.8])
        cls.kin.set_up([-np.sin(p), np.cos(p)*np.sin(r), np.cos(p)*np.cos(r)])

    def setUp(self):
        # Approximate grasp from 1221_104221 with the right-hand blob isolated.
        q = np.array([-.31818, -.00547, -.00185, .60718, -.31424, -.00357,
                      -.40178, -.00418, .00212, .61166, -.25297, .00076,
                      -.00051, .00766, -.04654, .17215, .35442, .11367,
                      .23665, -.31905, -.15141, -.38405, .07391, .01117,
                      .22749, .05539, -.02166, .08591, -.05176])
        self.q = q
        t = self.t = B.Task.__new__(B.Task)
        t.kin = self.kin
        t.a = SimpleNamespace(lift=True, careful_lift=False, step=False, tilt_guard=False, no_vis=False)
        t.bias_h = dict(left=np.array([-.022, -.005, -.028]), right=np.array([-.028, -.013, -.027]))
        t.bias = {}
        t.live = True
        t.recovering = t.tray_airborne = False
        t.rb = SimpleNamespace(q=q.copy(), q_des=q.copy(), fault=None, int_on=False, legs_quiet_for=lambda: 10.)
        t.hands, t.vis = Mock(), Mock()
        t.hold_tray = Mock()
        t.settle = Mock()
        self.S = dict(zt=.7301, tray_h=.00493,
                      handles=dict(left=dict(axis=[.333, .2279]), right=dict(axis=[.3638, -.0783])))
        self.grips = {s: (np.array([432, 998, 669, 739, 668, 544], float), 4) for s in B.ARM}
        t.hands.cmd = {s: pos + [20, 2, 90, 90, 90, 90] for s, (pos, _) in self.grips.items()}
        t.hands.get.side_effect = lambda s: self.grips[s][0]
        t.hands.status.side_effect = lambda s: (self.grips[s][0], np.zeros(6), [])
        t.vis.tray_surface.side_effect = lambda c: (c[2], np.zeros(2), None)
        t.vis.motion_surface.side_effect = t.vis.tray_surface.side_effect

    def test_palms_end_above_elbows_with_wrist_in_line(self):
        t = self.t
        t.a.tray_pitch = 8.
        way, info = t.plan_steady_pose(self.q)
        self.assertTrue(np.all(t.palm_above_elbow(way[-1]) >= B.STEADY_PALM_ABOVE - 1e-9))
        self.assertTrue(np.all(info['above'] >= B.STEADY_PALM_ABOVE - 1e-9))
        with patch.object(B, 'STEADY_PALM_ABOVE', -1.):
            flat, _ = t.plan_steady_pose(self.q)
        wp = [idx[5] for idx in B.ARM.values()]
        np.testing.assert_allclose(way[-1][wp], flat[-1][wp], atol=np.radians(5))   # wrist angle kept
        self.assertGreater(info['tip'], 8.)
        for q in way:
            for s in B.ARM:
                self.assertGreaterEqual(t.body_gap(q, s), B.BODY_MIN)

    @patch.object(B, 'STEADY_PALM_ABOVE', -1.)
    def test_steady_pose_keeps_tray_rigid_level_and_ends_at_default_hands(self):
        t = self.t
        t.a.tray_pitch = 0.
        for waist in (0., .2, -.3):
            q0 = self.q.copy(); q0[B.WAIST_YAW] = waist
            way, info = t.plan_steady_pose(q0)
            qd = q0.copy(); qd[12:29] = B.STEADY_DEFAULT
            P0 = {s: t.kin.palm(s, q0) for s in B.ARM}
            Pf = {s: t.kin.palm(s, way[-1]) for s in B.ARM}
            self.assertAlmostEqual(way[-1][B.WAIST_YAW], 0.)
            # rigid: spacing kept; level: hand z axes unchanged up to a turn about vertical
            d0 = np.linalg.norm(P0['left'][0] - P0['right'][0])
            for q in way:
                p = {s: t.kin.palm(s, q) for s in B.ARM}
                self.assertAlmostEqual(np.linalg.norm(p['left'][0] - p['right'][0]), d0, delta=.004)
                for s in B.ARM:
                    np.testing.assert_allclose(p[s][1][2], P0[s][1][2], atol=.03)
                    self.assertGreaterEqual(t.body_gap(q, s), B.BODY_MIN)
            mid = (Pf['left'][0] + Pf['right'][0]) / 2
            mid_d = (t.kin.palm('left', qd)[0] + t.kin.palm('right', qd)[0]) / 2
            np.testing.assert_allclose(mid, mid_d, atol=.003)
            v = Pf['left'][0] - Pf['right'][0]
            self.assertLess(abs(v[0]), .005)                          # tray squared in front
            first = [q for q in way if np.linalg.norm(t.kin.palm('left', q)[0][:2] - P0['left'][0][:2]) < 1e-3]
            self.assertGreaterEqual(t.kin.palm('left', first[-1])[0][2] - P0['left'][0][2], B.STEADY_RISE_MIN - .002)
            self.assertLess(info['dev'], 30.)

    @patch.object(B, 'STEADY_PALM_ABOVE', -1.)
    def test_tray_pitch_raises_far_side(self):
        t = self.t
        t.a.tray_pitch = 0.
        flat, _ = t.plan_steady_pose(self.q)
        t.a.tray_pitch = 8.
        tipped, info = t.plan_steady_pose(self.q)
        self.assertEqual(info['pitch'], 8.)
        for s in B.ARM:
            Rf, Rt = t.kin.palm(s, flat[-1])[1], t.kin.palm(s, tipped[-1])[1]
            ang = np.degrees(np.arccos(np.clip((np.trace(Rf.T @ Rt) - 1) / 2, -1, 1)))
            self.assertAlmostEqual(ang, 8., delta=1.)
            self.assertGreater(Rt[2, 0], Rf[2, 0])                    # palm forward axis tips up: far side up
            np.testing.assert_allclose(t.kin.palm(s, tipped[-1])[0], t.kin.palm(s, flat[-1])[0], atol=.03)

    def test_saved_pose_retargets_grasp_without_replaying_legs_or_waist(self):
        t = self.t
        nominal = t.plan_steady_pose(self.q)[0][-1]
        saved = nominal.copy()
        saved[[15, 22]] -= .02
        t.st_saved_arms = saved[15:]
        way, info = t.plan_steady_pose(self.q)
        self.assertGreater(info["saved_steps"], 0)
        self.assertLess(np.linalg.norm(way[-1] - saved), np.linalg.norm(nominal - saved))
        def spacing(q):
            return np.linalg.norm(t.kin.palm("left", q)[0] - t.kin.palm("right", q)[0])
        for q in way[-info["saved_steps"]:]:
            np.testing.assert_array_equal(q[:15], nominal[:15])
            self.assertAlmostEqual(spacing(q), spacing(nominal), delta=.002)
        t.st_saved_arms = saved[15:] + .4
        way, info = t.plan_steady_pose(self.q)
        self.assertEqual(info["saved_steps"], 0)
        np.testing.assert_allclose(way[-1], nominal)

    def test_handoff_adjustment_preserves_grasp_and_leaves_legs_and_waist_unchanged(self):
        t = self.t
        q = t.plan_steady_pose(self.q)[0][-1]
        t.rb.q_des = t.rb.q = q.copy()
        t.st_policy = SimpleNamespace(default0=np.zeros(29))
        invalid = np.arange(29) == 16
        target = q.copy()
        target[16] = 4.
        end = t.plan_handoff_adjustment(invalid, target)
        self.assertIsNotNone(end)
        self.assertLess(end[16], q[16])
        self.assertLessEqual(np.max(np.abs(end - q)), np.radians(1.5) + 1e-9)
        np.testing.assert_array_equal(end[:15], q[:15])
        np.testing.assert_array_equal(end[22:], q[22:])
        for side in B.ARM:
            pos, rot = t.kin.palm(side, q)
            for sample in np.linspace(q, end, 31):
                p, r = t.kin.palm(side, sample)
                self.assertLess(np.linalg.norm(p - pos), .0005)
                self.assertLess(np.linalg.norm(r - rot), .003)
        self.assertIsNone(t.plan_handoff_adjustment(invalid, -target))
        self.assertIsNone(t.plan_handoff_adjustment(np.arange(29) == 4, target))
        with patch.object(t, "body_gap", return_value=0.):
            self.assertIsNone(t.plan_handoff_adjustment(invalid, target))

    def test_interrupted_adjustment_retraces_prefix_before_lowering(self):
        import steady_handoff as H
        t = self.t
        t.a.steadytray = True
        t.cam = None
        t.a.st_back_ly = "negative"
        t.rb.I = np.zeros(29)
        t.rb.gyro = np.zeros(3)
        t.st_policy = SimpleNamespace(default0=np.zeros(29))
        paths = []

        def move(way, history=None, on_tick=None, **kw):
            paths.append(way)
            if on_tick is None:
                self.follow(way, history)
                return
            on_tick()
            midpoint = (t.rb.q_des + way[-1]) / 2
            self.follow([midpoint], history)
            on_tick()
            self.fail("cancel was ignored")

        def prepare(controller, upper, on_switch):
            calls = []
            def cancel():
                calls.append(1)
                if len(calls) == 2:
                    raise KeyboardInterrupt
            target = t.rb.q_des.copy()
            target[16] = 4.
            controller.adjust_pose(np.arange(29) == 16, target, cancel)

        t.run_path = move
        with patch.object(H.Handoff, "run", prepare), self.assertRaises(KeyboardInterrupt):
            t.steady_pose(self.S, self.grips)
        self.assertEqual(len(paths), 3)
        np.testing.assert_array_equal(paths[2][0], paths[0][-1])
        np.testing.assert_array_equal(t.rb.q_des, self.q)

    def test_declined_handoff_lowers_and_reports_incomplete(self):
        self.t.a.steadytray = True
        self.t.run_path = self.follow
        self.t.start_steadytray = Mock(return_value=None)
        with self.assertRaisesRegex(B.Abort, "정책 전환 미완료"):
            self.t.steady_pose(self.S, self.grips)
        np.testing.assert_array_equal(self.t.rb.q_des, self.q)

    def test_unreachable_target_blocks_grip_boost_and_motion(self):
        with patch.object(B, 'BODY_MIN', 1.0), self.assertRaises(B.Abort):
            self.t.steady_pose(self.S, self.grips)
        self.t.hands.set.assert_not_called()
        np.testing.assert_array_equal(self.t.rb.q_des, self.q)

    def test_right_image_failure_borrows_left_correction(self):
        t = self.t
        t.vis.measure_hand.side_effect = [(np.array([.01, -.02, .03]), 'ok'), (None, '손가락 시작점 불명확')]
        t.vis_correct(list(B.ARM), dict(PL=None, h=None, info=dict(q=self.q)), [])
        self.assertTrue(all(c.kwargs['isolate'] for c in t.vis.measure_hand.call_args_list))
        np.testing.assert_allclose(t.bias_h['right'], t.bias_h['left'])
        f_, n_, t_ = B.hand_axes('right', 0., B.HANDLE_PITCH)
        np.testing.assert_allclose(t.bias['right'], np.array(t.bias_h['right']) @ [n_, t_, f_], atol=1e-12)

    def test_bounded_finger_command_keeps_thumb_and_motor_mode(self):
        t = self.t
        t.run_path = self.follow
        t.steady_pose(self.S, self.grips)
        self.assertEqual(t.hands.set.call_count, 2)
        for call in t.hands.set.call_args_list:
            s, cmd = call.args
            np.testing.assert_array_equal(cmd - t.hands.cmd[s], [0, 0, 20, 20, 20, 20])
            self.assertTrue(np.max(cmd) <= 1000)
        t.hands.squeeze.assert_not_called()

    def test_asymmetric_wrap_is_lifted_without_checks(self):
        self.grips['right'] = (np.array([566, 999, 355, 415, 325, 174]), 4)
        self.t.run_path = self.follow
        self.t.steady_pose(self.S, self.grips)
        self.assertEqual(self.t.hands.set.call_count, 2)
        np.testing.assert_array_equal(self.t.rb.q_des, self.q)

    def follow(self, way, history=None, monitor=None, **kw):
        for q in way:
            if history is not None:
                history.append(self.t.rb.q_des.copy())
            self.t.rb.q = self.t.rb.q_des = q.copy()
            if monitor:
                monitor(0.)

    def test_lift_and_return_without_camera_checks(self):
        t = self.t
        t.run_path = Mock(side_effect=self.follow)
        t.steady_pose(self.S, self.grips)
        self.assertEqual(t.run_path.call_count, 2)
        self.assertIsNone(t.run_path.call_args_list[0].kwargs.get('monitor'))
        t.vis.motion_surface.assert_not_called()
        t.vis.tray_surface.assert_not_called()
        t.hold_tray.assert_not_called()
        self.assertFalse(t.tray_airborne)
        np.testing.assert_array_equal(t.rb.q_des, self.q)

    def test_fault_mid_lift_puts_tray_down_along_commanded_prefix(self):
        t = self.t
        calls = []
        def run(way, history=None, **kw):
            calls.append(len(way))
            if history is not None:
                self.follow(way[:3], history)
                raise B.Abort("fault")
            self.follow(way)
        t.run_path = run
        with self.assertRaises(B.Abort):
            t.steady_pose(self.S, self.grips)
        self.assertEqual(calls[1], 4)       # 3 commanded points reversed + start pose
        self.assertFalse(t.recovering)
        np.testing.assert_array_equal(t.rb.q_des, self.q)
