"""Tabletop handoff tests. Fake control, camera and hand interfaces only."""
import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import bottle_to_tray as B
import steady_handoff as H
import test_elbow_lift
import test_handle_entry
import test_steady_handoff


class Options(unittest.TestCase):
    def parse(self, *args):
        with patch.object(sys, "argv", ["run.sh", *args]), patch.object(B, "live_session", contextlib.nullcontext), \
                patch.object(B, "run_task") as run, contextlib.redirect_stderr(io.StringIO()):
            B.main()
            return run.call_args.args[0]

    def test_stationary_wbc_is_opt_in(self):
        self.assertFalse(self.parse("--st-from-grasp", "--no-walk").st_wbc)
        for args in ([], ["--no-walk"], ["--st-from-grasp"],
                     ["--st-from-grasp","--no-walk","--plan"],
                     ["--st-from-grasp","--no-walk","--st-legs-only"]):
            with self.assertRaises(SystemExit):
                self.parse("--st-wbc", *args)
        for mode in ([], ["--st-preview"]):
            arg = self.parse("--st-wbc", "--no-walk", "--st-from-grasp", *mode)
            self.assertTrue(arg.st_wbc and arg.no_walk and arg.handles_only)
            self.assertEqual(arg.st_preview, bool(mode))

    def test_explicit_mode_only(self):
        a = self.parse("--st-from-grasp", "--no-walk")
        self.assertTrue(a.handles_only and a.steadytray and a.no_walk and not a.st_preview)
        self.assertFalse(self.parse("--handles-only", "--steadytray").st_from_grasp)
        self.assertTrue(self.parse("--st-from-grasp", "--st-preview").st_preview)
        self.assertTrue(self.parse("--st-from-grasp", "--plan").plan)
        with self.assertRaises(SystemExit):
            self.parse("--st-preview")
        for arg in ("--no-lift", "--careful-lift", "--st-legs-only", "--keep-grip", "--st-record-pose", "--no-vis"):
            with self.subTest(arg=arg), self.assertRaises(SystemExit):
                self.parse("--st-from-grasp", arg)


class StartHands(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(B.time, "sleep"))
        t = self.t = B.Task.__new__(B.Task)
        t.a = SimpleNamespace(st_from_grasp=True, step=False)
        t.live = True
        t.raised = []
        t.rb = SimpleNamespace(fault=None, q=np.zeros(29), t_state=B.time.monotonic())
        t.raise_arm, t.hands = Mock(), Mock()
        self.positions = {"left": [400, 400, 49, 50, 49, 49], "right": [400, 399, 49, 49, 49, 50]}
        t.hands.status.side_effect = lambda s: self.status(self.positions[s])

    @staticmethod
    def status(pos, state="Idle"):
        return np.array(pos, float), np.zeros(6), [state] * 6

    def test_logged_start_and_open_hands_are_read_only(self):
        self.t.check_start_hands(initial={s: np.array(p) for s, p in self.positions.items()})
        self.assertEqual(self.t.hands.status.call_count, 4)
        self.positions.update(left=B.H_FLAT, right=B.H_OPEN)
        self.t.check_start_hands()
        self.t.hands.shape.assert_not_called()
        self.t.hands.set.assert_not_called()

    def test_actual_grasp_and_partial_matches_block_start(self):
        for pos in ([380, 998, 738, 797, 673, 588], [400, 1000, 49, 49, 49, 50],
                    [400, 400, 100, 50, 50, 50], [0, 0, 0, 0, 151, 0], [np.nan]*6, [0]*5):
            self.positions["right"] = pos
            with self.subTest(pos=pos), self.assertRaisesRegex(B.Abort, "right"):
                self.t.check_start_hands()
        self.t.hands.shape.assert_not_called()

    def test_stale_or_unstable_status_blocks_start(self):
        with self.assertRaisesRegex(B.Abort, "위치 변화"):
            self.t.check_start_hands(initial={"left": np.array(B.H_OPEN)})
        for last in (TimeoutError(), self.status(B.H_OPEN, "Stall"), self.status(B.H_FLAT)):
            self.t.hands.status.side_effect = [self.status(B.H_OPEN)] * 3 + [last]
            with self.subTest(last=last), self.assertRaisesRegex(B.Abort, "right"):
                self.t.check_start_hands()
        self.t.hands.shape.assert_not_called()

    def test_near_handle_blocks_start_even_with_relaxed_thumb(self):
        self.t.handle_gap = Mock(side_effect=[.1, .002])
        with self.assertRaisesRegex(B.Abort, "right"):
            self.t.check_start_gap({})
        self.t.hands.shape.assert_not_called()

    def test_unopened_left_prevents_either_arm_raising(self):
        self.positions["right"] = B.H_OPEN
        with patch.object(B.time, "monotonic", side_effect=[0., 2.]), self.assertRaisesRegex(B.Abort, "left"):
            self.t.handle_phase({"zt": .73})
        self.t.hands.shape.assert_called_once_with(list(B.ARM), B.H_OPEN)
        self.t.raise_arm.assert_not_called()

    def test_opening_waits_without_repeating_the_command(self):
        self.t.hands.status.side_effect = [self.status(B.REVO_START)] + [self.status(B.H_OPEN)] * 3
        self.t.open_before_raise()
        self.t.hands.shape.assert_called_once_with(list(B.ARM), B.H_OPEN)
        self.assertEqual(self.t.hands.status.call_count, 4)

    def test_partial_thumb_is_still_rejected_on_withdrawal(self):
        self.t.hands.get.return_value = B.REVO_START.copy()
        with self.assertRaisesRegex(B.Abort, "회수 중단"):
            self.t.open_for_withdrawal(["left"], verify_only=True)
        self.assertTrue(self.t.handle_release_blocked)


class Grasp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_elbow_lift.ElbowLiftTest.setUpClass()
        test_handle_entry.HandleEntryTest.setUpClass()

    def setUp(self):
        case = test_elbow_lift.ElbowLiftTest()
        case.setUp()
        self.t, self.S, self.grips = case.t, case.S, case.grips
        t = self.t
        t.a.st_back_ly = "negative"
        t.a.steadytray = t.a.handles_only = t.a.st_from_grasp = True
        t.a.st_preview = t.a.no_walk = False
        t.st_policy, t.cam = Mock(), Mock()
        t.payload_half = .025
        t.engaged = t.gripping_handles = True
        t.rb.close = Mock()
        t.vis.tray_surface.side_effect = lambda c: (c[2], np.zeros(2), c[:2]+[.035,.1])
        t.vis.payload = B.tray_lift.tray_pose(self.S["handles"], B.TRAY_CENTRE_AHEAD, self.S["zt"])[0][:2]
        t.refresh_handles, t.plan_handle_entry = Mock(), Mock()
        t.enter_handles = Mock(return_value=self.grips)
        t.steady_pose = t.lift_phase = t.run_path = Mock(side_effect=AssertionError("unexpected path"))
        t.configure_carry_pose()

    def test_path_check_stops_at_grasp_and_plans_withdrawal(self):
        case = test_handle_entry.HandleEntryTest()
        case.setUp()
        t = case.t
        t.a.st_from_grasp, t.a.careful_lift = True, False
        t.plan_steady_pose = Mock(side_effect=AssertionError("carry path"))
        t.start_steadytray = Mock(side_effect=AssertionError("live"))
        moves = t.plan_handle_entry(case.S, case.S["zt"])
        self.assertTrue(moves and t.handle_exit)
        t.grasp_handoff(case.S, {})
        t.plan_steady_pose.assert_not_called()
        t.start_steadytray.assert_not_called()

    def test_direct_switch_never_moves_to_carry_or_releases(self):
        t = self.t
        expected = t.rb.q_des.copy()
        def switch(h, upper, on_switch):
            self.assertTrue(h.from_grasp)
            self.assertFalse(h.preview)
            self.assertIsNone(h.adjust_pose)
            self.assertIsNone(h.recorder)
            h.verify_hold()
            np.testing.assert_array_equal(upper, expected[12:])
            on_switch()
            return "SELECT"
        with patch.object(H.Handoff, "run", switch), self.assertRaises(B.HandedOff):
            t.grasp_handles(self.S)
        self.assertFalse(t.engaged)
        t.rb.close.assert_called_once()
        self.assertEqual(t.vis.tray_surface.call_count, 1)
        t.hands.set.assert_not_called()
        t.run_path.assert_not_called()
        t.finish()
        t.hands.shape.assert_not_called()

    def test_refusal_does_not_replay_lowering(self):
        t = self.t
        with patch.object(H.Handoff, "run", side_effect=H.NotStarted("지원 부족")), self.assertRaisesRegex(B.Abort, "지원 부족"):
            t.grasp_handles(self.S)
        self.assertTrue(t.engaged)
        self.assertFalse(t.grasp_support_pending)
        self.assertEqual(t.vis.tray_surface.call_count, 2)
        t.run_path.assert_not_called()

    def test_preview_then_reconfirm_support(self):
        t = self.t
        t.a.st_preview = True
        with patch.object(H.Handoff, "run", return_value="preview"):
            t.grasp_handles(self.S)
        self.assertFalse(t.grasp_support_pending)
        self.assertTrue(t.engaged)
        t.run_path.assert_not_called()

    def test_moved_tray_blocks_automatic_withdrawal(self):
        t = self.t
        t.a.st_preview = True
        def disturbed(*args, **kwargs):
            t.vis.tray_surface.side_effect = lambda c: (c[2]+.02, np.zeros(2), c[:2]+[.035,.1])
            return "preview"
        with patch.object(H.Handoff, "run", side_effect=disturbed), self.assertRaisesRegex(B.Abort, "높이"):
            t.grasp_handles(self.S)
        t.await_support = Mock()
        t.finish()
        t.await_support.assert_called_once()
        t.hands.shape.assert_not_called()

    def test_missing_contacts_prevent_transfer(self):
        self.grips["right"] = (self.grips["right"][0], 1)
        with patch.object(H.Handoff, "run") as run, self.assertRaises(B.HandleGripError):
            self.t.grasp_handoff(self.S, self.grips)
        run.assert_not_called()


class Transfer(unittest.TestCase):
    def setUp(self):
        case = test_steady_handoff.HandoffTest()
        case.setUp()
        self.addCleanup(case.tearDown)
        self.case = case
        self.h = H.Handoff(case.rb, case.kin, None, case.P, from_grasp=True)
        case.rb.q_des = np.linspace(-.2,.2,29)
        case.rb.q = case.rb.q_des.copy()

    def test_preview_runs_inference_without_switch_or_publisher(self):
        self.h.preview = True
        with patch.object(self.h, "_release") as release, patch("unitree_sdk2py.core.channel.ChannelPublisher") as pub:
            why = self.h.run(self.case.rb.q_des[12:])
        self.assertEqual(why, "preview")
        self.assertTrue(self.case.svc.alive)
        release.assert_not_called()
        pub.assert_not_called()
        self.assertGreaterEqual(len(self.case.P.prev), H.HISTORY_FRAMES)
        np.testing.assert_allclose(self.case.P.default, self.case.P.default0)
        np.testing.assert_allclose(self.case.P.prev[0], self.case.P.action_of(self.case.rb.q_des))

    def test_sticks_locked_select_available(self):
        import struct
        rb = self.case.rb
        rb.remote = bytearray(40)
        for _ in range(12):
            self.h._inputs(np.zeros(29), True)
        struct.pack_into("<ff8xf", rb.remote, 4, .5, .5, -.9)
        np.testing.assert_array_equal(self.h._inputs(np.zeros(29), True)[4], 0.)
        rb.remote[2] = 8
        self.assertEqual(self.h._check_stop(), "SELECT")

    def test_transfer_from_table_mirrors_hold_then_blends_to_policy(self):
        h, c = self.h, self.case
        def release():
            c.svc.stop()
            h.released = True
        h._release = release
        switched = Mock()
        c.press_select_after(1.45)
        self.assertEqual(h.run(c.rb.q_des[12:], on_switch=switched), "SELECT")
        switched.assert_called_once()
        live = [x for x in c.pub.sent if x[2][0] > 0]
        np.testing.assert_allclose(live[0][1], c.svc.cmd[:, 0])
        np.testing.assert_allclose(live[-1][1], c.P.default0 + c.P.offset)
        np.testing.assert_array_equal(c.pub.sent[-1][2], 0.)

    def test_drift_before_release_blocks_transfer(self):
        self.h.svc = self.case.svc
        self.h.target = np.zeros(29)
        self.case.rb.gyro[0] = .4
        with self.assertRaisesRegex(H.NotStarted, "자세 변화"):
            self.h._check_release_support()
        self.assertFalse(self.case.pub.sent)
