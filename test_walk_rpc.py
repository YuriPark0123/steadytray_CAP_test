"""Offline tests for ambiguous G1 walking acknowledgements. No DDS or motor I/O."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

import bottle_to_tray as B


def scene(x):
    return dict(handles={"left": {"axis": [x, .17]}, "right": {"axis": [x, -.13]}},
                x_edge=x - .09, edge_observed=True, tray_centre=[x + .085, .02])


class WalkRpcTest(unittest.TestCase):
    def setUp(self):
        t = self.t = B.Task.__new__(B.Task)
        t.a = SimpleNamespace(fsm=501, steadytray=True, handles_only=True,
                              st_policy="mock", st_config="mock")
        t.live = True
        t.rb = SimpleNamespace(t_state=time.monotonic(), q=np.zeros(29), dq=np.zeros(29),
                               up_W=lambda: np.array([0., 0., 1.]))
        t.loco, t.vis, t.kin, t.report = Mock(), Mock(), Mock(), Mock()
        t.loco.GetFsmId.return_value = 0, 501
        t.loco.SetVelocity.side_effect = [3104, 0]
        t.vis.scene.return_value = scene(.38)
        t.legs_still = Mock(return_value=True)
        p = patch.object(B.time, "sleep")
        p.start()
        self.addCleanup(p.stop)

    def test_far_handles_near_table_never_trigger_side_step_or_turn(self):
        # 1221_170410, after ten pulses. Both normal and exact stance were impossible.
        s = scene(.533)
        s["handles"]["left"]["axis"] = [.523, .224]
        s["handles"]["right"]["axis"] = [.543, -.063]
        for edge in (.226, .29):
            for exact in (False, True):
                with self.subTest(edge=edge, exact=exact), self.assertRaisesRegex(B.Abort, "전진 가능"):
                    self.t.auto_stance(dict(s, x_edge=edge), exact=exact)
        self.t.loco.SetVelocity.assert_not_called()
        B.time.sleep.assert_not_called()

    def test_missing_edge_cannot_authorize_walk(self):
        with self.assertRaisesRegex(B.Abort, "모서리 미확인"):
            self.t.auto_stance(dict(scene(.46), edge_observed=False))
        self.t.loco.SetVelocity.assert_not_called()

    def test_reversed_floor_tag_even_within_reach(self):
        with self.assertRaisesRegex(B.Abort, "트레이 방향"):
            self.t.auto_stance(dict(scene(.38), tray_tag=[.15, .04, .74]))
        self.t.loco.SetVelocity.assert_not_called()

    def test_new_edge_blocks_second_pulse(self):
        self.t.loco.SetVelocity.side_effect = [0, 0]
        self.t.vis.scene.return_value = dict(scene(.44), x_edge=.27)
        with self.assertRaisesRegex(B.Abort, "전진 가능"):
            self.t.auto_stance(scene(.46))
        self.assertEqual(self.t.loco.SetVelocity.call_count, 2)

    def test_clipped_step_logs_change_of_raw_measurements(self):
        self.t.loco.SetVelocity.side_effect = [0, 0]
        self.t.vis.scene.return_value = dict(scene(.40), x_edge=.26)
        with patch.object(B, "log") as log:
            self.t.auto_stance(dict(scene(.46), x_edge=.32))
        self.assertIn("앞 +6.0 /", str(log.call_args_list))

    def test_side_drift_is_not_forward_progress(self):
        self.t.loco.SetVelocity.side_effect = [0, 0]
        s = scene(.46)
        for h in s["handles"].values():
            h["axis"][1] += .04
        self.t.vis.scene.return_value = s
        with self.assertRaisesRegex(B.Abort, "명령 방향"):
            self.t.auto_stance(scene(.46))
        self.assertEqual(self.t.loco.SetVelocity.call_count, 2)

    def test_lost_ack_with_fresh_target_does_not_replay(self):
        t = self.t
        self.assertIs(t.auto_stance(scene(.46)), t.vis.scene.return_value)
        t.vis.scene.assert_called_once()
        t.legs_still.assert_called_once()
        self.assertEqual(t.loco.GetFsmId.call_count, 2)
        with self.assertRaisesRegex(B.Abort, "추가 보행"):
            t.walk_pulse((.15, 0., 0.), 1.)
        self.assertEqual(t.loco.SetVelocity.call_count, 2)
        self.assertEqual(t.loco.SetVelocity.call_args_list[0].args[0], .15)
        self.assertEqual(t.loco.SetVelocity.call_args_list[1], call(0., 0., 0., 1.))

    def test_lost_ack_without_progress_never_increases_speed(self):
        self.t.vis.scene.return_value = scene(.46)
        with self.assertRaisesRegex(B.Abort, "추가 보행"):
            self.t.auto_stance(scene(.46))
        self.assertEqual(self.t.loco.SetVelocity.call_count, 2)

    def test_lost_stop_ack_precludes_recovery(self):
        self.t.loco.SetVelocity.side_effect = [3104, 3104]
        with self.assertRaisesRegex(B.Abort, "정지 응답 미확인"):
            self.t.auto_stance(scene(.46))
        self.t.vis.scene.assert_not_called()

    def test_timeout_before_command_sends_nothing(self):
        self.t.loco.GetFsmId.return_value = 3104, None
        with self.assertRaisesRegex(B.Abort, "조회 응답 시간 초과"):
            self.t.auto_stance(scene(.46))
        self.t.loco.SetVelocity.assert_not_called()

    def test_interrupt_during_call_still_sends_zero(self):
        self.t.loco.SetVelocity.side_effect = [KeyboardInterrupt(), 0]
        with self.assertRaises(KeyboardInterrupt):
            self.t.auto_stance(scene(.46))
        self.t.loco.SetVelocity.assert_called_with(0., 0., 0., 1.)

    def test_successful_walk_still_remeasures(self):
        self.t.loco.SetVelocity.side_effect = [0, 0]
        self.assertIs(self.t.auto_stance(scene(.46)), self.t.vis.scene.return_value)
        self.t.vis.scene.assert_called_once()

    def test_lost_ack_no_recovery_near_edge(self):
        self.t.vis.scene.return_value["x_edge"] = .20
        with self.assertRaisesRegex(B.Abort, "추가 보행"):
            self.t.auto_stance(scene(.46))

    def test_load_failure_precedes_scene_and_motion(self):
        self.t.configure_carry_pose = Mock()
        with patch("steady_handoff.Policy", side_effect=RuntimeError("load failed")), \
                self.assertRaisesRegex(B.Abort, "load failed"):
            self.t.run()
        self.t.vis.scene.assert_not_called()
        self.t.loco.SetVelocity.assert_not_called()
