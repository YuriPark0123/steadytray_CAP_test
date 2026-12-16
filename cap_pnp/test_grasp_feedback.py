"""Regression checks for grasp feedback. No hardware, network or model calls."""
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from run_chain import C, CarryAPI, G1CarrySim, carry_scene
from api import TaskFailure
from grasp_feedback import adjustment, stable_touch, FINGERS


class FeedbackTests(unittest.TestCase):
    def test_free_fingers_only_and_bounded_preload(self):
        current = np.array([1.5, 0.6, 0.39, 0.52, 1.21, 0.33])
        limit = np.array([1.57, 1.03, 1.41, 0.54, 1.41, 1.41])
        next_q = adjustment(current, limit, {"thumb", "index", "pinky"}, {"index"})
        np.testing.assert_allclose(next_q, [1.5, 0.6, 0.43, 0.54, 1.22, 0.33])

    def test_intermittent_contact_is_not_sustained(self):
        api = Mock()
        full = dict.fromkeys(FINGERS, True)
        api.robot.tactile.side_effect = [full, dict(full, thumb=False), full]
        self.assertNotIn("thumb", stable_touch(api, 0.2))

    def test_weak_handle_adjusts_only_one_thumb(self):
        robot = SimpleNamespace(hand_des_l=np.zeros(6), hand_des=np.zeros(6),
                                post_contacts=Mock(side_effect=[[1, 4]] * 3 + [[3, 4]] * 3),
                                step=Mock(), desk_contacts=set())
        api = CarryAPI(robot)
        self.assertEqual(api._check_handles(), [3, 4])
        np.testing.assert_allclose(robot.hand_des_l, [0, 0.04, 0, 0, 0, 0])
        np.testing.assert_allclose(robot.hand_des, np.zeros(6))

    def test_missing_or_persistently_weak_handle_aborts(self):
        for left in (0, 1):
            robot = SimpleNamespace(hand_des_l=np.zeros(6), hand_des=np.zeros(6),
                                    post_contacts=lambda: [left, 4], step=Mock(), desk_contacts=set())
            with self.assertRaises(TaskFailure):
                CarryAPI(robot)._check_handles()
            self.assertAlmostEqual(robot.hand_des_l[1], 0.12 if left else 0)

    def test_lost_can_does_not_lower(self):
        api = CarryAPI(SimpleNamespace(tactile=lambda: {"thumb": False}), holding=True)
        with self.assertRaisesRegex(TaskFailure, "lost can"):
            api.lower_until_contact()


class SimulatedGraspTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        xml = carry_scene.build(out=tmp.name + "/scene.xml", tray_pos=C.TRAY_XY, obj_pos=C.OBJECT_XY)
        self.robot = G1CarrySim(xml, stand=C.STAND)
        self.addCleanup(self.robot.close)
        self.api = CarryAPI(self.robot)
        self.robot.step(0.5)

    def events(self, name):
        return [e["out"] for e in self.api.trace if e["fn"] == name]

    def test_partial_closure_recovers_without_regrasp(self):
        # Reduce only the initial commands. All readings come from MuJoCo.
        with patch.dict("api.HAND_POSTURES", wrap=[1.5, 0, .32, .32, .32, .32],
                        squeeze=[1.5, .30, .32, .32, .32, .32]):
            self.api.pick_can()
        checks = self.events("grasp_support")
        self.assertFalse(checks[0]["accepted"])
        self.assertTrue(checks[-1]["accepted"])
        self.assertIn(len(self.events("adjust_grasp")), range(1, 5))
        self.assertFalse(self.events("retry_grasp"))
        self.assertGreater(self.events("verify_lift")[0]["rise_m"], 0.05)
        self.assertIsNone(self.robot.grasp_monitor)

    def test_contact_without_visible_rise_aborts(self):
        # Replay the initial camera observation at the lift check.
        original = self.api.detect
        first = None

        def frozen_camera(name):
            nonlocal first
            if first is None:
                first = original(name)
            return first

        with patch.object(self.api, "detect", side_effect=frozen_camera):
            with self.assertRaisesRegex(TaskFailure, "did not follow"):
                self.api.pick_can()
        self.assertFalse(self.events("verify_lift")[0]["accepted"])
        self.assertFalse(self.events("retry_grasp"))
        self.assertFalse(self.api.held)

    def test_repeated_empty_grasp_never_lifts(self):
        empty = [1.5, 0, 0, 0, 0, 0]
        with patch.dict("api.HAND_POSTURES", wrap=empty, squeeze=empty):
            with self.assertRaisesRegex(TaskFailure, "two attempts"):
                self.api.pick_can()
        self.assertEqual(len(self.events("retry_grasp")), 1)
        sequence = [e["fn"] for e in self.api.trace
                    if e["fn"] in ("grasp_support", "retry_grasp") or
                    (e["fn"] == "detect" and e["args"] == "can")]
        self.assertEqual(sequence, ["detect", "grasp_support", "retry_grasp", "detect", "grasp_support"])
        self.assertFalse(self.events("verify_lift"))
        self.assertFalse(self.events("adjust_grasp"))
        self.assertFalse(self.api.holding)
        self.assertIsNone(self.robot.grasp_monitor)


if __name__ == "__main__":
    unittest.main()
