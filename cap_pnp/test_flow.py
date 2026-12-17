"""Regression tests for delayed inference, visual approach and simulated desk motion."""
from pathlib import Path
import tempfile
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from run_chain import CarryAPI, C, G1CarrySim, carry_scene
from api import TaskFailure
from inference_clock import during_inference


def can(x=.42, y=-.22):
    return dict(pos=np.array([x, y, .79]), tilt_deg=0.)


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.robot = SimpleNamespace(mode="cap", desk_contacts=set(), caption="ready", step=Mock(),
                                     tactile=lambda: {}, camera_frame=lambda: SimpleNamespace(depth=None),
                                     d=SimpleNamespace(time=0.), dt=.002)
        self.api = CarryAPI(self.robot)
        self.api.walk = Mock()
        self.api._reachable = Mock(return_value=True)

    def concurrent_request(self, phase):
        ready = Event()
        main = get_ident()

        def step(dt):
            self.assertEqual(get_ident(), main)
            self.robot.d.time += dt
            if self.robot.d.time >= .04:
                ready.set()

        def request():
            self.assertNotEqual(get_ident(), main)
            self.assertTrue(ready.wait(2))
            return "decision"

        self.robot.step = step
        return during_inference(self.api, phase, request)

    def test_clock_advances_before_response(self):
        self.assertEqual(self.concurrent_request("planning"), "decision")
        log = self.api.trace[-1]["out"]
        self.assertGreaterEqual(log["steps"], 20)
        self.assertAlmostEqual(log["wall_s"], log["sim_s"], delta=.00101)
        self.assertEqual(self.robot.caption, "ready")

    def test_no_motion_after_transient_tray_loss_during_preparation(self):
        ok = dict(base_supported=True,controller="cap",can_on_tray=True,
                  desk_clear=True,post_contacts=[0,0])
        self.api.handoff_observation = Mock(side_effect=[ok,dict(ok,can_on_tray=False),ok])
        with self.assertRaisesRegex(TaskFailure, "preparation state changed"):
            self.concurrent_request("preparation")
        self.assertEqual(self.api.trace[-1]["out"]["checks"], 2)

    def test_transient_loss_rejects_response(self):
        ok = dict(post_contacts=[5, 6], can_tilt_deg=2.)
        self.api.check_handoff = Mock(side_effect=[ok, TaskFailure("slip"), ok, ok])
        with self.assertRaisesRegex(TaskFailure, "slip"):
            self.concurrent_request("handoff")
        log = self.api.trace[-1]["out"]
        self.assertLess(log["rejected_at"], log["sim_end"])
        self.assertEqual(log["min_links"], 5)

    def test_missing_landmarks_stop(self):
        self.api.detect = Mock(return_value=None)
        with self.assertRaises(TaskFailure):
            self.api.approach()
        self.api.walk.assert_not_called()

    def test_search_requires_consistent_new_coordinates(self):
        tray = dict(pos=np.array(C.TRAY_XY) - [0, .16])
        self.api.detect = Mock(side_effect=[None, None, tray, can(), can(.47), None])
        with self.assertRaises(TaskFailure):
            self.api.approach()
        self.api.walk.assert_called_once_with(0., -.10)

    @patch("carry_api.front_edge", side_effect=[.49, .37])
    def test_distant_can_is_reobserved(self, edge):
        final = can()
        self.api.detect = Mock(side_effect=[can(.66), can(.54), final])
        self.assertIs(self.api.approach(), final)
        self.assertEqual(self.api.walk.call_count, 2)
        self.assertEqual(edge.call_count, 2)
        for args, _ in self.api.walk.call_args_list:
            self.assertLessEqual(np.linalg.norm(args), .120001)

    def test_no_forward_motion_without_visible_edge(self):
        self.api.detect = Mock(return_value=can(.8))
        with self.assertRaisesRegex(TaskFailure, "clearance"):
            self.api.approach()
        self.api.walk.assert_not_called()

    def test_no_search_while_holding_or_touching(self):
        self.api.holding = True
        with self.assertRaises(TaskFailure):
            self.api.approach()
        self.api.holding = False
        self.robot.tactile = lambda: {"thumb": True}
        self.api.detect = Mock(return_value=can(.7))
        with self.assertRaises(TaskFailure):
            self.api.approach()
        self.api.walk.assert_not_called()

    def test_long_walk_preserves_desk_support(self):
        offset = np.array([.60, 0.])
        with tempfile.TemporaryDirectory() as tmp:
            xml = carry_scene.build(out=str(Path(tmp) / "scene.xml"), tray_pos=C.TRAY_XY + offset,
                                    obj_pos=C.OBJECT_XY + offset, offset=offset)
            sim = G1CarrySim(xml, stand=C.STAND)
            try:
                sim.step(.3)
                before = sim.state()["tray_z"]
                for _ in range(5):
                    sim.walk(.12, 0.)
                self.assertAlmostEqual(sim.state()["tray_z"], before, delta=.002)
            finally:
                sim.close()


if __name__ == "__main__":
    unittest.main()
