"""Fast carry regressions. Run from the repository root with python cap_pnp/test_carry.py."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from run_chain import C, K, HERE, CarryAPI, G1CarrySim, cap, carry_scene, summarize
from api import TaskFailure
from carry_robot import CarrySample


class CarryTests(unittest.TestCase):
    def test_prompt_and_api_are_opt_in(self):
        with self.assertRaises(ValueError):
            cap.check_program("grasp_tray()")
        for name in ("pick_place_carry", "carry_right"):
            cap.check_program((HERE / "programs" / (name + ".py")).read_text(), carry=True)
        with patch.object(cap, "AnthropicLLM") as llm, tempfile.TemporaryDirectory() as tmp:
            llm.return_value.model = "test"
            llm.return_value.return_value = "```python\nalign_to_tray()\ngrasp_tray()\ncarry_walk(vx=-0.3)\n```"
            code, meta = cap.generate("back up", save_dir=tmp, carry=True)
            self.assertIn("carry_walk(", llm.return_value.call_args.args[0])
            self.assertIn("back up", llm.return_value.call_args.args[1])
            self.assertIn(code, Path(meta["saved"]).read_text())

    def test_keepout(self):
        p = np.array([0.4, 0, 0.742])
        tray = dict(pos=p, yaw=0, half_size=C.TRAY["half"][:2], tag_xy=p[:2]+C.TRAY_TAG_OFFSET,
                    blocked=K.keepout_points(p, 0))
        self.assertTrue(CarryAPI._clear_spot(tray, p[:2]))
        for offset in (K.POST_XY, C.TRAY_TAG_OFFSET, (0.16, 0), (0, -0.2)):
            self.assertFalse(CarryAPI._clear_spot(tray, p[:2] + offset))

    def test_false_success(self):
        sim = SimpleNamespace(d=SimpleNamespace(time=3), pose_errors=[], desk_contacts=[], log=[],
                              state=lambda: dict(can_on_tray=True, post_contacts=[3, 4]))
        api = SimpleNamespace(trace=[], walk_start=0)
        self.assertFalse(summarize(sim, api, True, None)["success"])
        first = CarrySample(0, 0, 0, [], 0.78, 0.77, True, [4, 4], [0, 0])
        last = first._replace(pelvis_xy=[0.5, 0])
        sim.log = [first, last]
        self.assertTrue(summarize(sim, api, True, None)["success"])
        for key, value in [(5, 0.3), (6, False), (7, [0, 3]), (1, 60)]:
            bad = list(first)
            bad[key] = value
            sim.log = [first, CarrySample(*bad), last]
            self.assertFalse(summarize(sim, api, True, None)["success"])

    def test_warmup_keeps_base_supported_and_history_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml = carry_scene.build(out=str(Path(tmp) / "scene.xml"), tray_pos=C.TRAY_XY, obj_pos=C.OBJECT_XY)
            sim = G1CarrySim(xml, stand=C.STAND)
            self.addCleanup(sim.close)
            before = sim.d.qpos.copy()
            sim.prepare_policy()
            self.assertEqual(sim.mode, "cap")
            self.assertTrue(sim.d.eq_active[sim.weld])
            self.assertEqual(sim.log, [])
            self.assertEqual(len(sim.timing_report()["warmup_ms"]), 5)
            self.assertIsNone(sim.timing_report()["inference"])
            np.testing.assert_array_equal(sim.d.qpos, before)
            with patch("carry_robot.load_policy", side_effect=AssertionError("unexpected reload")):
                sim.start_policy()
            self.assertFalse(np.any(sim.action))
            self.assertFalse(np.any(sim.fs))
            self.assertFalse(np.any(sim.efs))

    def test_handles(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml = carry_scene.build(out=str(Path(tmp) / "scene.xml"), tray_pos=(K.CARRY_TRAY_X, 0), obj_pos=(0.4, -0.35))
            r = G1CarrySim(xml, stand=C.STAND)
            self.addCleanup(r.close)
            api = CarryAPI(r)
            r.step(0.5)
            self.assertEqual(len(r.robot_j), 29)
            self.assertEqual(len(set(r.qadr)), 29)
            self.assertEqual(r.post_contacts(), [0, 0])
            with self.assertRaises(TaskFailure):
                api.carry_walk(vx=0.2)
            top, yaw = r.tray_pose_gt()
            detected = api.detect("tray")
            np.testing.assert_allclose(detected["pos"], top, atol=0.005)
            lift, _ = api._approach_path(top, yaw)
            r.hand_des[:] = r.hand_des_l[:] = K.HANDLE_PRE
            r.move_joints(lift[0], 2.0)
            before = r.d.qpos.copy()
            with patch.object(K, "WAIT_OUT", 0.045):
                path, width = api._approach_path(top, yaw, raised=True)
                self.assertGreater(width, 0.045)
                self.assertIsNotNone(api.trace[-2]["out"]["obstacle"])
            np.testing.assert_array_equal(r.d.qpos, before)


if __name__ == "__main__":
    unittest.main()
