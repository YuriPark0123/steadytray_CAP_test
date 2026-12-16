"""Offline contract, model selection and handoff tests. No weights or credentials needed."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from run_chain import CarryAPI, language_carry, orchestrator
from api import TaskFailure

PLACE = """use_policy("cap")
pick_can()
place_can("center")
"""
GRIP = PLACE + "align_to_tray()\ngrasp_handles()\n"
LIFT = GRIP + 'use_policy("steadytray")\nlift_tray()\n'
PLAN = 'goal("carried")\n' + LIFT + "back_away()\nturn_right(90)\nwalk_forward(1.2)\nstop()\n"


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.state = dict(can_on_tray=True, post_contacts=[6, 6], tray_tilt=0.3, obj_tilt=0.26)
        self.robot = SimpleNamespace(mode="cap", d=SimpleNamespace(time=0., eq_active=[True]),
                                     weld=0, desk_contacts=set(), state=lambda: self.state.copy(),
                                     start_policy=Mock(), log=[])
        self.api = CarryAPI(self.robot)
        self.api._handle_grip = dict(contacts=[6, 6])
        self.api.pick_can = Mock()
        self.api.align_to_tray = Mock()
        self.api.grasp_handles = Mock()
        self.skills = Mock()
        self.meta = dict(backend="astra", instruction="운반", model="model",
                         orchestration=orchestrator.compile_plan(PLAN))

    def test_reject_before_motion(self):
        for code in (PLAN.replace('use_policy("cap")', ''), PLAN.replace('"cap"', '"steadytray"'),
                     PLAN.replace('"steadytray"', '"other"'), PLAN.replace('use_policy("steadytray")', ''),
                     PLAN.replace("grasp_handles()", ""), PLAN.replace("stop()", ""),
                     PLAN.replace("1.2", "True"), PLAN.replace("1.2", "1e309"),
                     PLAN.replace("1.2", "0.1"), PLAN.replace("90", "181"),
                     PLAN.replace("center", "edge"), PLAN.replace("carried", "lifted"),
                     PLAN.replace("turn_right(90)", "turn_right(90)\n"*8),
                     PLAN + "import os", PLAN + 'use_policy("cap")', PLAN + "robot.stop()"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                orchestrator.compile_plan(code)

    def test_partial_goals(self):
        for goal, commands, policies in (("placed", PLACE, ["cap"]), ("handles", GRIP, ["cap"]),
                                         ("lifted", LIFT, ["cap", "steadytray"])):
            plan = orchestrator.compile_plan(f'goal("{goal}")\n' + commands)
            self.assertEqual([s["policy"] for s in plan["stages"]], policies)

    @patch("astra_llm.generate")
    def test_placement_only(self, model):
        model.return_value = dict(text='goal("placed")\n' + PLACE, prompt="test")
        with tempfile.TemporaryDirectory() as tmp:
            _, meta = language_carry.generate("캔만 놓기", None, Path(tmp))
        self.assertEqual(orchestrator.execute(self.api, self.skills, meta), (True, None))
        model.assert_called_once()
        self.skills.place_can.assert_called_once_with("center")
        self.api.grasp_handles.assert_not_called()
        self.robot.start_policy.assert_not_called()

    def simulate_lift(self):
        self.robot.mode = "policy"
        self.robot.log.append(SimpleNamespace(stable=lambda: True))

    @patch("astra_llm.generate")
    def test_preplanned_never_calls_model_during_execution(self, model):
        model.return_value = dict(text=PLAN, prompt="initial")
        with tempfile.TemporaryDirectory() as tmp:
            _, meta = language_carry.generate("운반", None, Path(tmp))
        model.side_effect = AssertionError("unexpected call during motion")
        self.api.lift_tray = self.simulate_lift
        self.assertEqual(orchestrator.execute(self.api, self.skills, meta), (True, None))
        model.assert_called_once()
        decision, = meta["orchestration"]["decisions"]
        self.assertEqual(decision["source"], "preplanned")
        self.assertFalse(decision["model_call"])
        self.assertEqual(decision["observation"]["post_contacts"], [6, 6])
        self.skills.stop.assert_called_once()

    @patch("astra_llm.generate")
    def test_selection_after_measured_grip(self, model):
        model.side_effect = [dict(text=PLAN, prompt="initial"),
                             dict(text='use_policy("steadytray")', prompt="next")]
        with tempfile.TemporaryDirectory() as tmp:
            _, meta = language_carry.generate("운반", None, Path(tmp))
        self.api.lift_tray = self.simulate_lift
        self.assertEqual(orchestrator.execute(self.api, self.skills, meta, handoff="live"), (True, None))
        self.assertEqual(model.call_count, 2)
        for call in model.call_args_list:
            for card in orchestrator.CATALOG.values():
                self.assertIn(card["description"], call.args[0])
        request = json.loads(model.call_args.args[0].split("Current request\n")[-1])
        self.assertEqual(request["measurements"]["post_contacts"], [6, 6])
        self.assertEqual(request["remaining"][0], dict(name="lift_tray", args=[]))
        self.assertNotIn("steadytray", json.dumps(request))
        self.assertTrue(meta["orchestration"]["decisions"][0]["accepted"])
        self.skills.motion.assert_called_with("walk_forward", 1.2)
        self.skills.stop.assert_called_once()

    @patch("astra_llm.generate")
    def test_no_lift_if_model_disagrees_or_fails(self, model):
        for code in ('use_policy("cap")', 'reject()', 'use_policy("steadytray")\nlift_tray()'):
            model.return_value = dict(text=code, prompt="test")
            self.assertFalse(orchestrator.execute(self.api, self.skills, self.meta, handoff="live")[0])
            self.assertFalse(self.meta["orchestration"]["decisions"][-1]["accepted"])
        model.side_effect = RuntimeError("unavailable")
        self.assertFalse(orchestrator.execute(self.api, self.skills, self.meta, handoff="live")[0])
        self.robot.start_policy.assert_not_called()
        self.skills.back_away.assert_not_called()

    @patch("astra_llm.generate")
    def test_invalid_observation_prevents_selection(self, model):
        for change in (dict(post_contacts=[1, 6]), dict(post_contacts=[6, 0]),
                       dict(can_on_tray=False), dict(obj_tilt=30), dict(tray_tilt=25)):
            with patch.dict(self.state, change):
                self.assertFalse(orchestrator.execute(self.api, self.skills, self.meta)[0])
        self.robot.d.eq_active[0] = False
        self.assertFalse(orchestrator.execute(self.api, self.skills, self.meta)[0])
        self.robot.d.eq_active[0] = True
        self.robot.desk_contacts.add("wrist")
        with self.assertRaises(TaskFailure):
            self.api.lift_tray()
        self.robot.desk_contacts.clear()
        self.api._handle_grip = None
        with self.assertRaises(TaskFailure):
            self.api.lift_tray()
        model.assert_not_called()
        self.robot.start_policy.assert_not_called()

    @patch("astra_llm.generate")
    def test_recheck_after_model_latency(self, model):
        def dropped(*args):
            self.state["post_contacts"] = [0, 6]
            return dict(text='use_policy("steadytray")', prompt="test")
        model.side_effect = dropped
        ok, error = orchestrator.execute(self.api, self.skills, self.meta, handoff="live")
        self.assertFalse(ok)
        self.assertIn("cannot hand off", error)
        model.assert_called_once()
        self.robot.start_policy.assert_not_called()

    @patch("astra_llm.generate")
    def test_replay_still_checks_contact(self, model):
        self.meta["backend"] = "plan"
        self.state["post_contacts"] = [6, 1]
        self.assertFalse(orchestrator.execute(self.api, self.skills, self.meta)[0])
        self.robot.start_policy.assert_not_called()
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
