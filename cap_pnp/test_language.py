"""Check the restricted local language path without loading weights or starting MuJoCo."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_chain
from language_carry import execute, generate, parse_program

BASE = """pick_can()
place_can("right")
align_to_tray()
grasp_tray()
back_away()
"""
PLAN = BASE + "turn_left(135)\nwalk_forward(1.2)\nstop()\n"


class LanguageTests(unittest.TestCase):
    def test_literal_parameters_and_route(self):
        self.assertEqual(parse_program(PLAN)[1], ("place_can", ["right"]))
        self.assertEqual(parse_program(PLAN)[5:], [
            ("turn_left", [135]), ("walk_forward", [1.2]), ("stop", [])])
        self.assertEqual(len(parse_program(BASE + "turn_right(180)\n" * 8 + "stop()")), 14)

    def test_invalid_program_fails_before_dispatch(self):
        for code in ("", "reject()", PLAN + "pick_can()", PLAN.replace("stop()", ""),
                     PLAN.replace("right", "edge"), PLAN.replace("align_to_tray()", "pick_can()"),
                     PLAN.replace("135", "181"), PLAN.replace("1.2", "0.1"),
                     BASE + "walk_forward(1)\n" * 9 + "stop()"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                execute(code, None)

    def test_only_direct_calls(self):
        for line in ("import os", "while True: pass", "x = 1", "robot.stop()", "turn_left(20+5)",
                     "turn_right(True)", "walk_forward(float(1))", "walk_forward(meters=1)",
                     "walk_forward(1e309)", "walk_forward(-1)", "print('x')"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                execute(BASE + line + "\nstop()", None)

    def test_generate_records_instruction_and_code(self):
        with patch("language_carry.subprocess.run") as worker, tempfile.TemporaryDirectory() as tmp:
            worker.return_value.returncode = 0
            worker.return_value.stdout = json.dumps({"text": PLAN, "device": "cpu"})
            code, meta = generate("좌회전 135도", "model", Path(tmp))
            self.assertEqual(json.loads(worker.call_args.kwargs["input"])["instruction"], "좌회전 135도")
            self.assertEqual(code, PLAN)
            self.assertEqual(Path(meta["saved"]).read_text(), PLAN)
            worker.return_value.stdout = json.dumps({"text": "reject()"})
            with self.assertRaises(ValueError):
                generate("노래 불러 줘", "model", Path(tmp))

    def test_instruction_defaults_to_local_without_simulation(self):
        with tempfile.TemporaryDirectory() as tmp, patch("run_chain.language_carry.generate") as llm, \
                patch("run_chain.carry_scene.build") as build:
            out = Path(tmp) / "run.json"
            llm.return_value = PLAN, {"backend": "local", "code": PLAN}
            with patch.object(sys, "argv", ["run_chain.py", "--instruction", "운반", "--generate-only",
                                             "--out", str(out)]):
                self.assertEqual(run_chain.main(), 0)
            llm.assert_called_once_with("운반", None, out.parent / "generated")
            build.assert_not_called()
            self.assertEqual(json.loads(out.read_text())["program"]["code"], PLAN)


if __name__ == "__main__":
    unittest.main()
