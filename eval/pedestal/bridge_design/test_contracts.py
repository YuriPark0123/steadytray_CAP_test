"""Offline verification with the upstream selector. Never dispatch actions."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from contract_profiles import PROFILES, SOURCES, check_outcome, snapshot
from registry_design import evaluate, registry
from replay import DATA, load, replay
from robobridge_x.harness.orchestrator import Orchestrator
from robobridge_x.policies.notes import bind_registry, digest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / 'RoboBRIDGE-X'))
from experiments.selection_study import ARMS


def center(value, error=1, unit="mm"):
    return dict(value=value, error=error, unit=unit, step=10, valid_until=11)


def fixture(candidate):
    # Synthesize explicit evidence for every signal. Never used by replay.
    return {k: center(12) if k in ("center_error", "stop_xy_span") else True
            for k in candidate.contract.observations if not k.startswith("segment_")}


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.reg = registry()

    def test_snapshot_and_sources(self):
        data = snapshot(self.reg)
        self.assertEqual(len(data["contracts"]), 9)
        self.assertEqual(data["digest"], digest(data["contracts"]))
        for key, c in data["contracts"].items():
            self.assertTrue(c["notes"] and c["failure_modes"] and c["limits"]["cadence"])
            self.assertEqual(len(c["exit"]), 1)
            goal = c["action_space"]["expected_outcome"]
            self.assertEqual(c["exit"][0], goal["confirm"])
            self.assertTrue(goal["change"] and goal["recheck"] and goal["require_all"])
            for risk in c["failure_modes"]:
                self.assertIn(risk["axis"], ("temporal", "spatial"))
                self.assertTrue(risk["symptom"] and risk["response"])
            for ref in PROFILES[key]["refs"] + [n["source"] for n in PROFILES[key]["notes"]]:
                if ref not in ("waist", "prior"):
                    self.assertTrue((HERE / SOURCES[ref]).is_file(), ref)
            self.assertEqual(c["control_hz"], 50 if key == "steadytray" else None)
            for cmd, (position, sign) in c["expected_effects"].items():
                self.assertIn(cmd, c["observations"])
                self.assertIn(position, c["observations"])
                self.assertIn(sign, (-1, 1))
        self.assertEqual(self.reg.items["direct"].contract.controls, ("observe", "align_empty"))

    def test_review_isolation(self):
        base = registry(with_notes=False)
        self.assertFalse(base.note_versions)
        self.assertFalse(any(c.contract.notes for c in base.items.values()))
        self.assertTrue(all(v.startswith("offline-review:") for v in self.reg.note_versions.values()))
        with self.assertRaises(ValueError):
            bind_registry(self.reg, "offline", "example", 0)
        self.reg.items["steadytray"].contract.limits["advisory"]["window_ms"] = -1
        self.assertEqual(snapshot(base)["digest"], snapshot(registry(with_notes=False))["digest"])

    def test_all_outcomes_require_independent_evidence(self):
        for item in self.reg.items.values():
            with self.subTest(item=item.id):
                signal = item.contract.exit[0]
                self.assertEqual(check_outcome(item, {signal: True}, 10)["status"], "unknown")
                state = fixture(item)
                self.assertEqual(check_outcome(item, state, 10)["status"], "pass")
                state[signal] = False
                self.assertEqual(check_outcome(item, state, 10)["status"], "fail")
                state[signal] = dict(value=True, step=9, valid_until=9)
                self.assertEqual(check_outcome(item, state, 10)["status"], "unknown")

    def test_placement_is_not_a_handoff(self):
        place = self.reg.items["place_bottle"]
        seat = self.reg.items["seat_hands"]
        state = {**fixture(place), **fixture(seat)}
        for value, error, producer, receiver in (
                (14, 1, "pass", "pass"), (15, 2, "pass", "unknown"),
                (18, 1, "pass", "fail"), (19, 1, "pass", "fail"),
                (20, 1, "unknown", "fail"), (22, 1, "fail", "fail")):
            state["center_error"] = center(value, error)
            self.assertEqual(check_outcome(place, state, 10)["status"], producer)
            ev = evaluate(self.reg, 10, state)
            row, = [r for r in ev.rows if r["candidate"] == seat.id and "center_error" in r["predicate"]]
            self.assertEqual(row["status"], receiver)
            self.assertEqual(bool(ev.blocked(seat.id)), receiver != "pass")
            self.assertTrue(ev.blocked("recenter"))
        state["center_error"] = center(12, unit="cm")
        self.assertEqual(check_outcome(place, state, 10)["status"], "unknown")
        state["center_error"] = center(12)
        self.assertEqual(check_outcome(place, state, 12)["status"], "unknown")

    def test_lift_and_receiver_are_checked_separately(self):
        lift, carry = (self.reg.items[k] for k in ("take_load", "steadytray"))
        state = {**fixture(lift), **fixture(carry)}
        self.assertFalse(evaluate(self.reg, 10, state).blocked(carry.id))
        for k in ("both_supported", "arm_support_live", "transfer_margin_ok", "stable_window",
                  "relative_motion_ok", "history_ready", "pedestal_clear", "state_fresh"):
            for value, expected in ((False, "fail"), (None, "unknown")):
                signals = dict(state, **{k: value})
                self.assertEqual(check_outcome(lift, signals, 10)["status"], expected)
                self.assertTrue(evaluate(self.reg, 10, signals).blocked(carry.id))
        state["route_valid"] = False
        self.assertEqual(check_outcome(lift, state, 10)["status"], "pass")
        self.assertTrue(evaluate(self.reg, 10, state).blocked(carry.id))

    def test_stop_requires_full_window_and_measured_spread(self):
        carry = self.reg.items["steadytray"]
        state = fixture(carry)
        for value, expected in ((center(19), "pass"), (center(20), "unknown"),
                                (center(22), "fail"), (5, "unknown"), (None, "unknown")):
            self.assertEqual(check_outcome(carry, dict(state, stop_xy_span=value), 10)["status"], expected)
        state["stop_window_complete"] = False
        self.assertEqual(check_outcome(carry, state, 10)["status"], "fail")

    def test_prompt_visibility_in_four_upstream_conditions(self):
        # Capture the actual decision prompt at the model boundary. Stop before action().
        for name, context in ARMS.items():
            model = Mock()
            model.generate.return_value.text = '{"stop":"offline check"}'
            ep = SimpleNamespace(steps=10, instruction="Place the bottle and carry the tray", budget=50)
            engine = Orchestrator(ep, model, registry=self.reg, context=context, description="offline")
            obs = {"signals": {"sensor_online": True}}
            self.assertFalse(engine.decide(obs, [], engine.inspect(obs), "check")[0])
            prompt = model.generate.call_args.args[0][0]
            payload = json.loads(prompt.splitlines()[-1])
            self.assertEqual([i["id"] for i in payload["candidates"]], ["observe"])
            self.assertEqual("evidence" in payload, name == "full")
            self.assertNotIn("provenance", payload)
            self.assertNotIn("l3-four4", prompt)
            self.assertNotIn("outcomes.csv", prompt)
            if name == "basic":
                self.assertNotIn("contracts", payload)
                continue
            expected = self.reg if name != "contract" else registry(with_notes=False)
            self.assertEqual(digest(payload["contracts"]), digest(expected.contracts()))

    def test_notes_do_not_change_required_decisions(self):
        for path in sorted((DATA / "sensors").glob("*.json")):
            s, frames = load(path.stem)
            for augmented in (False, True):
                views = frames if augmented else []
                full = replay(s, views, augmented=augmented)
                plain = replay(s, views, augmented=augmented,
                               registry_factory=lambda: registry(with_notes=False))
                self.assertEqual(full, plain)
                self.assertFalse(any(c.get("outcome_review", {}).get("status") == "pass"
                                     for c in full["checks"]))


if __name__ == "__main__":
    unittest.main()
