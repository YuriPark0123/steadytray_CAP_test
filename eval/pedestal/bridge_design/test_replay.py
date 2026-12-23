"""Offline regression tests with the real RBX inspector and recorded fixtures."""
from copy import deepcopy
import json
import unittest

from replay import DATA, load, replay, score_fingers, settle
from audit import evaluate_all, summarize


class ArchiveTests(unittest.TestCase):
    def test_causal(self):
        s, v = load("l3-four4")
        baseline = replay(s, v, augmented=True)
        for cutoff in (3200, 27050, 46290, 48850):
            past = dict(s, samples=[r for r in s["samples"] if r["t"] <= cutoff],
                        events=[r for r in s["events"] if r["at"] <= cutoff])
            last = past["samples"][-1]["t"]
            projected = replay(past,[f for f in v if f["available"] <= last],augmented=True)
            for field in ("checks", "series"):
                self.assertEqual(projected[field],[r for r in baseline[field] if r["ms"]<=last])

    def test_labels_ignored(self):
        s, v = load("l1-index24")
        expected = replay(s,v,augmented=False)
        s.update(stop="secret", outcome="pass", gt={"supported":True})
        for r in s["samples"]:
            r.update(drift_mm=31, support=1, thumbL=1, x=1)
        self.assertEqual(expected, replay(s,[],augmented=False))

    def test_images_do_not_prove_load(self):
        s,v = load("l1-index24")
        result = replay(s,v,augmented=True)
        row = next(c for c in result["checks"] if c["reason"]=="transfer")
        unknown = row["blocked"]["steadytray"]["unknown"]
        self.assertIn("maintain.both_supported",unknown)
        self.assertIn("entry.transfer_margin_ok",unknown)
        self.assertNotIn("maintain.center_error.max",unknown)
        self.assertNotIn("steadytray",row["eligible"])
        self.assertFalse(any("both_supported" in c["signals"] for c in result["checks"]))

    def test_stale_or_late_image(self):
        s,v = load("l1-index24")
        transfer = s["start_entry"]+8350+2650
        early = [f for f in v if f["captured"] < transfer-250 or f["available"] > transfer]
        row = next(c for c in replay(s,early,augmented=True)["checks"] if c["reason"]=="transfer")
        self.assertNotIn("center_error",row["signals"])
        invalid = deepcopy(v)
        invalid[0]["available"] = invalid[0]["captured"] - 1
        with self.assertRaises(ValueError):
            replay(s,invalid,augmented=True)

    def test_knee_case(self):
        s,v = load("l6-cap")
        row = next(c for c in replay(s,v,augmented=True)["checks"] if c["reason"]=="search_request")
        self.assertNotIn("align_empty",row["eligible"])
        self.assertIn("maintain.swept_path_clear", row["blocked"]["align_empty"]["unknown"])

    def test_missing_windows(self):
        self.assertEqual(score_fingers([]),(None,None))
        self.assertEqual(settle([]),{})
        s,_ = load("l1-index24")
        skipped = s["samples"][-7:-3]+s["samples"][-2:]
        self.assertEqual(score_fingers(skipped),(None,None))

    def test_unanchored_feet(self):
        rows=[dict(t=i*20,feet_diff_mm=[i,0],base_rel_feet_mm=[0,0]) for i in range(25)]
        self.assertEqual(settle(rows)["settling"], "unknown")

    def test_evaluation_only(self):
        runs = evaluate_all()
        for streams in runs.values():
            self.assertNotIn("evaluation",streams)
            for audit in streams.values():
                for row in audit["checks"]:
                    self.assertFalse(set(row["eligible"])-{"observe"})
                    self.assertNotIn("drift", row["signals"])
        table,stats = summarize(runs)
        self.assertEqual(len(table),29)
        cues = next(r for r in stats if r["signal"]=="opening" and r["threshold"]==.5)
        self.assertEqual((cues["early"],cues["other_alerts"]),(5,10))


if __name__=="__main__":
    unittest.main()
