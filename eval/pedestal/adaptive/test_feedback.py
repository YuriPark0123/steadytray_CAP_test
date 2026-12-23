"""Offline tests for the reactive simulation and the recorded paired interventions."""
import unittest

from reflex import GripFeedback
from test_adaptive import read,events


class FeedbackTests(unittest.TestCase):
    def test_slip_precedes_correction_and_release_resets(self):
        guard=GripFeedback()
        self.assertEqual(guard.sample("grip",-40,True),0.)
        self.assertEqual(guard.sample("lift",-35,True),0.)
        self.assertEqual(guard.sample("transfer",-36,False),0.)
        for _ in range(20):
            value=guard.sample("transfer",-36,True)
        self.assertEqual(value,.003)
        for _ in range(15):
            value=guard.sample("release",-41,False)
        self.assertEqual(value,0.)
        with self.assertRaises(ValueError):
            guard.sample("lift",float("nan"),True)

    def test_scene_change_cancels_before_reply(self):
        stale,bad,current=events("online","decision")
        change,=events("online","replacement")
        self.assertEqual(stale["cancelled"],"geometry")
        self.assertNotIn("plan",stale)
        self.assertNotIn("dispatch",stale)
        self.assertTrue(read("online","cancel_ack")["cancelled"])
        self.assertEqual([s["change"] for s in stale["camera_checks"][-2:]],["geometry"]*2)
        self.assertAlmostEqual(stale["wait_end"]-change["t"],.36)
        self.assertLess(stale["wait_end"],bad["t"])
        self.assertNotIn("dispatch",bad)
        self.assertIn("rejected",bad)
        self.assertEqual(current["before"]["fit_mm"],100)
        self.assertEqual(current["plan"]["candidate_ids"],["compose"])
        self.assertEqual(current["dispatch"],events("online","motion")[0]["t"])
        self.assertFalse(read("online","transport")["stop"])
        self.assertEqual(len(read("online","monitor")),368)

    def test_actual_thumb_deficit_and_replan(self):
        checks=[row['out'] for row in read('opposition')['trace'] if row['fn']=='opposition_check']
        self.assertEqual(len(checks),2)
        self.assertTrue(all(q['actual_rad']<.1 for q in checks))
        first,second=events("opposition","decision")
        self.assertEqual(first["plan"]["candidate_ids"],["light_wrap"])
        self.assertIn("opposition failed",second["previous"]["outcome"])
        self.assertEqual(second["plan"]["candidate_ids"],["compose"])
        self.assertTrue(read("opposition")["placed"])
        self.assertLess(events("opposition","placement")[0]["center_mm"],10)
        self.assertEqual(len(events("open_check","decision")),1)
        self.assertTrue(read("open_check")["placed"])

    def test_paired_force_data_and_stop(self):
        samples=read('feedback','summary')
        self.assertEqual(len(samples),32)
        by_key={(r['stage'],r['force_N'],r['active']):r for r in samples}
        for stage,force,flag in by_key:
            self.assertIn((stage,force,not flag),by_key)
        self.assertFalse(by_key["grip",3,False]["passed"])
        self.assertTrue(by_key["grip",3,True]["passed"])
        self.assertEqual(by_key["grip",3,True]["added_mm"],3.)
        self.assertEqual(by_key["grip",3.5,True]["stop"],"bilateral support lost")
        self.assertEqual(by_key["carry",6,True]["stop"],"drift")
        self.assertGreater(by_key["carry",6,True]["drift_mm"],30.)
        self.assertLess(by_key["carry",8,True]["min_speed_scale"],1)
        self.assertEqual(by_key["carry",0,True]["min_speed_scale"],1.)
        for row in samples:
            if row["stage"]=="carry":
                self.assertLessEqual(row["peak_elbow_rad"],.019)
                self.assertGreaterEqual(row["min_speed_scale"],.8)

if __name__=='__main__':
    unittest.main()
