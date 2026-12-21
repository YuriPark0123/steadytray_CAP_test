"""Offline evidence checks. Requires the experiment outputs in this workspace."""
import unittest
from pathlib import Path
import tempfile
import numpy as np
from audit import score,here
from report import evaluate

class RecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample=here/'final_fault/mid/walk-policy/center_730_back.npz'
        with np.load(cls.sample) as f:
            cls.source=dict(f)

    def test_deceleration_and_latching(self):
        row=score(self.sample)
        self.assertEqual(row['status'],'braked to stand')
        self.assertEqual(row['warm_pairs'],260)
        self.assertTrue(row['matched_injection'])
        self.assertEqual(row['switch_ms'],10)
        self.assertLess(row['prewalk_ankle_Nm'],18.)
        self.assertLessEqual(row['cmd_zero_ms'],820)

    def test_corrupted_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/self.sample.name
            for i,j,value in [(2605,63,0.),(2615,62,0.),(3220,53,-.1),(4200,51,0.),(2621,28,2500)]:
                log=self.source['log'].copy()
                log[i,j]=value
                np.savez(path,**dict(self.source,log=log))
                with self.assertRaises(AssertionError): evaluate(path)

    def test_gyro_contradiction_rejected(self):
        for sign in ('up','down'):
            path=next((here/'final_probe'/sign).rglob('*.npz'))
            row=score(path)
            self.assertEqual(row['code'],42)
            self.assertGreater(row['imu_peak_deg'],.6)
            self.assertLess(row['last_tick_s'],3.85)

    def test_guarded_output_not_published(self):
        row=score(next((here/'probe/down').rglob('*.npz')))
        self.assertEqual(row['code'],41)
        self.assertGreaterEqual(row['rejected_demand_Nm'],18.)

    def test_standby_is_late(self):
        row=score(next((here/'standby/spare').rglob('*.npz')))
        self.assertEqual(row['late_worker'],'standby')
        self.assertEqual(row['status'],'braked to stand')
        self.assertTrue(row['matched_injection'])

    def test_double_fault_cannot_report_success(self):
        row=score(next((here/'stress/both').rglob('*.npz')))
        self.assertEqual(row['code'],38)
        self.assertEqual(row['samples'],2611)

if __name__=='__main__': unittest.main()
