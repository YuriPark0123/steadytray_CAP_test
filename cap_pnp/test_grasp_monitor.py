"""Position diagnostics and tactile decisions, using a fake Revo2 without a serial port."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from grasp_monitor import GraspMonitor
from real_robot import G1Revo2Real, Revo2Adapter
from run_real import MonitoredAPI


class MonitorTests(unittest.TestCase):
    def test_flexion_order_and_stalls(self):
        for stuck, verdict in (([], "EMPTY"), ([0], "EMPTY"), ([1], "CROOKED"),
                               ([1, 2, 5], "FORMED")):
            with self.subTest(stuck=stuck):
                monitor = GraspMonitor(Revo2Adapter.SIM_MAX)
                for tick in range(35):
                    target = tick * 0.02 * Revo2Adapter.SIM_MAX
                    sensed = target.copy()
                    sensed[stuck] = 0.
                    monitor.sample(0.02 * tick, target, sensed)
                report = monitor.report()
                self.assertEqual(report["verdict"], verdict)
                if verdict == "FORMED":
                    self.assertEqual(report["fingers"], ["thumb_flexion", "index", "little"])

    def test_bad_feedback(self):
        monitor = GraspMonitor(np.ones(6))
        with self.assertRaises(ValueError):
            monitor.sample(0, np.zeros(6), np.full(6, np.nan))

    def test_diagnostic_does_not_override_touch(self):
        def issue(q):
            hand.q_cmd = q

        r = G1Revo2Real.__new__(G1Revo2Real)
        r.timing = None
        r.hand = hand = SimpleNamespace(SIM_MAX=Revo2Adapter.SIM_MAX, sdk=object(),
                                        q_cmd=np.zeros(6), set_positions=issue,
                                        get_positions=lambda: np.zeros(6),
                                        touch=lambda: {"thumb": False})
        api = MonitoredAPI(r)
        with patch("real_robot.time.sleep"), patch("real_robot.time.monotonic",
                                                    side_effect=np.arange(0, 3, 0.02)):
            api.set_hand("wrap")
            api.set_hand("squeeze")
            self.assertEqual(api.trace[-1]["out"]["verdict"], "FORMED")
            self.assertFalse(api.is_grasped())
            self.assertIsNone(r.grasp_monitor)
            hand.sdk = None
            api.set_hand("wrap")
            api.set_hand("squeeze")
            self.assertIsNone(api.trace[-1]["out"])


if __name__ == "__main__":
    unittest.main()
