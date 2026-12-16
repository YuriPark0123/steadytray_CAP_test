"""Clock and sensor tests with synthetic frames and a disconnected hand."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from api import RobotAPI
from real_robot import G1Revo2Real
from run_real import TimingAPI
from timing_stats import FrameTiming, Timings, frame_age_ms, summarize_ms


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.rs = SimpleNamespace(timestamp_domain=SimpleNamespace(global_time=1, system_time=2))
        self.timing = Timings()

    @staticmethod
    def frame(stamp, domain=1):
        return SimpleNamespace(get_frame_timestamp_domain=lambda: domain, get_timestamp=lambda: stamp)

    def test_oldest_stream_and_unknown_timestamps(self):
        frames = [self.frame(9900), self.frame(9800, 2)]
        self.assertEqual(frame_age_ms(frames, self.rs, 10), 200)
        for bad in (self.frame(9900, 3), self.frame(float("nan")), self.frame(10001), self.frame(0)):
            self.assertIsNone(frame_age_ms([frames[0], bad], self.rs, 10))

    def test_capture_age_uses_monotonic_time_after_receipt(self):
        pair = SimpleNamespace(get_color_frame=lambda: self.frame(9950),
                               get_depth_frame=lambda: self.frame(9940))
        with patch("timing_stats.time.monotonic", side_effect=[2, 2.015]), \
                patch("timing_stats.time.time", side_effect=[10]):
            stamp = FrameTiming.from_rgbd(pair, self.rs)
            stamp.record_age(self.timing, "can_pose")
        self.assertEqual(self.timing.report()["frame_to_can_pose"]["max_ms"], 75)

    def test_missing_can_invalidates_last_measurement(self):
        r = SimpleNamespace(timing=self.timing, last_frame_timing=FrameTiming(), set_hand=Mock())
        api = TimingAPI(r)
        with patch.object(RobotAPI, "detect", side_effect=[dict(pos=[0, 0, 0]), None]):
            api.detect("can")
            api.set_hand("pre_grasp")
            api.set_hand("wrap")
            api.detect("can")
            api.set_hand("wrap")
        self.assertEqual(r.set_hand.call_count, 3)
        stats = self.timing.report()
        self.assertEqual(stats["detect_can"]["n"], 2)
        self.assertEqual(stats["receipt_to_wrap"]["n"], 1)
        self.assertNotIn("frame_to_wrap", stats)

    @patch("real_robot.time.sleep")
    def test_timing_does_not_add_hand_io(self, sleep):
        r = G1Revo2Real.__new__(G1Revo2Real)
        r.dry_run = False
        r.timing = self.timing
        r.hand = Mock(q_cmd=np.zeros(6))
        r.grasp_monitor = None
        r.set_hand(np.ones(6), duration=0.1)
        self.assertEqual(r.hand.set_positions.call_count, 5)
        r.hand.get_positions.assert_not_called()
        r.hand.touch.assert_not_called()
        r.tactile()
        r.hand.touch.assert_called_once()
        self.assertEqual(self.timing.report()["hand_step"]["n"], 5)
        self.assertEqual(self.timing.report()["touch_read"]["n"], 1)

    def test_period_exceedance_in_raw_samples(self):
        stats = summarize_ms([1, 1, 20, 20.00001, 35], 20)
        self.assertEqual(stats["over_period"], 2)
        self.assertEqual(stats["p50_ms"], 20)
        self.assertIsNone(summarize_ms([]))


if __name__ == "__main__":
    unittest.main()
