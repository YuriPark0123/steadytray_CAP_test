"""No DDS, camera, hand or motion connections."""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import bottle_to_tray as B
import steady_pose as S


class RecordingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "pose.json")
        self.key = {"version": 1, "policy": "test"}
        self.verify, self.log = Mock(), Mock()
        self.record = S.Recorder(self.path, self.key, self.verify, self.log)
        self.kin = SimpleNamespace(lo=np.full(29, -1.), hi=np.full(29, 1.))

    def feed(self, i, **kw):
        now = i * .02
        args = dict(now=now, stamp=now, q=np.linspace(-.2, .2, 29), dq=np.zeros(29),
                    gyro=np.zeros(3), tilt=2., obj=np.array([.47, 0, .12, 1., 0, 0, 0]), age=.01, neutral=True)
        self.record.observe(**{**args, **kw})

    def test_only_stable_neutral_pose_is_saved_and_only_arms_are_loaded(self):
        for i in range(210):
            self.feed(i, neutral=i % 35 != 0)
        self.assertIsNone(self.record.worker)
        for i in range(210, 318):
            self.feed(i)
        self.record.finish()
        self.verify.assert_called_once()
        self.assertTrue(self.record.saved)
        np.testing.assert_allclose(S.load_pose(self.path, self.key, self.kin), np.linspace(-.2, .2, 29)[15:])
        with self.assertRaises(ValueError):
            S.load_pose(self.path, {"policy": "unrelated"}, self.kin)

    def test_stale_sensor_shake_and_tag_motion_do_not_record(self):
        for i in range(130):
            self.feed(i, age=.25)
        for i in range(130, 260):
            self.feed(i, gyro=np.full(3, .4))
        for i in range(260, 390):
            self.feed(i, stamp=1.)
        for i in range(390, 520):
            self.feed(i, obj=np.array([.45 + (i % 2)*.03, 0, .12]))
        self.record.finish()
        self.assertFalse(os.path.exists(self.path))
        self.verify.assert_not_called()

    def test_failed_grip_verification_preserves_prior_pose(self):
        S.save_pose(self.path, self.key, np.zeros(29))
        self.verify.side_effect = B.Abort("grip")
        for i in range(110):
            self.feed(i)
        self.record.finish()
        self.assertFalse(self.record.saved)
        np.testing.assert_allclose(S.load_pose(self.path, self.key, self.kin), 0.)

    def test_default_learns_once_then_reuses_and_explicit_override_is_required(self):
        t = B.Task.__new__(B.Task)
        t.kin = self.kin
        t.a = SimpleNamespace(st_record_pose=False, st_ignore_pose=False, st_policy="", st_config="", tray_pitch=8.)
        with patch.object(S, "POSE_FILE", self.path), patch.object(S, "identity", return_value=self.key):
            t.configure_carry_pose()
            self.assertEqual(t.st_capture_key, self.key)
            S.save_pose(self.path, self.key, np.zeros(29))
            t.configure_carry_pose()
            self.assertIsNone(t.st_capture_key)
            np.testing.assert_array_equal(t.st_saved_arms, np.zeros(14))
            t.a.st_record_pose = True
            t.configure_carry_pose()
            self.assertIsNone(t.st_saved_arms)
            self.assertEqual(t.st_capture_key, self.key)
            t.a.st_record_pose = False
            t.a.st_ignore_pose = True
            t.configure_carry_pose()
            self.assertIsNone(t.st_capture_key)
            self.assertIsNone(t.st_saved_arms)
            t.a.st_ignore_pose = False
            with open(self.path, 'w') as f:
                json.dump(dict(identity=self.key, measured_rad=[7.]*29), f)
            t.configure_carry_pose()
            self.assertIsNone(t.st_saved_arms)
            self.assertIsNone(t.st_capture_key)
