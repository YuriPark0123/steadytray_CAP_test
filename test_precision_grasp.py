"""Offline tests for the run.sh handle approach. No DDS or hand devices."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
import bottle_to_tray as B


class VisionTest(unittest.TestCase):
    def test_105610_basket_touches_image_but_not_hand_in_3d(self):
        v = B.Vision.__new__(B.Vision)
        v.kin = Mock()
        v.kin.palm.return_value = (np.zeros(3), np.eye(3))
        cloud = np.empty((32, 164, 3))
        # No empty pixels between the two objects. Their projections overlap
        # along the finger axis, and the background extends 138 mm past the tip.
        cloud[:16, :, 0] = np.linspace(-.02, .091, 164)
        cloud[:16, :, 1:] = [-.020, .040]
        cloud[16:, :, 0] = np.linspace(.080, .231, 164)
        cloud[16:, :, 1:] = [-.048, .052]
        h = np.full(cloud.shape[:2], .1)
        d, _ = v.measure_hand('right', cloud, h, None, [], isolate=True)
        np.testing.assert_allclose(d, [0., -.020, 0.], atol=.002)

    def test_disconnected_background_beyond_fingers(self):
        v = B.Vision.__new__(B.Vision)
        v.kin = Mock()
        v.kin.palm.return_value = (np.zeros(3), np.eye(3))
        cloud = np.zeros((25, 110, 3))
        cloud[..., 1:] = [-.02, .04]
        cloud[:10, :, 0] = np.linspace(-.015, .091, 110)
        cloud[15:, :, 0] = np.linspace(.085, .19, 110)
        h = np.full(cloud.shape[:2], .1)
        h[10:15] = np.nan
        # Two stray pixels per row bridge the fingers to the rear object.
        h[10:15, 50:52] = .1
        cloud[10:15, 50:52, 0] = .09
        d, _ = v.measure_hand('right', cloud, h, None, [], isolate=True)
        np.testing.assert_allclose(d, [0., -.02, 0.], atol=.002)
        # Two plausible palm regions must not be resolved by picking one at random.
        cloud[15:] = cloud[:10]
        d, _ = v.measure_hand('right', cloud, h, None, [], isolate=True)
        self.assertIsNone(d)

    def test_cap_heights_are_absolute_and_exclude_fingers(self):
        v = B.Vision.__new__(B.Vision)
        v.cam = Mock()
        v.cam.grab.return_value = (None, None)
        handles = {s: dict(cap=np.array([.32, -B.SIGN[s]*.15]), h_top=.13) for s in B.ARM}
        scene = dict(zt=.73, handles=handles)
        xy = np.mgrid[-.02:.02:.001, -.02:.02:.001].reshape(2, -1).T
        top = np.vstack([xy + h['cap'] for h in handles.values()])
        cloud = np.column_stack([top, np.full(len(top), .86)])
        v._level_points = Mock(return_value=np.stack([cloud, cloud+[.04, 0., -.02]]))
        np.testing.assert_allclose(v.grasp_caps(scene), [[.32, .15, .86], [.32, -.15, .86]], atol=.002)
        v._level_points.return_value = cloud[None, :len(xy)]
        self.assertIsNone(v.grasp_caps(scene))


class HandbackTest(unittest.TestCase):
    def test_ctrl_c_during_fade_finishes_zero_publication(self):
        rb = B.Robot.__new__(B.Robot)
        rb.weight, rb.int_on = .87, True
        weights = []
        def wait(seconds):
            weights.append(rb.weight)
            if len(weights) in (22, 102):
                raise KeyboardInterrupt
        with patch.object(B.time, 'sleep', side_effect=wait):
            rb.disengage()
        self.assertFalse(rb.int_on)
        self.assertTrue(np.all(np.diff(weights) <= 0.))
        self.assertEqual(weights[-3:], [0., 0., 0.])
        self.assertEqual(len(weights), 103)
