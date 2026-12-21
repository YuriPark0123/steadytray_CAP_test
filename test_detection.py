"""Offline detections near the pre-walk field boundaries. No camera or DDS."""
import warnings
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

import bottle_to_tray as B


class DetectionTest(TestCase):
    def setUp(self):
        self.v = B.Vision.__new__(B.Vision)

    def caps(self, *objects, **kw):
        xy = np.mgrid[-.025:.026:.0015, -.025:.026:.0015].reshape(2, -1).T
        xy = xy[np.linalg.norm(xy, axis=1) < .025]
        points = np.vstack([np.c_[xy + [x, y], np.full(len(xy), .72 + z)] for x, y, z in objects])
        return self.v.caps(points, points[:, 2] - .72, [], **kw)

    def test_far_post(self):
        posts = [(.582, .246, .132), (.616, -.052, .128)]
        pair = self.caps(*posts, (.74, -.21, .23))
        np.testing.assert_allclose([p['c'] for p in pair], np.array(posts)[:, :2], atol=.002)

    def test_lateral_post(self):
        posts = [(.472, .445, .133), (.506, .135, .131)]
        pair = self.caps(*posts, (.775, .06, .141))
        np.testing.assert_allclose([p['c'] for p in pair], np.array(posts)[:, :2], atol=.002)

    def test_unrelated_objects(self):
        for other in ((.7, .05, .13), (.41, -.26, .23), (.41, -.26, .10), (.41, -.18, .13)):
            self.assertEqual(self.caps((.4, .05, .13), other), [])

    def test_near_tracking(self):
        posts = [(.34, .25, .129), (.37, -.05, .128)]
        prior = np.array(posts)[:, :2]
        pair = self.caps(*posts, prior=prior)
        np.testing.assert_allclose([p['c'] for p in pair], prior, atol=.002)
        self.assertIsNone(self.caps(posts[0], prior=prior, partial=True)[1])

    def test_retry_without_reusing_old_frame(self):
        good = dict(handles={'left': {}, 'right': {}}, tray_centre=[.6, 0.])
        self.v._scene_once = Mock(side_effect=[dict(lid=[.5, 0., .8]), good])
        self.assertIs(self.v.scene(), good)
        self.v._scene_once = Mock(return_value={})
        self.assertEqual(self.v.scene(), {})
        self.assertEqual(self.v._scene_once.call_count, 3)

    def test_missing_depth_stays_invalid(self):
        cam = B.Camera.__new__(B.Camera)
        cam.pipe, cam.scale = Mock(), .001
        f = cam.pipe.wait_for_frames.return_value
        f.get_depth_frame.return_value.get_data.side_effect = [
            np.array([[0, 500, 0]]), np.array([[0, 600, 900]])]
        f.get_infrared_frame.return_value.get_data.return_value = np.zeros((1, 3))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            z, _ = cam._grab(n=2)
        np.testing.assert_allclose(z, [[np.nan, .55, .90]], equal_nan=True)
