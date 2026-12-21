"""RealSense loss and recovery using a fake pipeline. No robot or camera."""
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import bottle_to_tray as B


def frame(mm):
    fr = Mock()
    fr.get_depth_frame.return_value.get_data.return_value = np.full((2, 3), mm, np.uint16)
    fr.get_infrared_frame.return_value.get_data.return_value = np.full((2, 3), mm // 10, np.uint8)
    return fr


class CameraTest(unittest.TestCase):
    def setUp(self):
        self.cam = B.Camera.__new__(B.Camera)
        self.cam.pipe = self.old = Mock()
        self.cam.serial = 'D435-test'
        self.cam.lock = threading.Lock()
        self.cam.scale = .001
        self.timeout = RuntimeError("Frame didn't arrive within 1500")

    def test_partial_frame_batch_discarded(self):
        self.old.wait_for_frames.side_effect = [frame(400)] * 5 + [self.timeout] + [frame(700)] * 6
        z, ir = self.cam.grab(2)
        np.testing.assert_allclose(z, .7)
        np.testing.assert_array_equal(ir, 70)
        self.old.stop.assert_not_called()

    def test_reconnect_same_device_and_ir_recording(self):
        self.old.wait_for_frames.side_effect = self.timeout
        self.old.stop.side_effect = RuntimeError("device disconnected")
        rs = Mock()
        pipe = rs.pipeline.return_value
        prof = pipe.start.return_value
        dev = prof.get_device.return_value
        dev.get_info.return_value = self.cam.serial
        dev.first_depth_sensor.return_value.get_depth_scale.return_value = .0005
        prof.get_stream.return_value.as_video_stream_profile.return_value.get_intrinsics.return_value = (
            SimpleNamespace(fx=610., fy=615., ppx=640., ppy=360.))
        fr = frame(1200)
        pipe.wait_for_frames.return_value = fr
        with patch.dict(sys.modules, pyrealsense2=rs):
            z, ir = self.cam.grab()
        self.old.stop.assert_called_once()
        rs.config.return_value.enable_device.assert_called_once_with('D435-test')
        self.assertEqual(rs.config.return_value.enable_stream.call_count, 2)
        np.testing.assert_allclose(z, .6)
        np.testing.assert_array_equal(ir, 120)
        self.assertEqual(self.cam.K, (610., 615., 640., 360.))
        fr.get_color_frame.return_value = None
        pipe.poll_for_frames.return_value = fr
        self.cam.rec = Mock()
        self.assertTrue(self.cam._record_one())
        self.assertEqual(self.cam.rec.write.call_args.args[0].shape, (480, 640, 3))

    def test_recorder_does_not_wait(self):
        self.old.poll_for_frames.return_value = None
        self.assertFalse(self.cam._record_one())
        self.old.wait_for_frames.assert_not_called()

    def test_motion_frame_discards_buffer_and_rejects_repeat(self):
        buffered, current = frame(400), frame(735)
        current.get_depth_frame.return_value.get_frame_number.return_value = 43
        self.old.poll_for_frames.side_effect = [buffered, current]
        self.old.wait_for_frames.return_value = current
        z, ir = self.cam.motion_frame()
        np.testing.assert_allclose(z, .735)
        np.testing.assert_array_equal(ir, 73)
        self.assertEqual(z.shape, (1, 2))
        with self.assertRaisesRegex(B.Abort, "반복"):
            self.cam.motion_frame()
        self.assertFalse(self.cam.lock.locked())

    def test_motion_dropout_aborts_without_reconnecting(self):
        self.old.poll_for_frames.return_value = None
        self.old.wait_for_frames.side_effect = self.timeout
        self.cam._open = Mock()
        with self.assertRaisesRegex(B.Abort, "영상 수신 실패"):
            self.cam.motion_frame()
        self.old.wait_for_frames.assert_called_once_with(120)
        self.cam._open.assert_not_called()
        self.assertFalse(self.cam.lock.locked())

    def test_stereo_uses_capture_time_and_discards_old_pairs(self):
        cam = self.cam
        cam.stereo = True
        fr = frame(735)
        depth = fr.get_depth_frame()
        infrared = fr.get_infrared_frame(2)
        depth.get_frame_number.return_value = 26
        infrared.get_frame_number.return_value = 25
        depth.get_timestamp.return_value = infrared.get_timestamp.return_value = 600.
        depth.get_frame_timestamp_domain.return_value = infrared.get_frame_timestamp_domain.return_value = 1
        z, ir = np.full((2,3), .735), np.zeros((2,3))
        cam._pair_ir(fr, depth, z, ir)
        self.assertIs(cam.pair[0], ir)
        self.assertIs(cam.pair[2], z)
        infrared.get_timestamp.return_value += 33.
        with self.assertRaisesRegex(RuntimeError, "동기화"):
            cam._pair_ir(fr, depth, z, ir)
        self.assertIsNone(cam.pair)

    def test_right_tag_requires_projected_depth_and_matching_frame(self):
        v = B.Vision(self.cam, None, None, None)
        self.cam.fx_baseline = 30.
        right = np.zeros((100, 150), np.uint8)
        corners = np.array([[[30,30],[70,30],[70,70],[30,70]]],np.float32)
        v.det = Mock()
        v.det.detectMarkers.side_effect = lambda img: (
            ([corners],np.array([[1]]),[]) if img is right else ([],None,[]))
        for stride in (1,2):
            left = right[::stride,::stride].copy()
            z = np.full(left.shape, .75)
            rows,cols = np.indices(z.shape)
            pl = np.stack((cols*stride,rows*stride,z),axis=2)
            self.cam.pair = (left,right,z)
            h = np.zeros_like(z)
            tag = v.tags(pl,h,left,stride)[1]
            np.testing.assert_allclose(tag["p"],[90,50,.75])
            self.assertNotIn(1,v.tags(pl,h,left.copy(),stride))
            self.assertNotIn(1,v.tags(pl,h+.12,left,stride))
            z[:,cols[0]*stride > 88] = np.nan
            self.assertNotIn(1,v.tags(pl,h,left,stride))

    def test_persistent_timeout_finishes_before_shutdown(self):
        self.old.wait_for_frames.side_effect = self.timeout
        self.cam._open = Mock(side_effect=RuntimeError("no device"))
        task = Mock()
        task.run.side_effect = self.cam.grab
        with patch.object(B.sys, 'argv', ['test']), patch.object(B, 'Task', return_value=task), patch.object(B, 'live_session'):
            with self.assertRaises(SystemExit) as ex:
                B.main()
        self.assertEqual(ex.exception.code, 2)
        self.assertEqual([c[0] for c in task.method_calls], ['run', 'finish', 'shutdown'])
        self.assertEqual(self.old.wait_for_frames.call_count, 2)
        self.cam._open.assert_called_once_with(color=False)
        self.assertIsNone(self.cam.pipe)
        self.assertFalse(self.cam.lock.locked())

    def test_interrupt_propagates(self):
        self.old.wait_for_frames.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.cam.grab()
        self.old.stop.assert_not_called()
        self.assertFalse(self.cam.lock.locked())


if __name__ == '__main__':
    unittest.main()
