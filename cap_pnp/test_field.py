"""Hardware-path regressions with fake RealSense frames. No serial or DDS connections."""
import sys
import tempfile
import time
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import Mock, patch

import mujoco
import numpy as np

import build_scene
from api import RobotAPI, TaskFailure
from perception import CameraFrame, TagDetector, measure_support_edge
from real_robot import G1Revo2Real
from robot import G1Revo2Sim
import task_config as C
from tools.cap_perception_check import pose_summary, support_tilt


class FieldTests(TestCase):
    def setUp(self):
        self.robot = NS(step=Mock(), tactile=lambda: {}, walk=Mock())
        self.api = RobotAPI(self.robot)
        self.can = dict(pos=np.array([.40, -.22, .76]), tilt_deg=0.)
        self.plan = NS(approach_deg=60, ik_err=.004)

    def test_one_lost_frame_retries_without_walking_or_duplicate_ik(self):
        self.api.detect = Mock(side_effect=[None, self.can])
        self.api.plan_side_grasp = Mock(return_value=self.plan)
        _, result = self.api.approach(with_plan=True)
        self.assertIs(result, self.plan)
        self.api.plan_side_grasp.assert_called_once()
        self.robot.walk.assert_not_called()

    def test_persistent_loss_does_not_request_blind_motion(self):
        self.api.detect = Mock(return_value=None)
        with self.assertRaises(TaskFailure):
            self.api.approach()
        self.robot.walk.assert_not_called()

    def test_replan_small_shift_keep_grasp_direction(self):
        shifted = dict(self.can, pos=self.can["pos"] + [.012, 0., 0.])
        self.api.detect = Mock(return_value=shifted)
        self.api.plan_side_grasp = Mock(return_value=self.plan)
        self.api.refresh_grasp(self.can, self.plan)
        self.api.plan_side_grasp.assert_called_once_with(shifted, approach_deg=60)

    def test_stale_or_invalid_target_rejected(self):
        for result in (None, dict(self.can, tilt_deg=24.), dict(self.can, pos=np.zeros(3)),
                       dict(self.can, pos=np.full(3, np.nan))):
            self.api.detect = Mock(return_value=result)
            with self.assertRaises(TaskFailure):
                self.api.refresh_grasp(self.can, self.plan)
            self.assertFalse(self.api._size_locked)
        with self.assertRaises(TaskFailure):
            self.api.refresh_grasp(dict(self.can, _epoch=-1), self.plan)
        self.robot.tactile = lambda: {"thumb": True}
        with self.assertRaises(TaskFailure):
            self.api.refresh_grasp(self.can, self.plan)

    def test_overhanging_can_is_not_placed(self):
        self.api.detect = Mock(return_value=self.can)
        tray = dict(yaw=0., pos=np.array([.29, -.22, .70]), surface_z=.70, half_size=np.array([.127, .176]))
        self.assertFalse(self.api.on_tray(tray=tray))
        tray["pos"][0] = .34
        self.assertTrue(self.api.on_tray(tray=tray))

    def test_no_edge_in_invalid_or_cropped_depth(self):
        f = CameraFrame(None, np.array([[100.,0.,40.],[0.,100.,30.],[0.,0.,1.]]), np.array([0., 0., 1.]),
                        np.eye(3), np.ones((60, 80)))
        for value in (0., 1., np.nan):
            f.depth[:] = value
            self.assertFalse(measure_support_edge(f, np.zeros(3), np.array([0.,0.,1.]))["edge_visible"])
        f.depth[:40] = 1.
        self.assertTrue(measure_support_edge(f, np.zeros(3), np.array([0.,0.,1.]))["edge_visible"])

    def test_impulse_depth_is_not_used_for_pose(self):
        f = CameraFrame(np.zeros((90,90,3), np.uint8),
                        np.array([[500.,0.,45.],[0.,500.,45.],[0.,0.,1.]]),
                        np.zeros(3), np.eye(3), np.ones((90,90)))
        f.depth[::4, ::3] += .11
        detector = TagDetector()
        d = NS(tag_id=0, hamming=0, decision_margin=70., center=np.array([45.,45.]),
               corners=np.array([[35,35],[55,35],[55,55],[35,55]]))
        pose = np.eye(4)
        pose[2,3] = 1.1
        detector.det = Mock(detect=lambda gray: [d], detection_pose=lambda *args: (pose, 0, 0))
        np.testing.assert_allclose(detector.detect(f)[0].pos, [0.,0.,-1.])

    def test_depth_resolves_alternate_planar_pose_without_forcing_vertical(self):
        f = CameraFrame(np.zeros((90,90,3), np.uint8),
                        np.array([[500.,0.,45.],[0.,500.,45.],[0.,0.,1.]]),
                        np.zeros(3), np.eye(3), np.ones((90,90)))
        d = NS(tag_id=0, hamming=0, decision_margin=70., center=np.array([45.,45.]),
               corners=np.array([[35,35],[55,35],[55,55],[35,55]]))
        pose = np.eye(4)
        pose[:3,:3] = [[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]
        pose[2,3] = 1.
        det = TagDetector()
        det.det = Mock(detect=lambda gray: [d], detection_pose=lambda *args: (pose, 0, 0))
        # Tilt the camera 90 degrees. The reconstructed normal is horizontal in world axes.
        f.cam_R = pose[:3,:3]
        R = det.detect(f)[0].R
        np.testing.assert_allclose(R[:,2], [1.,0.,0.], atol=1e-6)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)

    def test_support_diagnostic_sees_mount_tilt(self):
        x, y = np.meshgrid(np.linspace(-.15,.15,40), np.linspace(-.15,.15,40))
        z = -.12 + x * np.tan(np.deg2rad(1.5))
        pts = np.stack((x, y, z), -1).reshape(-1, 3)
        frame = NS(depth=True, _cloud=pts)
        tilt = support_tilt(frame, NS(pos=np.zeros(3)), .12)
        self.assertAlmostEqual(tilt, 1.5, places=4)

    def test_repeatability_and_absolute_error_are_distinct(self):
        self.assertIsNone(pose_summary([]))
        r = pose_summary([[.42, -.22, .76]]*5, [.40, -.22, .76])
        self.assertEqual(r["p95_spread_mm"], 0.)
        self.assertEqual(r["bias_mm"], 20.)

    def test_rgbd_refreshes_camera_after_waist_motion_and_rejects_stale_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            kin = G1Revo2Sim(build_scene.build(out=tmp+'/s.xml'), stand=C.STAND, record=False)
            self.addCleanup(kin._r_cam.close)
            r = G1Revo2Real.__new__(G1Revo2Real)
            r.m, r.d, r.kin = kin.m, kin.d, kin
            r.cam_extrinsics, r.dry_run = None, False
            q = kin.q_des.copy()
            q[kin.robot_j.index(r.m.joint('waist_pitch_joint').id)] += .08
            before = kin.head_camera()[0]
            r._camera_state = time.monotonic(), q
            r._rs, r._align, r._K, r._dscale = Mock(), Mock(), np.eye(3), .001
            fs = Mock()
            r._rs.wait_for_frames.return_value = fs
            r._align.process.return_value = fs
            for frame in (fs.get_color_frame(), fs.get_depth_frame()):
                frame.get_frame_timestamp_domain.return_value = 1
                frame.get_timestamp.return_value = time.time()*1000 - 20
                frame.get_data.return_value = np.ones((2,2))
            rs = NS(timestamp_domain=NS(global_time=1, system_time=2))
            with patch.dict(sys.modules, pyrealsense2=rs):
                f = r.camera_frame()
                mujoco.mj_forward(kin.m, kin.d)
                self.assertGreater(np.linalg.norm(before-f.cam_pos), .005)
                np.testing.assert_allclose(f.cam_pos, kin.head_camera()[0])
                np.testing.assert_allclose(f.cam_R, kin.head_camera()[1])
                r._camera_state = time.monotonic()-1., q
                with self.assertRaisesRegex(RuntimeError, "joint state"):
                    r.camera_frame()
                fs.get_depth_frame().get_timestamp.return_value = time.time()*1000-1000
                with self.assertRaisesRegex(RuntimeError, "RGB-D"):
                    r.camera_frame()


if __name__ == '__main__':
    main()
