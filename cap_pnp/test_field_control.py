"""Offline checks. No camera, DDS, serial devices or language services."""
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from api import GraspPlan, Pose, RobotAPI, TaskFailure
import field_pick as pick
from field_handoff import Shadow, bilateral, grip_test, object_observation, K
from policy_orchestrator import compile_plan
from real_robot import G1Revo2Real, Revo2Adapter
from run_real import field_program


def touch(*fingers):
    return {f: f in fingers for f in pick.FINGERS}


def plan():
    return GraspPlan(*(Pose(np.array([x, 0., 0.]), np.eye(3)) for x in (1., 2., 3.)), 0, 0)


class FieldTests(unittest.TestCase):
    def test_thumb_interrupt_returns_to_start_of_reach(self):
        r = NS(q_des=None, tactile=Mock(side_effect=[touch(), touch("thumb"), touch()]))
        r.palm_pose = Mock(side_effect=[(np.zeros(3), np.eye(3)), (np.array([1.,0,0]), np.eye(3))])
        a = RobotAPI(r)
        targets = []
        def move(pose, duration, guard=None):
            targets.append(pose.pos[0])
            if guard:
                guard()
            return True
        a.move_palm = move
        self.assertFalse(pick.approach_open(a, plan()))
        self.assertTrue(a.thumb_blocked)
        self.assertEqual(targets, [1., 2., 1.])

    def test_retry_checks_all_poses(self):
        r = NS(q_des=None, ik=Mock(return_value=(None, 0., 0.)))
        a = RobotAPI(r)
        new = pick.retry_target(a, plan())
        np.testing.assert_allclose(new.grasp.pos, [2., 0., -.01])
        self.assertEqual(r.ik.call_count, 3)
        r.ik.return_value = (None,.02,0.)
        with self.assertRaises(TaskFailure):
            pick.retry_target(a, plan())

    def test_grip_needs_persistent_support(self):
        t = touch('thumb','index','middle')
        r = NS(step=Mock(), tactile=Mock(side_effect=[t, touch('thumb'), t]))
        self.assertEqual(pick.stable_touch(RobotAPI(r), .2), {'thumb'})

    def test_close_adjusts_missing_fingers_only(self):
        q = np.zeros(6)
        r = NS(hand_des=q, hand=NS(SIM_MAX=np.ones(6)), step=Mock(),
               tactile=lambda:touch('thumb','index'), set_hand=Mock())
        a = RobotAPI(r)
        a.set_hand = Mock()
        self.assertFalse(pick.close_supported(a, 1))
        self.assertEqual(r.set_hand.call_count, pick.MAX_ADJUSTMENTS)
        new = r.set_hand.call_args.args[0]
        self.assertTrue(np.all(new[:3] == 0) and np.all(new[3:] > 0))

    def test_optional_position_veto(self):
        r = NS(hand_des=np.ones(6), hand=NS(SIM_MAX=np.ones(6), get_positions=lambda:np.ones(6)),
               step=Mock(), tactile=lambda:touch(*pick.FINGERS))
        a = RobotAPI(r)
        a.set_hand = Mock()
        self.assertTrue(pick.close_supported(a, 1))
        a.check_position = True
        self.assertFalse(pick.close_supported(a, 1))

    def test_no_nominal_when_lift_occluded(self):
        r = NS(q_des=None, palm_pose=lambda q:(np.array([.4,-.26,.9]),np.eye(3)),
               step=Mock(), tactile=lambda:touch(*pick.FINGERS))
        a = RobotAPI(r)
        a.move_palm = Mock(return_value=True)
        a.detect = Mock(return_value=None)
        with self.assertRaisesRegex(TaskFailure, "verify held"):
            pick.verify_lift(a, {}, 1)
        self.assertEqual(a.move_palm.call_count, 2)
        self.assertFalse(a.held)

    def test_recovery_needs_landmarks(self):
        a = RobotAPI(NS(tactile=touch))
        a.walk = Mock()
        a.detect = Mock(return_value=None)
        with self.assertRaises(TaskFailure):
            pick.recover_view(a)
        a.walk.assert_not_called()

    @patch('field_pick.measure_support_edge', return_value={'edge_visible':True, 'edge_x':.4})
    def test_recovery_rechecks_can(self, edge):
        a = RobotAPI(NS(tactile=touch, camera_frame=lambda:NS(depth=1), step=Mock()))
        a.walk = Mock()
        tray = dict(pos=np.array([.4, pick.C.TRAY_XY[1]-.12, .7]),surface_z=.7)
        can = dict(pos=np.array([.4, -.22, .8]))
        a.detect = Mock(side_effect=[tray, tray, can, can])
        self.assertIs(pick.recover_view(a), can)
        a.walk.assert_called_once_with(0., -.08)

    def test_stock_walk_disabled_and_stops_on_error(self):
        r = object.__new__(G1Revo2Real)
        r.dry_run = r.allow_walk = False
        r._loco = Mock()
        with self.assertRaises(RuntimeError):
            r.walk(.08,0.)
        r._loco.SetVelocity.assert_not_called()
        r.allow_walk = True
        r._loco.SetVelocity.return_value = 1
        r._loco.StopMove.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "refused"):
            r.walk(.08,0.)
        r._loco.StopMove.assert_called_once()
        with self.assertRaises(ValueError):
            r.walk(.13,0.)

    def test_no_partial_execution(self):
        for goal, spot in (('placed','center'), ('handles','center'), ('placed','left')):
            code = f'goal("{goal}")\nuse_policy("cap")\npick_can()\nplace_can("{spot}")'
            if goal == 'handles':
                code += '\nalign_to_tray()\ngrasp_handles()'
            meta = dict(orchestration=compile_plan(code))
            if goal == 'placed' and spot == 'center':
                self.assertIn("guarded_pick()", field_program(meta))
            else:
                with self.assertRaises(ValueError):
                    field_program(meta)

    def test_bilateral_support(self):
        h = NS(touch=lambda:touch("thumb","index"))
        self.assertEqual(bilateral([h,h]), [2,2])
        with self.assertRaises(TaskFailure):
            bilateral([h,NS(touch=lambda:touch("index","middle"))])

    def test_bench_releases_on_sensor_loss(self):
        hands = [NS(touch=touch, get_positions=lambda:np.array(K.HANDLE_PRE), set_positions=Mock())
                 for _ in range(2)]
        verify = Mock(side_effect=[None, None, TaskFailure("sensor lost")])
        with self.assertRaisesRegex(TaskFailure, "sensor lost"):
            grip_test(hands, verify, pause=lambda t:None)
        for h in hands:
            self.assertGreater(h.set_positions.call_count, 1)
            np.testing.assert_allclose(h.set_positions.call_args.args[0], K.HANDLE_PRE)

    @patch('field_handoff.check_scene', return_value=(None, None))
    def test_stale_and_unknown_ages(self, check):
        now = time.monotonic()
        shadow = object.__new__(Shadow)
        for age, gap in ((None,0), (85,0), (0,.2)):
            with self.assertRaises(TaskFailure):
                shadow.check((now-gap,None,None,None,None), {}, None, NS(received=now,age_at_receive=age))

    def test_camera_axes(self):
        frame = NS(cam_R=np.eye(3), cam_pos=np.zeros(3))
        tag = NS(pos=np.array([.1, .2, -.5]), R=np.eye(3))
        obs = object_observation(tag, frame)
        np.testing.assert_allclose(obs[:3], [.5,-.1,.2])
        self.assertAlmostEqual(np.linalg.norm(obs[3:]),1)
        tag.pos *= -1
        with self.assertRaises(TaskFailure):
            object_observation(tag,frame)

    def test_bad_hand_feedback(self):
        hand = Revo2Adapter(dry_run=True)
        hand.sdk = True
        hand._call = lambda fn: [0,0,0,0,0,np.nan]
        with self.assertRaises(RuntimeError):
            hand.get_positions()
        hand._call = lambda fn: []
        with self.assertRaises(RuntimeError):
            hand.touch()


if __name__ == '__main__':
    unittest.main()
