"""Regression tests for the floating backend. Never open a hardware interface."""
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from transfer import C, TaskFailure, carry_scene
from trial import TestSim
from carry_api import base_supported
from capture import Agent


class GaitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.r = TestSim(carry_scene.build(tmp.name+'/test.xml'),stand=C.STAND,render_camera=False)
        self.addCleanup(self.r.close)
        self.r.step(.5)

    def test_support_is_independent_of_weld(self):
        r = self.r
        self.assertTrue(base_supported(r))
        r.d.eq_active[r.weld] = 1
        self.assertFalse(base_supported(r))
        r.d.eq_active[r.weld] = 0
        r.d.qvel[3]=.2
        self.assertFalse(base_supported(r))

    def test_real_displacement_and_static_world(self):
        r = self.r
        desk = r.m.geom_pos[r.desk_id].copy()
        obj = r.d.xpos[r.obj_b].copy()
        r.walk(0,-.06)
        np.testing.assert_array_equal(desk,r.m.geom_pos[r.desk_id])
        np.testing.assert_allclose(obj,r.d.xpos[r.obj_b],atol=.001)
        self.assertLess(abs(r.d.qpos[1]+.06),.01)
        self.assertTrue(base_supported(r))
        self.assertGreaterEqual(r.monitor[-1]['stable_samples'],10)
        self.assertGreater(np.ptp([e['pelvis'][2] for e in r.monitor]),.02)

    def test_grip_loss_interrupts_walk(self):
        r = self.r
        with patch.object(r,'move_palm',return_value=(0,0)):
            with self.assertRaisesRegex(TaskFailure,'lost grip'):
                r.walk(0,.06,carry=('object',))
        self.assertFalse(r.walks[-1]['settled'])
        self.assertLessEqual(len(r.monitor),3)

    def test_unexpected_contact_stops_recovery(self):
        api=Agent(self.r)
        self.assertTrue(api.clear_for_recovery())
        with patch.object(self.r,'tactile',return_value={'thumb':True}):
            self.assertFalse(api.clear_for_recovery())

    def test_recovery_rejects_untrusted_motion(self):
        api=Agent(self.r)
        api.meta={'model':'test','orchestration':{'decisions':[]}}
        for value,expected in [('walk_then_reobserve()', 'walk_then_reobserve'),
                               ('walk_then_reobserve(0.5)', 'stop'),
                               ('walk_then_reobserve()\nlift_tray()', 'stop')]:
            with patch.object(self.r,'wait_for',create=True,return_value={'text':value}):
                self.assertEqual(api.replan({}),expected)


if __name__=='__main__':
    unittest.main()
