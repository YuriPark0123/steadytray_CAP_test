"""Offline regression for bottle entry and withdrawal. No robot or camera."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

import bottle_to_tray as B


class WithdrawalTest(unittest.TestCase):
    def setUp(self):
        # scene_05 and raw_08, with the release joints reconstructed by IK after
        # the logged (-32, +1) mm correction. The seated posture was not recorded.
        self.scene = dict(zt=0.732317, bottle_half=0.025859, handles={
            "left": dict(axis=[0.3307, 0.2236], h_top=0.12786),
            "right": dict(axis=[0.3671, -0.0855], h_top=0.12882),
        })
        self.palm = np.array([0.394285, 0.101199, 0.804158])
        seated = np.array([
            -0.36896, -0.02953, 0.02042, 0.61245, -0.27503, 0.03715,
            -0.35961, 0.02506, -0.01555, 0.61743, -0.30854, -0.02240,
            0.52344, 0.00059, -0.04047, 0.29022, 0.20333, -0.05275, 0.98665,
            0.10563, 0.06185, -0.04224, -0.33456, 0.19654, 0.12764, 0.92098,
            -0.10405, -0.43511, -0.51037])
        t = self.task = B.Task.__new__(B.Task)
        t.live = False
        t.rb = SimpleNamespace(q_des=seated, q=seated.copy(), fault=None)
        t.kin = B.Kin()
        r, p = np.radians([0.4, 2.6])
        t.kin.set_up([-np.sin(p), np.cos(p)*np.sin(r), np.cos(p)*np.cos(r)])
        t.bias_h = {"right": np.array([-0.024, 0.003, -0.020])}
        ready = seated.copy()
        ready[22:] = [1.06502, -0.57469, -0.50739, -0.47389, 0.81477, -0.08975, 0.39136]
        t.raise_path = {"right": [ready]}
        t.rest = {"right": ready[22:].copy()}

    def test_arm_only(self):
        t = self.task
        q = t.rb.q_des.copy()
        rest = t.rest["right"].copy()
        withdrawal, route = t.plan_withdrawal(self.scene, self.palm, 20.0)
        self.assertIsNotNone(route)
        np.testing.assert_array_equal(t.rb.q_des, q)
        np.testing.assert_array_equal(t.rest["right"], rest)
        self.assertEqual(len(withdrawal), 4)
        # Resample more densely than the planner, including the final joint sweep.
        for i, (way, _) in enumerate(withdrawal + route.moves + [([route.ready], 0)]):
            for end in way:
                n = max(3, int(np.ceil(np.max(np.abs(end - q)) / 0.02)))
                for sample in np.linspace(q, end, n + 1):
                    self.assertGreaterEqual(t.body_gap(sample), B.BODY_MIN)
                    g = t.handle_gap("right", sample, self.scene, thumb=i < 4,
                                     thumb_n=0.024 + 2 * self.scene["bottle_half"])
                    self.assertGreaterEqual(g, B.GAP_MIN if i < 4 else 0.025)
                q = end
        np.testing.assert_allclose(q[22:], rest)
        self.assertEqual(q[B.WAIST_YAW], 0)

    def test_blocked_exit(self):
        self.task.body_gap = lambda q: B.BODY_MIN - 0.001
        with self.assertRaises(B.Abort):
            self.task.plan_withdrawal(self.scene, self.palm, 20.0)

    def test_level_exit_before_lift(self):
        legs = self.task.exit_legs(self.palm, 20.0)
        for p, _ in legs[:3]:
            self.assertAlmostEqual(p[2], self.palm[2])
        np.testing.assert_allclose(legs[3][0] - legs[2][0], [0, 0, 0.09])

    def test_entry_behind_lid(self):
        # Approximate 1220_133028 at the end of the first visual correction.
        t = self.task
        r, p = np.radians([0.1, 2.2])
        t.kin.set_up([-np.sin(p), np.cos(p)*np.sin(r), np.cos(p)*np.cos(r)])
        t.rb.q_des[12:15] = [-0.000174, -0.000099, -0.037593]
        t.rb.q_des[22:] = [0.144205, -0.263507, -0.205982, 0.507182, 0.332829, -0.426821, 0.050005]
        t.rest["right"] = np.array([1.01704, -0.58831, -0.51107, -0.43952, 0.81729, -0.05719, 0.39830])
        t.bias_h["right"] = np.array([-0.026, 0.008, -0.019])
        scene = dict(zt=0.731527, handles={
            "left": dict(axis=[0.345, 0.2304], h_top=0.12903),
            "right": dict(axis=[0.3771, -0.0755], h_top=0.12874),
        })
        pg = np.array([0.339726, -0.225523, 0.797124])
        _, n, fh, _ = t.bottle_palm([0.3761, -0.2133], 0.7334, -20, 0.064, 0.02793)
        moves = t.plan_bottle_entry(scene, pg, n, fh, 0.7334)
        path = [q for way, _ in moves for q in way]
        bias = t.bias_at("right", -20, 8)
        behind = t.kin.palm("right", moves[1][0][-1])[0] + bias - pg
        self.assertLess(behind @ fh, -0.03)
        self.assertLess(behind[2], -0.002)
        self.assertGreater(min(t.finger_floor(q) for q in t.joint_samples(t.rb.q_des, path)), 0.7334 + 0.005)
        np.testing.assert_allclose(t.kin.palm("right", path[-1])[0] + bias, pg, atol=0.001)

    def test_reposition_for_close_bottle(self):
        # 1220_134147, after the second sighting moved the bottle estimate back 11 mm.
        t = self.task
        r, p = np.radians([0.4, 2.2])
        t.kin.set_up([-np.sin(p), np.cos(p)*np.sin(r), np.cos(p)*np.cos(r)])
        t.bias_h["right"] = np.array([-0.022, 0.007, -0.018])
        t.home = t.rb.q.copy()
        t.home[12:15] = [-0.00060, -0.00214, -0.03681]
        t.home[22:] = t.home[15:22] * [1, -1, -1, 1, -1, 1, -1]
        scene = dict(zt=0.73303, x_edge=0.23768, bottle_half=0.03226,
                     bottle_axis=np.array([0.3387, -0.1709]), handles={
                         "left": dict(axis=[0.3384, 0.2564], cap=[0.3507, 0.2562], h_top=0.1300),
                         "right": dict(axis=[0.3733, -0.046], cap=[0.3828, -0.0436], h_top=0.1278)})
        t.plan_raise("right", scene)
        with self.assertRaises(B.NoBottleEntry):
            t.check_entry_and_lift(scene)
        self.assertEqual(t.entry_step(scene), (0.0, 0.04))
        t.check_entry_and_lift(t.moved_scene(scene, 0, 0, 0.04))

    def test_retry_only_once_and_only_on_entry_failure(self):
        t = self.task
        t.requested_left = 5
        t.approach_bottle = Mock(return_value=(None, None, None, 0.73, None, []))
        t.retry_bottle_stance = Mock(return_value=self.scene)
        for no_walk, error, count in ((True, B.NoBottleEntry, 0), (False, B.Abort, 0),
                                      (False, B.NoBottleEntry, 1)):
            t.a = SimpleNamespace(no_walk=no_walk)
            t.retry_bottle_stance.reset_mock()
            t.plan_bottle_entry = Mock(side_effect=error("blocked"))
            with self.assertRaises(error):
                t.bottle_phase(self.scene)
            self.assertEqual(t.retry_bottle_stance.call_count, count)
            self.assertEqual(t.plan_bottle_entry.call_count, count + 1)


if __name__ == "__main__":
    unittest.main()
