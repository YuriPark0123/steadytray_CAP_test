"""Offline only. Publisher, service, RPC and policy are fakes."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock
from pathlib import Path

import numpy as np

import steady_handoff as H
import test_steady_handoff as fake
from wbc_shadow.guard import Guard, Refused
from wbc_shadow.check_handoff import check

LOG = Path(__file__).resolve().parent / 'logs/1221_195216'
RPC = 'unitree_sdk2py.comm.motion_switcher.motion_switcher_client.MotionSwitcherClient'


class Sample(SimpleNamespace):
    delay = 0.

    @property
    def st_sample(self):
        return self.q, self.dq, self.quat, self.gyro, self.remote, self.tau, time.monotonic()-self.delay


class FieldTest(unittest.TestCase):
    def setUp(self):
        self.guard = Guard()
        self.addCleanup(self.guard.close)
        with np.load(LOG / 'steady_preflight.npz', allow_pickle=False) as f:
            self.rb = Sample(q=f['q'][-1], dq=f['dq'][-1], quat=f['quat'][-1], gyro=f['gyro'][-1],
                             tau=f['tau_est'][-1], remote=None, up_W=lambda: np.array([0., 0., 1.]))
            self.pd = f['standing_pd'][-1]

    def test_recorded_prefix(self):
        self.assertEqual(check(LOG / 'steady_preflight.npz')['accepted_prefix'], 32)
        result = check(LOG / 'steady_transition.npz')
        self.assertEqual(result['accepted_prefix'], 40)
        self.assertAlmostEqual(result['time_s'], 1.1932, places=4)
        self.assertLess(result['metrics'][3], 5)
        self.assertGreater(result['metrics'][7], 18)
        self.assertLess(result['metrics'][8], 18)
        self.assertIn('발목 WBC', result['stop'])

    def test_watchdogs_latch(self):
        sample = self.rb.st_sample
        for age, tag, policy in [(.011,0,0), (0,.061,0), (0,0,.011), (0,np.nan,0), (-.001,0,0)]:
            with self.subTest(age=age, tag=tag, policy=policy):
                g = Guard()
                self.addCleanup(g.close)
                with self.assertRaises(Refused):
                    g.check(sample, self.pd, sample[-1]+age, tag, policy)
                with self.assertRaises(Refused):
                    g.check(sample, self.pd, sample[-1], 0., 0.)

    def test_same_sample_rechecks_each_candidate(self):
        sample = self.rb.st_sample
        t = sample[-1]
        self.guard.check(sample, self.pd, t, 0, 0)
        pd = self.pd.copy()
        pd[4, 4] += 1.
        self.guard.check(sample, pd, t+.002, 0, 0)
        self.assertEqual(len(self.guard.window), 1)
        pd[4, 4] += 15.
        with self.assertRaisesRegex(Refused, 'PD'):
            self.guard.check(sample, pd, t+.003, 0, 0)

    def test_imu_mismatch(self):
        self.guard.check((*self.rb.st_sample[:-1], 1.), self.pd, 1., 0, 0)
        self.rb.quat[:] = [1., 0., 0., 0.]
        with self.assertRaisesRegex(Refused, 'IMU'):
            self.guard.check((*self.rb.st_sample[:-1], 1.002), self.pd, 1.002, 0, 0)

    def test_invalid_torque_and_lost_support(self):
        for value in (np.nan, 0.):
            g = Guard()
            self.addCleanup(g.close)
            self.rb.tau.fill(value)
            with self.assertRaises(Refused):
                g.check(self.rb.st_sample, self.pd, time.monotonic(), 0., 0.)

    def make_handoff(self):
        c = fake.HandoffTest()
        c.setUp()
        self.addCleanup(c.tearDown)
        self.enterContext(patch.object(H, 'HISTORY_FRAMES', 2))
        c.svc.cmd = self.pd.copy()
        self.rb.q_des = self.rb.q.copy()
        c.P.default0 = self.rb.q.copy()
        c.P.offset = 0.
        self.case = c
        return H.Handoff(self.rb, c.kin, None, c.P, logger=lambda msg: None, from_grasp=True, guard=self.guard)

    def test_preflight_bad_sensor_keeps_original_owner(self):
        h = self.make_handoff()
        self.rb.tau[4] = np.nan
        switched = Mock()
        with patch.object(h, '_release') as release, self.assertRaisesRegex(H.NotStarted, 'WBC'):
            h.run(self.rb.q[12:], switched)
        release.assert_not_called()
        switched.assert_not_called()
        self.assertFalse(self.case.pub.sent)

    def test_last_check_before_rpc_no_publish(self):
        h = self.make_handoff()
        switched = Mock()

        def change_state():
            self.rb.delay = .018
            return 0, {'name':'standing'}

        with patch(RPC) as client:
            client.return_value.CheckMode.side_effect = change_state
            why = h.run(self.rb.q[12:], switched)
            client.return_value.ReleaseMode.assert_not_called()
        self.assertIn('10 ms', why)
        switched.assert_not_called()
        self.assertFalse(self.case.pub.sent)

    def test_acknowledged_release_rejects_first_bad_packet(self):
        h = self.make_handoff()
        switched = Mock()

        def released():
            h.release_requested = True
            self.case.svc.stop()
            h.released = True

        def overloaded(*args):
            q, kp, kd, tau, dq, ref = original(*args)
            tau[4] = 40.
            return q, kp, kd, tau, dq, ref

        h._release = released
        original = h._blend
        h._blend = overloaded
        why = h.run(self.rb.q[12:], switched)
        self.assertIn('발목 PD', why)
        self.assertFalse(h.transition_trace[-1]['sent'])
        self.assertTrue(all(abs(row[4][4]) < 40 for row in self.case.pub.sent))
        self.assertEqual(h.damp_sent, 250)
        switched.assert_called_once()

    def test_no_retry_after_ambiguous_release(self):
        h = self.make_handoff()
        switched = Mock()
        with patch(RPC) as client:
            client.return_value.CheckMode.return_value = (0, {'name':'standing'})
            client.return_value.ReleaseMode.side_effect = TimeoutError('late response')
            why = h.run(self.rb.q[12:], switched)
            client.return_value.ReleaseMode.assert_called_once()
            client.return_value.SelectMode.assert_not_called()
        self.assertIn('late response', why)
        switched.assert_called_once()
        self.assertIsNone(h.damp_sent)

    def test_late_policy_result_never_consumed(self):
        h = self.make_handoff()
        h.pending = 1.
        h.results.put((np.zeros(29), self.rb.q.copy()))
        with self.assertRaisesRegex(RuntimeError, "10 ms"):
            h._poll_policy(1.011, None, False)
        self.assertEqual(h.guard_trace[-1]["phase"], "timeout")
        self.assertEqual(h.results.qsize(), 1)
        self.assertFalse(self.case.pub.sent)

    def test_healthy_packets_unchanged_until_stop(self):
        h = self.make_handoff()
        def released():
            h.release_requested = True
            self.case.svc.stop()
            h.released = True
        h._release = released
        publish = h._publish
        def stop_on_full(*args):
            result = publish(*args)
            if getattr(h, "_full", False):
                h._interrupt()
            return result
        h._publish = stop_on_full
        self.assertEqual(h.run(self.rb.q[12:]), "Ctrl-C")
        self.assertTrue(h._full)
        self.assertEqual({x['phase'] for x in h.guard_trace}, {'prepare', 'mirror', 'blend', 'hold'})
        self.assertFalse(any(row["error"] for row in h.guard_trace))
        live = [x for x in self.case.pub.sent if x[2][0] > 0]
        np.testing.assert_allclose(live[0][1], self.pd[:, 0])
        np.testing.assert_allclose(live[-1][1], self.rb.q)
        self.assertEqual(h.damp_sent, 250)

    def test_foreign_writer_returns(self):
        h = self.make_handoff()

        def released():
            h.release_requested = True
            self.case.svc.stop()
            h.released = True

        at_switch = []
        def other():
            at_switch.append(len(self.case.pub.sent))
            self.case.svc.alive = True

        h._release = released
        self.assertIn('다른 제어기', h.run(self.rb.q[12:], other))
        self.assertEqual(at_switch, [len(self.case.pub.sent)])
        self.assertIsNone(h.damp_sent)


if __name__ == '__main__':
    unittest.main()
