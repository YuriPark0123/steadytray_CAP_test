"""Field controller tests. All SDK endpoints, RPC and clocks are replaced."""
from pathlib import Path
from types import SimpleNamespace as NS
import time
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from ..field import Controller, Stationary, Refused
from ..guard import Guard
import steady_handoff as st

ROOT = Path(__file__).resolve().parent
LOG = ROOT.parents[1]/'logs/1221_195216'


def policy():
    with np.load(ROOT.parent/'config.npz', allow_pickle=False) as z:
        joints = z['joints'].tolist()
    kp = [40.2,99.1,40.2,99.1,28.5,28.5]*2 + [40.2,28.5,28.5] + ([14.3]*5+[16.8]*2)*2
    kd = [2.56,6.31,2.56,6.31,1.81,1.81]*2 + [2.56,1.81,1.81] + ([.907]*5+[1.07]*2)*2
    return NS(cfg=NS(control_dt=.02),training_gravity=NS(joints=joints),obj_dim=7,
              kps=np.array(kp),kds=np.array(kd),pitch_limits=(-.52,.52),
              action_of=lambda q:q,soft=(np.full(29,-4.),np.full(29,4.)))


def logged(f,i,now):
    return tuple(f[k][i] for k in ('q','dq','quat','gyro'))+(None,f['tau_est'][i],now)


def simulated(a,now):
    return a[:29],a[29:58],a[87:91],a[91:94],None,a[58:87],now


def initial_pd(x):
    return np.column_stack((x[:29],x[29:58],np.ones((29,2)),x[181:210],np.ones(29)))


class FieldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(LOG/'steady_preflight.npz',allow_pickle=False) as z:
            cls.f = dict(z)
        with np.load(ROOT/'reference.npz',allow_pickle=False) as z:
            cls.x = z['inputs']

    def make(self):
        c = Controller()
        self.addCleanup(c.close)
        return c

    def test_first_packet_all_real_samples(self):
        for i,p in enumerate(self.f['standing_pd']):
            g = self.make()
            out = g.propose(logged(self.f,i,0.),p,self.f['target'][i],np.zeros(29),0.)
            np.testing.assert_allclose(out,p[:,:5],atol=1.e-8,rtol=0)
            g.close()

    def test_latched_refusals(self):
        p = self.f['standing_pd'][0]
        for failure in ('bad_state','stale','mode','overload','jump','nonfinite'):
            g = self.make()
            sample = list(logged(self.f,0,0.))
            pd = p.copy()
            target = sample[0].copy()
            if failure=='bad_state': sample[2] = np.zeros(4)
            if failure=='stale': sample[-1] = -.005
            if failure=='mode': pd[4,5] = 0
            if failure=='overload':
                sample[5] = sample[5].copy()
                sample[5][10] = 18.
            if failure=='jump': pd[2,4] += 20.
            if failure=='nonfinite': target[0] = np.nan
            with self.subTest(failure), self.assertRaises(Refused):
                g.propose(sample,pd,target,np.zeros(29),0.)
            with self.assertRaises(Refused):
                g.propose(logged(self.f,0,0.),p,sample[0],np.zeros(29),0.)

    def test_gate_rejects_missing_policy_history(self):
        c = self.make()
        p = initial_pd(self.x[0])
        for k,a in enumerate(self.x[:1301]):
            c.propose(simulated(a,k*.002),p,a[:29],np.zeros(29),k*.002,frame=False)
        self.assertEqual(c.trip,11)
        self.assertEqual(c.diag[5],1300)

    def test_wrong_gains(self):
        p = policy()
        p.kps[4] += .1
        with self.assertRaises(Refused):
            Stationary(p,lambda:None)

    def session(self):
        p = policy()
        s = Stationary(p,lambda:None)
        self.addCleanup(s.close)
        guard = Guard(field=True)
        self.addCleanup(guard.close)
        rb = NS(fault=None,field_fault=None,field_machine=5,remote=None,select_count=0)
        h = st.Handoff(rb,None,None,p,from_grasp=True,guard=guard,field=s)
        h.released = h.release_requested = True
        h.svc = NS(snapshot=lambda:(None,-1.,-1.,5,0))
        h.tags = NS(latest=lambda:(np.ones(7),0.))
        h.msg = NS(motor_cmd=[NS() for _ in range(29)],reserve=[0])
        h._crc = NS(Crc=lambda m:1234)
        h.pub = NS(Write=Mock(return_value=True))
        return s,h

    def test_first_command_preflight_does_not_consume_lift(self):
        s,h = self.session()
        h.target = self.f['target'][-1]
        position = self.f['standing_pd'][-1]
        s.grip_time = time.monotonic()
        h.rb = NS(fault=None,field_fault=None,field_machine=5,
                  st_sample=logged(self.f,-1,s.grip_time))
        with patch('wbc_shadow.field.time', NS(monotonic=lambda:s.grip_time)):
            s.preflight(h,position)
            self.assertEqual(s.ctrl.tick,0)
            h.rb.field_machine = 2
            with self.assertRaises(Refused):
                s.preflight(h,position)
        h.pub.Write.assert_not_called()

    def test_foreign_mark_and_malformed_service_are_not_ignored(self):
        for mark,crc in [(st.MARK,123), (0,124)]:
            capture = st.ServiceCapture.__new__(st.ServiceCapture)
            capture.lock = threading.Lock()
            capture.strict = True
            capture.crc = NS(Crc=lambda m:123)
            capture._on(NS(reserve=[mark],crc=crc,mode_machine=5,mode_pr=0))
            self.assertTrue(capture.invalid_source)
            self.assertGreater(capture.t_any,0.)

    def test_writer_reappears_during_serialization(self):
        s,h = self.session()
        h.field_deadline = time.monotonic()+1.
        def crc(msg):
            h.svc.snapshot = lambda:(None,0.,time.monotonic(),5,0)
            return 1234
        h._crc.Crc = crc
        z = np.zeros(29)
        self.assertFalse(h._publish(z,z,z,z))
        h.pub.Write.assert_not_called()

    def test_no_writer_if_unconfirmed_or_foreign(self):
        s,h = self.session()
        h.released = False
        with self.assertRaises(Refused):
            s.run(h,None)
        h.released = True
        h.svc.snapshot = lambda:(None,0.,time.monotonic(),5,0)
        with self.assertRaises(Refused):
            s.run(h,None)
        h.pub.Write.assert_not_called()

    def test_stale_at_crc_or_lost_grip(self):
        s,h = self.session()
        h.field_deadline = time.monotonic()-1.
        z = np.zeros(29)
        self.assertFalse(h._publish(z,z,z,z))
        h.pub.Write.assert_not_called()
        s.grip_time = time.monotonic()
        s.grip_error = 'grip lost'
        with self.assertRaises(Refused):
            s.sensors(h)

    def test_timeout_latches_return(self):
        s,h = self.session()
        s.grip_time = time.monotonic()
        h.pending, h.next_policy = s.grip_time-.011, s.grip_time+.01
        self.assertEqual(s.poll(h,None,s.grip_time), (13,False))
        h.pending = None
        self.assertEqual(s.poll(h,None,s.grip_time), (13,False))

    def test_real_publisher_adapter_with_mock_transport(self):
        # Drive the exact field loop from synthetic measurements. Stored policy
        # efforts emulate the worker, never feed the expected WBC command back.
        s,h = self.session()
        hold = initial_pd(self.x[0])
        self.x = np.vstack((self.x, self.x[[-1]*10]))
        h._arm_gravity = lambda q:np.zeros(29)
        clock = NS(ns=1_000_000_000)
        clock.monotonic_ns = lambda:clock.ns
        clock.monotonic = lambda:clock.ns*1.e-9
        h.tags.latest = lambda:(np.ones(7),.061 if s.ctrl.tick==1514 else .002)
        h.action = np.zeros(29)
        h.next_policy = 1.
        h.target = self.x[0,:29].copy()
        def wait(due):
            clock.ns = due
            k = s.ctrl.tick
            if k == len(self.x):
                h.stop_reason = 'operator'
                return 0
            h.rb.st_sample = simulated(self.x[k],clock.monotonic())
            s.grip_time = clock.monotonic()
            return 0
        def infer(now, prev, enabled):
            self.assertFalse(enabled)
            self.assertLess(s.ctrl.tick,1514)
            if h.pending is not None:
                a = self.x[s.ctrl.tick]
                h.target = a[:29].copy()
                h.pending = None
            if now >= h.next_policy:
                h.pending = now
                h.next_policy += .02
        def write(msg):
            a = self.x[s.ctrl.tick-1]
            self.assertEqual(msg.crc,1234)
            for i in (4,10):
                m = msg.motor_cmd[i]
                u = m.kp*(m.q-a[i])+m.kd*(m.dq-a[i+29])+m.tau
                self.assertLess(abs(u),18.)
            return True
        s.wait, h._poll_policy, h.pub.Write = wait, infer, write
        with patch('steady_handoff.time',clock), patch('wbc_shadow.field.time',clock):
            self.assertEqual(s.run(h,hold),'operator')
        self.assertEqual(s.count,len(self.x))
        self.assertTrue(np.all(s.trace[:s.count,17]==1))
        self.assertEqual(s.ctrl.trip,8)
        self.assertEqual(s.ctrl.diag[5],1514)
        self.assertEqual(s.ctrl.diag[8],1.)
        self.assertGreater(s.trace[1300,7],4)


if __name__ == '__main__':
    unittest.main()
