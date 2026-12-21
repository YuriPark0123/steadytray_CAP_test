"""No SDK, no network. Compile the same diagnostic-only library as check_desk.sh."""
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path
import numpy as np
import mujoco as mj
from .verify import ROOT, run, verify_field
from .load_check import concurrent_check, inputs
from ..observe import check_abi
from ..check_handoff import check


class DeskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT / 'reference.npz', allow_pickle=False) as z:
            cls.x, cls.mm = z['inputs'], float(z['mm'])
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = Path(tmp.name)/'bench.so'
        folder = Path(mj.__file__).parent
        subprocess.run(['g++', '-O3', '-Wall', '-Wextra', '-Werror', '-std=c++17', '-pthread',
                        '-DDESK_REPLAY', '-fPIC', '-shared', str(ROOT.parent/'shadow.cpp'),
                        '-I'+str(folder/'include'), *map(str,folder.glob('libmujoco.so.*')),
                        '-Wl,-rpath,'+str(folder), '-o', str(cls.lib)], check=True)

    def test_native_version_before_pointers(self):
        lib = Mock()
        lib.observer_mj_version.return_value = 0
        with self.assertRaisesRegex(ValueError, 'ABI mismatch'):
            check_abi(lib, replay=True)
        with self.assertRaisesRegex(ValueError, 'outdated'):
            check_abi(object(), replay=True)
        lib.observer_mj_version.return_value = mj.mj_version()
        del lib.replay_desk
        with self.assertRaisesRegex(ValueError, 'offline replay'):
            check_abi(lib, replay=True)
        with patch.object(mj, '__version__', '4.1.0'):
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                check_abi(lib, replay=False)

    def test_reject_changed_veto_time_or_value(self):
        field = ROOT.parents[1] / 'logs/1221_195216'
        before = check(field/'steady_preflight.npz', library=self.lib)
        old = check(field/'steady_transition.npz', library=self.lib)
        verify_field(before, old)
        with self.assertRaises(RuntimeError):
            verify_field(before, dict(old, time_s=1.2))
        old['metrics'][7] += .001
        with self.assertRaises(AssertionError):
            verify_field(before, old)

    def test_policy_history_and_unknown_weights(self):
        source = ROOT.parents[1] / 'logs/1221_195216/steady_preflight.npz'
        with np.load(source, allow_pickle=False) as f:
            enc, obs, target = inputs(f)
            self.assertEqual((enc.shape, obs.shape, target.shape), ((32,1,103), (1,480), (29,)))
            np.testing.assert_array_equal(enc[-1,0,-7:], f['object_obs'][-1].astype(np.float32))
            with self.assertRaises(ValueError):
                inputs({'frame': f['frame'][::-1]})
        with patch.dict('os.environ', DESK_POLICY=str(source)):
            self.assertEqual(concurrent_check(source, self.lib)['load_status'], 'policy_hash_mismatch')

    def test_matches_simulation(self):
        t = run(self.lib, self.x, self.mm, False)
        self.assertLess(t[:,2].max(), 1e-5)
        self.assertGreater(len(t), 3000)

    def test_reject_altered_reference(self):
        x = self.x.copy()
        x[0,181] += .01
        with self.assertRaisesRegex(ValueError, 'torque mismatch'):
            run(self.lib, x, self.mm, False)

    def test_reject_nonfinite_and_bad_quaternion(self):
        for idx,value in [(0,np.nan), (29,np.inf), (58,1e6), (87,0), (91,np.nan), (210,2.)]:
            with self.subTest(idx=idx):
                x = self.x.copy()
                x[0,idx] = value
                with self.assertRaisesRegex(ValueError, 'code 5[12]'):
                    run(self.lib, x, self.mm, False)

    def test_never_consume_late_policy_or_restart(self):
        x = self.x.copy()
        start = np.flatnonzero(x[:,210])[0]
        x[start:,123:152] = 5000.
        x[start+1:,210] = 0.
        np.testing.assert_allclose(run(self.lib,x,self.mm,False)[:,2], 0., atol=1e-5)

    def test_partial_landing_is_not_success(self):
        with self.assertRaisesRegex(ValueError, 'code 55'):
            run(self.lib,self.x[:-1],self.mm,False)

    def test_hardware_trace_remains_rejected(self):
        source = ROOT.parents[1] / 'logs/1221_195216/steady_transition.npz'
        result = check(source, library=self.lib)
        self.assertFalse(result['authorized'])
        self.assertEqual(result['accepted_prefix'], 40)
        self.assertIn('발목 WBC',result['stop'])

    def test_single_pass_matches_two_independent_projections(self):
        from ..guard import Guard, Refused
        from ..observe import Observer
        for fname in ('steady_preflight.npz', 'steady_transition.npz'):
            with self.subTest(file=fname):
                source = ROOT.parents[1] / 'logs/1221_195216' / fname
                g = Guard(library=self.lib)
                self.addCleanup(g.close)
                original = Observer(True, .65, False, library=self.lib)
                reserve = Observer(True, .65, True, library=self.lib)
                self.addCleanup(original.close)
                self.addCleanup(reserve.close)
                with np.load(source, allow_pickle=False) as f:
                    packets = f['command'] if 'command' in f else f['standing_pd']
                    rows = [f[key] for key in ('q','dq','tau_est','quat','gyro','time')]
                last = None
                for i,(q,dq,tau,quat,gyro,t) in enumerate(zip(*rows)):
                    sample = (q,dq,quat,gyro,None,tau,t)
                    pd = packets[i][:,:5]
                    x = np.concatenate((q,dq,tau,quat,gyro))
                    dt = .002 if last is None else t-last
                    last = t
                    projections = []
                    for ref in (original, reserve):
                        code, y = ref.step(x, dt, pd)
                        self.assertEqual(code, 0)
                        projections.append(abs(y[[16,22]]).max())
                    if not i:
                        origin = y[10:12].copy()
                    refusal = projections[0]>=18 or projections[1]>=18-1e-6
                    if refusal:
                        with self.assertRaisesRegex(Refused, '발목 WBC'):
                            g.check(sample, pd, t, 0., 0.)
                    else:
                        g.check(sample, pd, t, 0., 0.)
                    np.testing.assert_allclose(g.metrics[5:10],
                        [*(y[10:12]-origin), *projections, min(y[:2])], rtol=0, atol=1e-9)
                    if refusal:
                        break
                self.assertEqual(i, 40 if fname=='steady_transition.npz' else 31)

    def test_reject_invalid_proposal_and_mutated_duplicate(self):
        from ..guard import Guard, Refused
        path = ROOT.parents[1] / 'logs/1221_195216/steady_preflight.npz'
        with np.load(path, allow_pickle=False) as f:
            pd = f['standing_pd'][0].copy()
            q,dq,tau,quat,gyro = [f[key][0] for key in ('q','dq','tau_est','quat','gyro')]
        sample = (q,dq,quat,gyro,None,tau,1.)
        for column, bad in enumerate([np.nan, np.inf, -1., -1., np.inf]):
            guard = Guard(library=self.lib)
            self.addCleanup(guard.close)
            proposal = pd.copy()
            proposal[14,column] = bad
            with self.assertRaises(Refused):
                guard.check(sample, proposal, 1., 0., 0.)
            with self.assertRaises(Refused):
                guard.check(sample, pd, 1., 0., 0.)
        guard = Guard(library=self.lib)
        self.addCleanup(guard.close)
        guard.check(sample, pd, 1., 0., 0.)
        q[0] += .001
        with self.assertRaisesRegex(Refused, '같은 시각'):
            guard.check(sample, pd, 1.001, 0., 0.)
