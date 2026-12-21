"""No SDK, no network. Compile the same diagnostic-only library as check_desk.sh."""
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
import mujoco as mj
from .verify import ROOT, run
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
