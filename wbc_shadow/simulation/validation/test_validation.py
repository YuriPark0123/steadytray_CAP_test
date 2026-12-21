"""Replay calibration, input age and diagnostic validity checks."""
import sys,unittest,tempfile,io,json
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parents[1])]
from trace_inputs import trace_inputs,FIELD,CAPTURES,N
from observe import record,replay,complete_stream

class Checks(unittest.TestCase):
    def test_age_and_selection(self):
        for key,name in CAPTURES.items():
            with np.load(FIELD/f'shadow_20261221_{name}.npz') as f:
                t=f['time'][f['reject']==0]-f['time'][0]
            age=trace_inputs(key)[:,0]
            grid=np.arange(N)*.002
            j=np.searchsorted(t,grid,side='right')-1
            np.testing.assert_allclose(age,grid-t[j])
            self.assertTrue((t[j]<=grid).all() and (t[j+1]>grid).all())
            self.assertEqual(age.max()>.004,key=='221146')
        for key,offset in [('224741',-1.),('unknown',0.),('224741',1.2)]:
            with self.assertRaises(ValueError):
                trace_inputs(key,offset)

    def test_recording_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder,redirect_stdout(io.StringIO()):
            for key,name in CAPTURES.items():
                path=FIELD/f'shadow_20261221_{name}.npz'
                out=Path(folder)/(key+'.npz')
                gain=.65 if key=='224741' else 0.
                info=record(replay(path),out,False,gain)
                self.assertFalse(info['authorized'])
                self.assertEqual(complete_stream(info,10),key=='222043')
                with np.load(path) as raw,np.load(out) as check:
                    np.testing.assert_equal(raw['status'],check['status'])
                    np.testing.assert_allclose(raw['projection'],check['projection'],atol=1.e-8)
                    self.assertEqual(json.loads(str(check['summary']))['reader'],'offline')
                    if key=='224741':
                        self.assertEqual(info['missed_ticks'],563)
                        self.assertEqual(info['same_tick_samples'],365)

if __name__=='__main__': unittest.main()
