"""Offline checks of plan constraints, untrusted replies and measured handovers."""
from copy import deepcopy
import unittest
from program import InvalidProgram, compile_calls
from selector import check, selector
from test_adaptive import read, events, evaluate


class ContactPrograms(unittest.TestCase):
    def setUp(self):
        self.first,self.second = events('exchange','decision')
        self.obs = self.second['rechecked']
        self.calls = self.second['plan']['parameters']['compose']['program']

    def test_live_reselects_after_exchange(self):
        before,after = self.first,self.second
        self.assertTrue(before['discarded'])
        self.assertNotIn('dispatch',before)
        self.assertEqual(before['plan']['candidate_ids'],['light_wrap'])
        self.assertEqual(after['available'],['compose'])
        self.assertEqual(after['before']['fit_mm'],100)
        self.assertEqual(after['before']['hands'],['left','right'])
        self.assertLess(before['t'],events('exchange','replacement')[0]['t'])
        self.assertLess(events('exchange','replacement')[0]['t'],before['wait_end'])
        engine=selector(read('exchange')['task'],None,True)
        for event,model_input in zip((before,after),read('exchange','inputs'),strict=True):
            self.assertEqual(event['model'],'gpt-6.3-astra')
            self.assertAlmostEqual(event['wait_end']-event['t'],event['wall_s'],delta=.01)
            self.assertEqual(model_input['feedback']['depth'],event['before'])
            self.assertEqual(check(event['plan'],engine,evaluate(engine,event))[1],'carry_if_verified')

    def test_bounds_and_ownership(self):
        for index,call in [(0,['pad','right','-y']),(0,['pad','left','-y']),
                           (1,['pad','right','+y']),(2,['close',5,100]),
                           (2,['close',True,10]),(3,['check',0]),(3,['exec','anything']),
                           (4,['lift',float('nan')]),(5,['lift',170]),(-1,['place','desk'])]:
            proposal=deepcopy(self.calls)
            proposal[index]=call
            with self.assertRaises(InvalidProgram):
                compile_calls(proposal,self.obs)
        for changes in [dict(fit_mm=112),dict(profile='flat'),dict(tilt_deg=9),dict(stationary=False)]:
            with self.assertRaises(InvalidProgram):
                compile_calls(self.calls,dict(self.obs,**changes))

    def test_lift_and_release_order(self):
        for case in ['exchange','paired94','recovered']:
            accepted=events(case,'decision')[-1]
            spec=compile_calls(accepted['plan']['parameters']['compose']['program'],accepted['rechecked'])
            self.assertEqual(spec.pads,('left','right'))
            path=events(case,'motion')
            phases=[x['phase'] for x in path]
            grip=phases.index('grip')
            self.assertGreaterEqual(path[grip]['stable_ms'],spec.check_ms)
            expected=0
            for i,increment in enumerate(spec.lifts,grip+1):
                expected+=increment
                self.assertEqual(path[i]['expected_mm'],expected)
                self.assertGreaterEqual(path[i]['rise_mm'],max(expected-10,expected/2))
            self.assertEqual(phases[i+1:i+4],['transfer','lower','release'])
            self.assertTrue(all(e['landed'] for e in path[i+2:]))
            self.assertTrue(all(e['samples']==e['both_samples'] for e in path[grip+1:i+2]))
            self.assertLess(max(e['peak_tilt'] for e in path),10)
            self.assertLess(events(case,'placement')[0]['center_mm'],10)

    def test_alternate_programs(self):
        one=self.calls[:4]+[['lift',150],self.calls[-1]]
        self.assertEqual(compile_calls(one,self.obs).lifts,(150,))
        three=self.calls[:4]+[['lift',20],['lift',50],['lift',80],self.calls[-1]]
        self.assertEqual(compile_calls(three,self.obs).lifts,(20,50,80))
        custom=[['wrap','right',60,680,480],['place','center']]
        self.assertEqual(compile_calls(custom,self.first['before']).wrap,(.68,.48,60))
        with self.assertRaises(InvalidProgram):
            compile_calls(custom,self.obs)

    def test_stop_and_invalid_reply(self):
        stop,=events('limit112','decision')
        self.assertEqual(stop['available'],['compose'])
        self.assertEqual(stop['model'],'gpt-6.3-astra')
        self.assertIn('stop',stop['plan'])
        self.assertNotIn('dispatch',stop)
        self.assertFalse(events('limit112','motion'))
        bad,retry=events('recovered','decision')
        self.assertIn('rejected',bad)
        self.assertNotIn('dispatch',bad)
        self.assertEqual(retry['previous']['outcome'],bad['rejected'])
        self.assertLess(bad['wait_end'],retry['t'])

    def test_conditional_carry(self):
        self.assertFalse(read('paired94')['carry_requested'])
        for case in ['exchange','recovered']:
            self.assertLessEqual(events(case,'aligned')[0]['center_mm']+5,15)
            result=read(case,'transport')
            self.assertFalse(result['stop'])
            self.assertLess(result['dx'],-500)
            self.assertLess(result['bottle'],10)
            reviews=read(case,'monitor')
            self.assertEqual(len(reviews),368)
            self.assertTrue(all(e['decision']=='eligible' for e in reviews))


if __name__=='__main__':
    unittest.main()
