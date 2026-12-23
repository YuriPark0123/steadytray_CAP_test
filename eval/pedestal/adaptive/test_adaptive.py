"""Offline contract and captured experiment checks. No network, no controllers."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np

from selector import PRESETS, ProgramError, check, inspect, selector

ROOT=Path(__file__).resolve().parent/"results"


def read(case, name="cap"):
    return json.loads((ROOT/case/(name+".json")).read_text())


def events(case, kind):
    return [e for e in read(case)["events"] if e["kind"]==kind]


def evaluate(engine, event, field='before', tried=()):
    obs=event[field]
    return inspect(engine, round(event['t']*1000), obs, {"tilt_deg": obs["tilt_deg"]}, tried, True)


class AdaptiveTests(unittest.TestCase):
    def test_live_contexts(self):
        count=0
        for case in ('wide','slim_auto','swap','carton','retry','retrycarry','no_grip'):
            states=read(case,"inputs")
            tried=[]
            engine=selector(read(case)["task"],None)
            for e in events(case,'decision'):
                ev=evaluate(engine,e,tried=tried)
                self.assertEqual(e['available'],[k for k in PRESETS if not ev.blocked(k)])
                if not e["available"]:
                    self.assertFalse(states)
                    self.assertIn("stop",e["plan"])
                    continue
                count+=1
                snapshot=states.pop(0)
                self.assertEqual(snapshot["feedback"]["depth"],e["before"])
                self.assertEqual(snapshot["feedback"]["previous"],e["previous"])
                self.assertEqual(snapshot['task'],read(case)['task'])
                self.assertEqual([i['id'] for i in snapshot['candidates']],e['available'])
                self.assertFalse(set(('gt','fixture','result','stop','success')) & snapshot.keys())
                self.assertLess(abs(e["wait_end"]-e["t"]-e["wall_s"]),.01)
                self.assertEqual(e['model'],'gpt-6.3-astra')
                key,_=check(e["plan"],engine,ev)
                if not e.get("discarded"):
                    self.assertFalse(evaluate(engine,e,'rechecked',tried).blocked(key))
                    tried.append(key)
            self.assertFalse(states)
            self.assertEqual(tried,[e['key'] for e in events(case,'grip')])
        self.assertEqual(count,8)

    def test_untrusted_output(self):
        engine=selector('test',None)
        event=events('wide','decision')[0]
        ev=evaluate(engine,event)
        for extra in ({"candidate_ids": ["narrow_wrap"]},{"candidate_ids": ["light_wrap","face_wrap"]},
                      {"parameters":{"light_wrap":{"after":"place","wrap":99}}},
                      {"parameters":{"light_wrap":{"after":"arbitrary"}}},
                      {"evidence_ids":["made-up"]}):
            with self.assertRaises(ProgramError):
                check(dict(copy.deepcopy(event["plan"]),**extra),engine,ev)

    def test_mid_inference_substitution(self):
        first,second=events('swap','decision')
        changed,=events('swap','replacement')
        self.assertLess(first['t'],changed['t'])
        self.assertLess(changed['t'],first['wait_end'])
        self.assertTrue(first["discarded"])
        self.assertNotIn("dispatch",first)
        self.assertEqual((first['before']['profile'],first['rechecked']['profile']),("round","flat"))
        self.assertEqual(second["plan"]["candidate_ids"],["face_wrap"])
        hist=np.load(ROOT/"swap/cap.npz")
        self.assertTrue(np.all(np.diff(hist['time'])>0))
        self.assertNotIn("light_wrap",hist["stage"])

    def test_no_lift_until_supported(self):
        old,new=events("retry","grip")
        self.assertFalse(old["support"][-1]["accepted"])
        self.assertEqual(old["support"][-1]["verdict"],"CROOKED")
        self.assertEqual(new["support"][-1]["verdict"],"FORMED")
        self.assertTrue(new["support"][-1]["accepted"])
        self.assertEqual(new["key"],"narrow_wrap")
        fault=events("retry","decision")[1]["previous"]
        self.assertEqual(fault["contact"],old["support"][-1])
        self.assertEqual([x["args"] for x in read('retry')["trace"] if x["fn"]=="verify_lift"],[2])
        self.assertLess(events("retry","placement")[0]["center_mm"],10)

    def test_handoff_remains_conditional(self):
        for case in ("slim_auto","retrycarry"):
            self.assertTrue(read(case)['placed'])
            self.assertGreater(events(case,'placement')[0]['center_mm']+5,15)
            self.assertFalse((ROOT/case/"transport.npz").exists())
        self.assertFalse(events("no_grip","grip"))
        for case in ("wide","swap"):
            transport=read(case,'transport')
            self.assertFalse(transport['stop'])
            self.assertLessEqual(transport['dx'],-200)
            self.assertLessEqual(transport['max_abs_y_mm'],100)
            self.assertLessEqual(abs(transport['yaw']),30)
            reviews=read(case,'monitor')
            self.assertEqual([r['ms'] for r in reviews],list(range(2650,10000,20)))
            self.assertTrue(all(r['decision']=='eligible' for r in reviews))
            self.assertGreater(min(reviews[0]['left_N'],reviews[0]['right_N']),.25)
            self.assertGreaterEqual(reviews[0]['margin_Nm'],0)


if __name__=='__main__':
    unittest.main()
