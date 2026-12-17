"""Receiver conditions, signed model corrections, time and action validation."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import numpy as np

from api import TaskFailure
import bridge_contract as b
from policy_orchestrator import CATALOG, calls, compile_plan

RULES = '''ensure("aligned","align_to_tray")
ensure("bilateral","grasp_handles")
ensure("settled","hold_still")
handoff_to("steadytray","blend_arms")'''
PROGRAM = '''goal("carried")
use_policy("cap")
pick_can()
place_can("center")
''' + RULES + '''
use_policy("steadytray")
lift_tray()
back_away()
stop()
'''
MEASURED = RULES.replace('"align_to_tray"', '"adjust_stance",-33.3,-59.2')


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.plan = compile_plan(PROGRAM)
        self.bridge = self.plan['bridge']
        self.contract = self.bridge['contract']
        self.meta = dict(orchestration=self.plan, backend="astra", model="test", instruction="운반")
        self.api = NS(robot=NS(d=NS(time=0.)), _log=Mock(), holding=False, held={},
                      adjust_stance=Mock(), align_to_tray=Mock(), grasp_handles=Mock(), check_handoff=Mock())

    def parse(self, code, satisfied=()):
        return b.parse_block(calls(code), "cap","steadytray",CATALOG,satisfied,measured=True)

    def state(self, n):
        return dict(predicates=dict(aligned=n>=1,bilateral=n>=2,settled=n>=3),
                    invariants={k:True for k in self.contract['invariants']},
                    contacts=[6,6] if n>=2 else [0,0], xy_error_mm=[-33,-59], yaw_deg=0.)

    def test_backchain(self):
        self.assertEqual(self.plan['stages'][0]['commands'][-1]['name'],'prepare_for')
        self.assertEqual(self.bridge['receiver'],'steadytray')
        self.assertEqual(self.bridge['rules'][0],['aligned','align_to_tray'])

    def test_incomplete_wrong_transition_or_injection(self):
        for block in ('\n'.join(RULES.splitlines()[1:]),RULES.replace('blend_arms','direct'),
                      RULES.replace('bilateral','aligned'),RULES.replace('grasp_handles','lift_tray'),
                      RULES.replace('hold_still','start_policy'),MEASURED,
                      RULES.replace('steadytray','cap'), RULES+'\nstop()'):
            with self.assertRaises(ValueError):
                compile_plan(PROGRAM.replace(RULES,block))

    def test_signed_literals_have_limits(self):
        self.assertEqual(self.parse(MEASURED)[0][2:],[-33.3,-59.2])
        for bad in ('True','1e400','-100','-abs(1)','2-1','--3','-True','__import__("os")'):
            with self.assertRaises(ValueError):
                self.parse(MEASURED.replace('-33.3',bad))

    def test_omit_only_satisfied(self):
        short = '\n'.join(RULES.splitlines()[1:])
        self.assertEqual(len(self.parse(short,['aligned'])),2)
        with self.assertRaises(ValueError):
            self.parse(short)

    @patch('bridge_contract.stationary_window')
    @patch('bridge_contract.observe')
    def test_preplanned_skips_satisfied(self, obs, window):
        obs.side_effect=[self.state(i) for i in (1,2,3)]
        b.prepare(self.api,self.meta,CATALOG,'preplanned',None)
        self.api.align_to_tray.assert_not_called()
        self.api.grasp_handles.assert_called_once()
        window.assert_called_once()

    @patch('bridge_contract.observe')
    def test_no_progress_no_retry(self, obs):
        obs.return_value=self.state(0)
        with self.assertRaisesRegex(TaskFailure,'failed to establish'):
            b.prepare(self.api,self.meta,CATALOG,'preplanned',None)
        self.api.align_to_tray.assert_called_once()
        self.api.grasp_handles.assert_not_called()

    @patch('astra_llm.generate',return_value=dict(text=MEASURED,prompt='test'))
    @patch('bridge_contract.observe')
    def test_stale_delta_after_model_response(self, obs, model):
        obs.side_effect=[self.state(0),dict(self.state(0),xy_error_mm=[33,59])]
        with self.assertRaisesRegex(TaskFailure,'ineffective'):
            b.prepare(self.api,self.meta,CATALOG,'contract',None)
        self.api.adjust_stance.assert_not_called()

    @patch('bridge_contract.observe')
    def test_no_change_when_gripped(self, obs):
        obs.return_value=dict(self.state(0),contacts=[0,1])
        with self.assertRaisesRegex(TaskFailure,'occupied'):
            b.prepare(self.api,self.meta,CATALOG,'preplanned',None)
        self.api.align_to_tray.assert_not_called()

    @patch('bridge_contract.observe')
    def test_reverify_before_release(self, obs):
        self.api._stationary_until=.02
        obs.return_value=self.state(1)
        with self.assertRaisesRegex(TaskFailure,'not ready'):
            b.verify(self.api,self.bridge)
        self.api.check_handoff.assert_not_called()

    def test_unstable_window(self):
        r=self.api.robot
        r.step=Mock()
        r.vadr=np.arange(29)
        r.d.qvel=np.ones(29)
        with self.assertRaisesRegex(TaskFailure,'stable joint window'):
            b.stationary_window(self.api,self.bridge)
        self.assertEqual(r.step.call_count,30)


if __name__ == "__main__":
    unittest.main()
