"""Faults injected into selector evidence, independent of the MuJoCo score."""
import unittest
from fault_sweep import sample, sweep
from resilience import Supervisor


class ReviewTests(unittest.TestCase):
    def test_matrix(self):
        rows = list(sweep())
        self.assertEqual(len(rows), 21)
        for row in rows:
            self.assertTrue(row['passed'], row)
        self.assertEqual(sum(row['new_accepted'] for row in rows), 11)

    def test_one_shot_and_no_same_frame_approval(self):
        g = Supervisor()
        sample(g, 0)
        self.assertFalse(g.accept(g.propose()))
        old = g.propose()
        sample(g, 20)
        self.assertTrue(g.accept(old))
        self.assertFalse(g.accept(old))

    def test_late_and_wrong_owner(self):
        for ms, tags in [(201,{}),(20,{'goal':1}),(20,{'owner':1}),(20,{'active':False})]:
            g = Supervisor()
            sample(g,0)
            proposal = g.propose()
            sample(g,ms,**tags)
            self.assertFalse(g.accept(proposal))

    def test_delayed_decisions_during_transient(self):
        for lag in range(20,421,20):
            for fault_time in range(20,lag+1,20):
                g = Supervisor()
                sample(g,0)
                proposal = g.propose()
                for t in range(20,lag+1,20):
                    sample(g,t,patch={"route_valid": False} if t==fault_time else {})
                self.assertFalse(g.accept(proposal), (lag,fault_time))

    def test_missing_repeated_and_future(self):
        for invalid in (0, -1, 50):
            g = Supervisor()
            sample(g,0)
            self.assertEqual(sample(g,20,capture=invalid).status, "preserve_support")
            self.assertEqual(sample(g,40).status, "confirming")
            self.assertEqual(sample(g,60).status, "confirming")
            self.assertEqual(sample(g,80).status, "reselect")
        with self.assertRaises(ValueError):
            sample(g,80)

    def test_untyped_or_stale_center(self):
        for bad in ({"value": 8, "error": 2}, {"value": 8, "unit": "mm"},
                    {"value": 8, "unit": "cm", "error": 2},
                    {"value": float("nan"), "unit":"mm", "error":2},
                    {"value": 3, "unit":"mm", "error":-1}):
            g = Supervisor()
            state = dict(bad, step=0, valid_until=300)
            self.assertFalse(sample(g,0,patch={'center_error':state}).candidate in g.latest.options)
        g = Supervisor()
        sample(g,0,patch={"route_valid":False})
        for t in (20,40,60,80):
            state = dict(value=4,error=1,unit="mm",step=20,valid_until=300)
            self.assertNotIn("steadytray",sample(g,t,patch={"center_error":state}).options)

    def test_bounded_replans(self):
        g = Supervisor()
        for i in range(3):
            sample(g,i*100,patch={"swept_path_clear":False})
            for delta in (20,40,60):
                review=sample(g,i*100+delta)
            self.assertEqual(review.status,"reselect" if i<2 else "review_required")

    def test_lost_support_cannot_switch_to_unloaded_skill(self):
        g = Supervisor()
        sample(g,0,patch={"right_supported":False})
        for key in ("direct", "align_empty", "pick_bottle", "steadytray"):
            self.assertEqual(sample(g,g.now+20,key,False).options, ('observe',))
            self.assertIsNone(g.propose())

    def test_direct_is_not_a_bypass(self):
        for key, clear, allowed in [('align_empty',False,False),('align_empty',True,True),
                                     ('pick_bottle',True,False),('observe',True,True)]:
            g=Supervisor()
            state=dict(target_localized=True, swept_path_clear=True, balance_ok=True)
            sample(g,0,'direct',False,state)
            ticket=g.propose()
            sample(g,20,'direct',False,dict(state,swept_path_clear=clear))
            self.assertEqual(g.accept(ticket,subcall=key),allowed)

    def test_combined_scope(self):
        for delay in (None, True, -2, 4, 8, 10, 12, 14, 16, 20, 24):
            for support in (None, False, True):
                g = Supervisor(combined=True)
                frame = sample(g,0,patch=dict(policy_delay_ms=delay, combined_support_verified=support))
                self.assertEqual("steadytray" in frame.options,
                                 support is True and delay in (4, 8, 12, 14))

    def test_transient_in_direct_subcall(self):
        g = Supervisor()
        state = dict(target_localized=True, swept_path_clear=True, balance_ok=True)
        sample(g,0,'direct',False,state)
        ticket = g.propose()
        sample(g,20,'direct',False,dict(state,swept_path_clear=False))
        sample(g,40,'direct',False,state)
        self.assertFalse(g.accept(ticket,subcall="align_empty"))

    def test_cannot_invent_recenter(self):
        g=Supervisor()
        self.assertNotIn("recenter", sample(g,0,"recenter",False).options)


if __name__ == "__main__":
    unittest.main()
