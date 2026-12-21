"""Hand-release checks using simulated devices only."""
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import open_hands as app


class OpenHandsTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(app.tray, "HERE", temp))
        self.enterContext(patch.object(app.tray, "Robot", side_effect=AssertionError("unexpected robot")))
        self.factory = self.enterContext(patch.object(app.tray, "Hands"))
        self.hands = self.factory.return_value
        self.hands.get.side_effect = lambda s: np.array([400, 998 if s == "left" else 317, 700, 710, 600, 500])
        self.hands.status.side_effect = lambda s: (np.array([0, 998 if s == "left" else 317, 0, 0, 0, 0]),
                                                   np.zeros(6), ["Idle"] * 6)
        self.enterContext(patch.object(app, "time", Mock(monotonic=Mock(side_effect=[0., .1, 6.]))))

    def test_only_flexion_is_opened(self):
        self.assertEqual(app.main(["--supported"]), 0)
        self.assertEqual(self.hands.set.call_count, 2)
        for command, side, rotation in zip(self.hands.set.call_args_list, app.SIDES, (317, 998)):
            self.assertEqual(command.args[0], side)
            np.testing.assert_array_equal(command.args[1], [0, rotation, 0, 0, 0, 0])
        self.assertEqual(self.hands.status.call_count, 4)
        self.hands.stop.assert_called_once()

    def test_missing_flag_or_existing_controller_opens_no_ports(self):
        self.assertEqual(app.main([]), 2)
        with app.tray.live_session():
            self.assertEqual(app.main(["--supported"]), 2)
        self.factory.assert_not_called()

    def test_bad_second_reading_prevents_both_commands(self):
        self.hands.get.side_effect = [np.zeros(6), np.full(6, np.nan)]
        self.assertEqual(app.main(["--supported"]), 2)
        self.hands.set.assert_not_called()
        self.hands.stop.assert_called_once()

    def test_blocked_finger_never_gets_another_command(self):
        self.hands.status.side_effect = lambda s: (np.full(6, 350), np.zeros(6), ["Stall"] * 6)
        self.assertEqual(app.main(["--supported"]), 2)
        self.assertEqual(self.hands.set.call_count, 2)
        self.hands.stop.assert_called_once()

    def test_interrupt_releases_ports(self):
        self.hands.status.side_effect = KeyboardInterrupt
        self.assertEqual(app.main(["--supported"]), 130)
        self.hands.stop.assert_called_once()
