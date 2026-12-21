"""Offline lock/release tests. No DDS or physical ports."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import bottle_to_tray as B


BUSY = "Failed to open Modbus context: Unable to acquire exclusive lock on serial port"


def client(side):
    return SimpleNamespace(
        get_device_info=AsyncMock(return_value=SimpleNamespace(hand_type=side)),
        get_finger_positions=AsyncMock(return_value=[0] * 6),
        set_finger_unit_mode=AsyncMock(),
    )


class HandPortsTest(unittest.TestCase):
    def setUp(self):
        # Some isolated test runners block the event loop's socketpair wakeup.
        # Let the mock I/O thread also wake on a timer, without touching serial devices.
        make_loop = B.asyncio.new_event_loop
        def mock_io_loop():
            loop = make_loop()
            def tick():
                loop.call_later(.02, tick)
            tick()
            return loop
        self.enterContext(patch.object(B.asyncio, 'new_event_loop', mock_io_loop))
        self.lib = Mock(modbus_open=AsyncMock())
        self.enterContext(patch.dict(sys.modules, bc_stark_sdk=SimpleNamespace(main_mod=self.lib)))
        self.sleep = self.enterContext(patch.object(B.asyncio, 'sleep', new_callable=AsyncMock))
        self.enterContext(patch.object(B, 'HAND_PORT', {'right': ('/fake/right', 127), 'left': ('/fake/left', 126)}))

    def test_short_lock(self):
        self.lib.modbus_open.side_effect = [RuntimeError(BUSY), client('right'), client('left')]
        hands = B.Hands(True)
        self.sleep.assert_awaited_once_with(.5)
        self.assertEqual(list(hands.dev), ['right', 'left'])
        hands.stop()
        hands.stop()
        self.assertEqual(self.lib.modbus_close.call_count, 2)
        self.assertTrue(hands.loop.is_closed())

    def test_left_stays_locked_release_right(self):
        right = client('right')
        self.lib.modbus_open.side_effect = [right] + [RuntimeError(BUSY)] * 7
        with patch.object(B, 'port_owner', return_value='점유 PID 333'):
            with self.assertRaisesRegex(B.Abort, 'left.*PID 333'):
                B.Hands(True)
        self.assertEqual(self.sleep.await_count, 6)
        self.lib.modbus_close.assert_called_once_with(right)

    def test_other_error_no_lock_retry(self):
        self.lib.modbus_open.side_effect = RuntimeError("no serial device")
        with self.assertRaisesRegex(B.Abort, "right.*no serial device"):
            B.Hands(True)
        self.sleep.assert_not_awaited()
        self.lib.modbus_close.assert_not_called()

    def test_unit_mode_failure_releases_port(self):
        right = client('right')
        right.set_finger_unit_mode.side_effect = RuntimeError('mode error')
        self.lib.modbus_open.return_value = right
        self.lib.modbus_close = AsyncMock()
        with self.assertRaisesRegex(B.Abort, 'mode error'):
            B.Hands(True)
        self.lib.modbus_close.assert_awaited_once_with(right)

    def test_duplicate_before_task_start_and_reacquire(self):
        with tempfile.TemporaryDirectory() as root, patch.object(B, 'HERE', root):
            with B.live_session(), patch.object(B, 'Task') as task, patch.object(sys, 'argv', ['test']):
                with self.assertRaises(SystemExit) as ex:
                    B.main()
                self.assertEqual(ex.exception.code, 2)
                task.assert_not_called()
            with B.live_session():
                with open(os.path.join(root, 'logs', '.live.lock')) as f:
                    self.assertEqual(f.read(), str(os.getpid()))
