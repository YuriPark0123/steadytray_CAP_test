"""Offline SteadyTray handoff sequence: fake DDS, fake locomotion service, stub policy. No robot."""
import signal
import struct
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import steady_handoff as H


class FakePub:
    def __init__(self, *a):
        self.sent = []

    def Init(self):
        pass

    def Write(self, m):
        self.sent.append((time.monotonic(), np.array([c.q for c in m.motor_cmd[:29]]),
                          np.array([c.kp for c in m.motor_cmd[:29]]), np.array([c.kd for c in m.motor_cmd[:29]]),
                          np.array([c.tau for c in m.motor_cmd[:29]]), int(m.reserve[0]), m.mode_machine))


class FakeService:
    """Unitree locomotion output: standing command, fresh until `stop()`."""
    def __init__(self):
        self.cmd = np.zeros((29, 6))
        self.cmd[:, 0] = np.linspace(-.2, .2, 29)            # q
        self.cmd[:12, 2] = 150.; self.cmd[12:, 2] = 60.       # kp
        self.cmd[:, 3] = 2.                                  # kd
        self.cmd[15:, 4] = .5                                # tau (arm gravity)
        self.alive = True
        self.t_stop = None

    def stop(self):
        self.alive = False; self.t_stop = time.monotonic()

    def snapshot(self):
        now = time.monotonic()
        t = now if self.alive else self.t_stop
        return self.cmd.copy(), t, t, 5, 0


class StubPolicy:
    def __init__(self, offset=.05):
        self.cfg = SimpleNamespace(control_dt=.02, vel_x_cmd=[-.3, .5], vel_y_cmd=[-.4, .4], yaw_cmd=[-.4, .4])
        self.obj_dim = None
        self.kps = np.full(29, 20.); self.kds = np.full(29, 1.)
        self.scale = np.full(29, .5)
        self.soft = (np.full(29, -3.), np.full(29, 3.))
        self.pitch_limits = (-.52, .52)
        self.offset = offset
        self.training_gravity = lambda q: np.zeros(29)
        self.prev = []
        self.default0 = np.zeros(29)
        self.cfg.default_angles = np.zeros(29)
        self.cfg.policy_to_robot = list(range(29))

    set_default = H.Policy.set_default

    def reset(self):
        pass

    def action_of(self, target):
        return (np.asarray(target) - self.default) / self.scale

    def step(self, q, dq, quat, gyro, cmd, prev, obj):
        self.prev.append(np.array(prev))
        tgt = self.default + self.offset
        return (tgt - self.default) / self.scale, tgt


class ServiceCaptureTest(unittest.TestCase):
    def test_filter_self_before_dds_listener(self):
        from cyclonedds.qos import Policy, Qos
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        with patch("unitree_sdk2py.core.channel.ChannelFactory") as factory:
            capture = H.ServiceCapture()
        create = factory.return_value.CreateChannel
        create.assert_called_once_with("rt/lowcmd", LowCmd_)
        create.return_value.SetReader.assert_called_once_with(
            Qos(Policy.IgnoreLocal.Participant), capture._on, 10)


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.svc = FakeService()
        self.rb = SimpleNamespace(q=np.zeros(29), dq=np.zeros(29), quat=np.array([1., 0, 0, 0]), gyro=np.zeros(3),
                                  remote=None, up_W=lambda: np.array([0, 0, 1.]))
        self.kin = SimpleNamespace(gravity=lambda q: np.full(29, .3))
        self.P = StubPolicy()
        self.h = H.Handoff(self.rb, self.kin, cam=None, policy=self.P)
        self.pub = FakePub()
        self.patches = [patch.object(H, "ServiceCapture", lambda: self.svc),
                        patch("unitree_sdk2py.core.channel.ChannelPublisher", lambda *a: self.pub),
                        patch.object(H, "HOLD_S", .1), patch.object(H, "LEG_BLEND_S", .2),
                        patch.object(H, "ARM_BLEND_S", .3)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def released_after(self, delay, ok=True):
        def rel(h=self.h):
            h.release_requested = True
            time.sleep(delay)
            if ok:
                self.svc.stop(); h.released = True
            else:
                h.release_error = "ReleaseMode 시간 초과"
        return rel

    def press_select_after(self, delay):
        def run():
            time.sleep(delay)
            raw = bytearray(40); raw[2:4] = (1 << 3).to_bytes(2, "little")
            self.rb.remote = bytes(raw)
        threading.Thread(target=run, daemon=True).start()

    def test_mirror_hold_blend_policy_then_damping(self):
        upper = np.linspace(.1, .3, 17)
        switched = []
        self.h._release = self.released_after(.15)
        self.press_select_after(1.55)
        why = self.h.run(upper, on_switch=lambda: switched.append(time.monotonic()))
        self.assertEqual(why, "SELECT")
        sent = self.pub.sent
        self.assertTrue(all(s[5] == H.MARK and s[6] == 5 for s in sent))
        t_stop = self.svc.t_stop
        # until (and right after) the service stops: exactly its standing command
        early = [s for s in sent if s[0] < t_stop]
        self.assertGreater(len(early), 20)
        for s in early:
            np.testing.assert_allclose(s[1], self.svc.cmd[:, 0]); np.testing.assert_allclose(s[2], self.svc.cmd[:, 2])
        self.assertEqual(len(switched), 1)
        self.assertGreaterEqual(switched[0], t_stop)
        # no jump anywhere: consecutive targets change by at most one blend step
        qs = np.array([s[1] for s in sent if s[2][0] > 0])
        steps = np.abs(np.diff(qs, axis=0)).max()
        self.assertLess(steps, .05)
        # full policy reached before SELECT: policy target + policy gains + arm gravity only
        full = [s for s in sent if np.allclose(s[2], self.P.kps)]
        self.assertTrue(full)
        np.testing.assert_allclose(full[-1][1], self.P.default + self.P.offset)
        np.testing.assert_allclose(full[-1][4][15:], .3 * H.ARM_GRAV); np.testing.assert_allclose(full[-1][4][:15], 0)
        np.testing.assert_allclose(self.P.default[H.WAIST], self.P.default0[H.WAIST])
        np.testing.assert_allclose(self.P.default[H.ARMS], upper[3:])
        # ends in damping
        np.testing.assert_allclose(sent[-1][2], 0); np.testing.assert_allclose(sent[-1][3], 8)

    def test_pose_recorded_only_after_full_takeover(self):
        import steady_pose as capture
        class LiveFeedback(SimpleNamespace):
            @property
            def t_state(self):
                return time.monotonic()
        self.h.rb = self.rb = LiveFeedback(**vars(self.rb))
        self.rb.remote = bytes(40)
        self.rb.q[19] = .08
        self.P.obj_dim = 7
        tags = Mock(tag_id=0, size=.05)
        tags.latest.return_value = (np.array([.47, 0, .12, 1., 0, 0, 0]), .01)
        verified = []
        def verify():
            verified.append((self.h._full, self.svc.alive))
        self.h._release = self.released_after(.05)
        with tempfile.TemporaryDirectory() as directory, patch.object(H, "TagObs", return_value=tags):
            path = directory + "/pose.json"
            self.h.recorder = capture.Recorder(path, {}, verify, self.h.log)
            self.press_select_after(4.1)
            why = self.h.run(np.zeros(17))
            self.assertEqual(why, "SELECT")
            self.assertEqual(verified, [(True, False)])
            self.assertTrue(self.h.recorder.saved)
            kin = SimpleNamespace(lo=np.full(29, -1.), hi=np.full(29, 1.))
            np.testing.assert_allclose(capture.load_pose(path, {}, kin), self.rb.q[15:])

    def test_release_rpc_failure_suppresses_replay_and_damping(self):
        switched = []
        self.h._release = self.released_after(.1, ok=False)
        why = self.h.run(np.zeros(17), on_switch=lambda: switched.append(1))
        self.assertIn("ReleaseMode", why)
        self.assertEqual(switched, [1])  # late RPC success cannot be excluded
        self.assertTrue(all(s[2][0] > 0 for s in self.pub.sent))   # never damped

    def test_no_standing_command_refuses_before_switch(self):
        self.svc.cmd[:12, 2] = 0.                                    # damping service output
        self.svc.snapshot = lambda: (None, -np.inf, time.monotonic(), 5, 0)
        with self.assertRaises(H.NotStarted):
            self.h.run(np.zeros(17))
        self.assertFalse(self.pub.sent)

    def test_joystick_parse(self):
        cfg = self.P.cfg
        raw = bytearray(40)
        raw[20:24] = struct.pack("f", .8); raw[8:12] = struct.pack("f", -.5)
        cmd, sel = H.joystick(bytes(raw), cfg)
        np.testing.assert_allclose(cmd, [.5 * 7/9, 0, .4 * 4/9]); self.assertFalse(sel)

    def test_remote_probe_is_receive_only_even_with_motion_flags(self):
        import bottle_to_tray as task
        raw = bytearray(40)
        struct.pack_into("<f", raw, 20, 1.)
        argv = ["bottle_to_tray.py", "--steadytray", "--st-check-remote", "--st-back-ly", "positive"]
        with patch.object(sys, "argv", argv), patch.object(task, "run_task") as run, \
                patch("unitree_sdk2py.core.channel.ChannelFactoryInitialize"), \
                patch("unitree_sdk2py.core.channel.ChannelSubscriber") as sub, \
                patch.object(H.time, "sleep"), patch.object(H, "log") as report:
            sub.return_value.Init.side_effect = lambda callback, n: callback(SimpleNamespace(wireless_remote=raw))
            task.main()
            run.assert_not_called()
            self.assertEqual(sub.call_args.args[0], "rt/lowstate")
            sub.return_value.Close.assert_called_once()
            self.assertIn("vx=-0.300", report.call_args.args[0])
            self.assertFalse(self.pub.sent)

    def test_stick_sign_ramp_neutral_and_tag_loss(self):
        prev = np.zeros(29)
        raw = bytearray(40)
        self.rb.remote = raw
        def vx(ly, enabled=True):
            struct.pack_into("<f", raw, 20, ly)
            return self.h._inputs(prev, enabled)[4][0]

        self.assertEqual(vx(1, False), 0)
        self.assertEqual(vx(1), 0)
        for _ in range(10):
            self.assertEqual(vx(0), 0)
        self.assertAlmostEqual(vx(-1), -.012)
        for _ in range(30):
            value = vx(-1)
        self.assertAlmostEqual(value, -.3)
        self.assertAlmostEqual(vx(1), .012)
        self.assertEqual(vx(.05), 0)
        self.h.back_ly = 1
        self.assertLess(vx(1), 0)
        self.h.tags = SimpleNamespace(latest=lambda: (np.zeros(7), 1.))
        self.assertEqual(vx(1), 0)
        self.h.tags = None
        self.assertEqual(vx(1), 0)
        self.assertEqual(vx(float("nan")), 0)
        raw[2] = 8
        self.assertTrue(H.joystick(raw, self.P.cfg)[1])

    def test_only_extra_gravity_is_compensated(self):
        self.P.training_gravity = lambda q: np.full(29, .2)
        residual = self.h._arm_gravity(self.rb.q)
        np.testing.assert_allclose(residual[:15], 0.)
        np.testing.assert_allclose(residual[15:], .1)

    def test_ctrl_c_during_inference_and_again_during_damping(self):
        switched = threading.Event()
        blocked = threading.Event()
        unblock = threading.Event()
        old = signal.getsignal(signal.SIGINT)
        step = self.P.step
        def slow(*args):
            if switched.is_set():
                blocked.set()
                unblock.wait(3)
            return step(*args)
        def interrupt():
            if blocked.wait(2):
                signal.raise_signal(signal.SIGINT)
                time.sleep(.1)
                signal.raise_signal(signal.SIGINT)
        self.P.step = slow
        self.h._release = self.released_after(.04)
        thread = threading.Thread(target=interrupt)
        thread.start()
        try:
            self.assertEqual(self.h.run(np.zeros(17), switched.set), "Ctrl-C")
        finally:
            unblock.set()
            thread.join()
        self.assertTrue(blocked.is_set())
        self.assertIs(signal.getsignal(signal.SIGINT), old)
        self.assertEqual(len([s for s in self.pub.sent if not s[2].any()]), 250)
        np.testing.assert_allclose(self.pub.sent[-1][3], 8.)

    def test_ctrl_c_in_prepare_never_calls_release(self):
        def interrupted(*args):
            self.h._interrupt()
            return np.zeros(29), np.zeros(29)
        self.P.step = interrupted
        with patch.object(self.h, "_release") as release:
            with self.assertRaises(KeyboardInterrupt):
                self.h.run(np.zeros(17))
            release.assert_not_called()
        self.assertFalse(self.pub.sent)

    def test_release_ack_with_another_writer_does_not_loop_or_replay(self):
        def other_writer():
            self.h.released = True
        self.h._release = other_writer
        switched = []
        why = self.h.run(np.zeros(17), lambda: switched.append(True))
        self.assertIn("다른 제어기", why)
        self.assertEqual(switched, [True])
        self.assertIsNone(self.h.damp_sent)
        self.assertTrue(all(s[2][0] > 0 for s in self.pub.sent))

    def test_select_before_release_has_no_publication(self):
        self.rb.remote = bytes([0, 0, 8] + [0] * 37)
        with self.assertRaises(KeyboardInterrupt):
            self.h.run(np.zeros(17))
        self.assertFalse(self.pub.sent)

    def test_brief_select_between_polls_is_latched(self):
        import bottle_to_tray as task
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
        rb = self.rb
        rb._have = threading.Event()
        rb.select_count = 0
        m = unitree_hg_msg_dds__LowState_()
        m.motor_state[14].tau_est = -13.5
        for key in (8, 0):
            m.wireless_remote = bytes([0, 0, key]) + bytes(37)
            task.Robot._on_state(rb, m)
        self.assertFalse(H.selected(rb.remote))
        self.assertEqual(rb.st_sample[5][14], -13.5)
        self.assertEqual(self.h._check_stop(), "SELECT")

    def test_cancel_during_mode_check_never_releases(self):
        client = Mock()
        def check():
            self.h._interrupt()
            return 0, {"name": "standing"}
        client.CheckMode.side_effect = check
        with patch("unitree_sdk2py.comm.motion_switcher.motion_switcher_client.MotionSwitcherClient",
                   return_value=client), patch.object(H, "HISTORY_FRAMES", 2):
            self.assertEqual(self.h.run(np.zeros(17)), "Ctrl-C")
        client.ReleaseMode.assert_not_called()
        self.assertIsNone(self.h.damp_sent)

    def test_no_policy_if_service_goes_silent_without_release_ack(self):
        def lost():
            self.h.release_requested = True
            self.svc.stop()
        self.h._release = lost
        with patch.object(H, "HISTORY_FRAMES", 2), patch.object(H, "RELEASE_TIMEOUT_S", .12):
            self.assertIn("시간 초과", self.h.run(np.zeros(17)))
        self.assertFalse(getattr(self.h, "_full", False))
        self.assertIsNone(self.h.damp_sent)

    def test_all_motor_torques_follow_the_blend_including_velocity(self):
        rng = np.random.default_rng(170410)
        q, dq, grav = rng.normal(size=(3, 29))
        hold = self.svc.cmd
        hold[:, 1] = rng.normal(size=29)
        hold[6, 3] = 0
        self.h.target = rng.normal(size=29)
        self.h.target[H.PITCH] = -.65
        standing, full, required = H.torque_match(hold, q, dq, self.P, self.h.target, grav)
        np.testing.assert_allclose(self.P.kps*(required-q) - self.P.kds*dq + grav, standing)
        for w in (np.zeros(29), rng.uniform(size=29), np.ones(29), np.r_[np.ones(12), np.zeros(17)]):
            pos, kp, kd, tau, vel, _ = self.h._blend(hold, q, w, grav)
            actual = kp*(pos-q) + kd*(vel-dq) + tau
            np.testing.assert_allclose(actual, (1-w)*standing + w*full, atol=1e-10)
            np.testing.assert_array_equal(vel[w == 0], hold[w == 0, 1])

    def test_input_units_and_estimate_are_separate(self):
        self.P.obj_dim = 7
        self.h.tags = SimpleNamespace(latest=lambda: (np.array([.4, 0., .1, 1.001, 0., 0., 0.]), .02))
        tau = np.arange(29.)
        self.rb.st_sample = (self.rb.q, self.rb.dq, self.rb.quat*.999, self.rb.gyro, bytes(40), tau)
        inputs = self.h._inputs(np.zeros(29), False)
        self.assertEqual(H.input_issue(inputs, self.P), "")
        np.testing.assert_allclose(inputs[2], self.rb.quat)
        self.assertAlmostEqual(inputs[-1][3], 1.)
        np.testing.assert_array_equal(self.h.input_tau, tau)
        np.testing.assert_array_equal(inputs[5], np.zeros(29))
        inputs[-1][0] = 1.01
        self.assertIn("물체 위치", H.input_issue(inputs, self.P))
        self.assertIn("크기", H.input_issue((*inputs[:-1], np.ones(6)), self.P))

    def test_bad_imu_never_populates_history_or_releases(self):
        self.rb.quat[:] = 0
        with patch.object(H, "READY_TIMEOUT_S", .15), patch.object(self.h, "_release") as release:
            with self.assertRaisesRegex(H.NotStarted, "쿼터니언"):
                self.h.run(np.zeros(17))
        release.assert_not_called()
        self.assertFalse(self.P.prev)
        self.assertFalse(self.pub.sent)

    def test_support_check_covers_other_active_joints(self):
        self.P.cfg.joint_limits_lower = np.full(29, -3.)
        self.P.cfg.joint_limits_upper = np.full(29, 3.)
        self.P.training_gravity.joints = [f"joint[{i}]" for i in range(29)]
        self.h.target = np.zeros(29)
        cmd = self.svc.cmd
        cmd[16, 4] = 90.
        self.assertIn("joint[16]", self.h._support_error(cmd, self.rb.q, self.rb.dq))
        self.h.legs_only = True
        self.assertEqual(self.h._support_error(cmd, self.rb.q, self.rb.dq), "")
        cmd[4, 4] = 110.
        self.assertIn("joint[4]", self.h._support_error(cmd, self.rb.q, self.rb.dq))

    def test_pitch_blends_torque_and_excludes_integral_from_observations(self):
        hold = self.svc.cmd
        i = H.PITCH
        q, dq = np.radians(-2.40), .04
        hold[i] = [np.radians(-7.86), .05, 120., 3., .6, 1.]
        self.rb.q_des = self.rb.q.copy()
        self.rb.q_des[i] = np.radians(-2.41)
        self.P.kps[i], self.P.kds[i] = 28.5, 1.81
        self.h.target = np.zeros(29)
        self.h.target[i] = np.radians(-23.)
        ref = self.h._standing_reference(self.rb.q)
        t0 = 120 * (hold[i, 0] - q) + 3 * (.05 - dq) + .6
        t1 = 28.5 * (self.h.target[i] - q) - 1.81 * dq
        for w in np.linspace(0, 1, 21):
            pos, kp, kd, tau, vel, feedback = self.h._blend(hold, ref, np.full(29, w), np.zeros(29))
            torque = kp[i] * (pos[i] - q) + kd[i] * (vel[i] - dq) + tau[i]
            self.assertAlmostEqual(torque, (1-w)*t0 + w*t1)
            if w == 0:
                self.assertAlmostEqual(feedback[i], self.rb.q_des[i])
                np.testing.assert_allclose(pos, hold[:, 0])
            if w == 1:
                np.testing.assert_allclose(feedback, self.h.target)
        self.h.target[i] = np.radians(-43.52)
        pos, *_, feedback = self.h._blend(hold, ref, np.ones(29), np.zeros(29))
        self.assertAlmostEqual(pos[i], -.52)
        self.assertAlmostEqual(feedback[i], -.52)
        self.assertAlmostEqual(np.degrees(self.h.target[i]), -43.52)

    def test_observed_pitch_rejected_before_release_even_inside_soft_limits(self):
        self.P.offset = 0.
        self.P.default0[14] = np.radians(-43.52)
        with patch.object(H, "READY_TIMEOUT_S", .3), patch.object(H, "HISTORY_FRAMES", 2), \
                patch.object(self.h, "_release") as release:
            with self.assertRaisesRegex(H.NotStarted, "joint.*14.*-43.52"):
                self.h.run(np.zeros(17))
        release.assert_not_called()
        self.assertFalse(self.pub.sent)

    def test_in_range_pitch_but_inadequate_support_never_releases(self):
        i = H.PITCH
        self.rb.q[i] = np.radians(-2.27)
        self.svc.cmd[i] = [np.radians(-6.59), 0., 120., 3., -6.78, 1.]
        self.P.kps[i], self.P.kds[i] = 28.5, 1.81
        self.P.default0[i] = np.radians(-24.23)
        self.P.offset = 0.
        with patch.object(H, "HISTORY_FRAMES", 2), patch.object(H, "READY_TIMEOUT_S", .3), \
                patch.object(self.h, "_release") as release:
            with self.assertRaisesRegex(H.NotStarted, "지지 명령 재현 불가"):
                self.h.run(np.zeros(17))
        self.assertFalse(self.pub.sent)
        release.assert_not_called()
        self.assertTrue(self.svc.alive)
        self.assertFalse(self.h.transition_trace)

    def test_legs_only_keeps_upper_body_on_held_command(self):
        # 1221_165309: waist support the policy gains cannot give. legs_only switches anyway, upper body held.
        i = H.PITCH
        self.rb.q[i] = np.radians(-2.27)
        self.svc.cmd[i] = [np.radians(-6.59), 0., 120., 3., -6.78, 1.]
        self.P.kps[i], self.P.kds[i] = 28.5, 1.81
        self.P.offset = 0.
        self.P.step = lambda *a, P=self.P: ((np.r_[np.full(12, .02), np.full(17, 9.)]),
                                            np.r_[P.default[:12] + .01, np.full(17, 9.)])   # absurd upper outputs
        self.h.legs_only = True
        switched = []
        self.h._release = self.released_after(.15)
        self.press_select_after(1.2)
        why = self.h.run(np.linspace(.1, .3, 17), on_switch=lambda: switched.append(1))
        self.assertEqual(why, "SELECT")
        self.assertEqual(switched, [1])
        live = [s for s in self.pub.sent if s[2][0] > 0]
        for s in live:                                              # waist + arms: exactly the standing packet
            np.testing.assert_allclose(s[1][H.UPPER], self.svc.cmd[H.UPPER, 0])
            np.testing.assert_allclose(s[2][H.UPPER], self.svc.cmd[H.UPPER, 2])
            np.testing.assert_allclose(s[4][H.UPPER], self.svc.cmd[H.UPPER, 4])
        legs = [s for s in live if np.allclose(s[2][:12], self.P.kps[:12])]
        self.assertTrue(legs)                                       # legs fully on the policy
        np.testing.assert_allclose(legs[-1][1][:12], self.P.default[:12] + .01)
        np.testing.assert_allclose(self.pub.sent[-1][2], 0)       # SELECT -> damping

    def test_support_rechecked_at_release_and_includes_feedforward(self):
        i = H.PITCH
        self.svc.cmd[i, 4] = -3.
        self.h.svc = self.svc
        self.h._check_release_support()
        self.svc.cmd[i, 4] = -11.
        with self.assertRaisesRegex(H.NotStarted, "지지 명령 재현 불가"):
            self.h._check_release_support()

    def test_rejected_policy_output_not_recorded_as_sent(self):
        switched = threading.Event()
        step = self.P.step
        def too_far(*args):
            a, target = step(*args)
            if switched.is_set():
                target[H.PITCH] = np.radians(-52.63)
            return a, target
        self.P.soft[0][H.PITCH] = np.radians(-50.65)
        self.P.step = too_far
        self.h._release = self.released_after(.06)
        with patch.object(H, "HISTORY_FRAMES", 2):
            self.assertIn("관절값 이상", self.h.run(np.zeros(17), switched.set))
        last = self.h.transition_trace[-1]
        self.assertFalse(last["sent"])
        self.assertTrue(np.isnan(last["command"]).all())
        self.assertAlmostEqual(np.degrees(last["target"][H.PITCH]), -52.63)
        self.assertEqual(self.h.damp_sent, 250)

    def test_integral_is_not_a_policy_reference_and_trace_can_be_read_back(self):
        import bottle_to_tray as task

        self.P.default0[14] = .01
        self.P.cfg.policy_to_robot = np.roll(np.arange(29), 5)
        planned = np.linspace(-.2, .2, 29)
        planned[14] = -.038
        self.rb.q = planned.copy()
        self.rb.q_des = planned.copy()
        self.rb.I = np.zeros(29)
        self.rb.I[14:] = -.12
        standing = planned + self.rb.I
        self.svc.cmd[:, 0] = standing
        self.h._release = self.released_after(.02, ok=False)
        self.h.run(planned[12:])
        np.testing.assert_allclose(self.P.default[:15], self.P.default0[:15])
        np.testing.assert_allclose(self.P.default[15:], planned[15:])
        np.testing.assert_allclose(self.P.cfg.default_angles[self.P.cfg.policy_to_robot], self.P.default)
        np.testing.assert_allclose(self.rb.q_des + self.rb.I, standing)
        np.testing.assert_allclose(self.pub.sent[0][1], standing)
        with tempfile.TemporaryDirectory() as directory:
            t = task.Task.__new__(task.Task)
            t.st_preflight_trace, t.out = self.h.preflight_trace, directory
            t.rb, t.hands, t.cam = Mock(), Mock(), Mock()
            t.shutdown()
            with np.load(directory + "/steady_preflight.npz", allow_pickle=False) as trace:
                self.assertEqual(trace["q"].shape, (H.HISTORY_FRAMES, 29))
                np.testing.assert_allclose(trace["integral"][-1], self.rb.I)
                np.testing.assert_allclose(trace["standing"][-1], standing)
                np.testing.assert_allclose(trace["standing_pd"][-1], self.svc.cmd)
                np.testing.assert_allclose(trace["reference"][-1], self.P.default)
                np.testing.assert_allclose(trace["previous_action"][-1], self.P.action_of(planned))
                np.testing.assert_allclose(trace["target"][-1], self.h.target)

    def test_load_bearing_ankle_packet_is_mirrored_but_not_policy_history(self):
        # 16:33:02: PR ankle targets and measured positions have opposite signs.
        q = np.zeros(29)
        q[[4, 10]] = [-.282, -.297]
        self.rb.q_des = q.copy()
        self.rb.q_des[:12] = .1
        self.rb.st_sample = (q, self.rb.dq, self.rb.quat, self.rb.gyro, bytes(40))
        self.svc.cmd[[4, 10], 0] = [.483, .410]
        self.h._release = self.released_after(.08, ok=False)
        with patch.object(H, "HISTORY_FRAMES", 3):
            self.h.run(np.zeros(17))
        self.assertGreater(len(self.P.prev), 3 + H.READY_FRAMES - 1)
        for previous in self.P.prev:
            np.testing.assert_allclose(previous[:12], self.P.action_of(q)[:12])
        self.assertTrue(self.pub.sent)
        for packet in self.pub.sent:
            np.testing.assert_allclose(packet[1], self.svc.cmd[:, 0])
        np.testing.assert_array_equal(q[[4, 10]], [-.282, -.297])

    def test_waist_target_violation_is_still_rejected(self):
        step = self.P.step
        def bad_waist(*args):
            action, target = step(*args)
            target[14] = np.radians(-58.52)
            return action, target
        self.P.soft[0][14] = np.radians(-50.65)
        self.P.step = bad_waist
        with patch.object(H, "READY_TIMEOUT_S", .35), patch.object(H, "HISTORY_FRAMES", 3), \
                patch.object(self.h, "adjust_pose") as adjust, patch.object(self.h, "_release") as release:
            with self.assertRaisesRegex(H.NotStarted, "joint.*14.*-58.52"):
                self.h.run(np.zeros(17))
            adjust.assert_not_called()
            release.assert_not_called()
        self.assertFalse(self.pub.sent)

    def test_transient_ankle_target_keeps_standing_controller_until_ready(self):
        first = H.HISTORY_FRAMES
        step = self.P.step
        logs = []
        self.h.log = logs.append
        counts = []
        def transient(*args):
            action, target = step(*args)
            if len(self.P.prev) in (first, first + 3):
                target[4] = 3.2
            return action, target
        def release():
            counts.append((len(self.P.prev), len(self.pub.sent)))
            self.svc.stop()
            self.h.released = True
        self.P.step = transient
        self.h._release = release
        with patch.object(self.h, "adjust_pose") as adjust:
            why = self.h.run(np.zeros(17), on_switch=self.h._interrupt)
            adjust.assert_not_called()
        self.assertEqual(why, "Ctrl-C")
        self.assertEqual(len(counts), 1)
        self.assertGreaterEqual(counts[0][0], first + 3 + H.READY_FRAMES)
        self.assertTrue(any("joint[4]" in msg and "초과" in msg for msg in logs))
        self.assertTrue(all(s[1][4] < 3. for s in self.pub.sent))

    def test_repeated_arm_violation_adjusts_once_and_refills_history(self):
        step = self.P.step
        adjusted = []
        def bad_arm(*args):
            action, target = step(*args)
            if not adjusted:
                target[16] = 3.2
            return action, target
        def adjust(invalid, target, check):
            check()
            self.assertTrue(self.svc.alive)
            self.assertFalse(self.pub.sent)
            self.assertEqual(np.flatnonzero(invalid).tolist(), [16])
            adjusted.append(len(self.P.prev))
            return True
        self.P.step = bad_arm
        self.h.adjust_pose = adjust
        self.h._release = self.released_after(.02, ok=False)
        with patch.object(self.P, "reset", wraps=self.P.reset) as reset:
            self.h.run(np.zeros(17))
        self.assertEqual(len(adjusted), 1)
        self.assertGreaterEqual(len(self.P.prev) - adjusted[0], H.HISTORY_FRAMES + H.READY_FRAMES - 1)
        self.assertEqual(reset.call_count, 2)

    def test_persistent_invalid_stays_with_service_without_publication(self):
        self.P.offset = 4.
        with patch.object(H, "READY_TIMEOUT_S", .35), patch.object(H, "HISTORY_FRAMES", 3), \
                patch.object(self.h, "_release") as release:
            with self.assertRaisesRegex(H.NotStarted, "전환 조건 미충족"):
                self.h.run(np.zeros(17))
            release.assert_not_called()
        self.assertFalse(self.pub.sent)
        self.assertTrue(self.svc.alive)

    def test_nonfinite_target_does_not_trigger_correction(self):
        self.P.offset = np.nan
        with patch.object(self.h, "adjust_pose") as adjust, patch.object(self.h, "_release") as release:
            with self.assertRaisesRegex(H.NotStarted, "비유한값"):
                self.h.run(np.zeros(17))
            adjust.assert_not_called()
            release.assert_not_called()
        self.assertFalse(self.pub.sent)

    def test_motion_must_settle_and_grip_be_verified_before_release(self):
        self.rb.dq[3] = 1.
        self.h._release = self.released_after(.02, ok=False)
        def settle():
            time.sleep(.15)
            self.rb.dq[3] = 0.
        def check_grip():
            self.assertEqual(self.rb.dq[3], 0.)
            self.assertFalse(self.pub.sent)
            raise H.NotStarted("grip lost")
        self.h.verify_hold = check_grip
        threading.Thread(target=settle, daemon=True).start()
        with self.assertRaisesRegex(H.NotStarted, "grip lost"):
            self.h.run(np.zeros(17))
        self.assertFalse(self.pub.sent)
        self.assertTrue(self.svc.alive)

    def test_timeout_or_bad_result_never_drives_next_command(self):
        self.h.pending = 1.
        with self.assertRaisesRegex(RuntimeError, "300 ms"):
            self.h._poll_policy(1.31, np.zeros(29), True)
        self.assertTrue(self.h.requests.empty())
        self.assertFalse(self.pub.sent)


if __name__ == "__main__":
    unittest.main()
