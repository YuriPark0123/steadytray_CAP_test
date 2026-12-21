"""Experimental stationary G1 desk handoff. No SDK import or transport here."""
import ctypes as C
import threading
import time
import numpy as np
from .guard import Guard, Refused


class Controller(Guard):
    """One controller per takeover. A hard fault poisons this instance."""
    def __init__(self):
        super().__init__(field=True)
        lib = self.observer.lib
        self.handle = None
        try:
            def buf(shape):
                return np.ctypeslib.ndpointer(dtype=np.float64, shape=shape, flags=('C_CONTIGUOUS','ALIGNED'))
            lib.field_create.argtypes = [C.c_void_p]
            lib.field_create.restype = C.c_void_p
            lib.field_destroy.argtypes = [C.c_void_p]
            lib.field_destroy.restype = None
            self._step = lib.field_step
            self._step.argtypes = [C.c_void_p,buf((94,)),C.c_double,buf((29,5)),buf((29,)),buf((29,)),
                                   C.c_int,C.c_int,buf((29,5)),buf((12,))]
            self._step.restype = C.c_int
            self.handle = lib.field_create(self.observer.handle)
            if not self.handle:
                raise ValueError("WBC 초기화 실패")
        except Exception:
            self.close()
            raise
        self.output = np.empty((29,5))
        self.diag = np.zeros(12)
        self.trip = self.tick = 0
        self.hold = None

    def close(self):
        if self.handle:
            self.observer.lib.field_destroy(self.handle)
            self.handle = None
        super().close()

    def propose(self, sample, hold, target, gravity, now, *, trip=0, frame=False):
        if self.fault or not self.handle:
            raise Refused(self.fault or 'closed WBC')
        try:
            if not self.tick:
                self.hold = np.array(hold[:,:5], dtype=float, order='C')
                if (hold.shape != (29,6) or not np.all(hold[:,5] == 1)
                        or not np.isfinite(hold).all()):
                    raise Refused('기립 명령 형식 오류')
            # Sensor validation remains active during descent. A lost policy
            # or tag is latched separately, never treated as a fresh result.
            dt = self._sample(sample, self.hold, now, 0., 0.)
            if now-sample[6] > .004 or dt > .006:
                raise Refused("WBC 상태 수신 지연")
            code = self._step(self.handle, self.x, dt, self.pd, np.ascontiguousarray(target, float),
                              np.ascontiguousarray(gravity, float), trip, frame, self.output, self.diag)
            if code or not np.isfinite(self.output).all() or not np.isfinite(self.diag).all():
                raise Refused(f'WBC 계산 거부 {code} (tick {self.tick})')
            self.trip = self.trip or int(self.diag[4])
            self.tick += 1
            return self.output
        except Exception as exc:
            self.fault = str(exc)
            raise Refused(self.fault) from exc


class Stationary:
    """One bounded lift, stationary policy transfer and latched return.

    The existing Handoff remains the only owner of the SDK publisher and RPC.
    No walking, autonomous finger opening or service restart.
    """
    def __init__(self, policy, grip_check):
        self.policy = policy
        self.ctrl = Controller()
        try:
            lib = self.ctrl.observer.lib
            self.wait = lib.desk_wait_until
            self.wait.argtypes = [C.c_int64]
            self.wait.restype = C.c_int
            vector = np.ctypeslib.ndpointer(dtype=np.float64, shape=(29,), flags='C_CONTIGUOUS')
            lib.field_gains.argtypes = [C.c_void_p, vector, vector]
            lib.field_gains.restype = C.c_int
            if (policy.obj_dim != 7 or abs(policy.cfg.control_dt-.020)>1.e-6
                    or self.ctrl.joints.tolist() != list(policy.training_gravity.joints)
                    or not lib.field_gains(self.ctrl.handle, np.ascontiguousarray(policy.kps,float),
                                           np.ascontiguousarray(policy.kds,float))):
                raise Refused('WBC 모델·정책 설정 불일치')
        except Exception:
            self.ctrl.close()
            raise
        self.read_grip = grip_check
        self.grip_time = -np.inf
        self.grip_error = None
        self.stop = threading.Event()
        self.thread = None
        self.gravity = np.zeros(29)
        self.previous = None
        self.last_result = -np.inf
        self.action = None
        self.trace = np.zeros((5000, 18))
        self.reason = ''
        self.count = 0

    def monitor(self):
        while not self.stop.is_set():
            try:
                self.read_grip()
                self.grip_time = time.monotonic()
            except Exception as exc:
                self.grip_error = str(exc) or '파지 감시 오류'
                return
            self.stop.wait(.10)

    def start_monitor(self):
        self.read_grip()
        self.grip_time = time.monotonic()
        self.thread = threading.Thread(target=self.monitor, name='wbc-grip', daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=.7)
        self.ctrl.close()

    def sensors(self, h):
        if self.grip_error or not 0 <= time.monotonic()-self.grip_time <= .5:
            raise Refused(self.grip_error or '파지 확인 수신 지연')
        if getattr(h.svc, 'invalid_source', False):
            raise Refused('외부 송신 또는 기립 명령 CRC 이상')
        if h.rb.field_fault:
            raise Refused(h.rb.field_fault)
        if h.rb.fault or not h.tags:
            raise Refused(h.rb.fault or '물체 관측기 없음')

    def preflight(self, h, cmd):
        self.sensors(h)
        _, _, _, machine, mode = h.svc.snapshot()
        if mode != 0 or machine not in (2,5) or machine != h.rb.field_machine:
            raise Refused('기립 PR 모드 또는 기종 불일치')
        # Separate context, so preview, release checks and live k=0 never
        # advance one another's estimator, lift clock or wrist references.
        probe = Controller()
        try:
            sample = h.rb.st_sample
            first = probe.propose(sample, cmd, h.target, self.gravity, time.monotonic())
            if not np.allclose(first, cmd[:,:5], rtol=0, atol=1.e-6):
                raise Refused('WBC 시작 명령 불연속')
        finally:
            probe.close()

    def poll(self, h, sample, now):
        if self.ctrl.trip:
            return self.ctrl.trip, False
        if self.reason:
            return 13, False
        obs, age = h.tags.latest()
        if obs is None or not 0 <= age <= .060:
            self.reason = '물체 관측 중단'
            return 8, False
        try:
            pending = h.pending
            if now >= h.next_policy:
                self.gravity = h._arm_gravity(sample[0])
                if not np.isfinite(self.gravity).all():
                    raise Refused('팔 보상값 이상')
                if self.previous is not None:
                    q,dq = sample[:2]
                    p = self.previous
                    effort = p[:,2]*(p[:,0]-q)+p[:,3]*(p[:,1]-dq)+p[:,4]
                    required = q+(effort+self.policy.kds*dq-self.gravity)/self.policy.kps
                    self.action = self.policy.action_of(required)
                else:
                    self.action = None
            h._poll_policy(now, self.action, False)
            frame = pending is not None and pending != h.pending
            if frame:
                if not np.isfinite(h.action).all() or h._target_error(sample[0])[0].any():
                    raise Refused('정책 결과 이상')
                self.last_result = now
            if now-self.last_result>.040:
                raise Refused('정책 결과 지연')
            return 0, frame
        except Exception as exc:
            self.reason = str(exc) or "정책 추론 오류"
            return 13, False

    def run(self, h, hold):
        # Called only after a confirmed release AND cessation of foreign writes.
        if not h.released or not h.release_requested or not h.from_grasp or h.preview:
            raise Refused('WBC 제어권 없음')
        self.last_result = time.monotonic()
        due = time.monotonic_ns()
        while True:
            if self.wait(due):
                raise Refused('WBC 단조 시계 오류')
            begin = time.monotonic_ns()
            if h._check_stop():
                return h.stop_reason
            if time.monotonic() - h.svc.snapshot()[2] <= .020:
                raise Refused('다른 제어기 송신 감지')
            now = time.monotonic()
            self.sensors(h)
            sample = h.rb.st_sample
            if begin-due>=4_000_000:
                raise Refused('WBC 제어 시작 지연')
            if begin-due>=2_000_000:
                self.reason = self.reason or 'WBC 주기 초과'
            trip, frame = self.poll(h, sample, now)
            if h._check_stop():
                return h.stop_reason
            if not self.ctrl.tick and trip:
                raise Refused(self.reason)
            target = h.target.copy()
            target[14] = np.clip(target[14], *self.policy.pitch_limits)
            packet = self.ctrl.propose(sample, hold, target, self.gravity, time.monotonic(),
                                       trip=trip, frame=frame)
            k = self.ctrl.tick-1
            diag = self.ctrl.diag
            if diag[4]:
                self.reason = self.reason or {11:'인계 조건 미충족',54:'손목 경로 이상',
                                               60:'정지 인계 시험 완료'}.get(int(diag[4]),'복귀')
            row = self.trace[k % len(self.trace)]
            row[:12] = diag
            row[12:18] = k, now, now-sample[6], (begin-due)*1.e-9, 0., 0.
            self.count = k+1
            q, dq, kp, kd, tau = packet.T
            h.field_deadline = min(sample[6]+.004, due*1.e-9+.004)
            try:
                if h._publish(q, kp, kd, tau, dq) is False:
                    raise Refused('WBC 송신 실패')
            finally:
                h.field_deadline = None
            end = time.monotonic_ns()
            row[16:] = (end-due)*1.e-9, 1.
            self.previous = packet
            if k%10==0:
                weight = float(np.clip((k-1300)/125.,0.,1.)) if not self.ctrl.trip else 0.
                h._record_transition(now, weight, weight, (q,dq,kp,kd,tau), True)
            if end-due>=4_000_000:
                raise Refused('WBC 송신 4 ms 초과')
            if end-due>=2_000_000:
                self.reason = self.reason or 'WBC 송신 주기 초과'
            # Never burst-publish late commands to catch up.
            due = max(due+2_000_000, end+500_000)
