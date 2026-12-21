"""Stationary table handoff only. Veto proposals, never send WBC output to motors."""
from collections import deque
import ctypes as C
import numpy as np
import mujoco as mj

from .observe import Observer


class Refused(RuntimeError):
    pass


class Guard:
    """One owner at a time. Preflight, final RPC check, then the publisher."""
    def __init__(self, *, library=None, field=False):
        self.observer = Observer(True, .65, True, library=library, field=field)
        self.joints = self.observer.joints
        try:
            self._project = self.observer.lib.guard_projection_v2
            def buf(shape):
                return np.ctypeslib.ndpointer(dtype=np.float64, shape=shape, flags=('C_CONTIGUOUS','ALIGNED'))
            self._project.argtypes = [C.c_void_p, buf((94,)), C.c_double, buf((29,5)), buf((10,))]
            self._project.restype = C.c_int
        except Exception:
            self.observer.close()
            raise
        self.x = np.empty(94)
        self.pd = np.empty((29,5))
        self.last_state = np.empty(94)
        self.origin = self.last = self.fault = None
        self.window = deque()
        self.metrics = np.full(10, np.nan)

    def close(self):
        self.observer.close()

    def check(self, sample, packet, now, tag_age, policy_age):
        if self.fault:
            raise Refused(self.fault)
        self.metrics.fill(np.nan)
        try:
            self._check(sample, packet, now, tag_age, policy_age)
        except Exception as exc:
            self.fault = f"WBC 인계 거부 · {exc}"
            raise Refused(self.fault) from exc

    def _sample(self, sample, packet, now, tag_age, policy_age):
        q, dq, quat, gyro, _, tau, stamp = sample
        age = now - stamp
        self.metrics[:3] = age, tag_age, policy_age
        if not 0 <= age <= .010:
            raise Refused("관절 상태 10 ms 초과 또는 시각 오류")
        if not 0 <= tag_age <= .060:
            raise Refused("물체 관측 60 ms 초과 또는 시각 오류")
        if not 0 <= policy_age <= .010:
            raise Refused("정책 추론 10 ms 초과 또는 시각 오류")
        dt = .002 if self.last is None else stamp - self.last
        if not 0 <= dt <= .050:
            raise Refused("상태 시각 역행 또는 관측 공백")
        if (q.shape != (29,) or dq.shape != (29,) or tau.shape != (29,)
                or quat.shape != (4,) or gyro.shape != (3,) or packet.shape not in ((29,5), (29,6))):
            raise Refused("관절·IMU·명령 입력 이상")
        x = self.x
        x[:29], x[29:58], x[58:87], x[87:91], x[91:] = q, dq, tau, quat, gyro
        self.pd[:] = packet[:, :5]
        if not .99 <= np.linalg.norm(quat) <= 1.01 or not np.isfinite(gyro).all():
            raise Refused("IMU 입력 이상")
        # Recheck PD for every candidate, even when no new state has arrived.
        # Don't advance the force filter or integrate a duplicate measurement.
        if dt == 0:
            if not np.array_equal(self.last_state, x):
                raise Refused("같은 시각의 서로 다른 상태")
            self.metrics[4] = self.last_imu
        else:
            if self.window:
                t, _, prev, total = self.window[-1]
                total = total + .5*(gyro+prev)*(stamp-t)
            else:
                total = np.zeros(3)
            unit = quat / np.linalg.norm(quat)
            self.window.append((stamp, unit, gyro.copy(), total))
            while stamp - self.window[0][0] > .050:
                self.window.popleft()
            delta = np.empty(3)
            mj.mju_subQuat(delta, unit, self.window[0][1])
            self.metrics[4] = np.rad2deg(np.linalg.norm(delta - (total-self.window[0][3])))
            if self.metrics[4] > .6:
                raise Refused("IMU 자세와 각속도 불일치")
        self.last, self.last_imu = stamp, self.metrics[4]
        self.last_state[:] = x
        return dt

    def _check(self, sample, packet, now, tag_age, policy_age):
        dt = self._sample(sample, packet, now, tag_age, policy_age)
        x = self.x
        code = self._project(self.observer.handle, x, dt, self.pd, self.metrics)
        if code == 5:
            raise Refused("발목 PD 명령 18 Nm 이상")
        if code:
            raise Refused(f"양발 지지·자세 계산 실패 ({code})")
        if self.origin is None:
            self.origin = self.metrics[5:7].copy()
        self.metrics[5:7] -= self.origin
        if abs(self.metrics[5]) > .040 or abs(self.metrics[6]) > .035:
            raise Refused("골반 변위 초과")
        budget = self.observer.ankle_budget
        if self.metrics[7] >= budget or self.metrics[8] >= budget-1e-6:
            raise Refused(f"발목 WBC 예상 토크 {self.metrics[7]:.2f} Nm · 18 Nm 여유 부족")
