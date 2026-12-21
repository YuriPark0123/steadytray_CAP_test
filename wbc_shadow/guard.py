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
    def __init__(self, *, library=None):
        self.raw = Observer(True, .65, library=library)
        try:
            self.reserve = Observer(True, .65, True, library=library)
        except Exception:
            self.raw.close()
            raise
        for obs in (self.raw, self.reserve):
            buf = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
            obs.lib.reproject_packet.argtypes = [C.c_void_p, buf, buf]
            obs.lib.reproject_packet.restype = C.c_int
        self.origin = self.last = self.fault = None
        self.window = deque()
        self.metrics = np.full(10, np.nan)

    def close(self):
        self.raw.close()
        self.reserve.close()

    def check(self, sample, packet, now, tag_age, policy_age):
        if self.fault:
            raise Refused(self.fault)
        self.metrics.fill(np.nan)
        try:
            self._check(sample, packet, now, tag_age, policy_age)
        except Exception as exc:
            self.fault = f"WBC 인계 거부 · {exc}"
            raise Refused(self.fault) from exc

    def _check(self, sample, packet, now, tag_age, policy_age):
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
        x = np.concatenate((q, dq, tau, quat, gyro))
        pd = np.asarray(packet)[:, :5]
        if (np.any(pd[:, 2:4] < 0) or x.shape != (94,) or pd.shape != (29, 5) or not np.isfinite(x).all()
                or not np.isfinite(pd).all() or abs(np.linalg.norm(quat)-1) > .01):
            raise Refused("관절·IMU·명령 입력 이상")
        effort = pd[:, 2]*(pd[:, 0]-q) + pd[:, 3]*(pd[:, 1]-dq) + pd[:, 4]
        self.metrics[3] = max(abs(effort[4]), abs(effort[10]))
        if self.metrics[3] >= self.raw.ankle_budget:
            raise Refused("발목 PD 명령 18 Nm 이상")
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
            self.window.append((stamp, unit, gyro, total))
            while stamp - self.window[0][0] > .050:
                self.window.popleft()
            delta = np.empty(3)
            mj.mju_subQuat(delta, unit, self.window[0][1])
            self.metrics[4] = np.rad2deg(np.linalg.norm(delta - (total-self.window[0][3])))
            if self.metrics[4] > .6:
                raise Refused("IMU 자세와 각속도 불일치")
        for index, obs in enumerate((self.raw, self.reserve)):
            if dt:
                code, y = obs.step(x, dt, pd)
            else:
                y = np.full(41, np.nan)
                code = obs.lib.reproject_packet(obs.handle, effort, y)
            if code or not np.isfinite(y).all() or not y[3]:
                raise Refused(f"양발 지지·자세 계산 실패 ({code})")
            if self.origin is None:
                self.origin = y[10:12].copy()
            drift = y[10:12] - self.origin
            self.metrics[5:7] = drift
            if np.any(abs(drift) > [.040, .035]):
                raise Refused("골반 변위 초과")
            self.metrics[7+index] = max(abs(y[16]), abs(y[22]))
            self.metrics[9] = min(y[0], y[1])
        if self.metrics[7] >= self.raw.ankle_budget or self.metrics[8] >= self.raw.ankle_budget-1e-6:
            raise Refused(f"발목 WBC 예상 토크 {self.metrics[7]:.2f} Nm · 18 Nm 여유 부족")
        self.last, self.last_state, self.last_imu = stamp, x, self.metrics[4]
