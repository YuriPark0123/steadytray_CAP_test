"""Verify the simulation kernel in the deployment interpreter. No robot imports."""
import ctypes as C
import json
from pathlib import Path
import platform
import time
import os
import sys
import numpy as np
from .. import observe
from ..guard import Guard
from ..check_handoff import check

ROOT = Path(__file__).resolve().parent


def run(libpath, x, mm, timed):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 211 or not 0 < len(x) <= 4425:
        raise ValueError("invalid frame shape")
    data = np.zeros((len(x), 3))
    obs = observe.Observer(True, library=libpath)
    try:
        f = obs.lib.replay_desk
        buf = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags='C_CONTIGUOUS')
        f.argtypes = [C.c_void_p, buf, C.c_int, C.c_double, C.c_int, buf]
        f.restype = C.c_int
        code = f(obs.handle, x, len(x), mm / 1000., timed, data)
        if code:
            raise ValueError(f"desk replay stopped, code {code}")
        if not np.isfinite(data).all() or data[:, 2].max() > 1e-5:
            raise ValueError(f"torque mismatch {data[:, 2].max():.8g} Nm")
        return data
    finally:
        obs.close()


def guard_timing(path, libpath):
    # Old PD and LowState are synchronized only at the recorded instants.
    # Time the real Python veto separately from the C++ control kernel.
    with np.load(path, allow_pickle=False) as f:
        fields = [f[k] for k in ('q', 'dq', 'quat', 'gyro', 'tau_est')]
        packets, stamps, tags = f['standing_pd'], f['time'], f['tag_age']
    elapsed = []
    for repeat in range(11):
        guard = Guard(library=libpath)
        try:
            for i, t in enumerate(stamps):
                q, dq, quat, gyro, tau = (a[i] for a in fields)
                sample = (q, dq, quat, gyro, None, tau, t)
                start = time.perf_counter_ns()
                guard.check(sample, packets[i], t, tags[i], 0.)
                if repeat:
                    elapsed.append((time.perf_counter_ns()-start)/1000.)
        finally:
            guard.close()
    return np.array(elapsed)


def paced_guard(path, libpath):
    # Same 32 synchronized pairs as guard_timing. Pace the CPU work at
    # 500 Hz while preserving the original sensor dt inside the estimator.
    # Each pass has its own anchor and a separate start time.
    with np.load(path, allow_pickle=False) as f:
        fields = [f[k] for k in ('q', 'dq', 'quat', 'gyro', 'tau_est')]
        packets, stamps, tags = f['standing_pd'], f['time'], f['tag_age']
    samples = [(q, dq, quat, gyro, None, tau, t)
               for q, dq, quat, gyro, tau, t in zip(*fields, stamps)]
    timings = np.zeros((50, len(stamps), 3))
    clock = time.perf_counter_ns
    for batch in timings:
        g = Guard(library=libpath)
        try:
            due = clock() + 2_000_000
            for i, sample in enumerate(samples):
                while clock() < due:
                    pass
                start = clock()
                cpu = time.thread_time_ns()
                g.check(sample, packets[i], stamps[i], tags[i], 0.)
                used = time.thread_time_ns() - cpu
                end = clock()
                batch[i] = (start-due, end-start, used)
                due += 2_000_000
        finally:
            g.close()
    wake, work, cpu = timings.reshape(-1, 3).T / 1000.
    total = wake+work
    worst = int(total.argmax())
    return dict(paced_n=len(total), paced_missed=int((total>=2000).sum()),
                paced_max_us=round(float(total[worst]), 1),
                worst_wake_us=round(float(wake[worst]), 1),
                worst_work_us=round(float(work[worst]), 1),
                worst_cpu_us=round(float(cpu[worst]), 1))


def main(libpath):
    with np.load(ROOT / 'reference.npz', allow_pickle=False) as f:
        x, mm, lag = f['inputs'], float(f['mm']), int(f['lag'])
    if not 1 <= lag <= 3 or len(x) < 2000 or np.count_nonzero(np.diff(x[:, 210])) != 1:
        raise ValueError("expected one recorded fault and delayed application")
    np.testing.assert_allclose(x[lag+1:, 152:181], x[:-lag-1, 181:210], atol=1e-10, rtol=0)
    field = ROOT.parents[1] / "logs/1221_195216"
    before = check(field / "steady_preflight.npz", library=libpath)
    old = check(field / "steady_transition.npz", library=libpath)
    if before['accepted_prefix'] != 32 or old['accepted_prefix'] != 40 or '발목 WBC' not in old['stop']:
        raise RuntimeError("field guard regression")
    guard = guard_timing(field / 'steady_preflight.npz', libpath)
    run(libpath, x, mm, False)
    stats = run(libpath, x, mm, True)
    spin = run(libpath, x, mm, 2)
    spin_delay = spin[:,0]+spin[:,1]
    wake, cost, err = stats.T
    delay = cost+wake
    paced = paced_guard(field / 'steady_preflight.npz', libpath)
    report = dict(version=2, deploy_status=os.getenv('DESK_DEPLOY_STATUS', 'unknown'),
                  bench_env=Path(sys.executable).parent.parent.name, guard_n=len(guard),
                  **paced, deploy_env=os.getenv('DESK_DEPLOY_ENV', 'unknown'),
                  guard_p99_us=round(float(np.percentile(guard,99)),1),
                  guard_max_us=round(float(guard.max()),1),
                  guard_over_2ms=int((guard>=2000).sum()),
                  field_veto_s=old['time_s'], machine=platform.machine(), python=platform.python_version(),
                  mujoco=observe.mj.__version__, samples=len(x),
                  kernel_p99_us=round(float(np.percentile(cost, 99)), 1),
                  kernel_max_us=round(float(max(cost)), 1),
                  wake_max_us=round(float(max(wake)), 1),
                  cycle_max_us=round(float(max(delay)), 1),
                  spin_max_us=round(float(spin_delay.max()),1),
                  spin_missed=int(np.sum(spin_delay >= 2000)),
                  missed=int(np.sum(delay >= 2000)), error_Nm=float(max(err.max(),spin[:,2].max())),
                  authorized=False)
    print("DESK_CHECK", json.dumps(report, separators=(',', ':')))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(strict=True))
