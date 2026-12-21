"""Re-evaluate recorded packets. No SDK, no clock sleeps, no actuator interface."""
from pathlib import Path
import json
import numpy as np
from .guard import Guard, Refused


def check(path, *, library=None):
    with np.load(path, allow_pickle=False) as f:
        before = 'standing_pd' in f
        times = f['time']
        packets = f['standing_pd' if before else 'command']
        sent = np.ones(len(times), bool) if before else f['sent']
        states = [f[k] for k in ('q', 'dq', 'quat', 'gyro', 'tau_est')]
        ages = f['tag_age'] if before else np.zeros(len(times))
    guard = Guard(library=library)
    try:
        result = dict(file=path.name, authorized=False, samples=len(times),
                      assumptions='synchronous state, no inference lag' + ('' if before else ', fresh tag'))
        for i, t in enumerate(times):
            if not sent[i]:
                result.update(stop='unsent')
                break
            q, dq, quat, gyro, tau = (s[i] for s in states)
            try:
                guard.check((q, dq, quat, gyro, None, tau, t), packets[i], t, ages[i], 0.)
            except Refused as exc:
                result.update(stop=str(exc), time_s=round(float(t-times[0]), 4),
                              metrics=[float(x) if np.isfinite(x) else None for x in guard.metrics])
                break
        else:
            i = len(times)
        result.update(accepted_prefix=i)
        return result
    finally:
        guard.close()


if __name__ == '__main__':
    folder = Path('logs/1221_195216')
    print(json.dumps([check(folder / name) for name in ('steady_preflight.npz', 'steady_transition.npz')],
                     indent=2, ensure_ascii=False, allow_nan=False))
