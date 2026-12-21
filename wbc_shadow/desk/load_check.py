"""Replay the last complete student history against the local CPU policy. No SDK."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import gc
import hashlib
import io
import os
from pathlib import Path
import time

import numpy as np
from ..guard import Guard

MODEL_SHA256 = '9435d02c2f33b96bad067126adaa3db5fcf4f1bdbb41700283b4dc95b30ab957'
# Fixed scale and order of g1_29dof_walk.yaml used for 1221_195216.
ORDER = [0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28]


def inputs(f):
    # Frames 5..36 lack the earlier history. Only frame 36 has all 32 inputs.
    if not np.array_equal(f['frame'], np.arange(5, 37)):
        raise ValueError('unexpected preflight history')
    q, dq, quat, gyro, cmd, ref, prev, obj = (
        f[key].astype(np.float32) for key in
        ('q','dq','quat','gyro','velocity','reference','previous_action','object_obs'))
    w, x, y, z = quat.T
    gravity = np.column_stack((2*(w*y-z*x), -2*(z*y+w*x), 1-2*(w*w+z*z)))
    groups = [gyro*.2, gravity, cmd, (q-ref)[:,ORDER], dq[:,ORDER]*.05, prev[:,ORDER]]
    enc = np.column_stack([*groups, obj])[:,None,:]
    obs = np.concatenate([g[-5:].ravel() for g in groups])[None,:]
    target = f['action'][-1,ORDER]
    if (enc.shape != (32,1,103) or obs.shape != (1,480) or target.shape != (29,)
            or not all(np.isfinite(x).all() for x in (enc, obs, target))):
        raise ValueError('invalid policy fixture')
    return enc, obs, target


def wait_until(due):
    left = due - time.monotonic_ns()
    if left > 0:
        time.sleep(left * 1e-9)


def concurrent_check(path, libpath):
    filename = os.getenv('DESK_POLICY')
    if not filename:
        return dict(load_status='no_policy_path')
    try:
        data = Path(filename).read_bytes()
    except OSError:
        return dict(load_status='policy_unavailable')
    # Only load the tested local model. Never download or load an unknown pickle.
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        return dict(load_status='policy_hash_mismatch')
    try:
        import torch
    except ImportError:
        return dict(load_status='torch_unavailable')
    torch.set_num_threads(1)
    model = torch.jit.load(io.BytesIO(data), map_location='cpu').eval()
    with np.load(path, allow_pickle=False) as f:
        enc, obs, target = inputs(f)
        pairs = list(zip(*(f[k] for k in ('q','dq','quat','gyro','tau_est','time','standing_pd','tag_age'))))
    args = torch.from_numpy(enc), torch.from_numpy(obs)

    def infer(count, start=None):
        errors, latency = [], []
        with torch.no_grad():
            for i in range(count):
                if start is not None:
                    due = start + i*20_000_000
                    wait_until(due)
                out = model(*args).squeeze(0).numpy()
                if start is not None:
                    latency.append((time.monotonic_ns()-due)/1000.)
                if out.shape != target.shape or not np.isfinite(out).all():
                    raise ValueError('invalid policy result')
                errors.append(float(np.max(np.abs(out-target))))
        return max(errors), np.array(latency)

    # No feedback into the recorded PD pairs. Split the 50 replays into
    # groups of five so at most five fresh MuJoCo arenas need allocating.
    collections = []
    def track_gc(phase, info):
        if phase == 'start':
            collections.append([time.monotonic_ns(), None])
        else:
            collections[-1][1] = time.monotonic_ns()

    def measure(pool, mode):
        times, latency, error = [], [], 0.
        for _ in range(10):
            with ExitStack() as stack:
                guards = []
                for _ in range(5):
                    g = Guard(library=libpath)
                    stack.callback(g.close)
                    guards.append(g)
                spin = g.observer.lib.desk_wait_until
                spin.argtypes = [C.c_int64]
                spin.restype = C.c_int
                due = time.monotonic_ns() + 5_000_000
                if mode != 'idle':
                    job = pool.submit(infer, len(guards)*len(pairs)//10, due)
                for guard in guards:
                    for q,dq,quat,gyro,tau,t,pd,age in pairs:
                        if mode == 'spin':
                            if spin(due):
                                raise RuntimeError('invalid monotonic deadline')
                        else:
                            wait_until(due)
                        begin = time.monotonic_ns()
                        cpu = time.thread_time_ns()
                        guard.check((q,dq,quat,gyro,None,tau,t), pd, t, age, 0.)
                        used = time.thread_time_ns() - cpu
                        times.append((begin-due, time.monotonic_ns()-begin, used, due))
                        due += 2_000_000
                if mode != 'idle':
                    err, elapsed = job.result()
                    error = max(error, err)
                    latency.extend(elapsed)
        wake, cost, cpu = np.array(times).T[:3] / 1000.
        total = wake + cost
        i = int(total.argmax())
        a, b, _, due = times[i]
        overlap = sum(max(0, min(end, due+a+b)-max(begin, due))
                      for begin,end in collections if end is not None)
        result = dict(n=len(times), missed=int((total>=2000).sum()), max_us=round(float(total[i]),1),
                      wake_us=round(float(wake[i]),1), work_us=round(float(cost[i]),1),
                      cpu_us=round(float(cpu[i]),1), gc_us=round(overlap/1000.,1))
        if latency:
            result.update(policy_n=len(latency), policy_max_us=round(float(max(latency)),1),
                          policy_over_10ms=int((np.array(latency)>10000).sum()))
        return result, error

    with ThreadPoolExecutor(max_workers=1) as pool:
        warm, _ = pool.submit(infer, 10).result()
        if warm > 1e-4:
            return dict(load_status='action_mismatch', action_error=warm)
        gc.callbacks.append(track_gc)
        try:
            initial, first = measure(pool, 'loaded')
            # Account for startup garbage outside the timed section. Keep
            # automatic GC active and retain the unmodified first run.
            t = time.monotonic_ns()
            gc.collect()
            collect_us = round((time.monotonic_ns()-t)/1000.,1)
            idle, _ = measure(pool, 'idle')
            loaded, a = measure(pool, 'loaded')
            spin, b = measure(pool, 'spin')
        finally:
            gc.callbacks.remove(track_gc)
    error = max(warm, first, a, b)
    return dict(load_status='completed' if error <= 1e-4 else 'action_mismatch',
                action_error=error, initial=initial, collect_us=collect_us,
                idle_sleep=idle, policy_sleep=loaded, policy_spin=spin)
