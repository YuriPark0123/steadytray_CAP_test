"""No participant, service, or publisher. Serialize to an in-memory sink."""
import gc
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import steady_handoff as st
from ..field import Controller
from ..guard import Guard, Refused
from .test_field import ROOT, LOG, logged, initial_pd, simulated, policy


def check():
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.utils.crc import CRC
    # Re-run the old refusal with the same library used by the active adapter.
    g = Guard(field=True)
    try:
        with np.load(LOG/'steady_transition.npz',allow_pickle=False) as f:
            f = dict(f)
        for i,t in enumerate(f['time']):
            try:
                g.check(logged(f,i,t),f['command'][i],t,0.,0.)
            except Refused as exc:
                if i!=40 or '발목 WBC' not in str(exc):
                    raise
                break
        else:
            raise RuntimeError('missing historical veto')
        demand = round(float(g.metrics[7]),4)
        if demand != 18.6212:
            raise RuntimeError('unexpected historical torque')
    finally:
        g.close()
    with np.load(ROOT/'reference.npz',allow_pickle=False) as f:
        x = f['inputs']
    p = policy()
    c = Controller()
    try:
        h = st.Handoff(NS(),None,None,p,from_grasp=True)
        h.msg = unitree_hg_msg_dds__LowCmd_()
        h.msg.mode_machine, h.msg.mode_pr = 5,0
        h._crc = CRC()
        h.pub = NS(Write=lambda msg: True)
        hold = initial_pd(x[0])
        duration = np.zeros(len(x))
        peak = 0.
        gc.collect()
        for k,a in enumerate(x):
            sample = simulated(a,k*.002)
            # Reconstruct a policy target from recorded efforts only for this
            # CPU timing trial. No policy outputs are transmitted.
            target = a[:29] + (a[123:152]+p.kds*a[29:58])/p.kps
            start = time.monotonic_ns()
            q,v,kp,kd,ff = c.propose(sample,hold,target,np.zeros(29),sample[6],
                                     trip=8*int(a[210]),frame=k%10==0).T
            h._publish(q,kp,kd,ff,v)
            duration[k] = (time.monotonic_ns()-start)/1000.
            peak = max(peak,float(c.diag[11]))
        if c.trip != 8 or c.diag[5] != 1514 or not peak < 18:
            raise RuntimeError('unexpected handoff or return')
        return dict(machine=platform.machine(),env=Path(sys.executable).parent.parent.name,
                    mujoco=mujoco.__version__,samples=len(x),old_veto_Nm=demand,
                    packet_ankle_Nm=round(peak,4),return_tick=int(c.diag[5]),
                    p99_us=round(float(np.percentile(duration,99)),1),
                    max_us=round(float(max(duration)),1),over_2ms=int(sum(duration>=2000)),
                    motor_writes=0,authorized=False)
    finally:
        c.close()


if __name__ == '__main__':
    print("FIELD_CHECK",json.dumps(check(),separators=(',',':')))
