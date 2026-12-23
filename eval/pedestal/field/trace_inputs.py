"""Resample measured packet arrivals and correlated standing residuals for MuJoCo."""
from pathlib import Path
import os
import numpy as np
from scipy.spatial.transform import Rotation

FIELD=Path(os.environ.get('CAP_TRACE_DIR', Path(__file__).resolve().parents[3]/'logs/wbc_shadow_live_1221'))
N=4426
CAPTURES={'221146':'221146','222043':'222043','224741':'224741_pitch65'}

def trace_inputs(key,offset=0.,bias_deg=0.):
    if key not in CAPTURES or not 0<=offset<=1.10 or not abs(bias_deg)<=4:
        raise ValueError('unsupported field trace or alignment')
    with np.load(FIELD/f'shadow_20261221_{CAPTURES[key]}.npz') as f:
        good=(f['reject']==0)
        t=f['time'][good]-f['time'][0]
        q=f['quat'][good]
        rot=Rotation.from_quat(q[:,[1,2,3,0]])
        angles=(rot[0].inv()*rot).as_rotvec()
        raw=np.column_stack([f['q'][good],f['dq'][good],f['tau_est'][good],angles,f['gyro'][good]])
    if (not np.isfinite(raw).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
        or raw.shape!=(len(t),93) or t[0]!=0):
        raise ValueError('invalid capture')
    # Offline detrending only. No future simulated states enter the controller.
    lo=np.searchsorted(t,t-.025)
    hi=np.searchsorted(t,t+.025,side='right')
    cumulative=np.vstack([np.zeros(93),raw.cumsum(axis=0)])
    noise=raw-(cumulative[hi]-cumulative[lo])/(hi-lo)[:,None]
    grid=offset+np.arange(N)*.002
    if grid[-1]>t[-1]: raise ValueError('short trace')
    j=np.searchsorted(t,grid,side='right')-1
    values=np.column_stack([grid-t[j],noise[j]])
    values[:,89]+=np.radians(bias_deg)
    return np.ascontiguousarray(values,dtype=np.float64)
