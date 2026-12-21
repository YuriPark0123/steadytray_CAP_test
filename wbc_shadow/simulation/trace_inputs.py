"""Resample measured packet arrivals and correlated standing residuals for MuJoCo."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

FIELD=Path(__file__).resolve().parents[2]/'logs/wbc_shadow_live_1221'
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


def pitch_grasp(r,degrees):
    """Simulation initial-state stressor only. Keep feet and wrists stationary."""
    import mujoco as mj
    from common import support
    if not 0<degrees<=4: raise ValueError('unsupported pose')
    m,d=r.m,r.d
    mj.mj_forward(m,d)
    hands=[a['body'] for a in r.arms.values()]
    bodies=list(r.gait.feet)+hands
    position=d.xpos[bodies].copy()
    rotation=d.xmat[bodies].copy()
    before=d.qpos[r.qadr].copy()
    R=Rotation.from_quat(np.roll(d.qpos[3:7],-1))
    delta=np.radians(degrees)-R.as_euler('xyz')[1]
    R2=R*Rotation.from_rotvec([0.,delta,0.])
    hip=m.body('left_hip_pitch_link').pos
    d.qpos[:3]+=R.apply(hip)-R2.apply(hip)
    d.qpos[3:7]=np.roll(R2.as_quat(),1)
    d.qpos[np.asarray(r.qadr)[[0,6]]]-=delta
    d.qpos[r.qadr[14]]=max(r.q_lo[14]+.005,before[14]-.8*delta)
    # Match full 6D wrist frames at the new torso position.
    for a in r.arms.values():
        b=a['body']; i=bodies.index(b)
        for _ in range(10):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            err=np.r_[position[i]-d.xpos[b],
                      Rotation.from_matrix(rotation[i].reshape(3,3)@d.xmat[b].reshape(3,3).T).as_rotvec()]
            if np.linalg.norm(err)<1.e-9: break
            J=np.empty((6,m.nv))
            mj.mj_jacBody(m,d,J[:3],J[3:],b)
            dq=np.linalg.lstsq(J[:,a['dof']],err,rcond=1.e-8)[0]
            d.qpos[np.asarray(r.qadr)[a['idx']]]+=dq
    after=d.qpos[r.qadr]
    if np.any(after<r.q_lo) or np.any(after>r.q_hi):
        raise ValueError('joint limit in initial pose')
    r.q_des=r.q_des+(after-before)
    mj.mj_forward(m,d)
    np.testing.assert_allclose(d.xpos[bodies],position,atol=1.e-7)
    np.testing.assert_allclose(d.xmat[bodies],rotation,atol=1.e-7)
    force=support(r)
    if min(force)<=0 or min(r.post_contacts())<2 or r.desk_contacts:
        raise ValueError(('initial support',force,r.post_contacts()))
    print('pitch stressor',degrees,'initial foot and desk N',force,flush=True)
