"""Closed-loop plant smoke test. No robot adapters. Simulation time, not a latency benchmark."""
from pathlib import Path
import sys, os, json
sys.path.insert(0,os.environ['BOTTLE_ROOT'])
sys.path.insert(0,str(Path(os.environ["SIM_RUNTIME"]).resolve()))
from run import prepare, restore, HERE
from trace_inputs import pitch_grasp
from common import Receiver, Gravity, state, apply, Monitor, sample
from trials import previous
from wbc_shadow.field import Controller
import numpy as np

from scipy.spatial.transform import Rotation

def crouch(r,degrees):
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
    # Lower the floating pelvis and match both original sole frames at
    # a deeper knee angle. No external supports or simulated motor sensors.
    d.qpos[2]-=.020
    d.qpos[0]-=.020
    for i,b in enumerate(r.gait.feet):
        sl=slice(6*i,6*i+6)
        for _ in range(15):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            J=np.empty((6,m.nv))
            mj.mj_jacBody(m,d,J[:3],J[3:],b)
            e=np.r_[position[i]-d.xpos[b], Rotation.from_matrix(rotation[i].reshape(3,3)@d.xmat[b].reshape(3,3).T).as_rotvec()]
            if np.linalg.norm(e)<1.e-9: break
            d.qpos[np.asarray(r.qadr)[sl]]+=np.linalg.solve(J[:,np.asarray(r.vadr)[sl]],e)
    print('knees',np.degrees(d.qpos[np.asarray(r.qadr)[[3,9]]]),flush=True)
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


def run(scene, fault, lag):
    extra=scene.startswith('heldout')
    grip=HERE.parent/('desk_lift/extra_grips' if extra else 'transfer_ab/grips')/(scene+'.npz')
    r,api,bridge=restore(grip)
    ctl=Controller()
    try:
        prepare(r,api,bridge)
        deep=bool(os.getenv("DEEP"))
        (crouch if deep else pitch_grasp)(r,2.28)
        p,g=Receiver(), Gravity()
        p.reset()
        mon=Monitor(r)
        effort=r.d.ctrl[r.act_robot].copy()
        q,dq,quat,gyro=state(r)
        if deep:
            with np.load(Path(os.environ["BOTTLE_ROOT"])/"logs/1221_195216/steady_preflight.npz") as f:
                effort=f["standing_torque"][-1]
        hold=np.column_stack((q+effort/p.kp,dq,p.kp,p.kd,np.zeros(29),np.ones(29)))
        history=[]
        reason=''
        for k in range(4300):
            try:
                mon.observe(r,k*.002,lowering=bool(ctl.trip))
                q,dq,quat,gyro=state(r)
                if k%10==0 and not ctl.trip:
                    grav=g(q)
                    _,target=p.step_raw(q,dq,quat,gyro,previous(p,q,dq,effort,grav),sample(r))
                    p.check(target)
                s=(q,dq,quat,gyro,None,effort,k*.002)
                y=ctl.propose(s,hold,target,grav,s[-1],trip=8 if k==fault else 0,frame=k%10==0)
                history.append(y.copy())
                a,b,c,d,e=history[max(0,k-lag)].T
                effort=c*(a-q)+d*(b-dq)+e
                if abs(effort[[4,10]]).max()>=18: raise ValueError('ankle')
                apply(r,effort)
                if ctl.diag[8] and k>ctl.diag[5]+min(1299,ctl.diag[5]-1)+950:break
            except Exception as exc:
                reason=str(exc)
                break
        M=np.array(mon.rows)
        print('PLANT',json.dumps(dict(scene=scene,lag=lag, fault=fault,k=k,stop=reason,trip=ctl.trip,
            peak_mm=float(max(M[:,3])),desk_N=float(np.mean(M[-100:,10])),**mon.summary())),flush=True)
    finally:
        ctl.close()
        r.close()

if __name__=='__main__':
    for scene in sys.argv[1:]:run(scene,int(os.getenv('FAULT','-1')),int(os.getenv('LAG','1')))
