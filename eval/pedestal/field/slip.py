"""Report relative tray drift without attachment constraints, from separation to stop."""
from carry import HERE, resume, path, entry, ease, interp, fingers, mj, np, Rot, TaskFailure, sys, json
from trace_inputs import trace_inputs
from collections import deque

def test(case,mode='flat',x=.25,y=.149,angle=-2,thumb=0.,curl=.55,speed=.30,
         stiff=1.,blend=False,lag=2,force=0.,record=True,duration=8.,pad=None,solver=None,index=.055,
         experiment=None,output=None,force_start=5.1):
    r=resume(case)
    d,m,o=r.d,r.m,r.opt
    folder=HERE/case if output is None else output
    file=folder/mode
    review=getattr(experiment,"review",None)
    stabilize=getattr(experiment,"stabilize",None)
    obs_height=getattr(experiment,"object_half_height",.075)
    route,err=path(r,x,y,angle)
    rep=dict(case=case,mode=mode,x=x,y=y,angle=angle,thumb=thumb,curl=curl,speed=speed,
             stiff=stiff,blend=blend,lag_ms=lag*2,force=force,duration=duration,index=index,solver=solver,pad=pad,ik_mm=round(1000*err,2))
    off=None;start=None;ref=None;miss=0;rows=[];stop=''
    try:
        if solver is not None:m.opt.noslip_iterations=solver
        if err>.003:raise TaskFailure('IK')
        entry(r,route)
        if pad is not None:
            for j,name in enumerate(r.body_names):
                if name.startswith(("right_","left_")) and name.split("_")[1] in fingers and m.geom_contype[j]==2:m.geom_friction[j,0]=pad
        r.prepare_policy()
        cfg=r.cfg
        cfg.default_angles[cfg.policy_to_robot]=np.array([-.1,0,0,.3,-.2,0]*2+[0]*3+[0]*4+[-np.pi/2,0,0]+[0]*4+[np.pi/2,0,0],np.float32)
        fs,efs=r._history()
        action=np.zeros(29,np.float32)
        sensor=trace_inputs(o.trace)
        history=deque(maxlen=100);cam=deque(maxlen=1+round(o.camera/.02));queue=deque(maxlen=1+lag)
        p=r.tray_b;b=r.obj_b
        target=d.qpos[r.qadr].copy()
        if experiment is not None:experiment.setup(m,r.qadr)
        assert r.dt==.002
        last=round(duration/r.dt)
        for k in range(last+1):
            t=k*r.dt
            q=d.qpos[r.qadr];dq=d.qvel[r.vadr]
            history.append((q,dq,d.qpos[3:7].copy(),d.qvel[3:6].copy()))
            cmd=-speed*ease((t-4)/.5)*ease((7-t)/.5)
            if k%10==0:
                cam.append(r.P['get_object_pose'](d,m,obs_height))
                w=sensor[k%len(sensor)]
                a,h,qt,g=history[-min(len(history),1+round(w[0]/r.dt))]
                quat=(Rot.from_quat(qt[[1,2,3,0]])*Rot.from_rotvec(w[88:91])).as_quat()[[3,0,1,2]]
                velocity=np.array([cmd,0,0],np.float32)
                view=cam[0]
                if experiment is not None:
                    velocity,view=experiment.sample(t,velocity,view,a+w[1:30],quat)
                action,goal=r.P['pr'].compute_policy_action(policy=r.P['policy'],frame_stack=fs,
                    qj=(a+w[1:30]).astype(np.float32),dqj=(h+w[30:59]).astype(np.float32),
                    quat=quat.astype(np.float32),omega=(g+w[91:94]).astype(np.float32),cmd=velocity,
                    previous_action=action,config=cfg,object_obs=view,policy_type='distillation',encoder_frame_stack=efs)
                r.frames.append(d.qpos.copy());r.timing.append([d.time,'lift' if t<4 else 'walk'])
            queue.append(goal)
            if k>=lag:target=queue[0]
            u=cfg.kps*(target-q)-cfg.kds*dq
            arm_goal=interp(route[13:],(t-.55)/1.95)
            if stabilize is not None:
                arm_goal=stabilize(r,k,arm_goal)
            arm=stiff*r.kp[15:]*(arm_goal-q[15:])-np.sqrt(stiff)*r.kd[15:]*dq[15:]+d.qfrc_bias[r.vadr[15:]]
            weight=ease((t-2.65)/1)
            aweight=weight if blend else 0.
            u[15:]=(1-aweight)*arm+aweight*u[15:]
            if weight<1:
                r.q_des[15:]=arm_goal
                r.gait.control()
                hold=np.r_[d.ctrl[r.act_robot[:12]],-r.kp[12:15]*q[12:15]-r.kd[12:15]*dq[12:15]+d.qfrc_bias[r.vadr[12:15]]]
                u[:15]=weight*u[:15]+(1-weight)*hold
            d.ctrl[r.act_robot]=np.clip(u,-r.tau_lim,r.tau_lim)
            hand=np.r_[np.array([thumb,thumb*curl])*ease((t-1.25)/.9),np.array([index,.045,.058,.086])*ease(t/.5)]
            d.ctrl[r.act_hand]=hand;d.ctrl[r.act_hand_l]=hand
            d.xfrc_applied[p,0]=force if force_start<=t<force_start+.2 else 0.
            if experiment is not None:
                d.xfrc_applied[p,1]=experiment.side_force(t)
                cmd=float(velocity[0])
            support=False;contact=[set(),set()];side=[0,0];far=[set(),set()]
            for i,j in d.contact.geom:
                if i in (r.block,r.desk_id) or j in (r.block,r.desk_id):
                    other=i if j in (r.block,r.desk_id) else j
                    if m.geom_contype[other]==2:stop='obstacle '+r.body_names[other]
                if m.geom_bodyid[j]==p:i,j=j,i
                if m.geom_bodyid[i]!=p:continue
                if j==r.block:support=True
                if j==r.desk_id:stop='tray on desk'
                n=r.body_names[j]
                if not n.startswith(('left_','right_')):continue
                l=int(n.startswith('right_'));part=n.split('_')[1];contact[l].add(part)
                if part=='thumb' and i==m.geom('rim'+str(2+l)).id:side[l]=1
                if part in fingers and i==m.geom('rim0').id:far[l].add(part)
            R=d.xmat[p].reshape(3,3)
            rel=R.T@(d.xpos[b]-d.xpos[p]);dist=1000*np.linalg.norm(rel[:2])
            tilt=np.degrees(np.arccos(np.clip([R[2,2],d.xmat[b,8]],-1,1)))
            height=1000*(d.xpos[p,2]-o.desk-.10-o.thick/2)
            local=((d.xpos[r.hands]-d.xpos[p])@R)[:,:2]*1000
            if off is None and height-90*abs(R[2,0])-75*abs(R[2,1])>3 and not support:
                off=t;ref=local.copy()
            delta=np.zeros((2,2)) if off is None else ref-local
            slip=np.linalg.norm(delta,axis=1).max()
            if off is not None:
                if support:stop='stand recontact'
                miss=miss+1 if not all(contact) else 0
                if miss>=25:stop='lost hand'
                if slip>30:stop='drift'
            if k==2000:start=d.qpos[:2].copy()
            if max(tilt)>10:stop='tilt'
            if dist>15:stop='bottle shift'
            if d.qpos[2]<.60 or not np.isfinite(d.qpos).all():stop='base'
            if k==1500 and (off is None or height<20):stop='insufficient lift'
            if review and not stop:
                stop=review(r,k,dist,tilt,height,slip,support,off,u,arm,lag,stiff,pad)
            if k%5==0 or stop:
                rows.append([t,cmd,height,*tilt,dist,*d.qpos[:3],slip,*delta.ravel(),*side,*map(len,far),*map(len,contact),int(support),u[4],u[10]])
            if stop or k==last:break
            mj.mj_step(m,d)
        data=np.array(rows);walk=1000*(d.qpos[:2]-start) if start is not None else np.zeros(2)
        if not stop and (walk[0]>-200 or np.ptp(data[-50:,6:8],axis=0).max()>.020):stop='retreat or stop'
        rep.update(off=off,end=t,max_lift=data[:,2].max(),tilt=data[:,3].max(),bottle=data[:,4].max(),shift=data[:,5].max(),
                   drift=data[:,9].max(),dx=walk[0],dy=walk[1],thumb_both=int(data[:,14:16].min(axis=1).sum()),
                   far=int(data[:,16:18].max()),ankle=np.abs(data[:,21:23]).max())
        if experiment is not None:
            rep.update(experiment.result(data))
        np.savetxt(str(file)+'.csv',data,delimiter=',',fmt='%.6f',comments='',header='t,vx,height_mm,tray_deg,bottle_deg,bottle_mm,x,y,z,drift_mm,Lx,Ly,Rx,Ry,thumbL,thumbR,farL,farR,partsL,partsR,support,ankleL,ankleR')
    except TaskFailure as e:stop=str(e)
    finally:r.close()
    rep.update(stop=stop)
    if record:np.savez_compressed(str(file)+'.npz',q=r.frames,t=[v[0] for v in r.timing])
    print(json.dumps(rep),flush=True)
    (folder/(mode+'.json')).write_text(json.dumps(rep,indent=2)+'\n')
if __name__=='__main__':
    for arg in sys.argv[1:]:test(**json.loads(arg))
