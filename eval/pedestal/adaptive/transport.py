"""Restore the actual placed state. Force and geometry checks here are simulation-only."""
from collections import deque
import json
from types import SimpleNamespace
from pathlib import Path
import sys

from grips import np, mj
from selector import HERE
from perturb import Experiment, test
from resilience import Supervisor


def loads(r):
    """Signed vertical tray reaction on each hand from MuJoCo contact forces."""
    out=np.zeros(2)
    wrench=np.empty(6)
    for i,contact in enumerate(r.d.contact):
        a,b=contact.geom
        if r.m.geom_bodyid[b]==r.tray_b:
            hand,sign=a,1
        elif r.m.geom_bodyid[a]==r.tray_b:
            hand,sign=b,-1
        else:
            continue
        name=r.body_names[hand]
        if not name.startswith(('left_', 'right_')):continue
        mj.mj_contactForce(r.m,r.d,i,wrench)
        out[int(name.startswith('right_'))]+=sign*(contact.frame.reshape(3,3).T@wrench[:3])[2]
    return out


class ReviewedCarry(Experiment):
    def __init__(self,height,folder,enabled=True,push=0.,onset=5.1):
        super().__init__(SimpleNamespace(output=folder,name="transport",onset=onset,push=push,dropout=0.,feedback=True,
                                         speed=.35,brake=.5,tail=.5,turn=3.,gain=7.))
        self.object_half_height=height/2000
        self.guard=Supervisor(combined=True)
        self.window=deque(maxlen=50)
        self.reviews=[]
        self.enabled=enabled
        self.offset=0.
        self.scale=1.
        self.slow_until=-1.
        self.corrections=[]

    def stabilize(self,r,k,arm_goal):
        # Keep the original transfer until both arms are supporting the tray.
        # Positive tray roll means the left edge is high. Increasing elbow
        # pitch lowers that hand. Equal opposite offsets preserve mean height.
        if k<2000 or not self.enabled:
            return arm_goal
        if k%5==0:
            roll=np.arcsin(np.clip(r.d.xmat[r.tray_b,7],-1,1))
            target=np.clip(.24*np.sign(roll)*max(abs(roll)-np.radians(2),0.),-.019,.019)
            self.offset+=float(np.clip(.09*(target-self.offset),-.00065,.00065))
        arm_goal[[3,10]] += [self.offset,-self.offset]
        return arm_goal

    def sample(self,t,cmd,view,joints,quat):
        cmd,view=super().sample(t,cmd,view,joints,quat)
        if self.enabled and t>=4:
            target=.80 if t<self.slow_until else 1.
            self.scale+=float(np.clip(target-self.scale,-.08,.025))
            cmd[0]*=self.scale
            self.log[-1][3]=float(cmd[0])
        return cmd,view

    def review(self,r,k,dist,tilt,height,slip,support,off,u,arm,lag,stiff,pad):
        if k<1275:return ''
        self.window.append([*loads(r),height])
        if k<1325 or (k-1325)%10:return ''
        window=np.array(self.window)
        left,right=window[:,:2].mean(axis=0)
        zspan=np.ptp(window[:,2])
        margin=float(np.min((r.tau_lim-np.abs(u))[[4,10,12,13,14]]))
        both=bool(min(left,right)>.25)
        clear=off is not None and not support and bool(height>=20)
        stable=bool(zspan<5 and clear and both)
        now=2*k
        if self.enabled and k>=2000 and (max(tilt)>6.5 or dist>10 or
                (slip>7 and slip-self.corrections[-3]["slip_mm"]>2)):
            self.slow_until=k*.002+.28
        if self.enabled:
            self.corrections.append(dict(ms=now,roll_offset_rad=self.offset,speed_scale=self.scale,
                                         tilt_deg=float(tilt[0]),slip_mm=float(slip),center_mm=float(dist)))
        sig=dict(center_error=dict(value=float(dist),error=0.,unit='mm',step=now,valid_until=now),
                 stable_window=stable, history_ready=k>=1000,transfer_margin_ok=margin>=0,
                 handoff_observed=stable and margin>=0, bottle_upright=bool(tilt[1]<=10),
                 bottle_on_tray=bool(any(set(r.m.geom_bodyid[c.geom])=={r.tray_b,r.obj_b}
                                         for c in r.d.contact)),
                 tray_stable=bool(tilt[0]<=10), arm_support_live=bool(np.isfinite(arm).all()
                                    and np.allclose(u[15:],arm)),
                 both_supported=both,pedestal_clear=clear,relative_motion_ok=bool(slip<=30),
                 balance_ok=bool(r.d.qpos[2]>=.60 and r.d.xmat[r.pelvis,8]>.94),
                 state_fresh=bool(np.isfinite(r.d.qpos).all()),swept_path_clear=not r.desk_contacts,
                 # This fixture contains only a desk ahead of the robot and clear floor behind.
                 route_valid=bool(r.d.xpos[r.tray_b,0]>r.d.qpos[0] and r.d.qpos[0]<r.opt.edge),
                 policy_delay_ms=lag*2,combined_support_verified=stiff==.85 and pad==.9)
        v=self.guard.update(now,now,sig,candidate="steadytray",active=bool(self.reviews))
        self.reviews.append(dict(ms=now,decision=v.status,reasons=list(v.reasons),
                                 left_N=round(float(left),2),right_N=round(float(right),2),
                                 zspan_mm=round(float(zspan),2),margin_Nm=round(margin,2)))
        return '' if v.status=='eligible' else 'monitor: '+','.join(v.reasons)


def carry(folder, *, output=None, enabled=True, push=0., onset=5.1):
    cap=json.loads((folder/'cap.json').read_text())
    if (cap["stop"] or not cap["placed"] or not cap["carry_requested"]
            or cap['events'][-1]['kind']!='aligned'):
        raise ValueError('conditional transfer not available')
    height=next(e['rechecked']['fit_height_mm'] for e in reversed(cap['events']) if e['kind']=='decision')
    output=output or folder
    output.mkdir(exist_ok=True,parents=True)
    probe=ReviewedCarry(height,output,enabled,push,onset)
    test(str(folder.resolve()),mode='transport',y=.182,thumb=.9,curl=.2,duration=10,index=.24,
         pad=.9,stiff=.85,speed=.35,experiment=probe,output=output)
    (output/'corrections.json').write_text(json.dumps(probe.corrections,indent=1))
    (output/'monitor.json').write_text(json.dumps(probe.reviews,indent=1))
    print('HANDOFF',probe.reviews[:1],probe.reviews[-1:])
    return json.loads((output/'transport.json').read_text())


if __name__=='__main__':
    carry(Path(sys.argv[1]))
