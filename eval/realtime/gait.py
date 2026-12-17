"""MuJoCo G1 torque control. No root forces, pose writes or world motion."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from api import TaskFailure


def ease(u):
    s = np.clip(u, 0., 1.)
    return s**3*(10-15*s+6*s*s)


def reference(start, delta, dt, speed):
    """Plan alternating foot placements, then preview the pressure path with a LIPM."""
    count = max(1, int(np.ceil(np.linalg.norm(delta) / min(.065, speed*1.1))))
    transfer, swing = .42, .48
    period = transfer+swing
    lead = .85
    end = lead + 2*count*period
    t = np.arange(0, end+1.35, dt)
    foot = np.tile(start, (len(t), 1, 1))
    left = np.full(len(t), .5)
    first = int(delta[1] > 0)
    prev = .5
    for k in range(2*count):
        side = (first+k)%2
        a = lead+k*period
        left += (side-prev)*ease((t-a)/transfer)
        prev = side
        u = (t-a-transfer)/swing
        foot[:,side,:2] += ease((u-.05)/.9)[:,None]*delta/count
        foot[:,side,2] += .019*np.sin(np.pi*np.clip(u, 0, 1))**2
    left += (.5-prev)*ease((t-end)/transfer)
    zmp = left[:,None]*foot[:,0,:2]+(1-left[:,None])*foot[:,1,:2]
    zmp[:,0] += .026
    # Discrete inverse of p - h/g p'' with stationary boundary conditions.
    a = np.exp(-np.sqrt(9.81/.70)*dt)
    p = zmp.copy()
    for i in range(1,len(t)):
        p[i] = a*p[i-1]+(1-a)*p[i]
    for i in range(len(t)-2,-1,-1):
        p[i] = a*p[i+1]+(1-a)*p[i]
    height = .7842-.034*(ease(t/.8)-ease((t-end-.45)/.8))
    ref = np.column_stack((p,height,foot.reshape(len(t),6)))
    vel = np.gradient(ref,dt,axis=0)
    return np.column_stack((ref,vel,np.gradient(vel,dt,axis=0),left))


class Gait:
    def __init__(self,r):
        self.r = r
        m,d = r.m,r.d
        d.eq_active[r.weld] = 0
        mujoco.mj_forward(m,d)
        self.feet = [m.body(f'{s}_ankle_roll_link').id for s in ('left','right')]
        self.origin = d.xpos[self.feet].copy()
        self.J = np.empty((12,m.nv))
        self.M = np.empty((m.nv,m.nv))
        self.target = np.r_[d.qpos[:3],self.origin.ravel(),np.zeros(18),.5]
        self.sequence = None
        self.i = 0

    def plan(self,dx,dy,speed):
        self.sequence = reference(self.target[3:9].reshape(2,3),np.array([dx,dy]),self.r.dt,speed)
        self.i = 0

    def control(self):
        r = self.r
        d,m = r.d,r.m
        if self.sequence is not None:
            self.target = self.sequence[self.i]
            self.i += 1
            if self.i >= len(self.sequence):
                self.sequence = None
        row = self.target
        J = self.J
        for i,b in enumerate(self.feet):
            mujoco.mj_jacBody(m,d,J[6*i:6*i+3],J[6*i+3:6*i+6],b)
        mujoco.mj_fullM(m,self.M,d.qM)
        acc = np.zeros(18)
        acc[:3] = row[18:21]+np.array([80,80,600])*(row[:3]-d.qpos[:3])+np.array([17,17,45])*(row[9:12]-d.qvel[:3])
        rotations = Rotation.from_matrix(d.xmat[[r.pelvis,*self.feet]].reshape(-1,3,3)).as_rotvec()
        acc[3:6] = -800*rotations[0]-52*d.qvel[3:6]
        speed = J[:,:18]@d.qvel[:18]
        for i,b in enumerate(self.feet):
            k = slice(6*i,6*i+6)
            j = slice(6+6*i,12+6*i)
            h = 3+3*i
            task = np.empty(6)
            task[:3] = row[h+18:h+21]+2200*(row[h:h+3]-d.xpos[b])+86*(row[h+9:h+12]-speed[k][:3])
            task[3:] = -1800*rotations[i+1]-80*speed[k][3:]
            acc[j] = np.linalg.solve(J[k,j],task-J[k,:6]@acc[:6])
        force = self.M[:18,:18]@acc+d.qfrc_bias[:18]-d.qfrc_passive[:18]
        # Contact wrench about each ankle. Split roll moment across the support polygon.
        wrench = np.zeros((2,6))
        w = row[-1]
        wrench[0,:3] = w*force[:3]
        wrench[1,:3] = (1-w)*force[:3]
        diff = force[:6]-J[:,:6].T@wrench.ravel()
        shift = np.clip(diff[3]/(d.xpos[self.feet[0],1]-d.xpos[self.feet[1],1]),-w*force[2],(1-w)*force[2])
        if w < .001 or w > .999: shift = 0.
        wrench[0,2] += shift
        wrench[1,2] -= shift
        moment = d.xmat[r.pelvis].reshape(3,3)@(force[:6]-J[:,:6].T@wrench.ravel())[3:]
        wrench[0,3:] = w*moment
        wrench[1,3:] = (1-w)*moment
        tau = force[6:]-J[:,6:18].T@wrench.ravel()
        d.ctrl[r.act_robot[:12]] = tau


class Floating:
    """Frame for CaP is gravity-aligned with its XY origin at the pelvis."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.gait = Gait(self)
        self.walks = []
        self.monitor = []
        self.floor = self.m.geom('floor').id

    def _ctrl(self):
        super()._ctrl()
        if self.mode == 'cap':
            self.gait.control()
            if self.d.eq_active[self.weld] or self.d.qpos[2]<.65 or self.d.xmat[self.pelvis,8]<.92:
                raise TaskFailure("unsupported floating base")

    def origin_xy(self):
        return np.array([*self.d.qpos[:2],0.])

    def desk_edge_x(self):
        return super().desk_edge_x()-self.d.qpos[0]

    def camera_frame(self):
        f = super().camera_frame()
        f.cam_pos -= self.origin_xy()
        return f

    def palm_pose(self,q=None):
        pos,rot = super().palm_pose(q)
        return pos-self.origin_xy(),rot

    def ik(self,pos,*args,**kwargs):
        return super().ik(pos+self.origin_xy(),*args,**kwargs)

    def tray_pose_gt(self):
        pos,yaw = super().tray_pose_gt()
        return pos-self.origin_xy(),yaw

    def world_targets(self,targets):
        return {s:(p+self.origin_xy(),rot) for s,(p,rot) in targets.items()}

    def wrist_ik(self,targets,*args,**kwargs):
        return super().wrist_ik(self.world_targets(targets),*args,**kwargs)

    def servo_wrists(self,targets,*args,**kwargs):
        return super().servo_wrists(self.world_targets(targets),*args,**kwargs)

    def approach_obstacle(self,waypoints,top,yaw):
        return super().approach_obstacle(waypoints,top+self.origin_xy(),yaw)

    def standing_support(self):
        d = self.d
        contact = {self.m.geom_bodyid[b if a==self.floor else a] for a,b in d.contact.geom
                   if self.floor in (a,b)}
        return (not d.eq_active[self.weld] and self.mode=='cap' and self.gait.sequence is None
                and all(b in contact for b in self.gait.feet) and d.xmat[self.pelvis,8]>.995
                and np.linalg.norm(d.qvel[:3])<.025 and np.linalg.norm(d.qvel[3:6])<.10)

    def walk(self,dx,dy,speed=.15,carry=()):
        if not self.standing_support() or any(self.post_contacts()) or self.desk_contacts:
            raise TaskFailure('walk requires stationary support and clear hands or a can')
        if not np.isfinite([dx,dy,speed]).all() or not 0<speed<=.15 or np.hypot(dx,dy)>.43:
            raise TaskFailure('invalid displacement')
        d = self.d
        held = 'object' in carry
        start = self.origin_xy()
        event = dict(start=d.time,holding=held,goal=[float(dx),float(dy)],settled=False)
        self.walks.append(event)
        if held:
            palm,rot = self.palm_pose(self.q_des)
            ep,er = self.move_palm(palm+[0,0,.04],rot,duration=.75)
            if ep>.005: raise TaskFailure("could not achieve walking clearance")
        self.gait.plan(dx,dy,speed)
        good = lost = 0
        for _ in range(len(self.gait.sequence)//10+100):
            self.step(.02)
            touch = self.tactile()
            fingers = sorted(k for k,v in touch.items() if v and k!='palm')
            grip = 'thumb' in fingers and len(fingers)>=3
            lost = lost+1 if held and not grip else 0
            good = good+1 if self.standing_support() else 0
            self.monitor.append(dict(t=d.time,held=held,fingers=fingers,omega=d.qvel[3:6].tolist(),
                                     pelvis=d.qpos[:3].tolist(),stable_samples=good))
            if self.desk_contacts or lost>=3 or (not held and any(touch.values())):
                raise TaskFailure('lost grip during walk' if lost else 'unexpected contact during walk')
            if good>=10:
                event.update(end=d.time,settled=True,actual=(self.origin_xy()-start)[:2].tolist())
                return
        raise TaskFailure('no stable 200 ms double support after walk')


class WalkingAPI:
    def _stance_error(self,name,info):
        dx,dy = super()._stance_error(name,info)
        # The language plan places at center. Keep the bent knees back from the desk.
        if name=='tray':
            dx = info['pos'][0]-.39
        return dx,dy

    def replan(self, evidence):
        # Deterministic simulation trials replay this bounded recovery.
        return "walk_then_reobserve"

    def clear_for_recovery(self):
        r=self.robot
        return (not self.holding and not self.held and not r.desk_contacts and not any(r.post_contacts())
                and not any(r.tactile().values()) and r.standing_support())

    def _approach_can(self, tries):
        from approach_vision import front_edge
        from api import MIN_DESK_CLEAR
        can = super()._approach_can(tries)
        xy = np.array(can['pos'][:2])
        # The far edge of the arm workspace can force a near-singular reach even
        # when endpoint IK converges. Reposition from the empty-hand stance only.
        if xy[0] <= .412 or abs(xy[1]+.22) <= .015:
            return can
        if not self.clear_for_recovery():
            self.fail('cannot recover reach with occupied hand or unstable stance')
        edge = front_edge(self.robot.camera_frame())
        delta = xy-[.40,-.22]
        if edge is None or edge-delta[0]<MIN_DESK_CLEAR:
            delta[0]=0.  # only lateral movement without visible depth edge
        if not .01<=np.linalg.norm(delta)<=.10:
            self.fail('insufficient clearance for reach recovery')
        evidence = dict(fault='outside_pick_envelope',can_xy=xy.tolist(),desk_edge=edge,
                        delta=delta.tolist(),limit_x=.412,empty=True,stable=True)
        self._log('monitor_fault','pick_can',evidence)
        decision = self.replan(evidence)
        self._log('recovery_decision',decision,evidence)
        if decision!='walk_then_reobserve' or not self.clear_for_recovery():
            self.fail('reach recovery refused')
        seen = self.detect('can')
        edge = front_edge(self.robot.camera_frame())
        if (not seen or not np.linalg.norm(xy-seen['pos'][:2])<.01 or seen['tilt_deg']>15
                or (delta[0]>0 and (edge is None or edge-delta[0]<MIN_DESK_CLEAR))):
            self.fail('reach evidence changed before step')
        self.desk_edge = edge
        self.walk(*delta)
        fresh = super()._approach_can(0)
        if fresh["pos"][0]>.412 and abs(fresh["pos"][1]+.22)>.015:
            self.fail('could not recover pick stance')
        self._log('recovery_complete','pick_can',dict(pos=fresh['pos'].tolist()))
        return fresh
