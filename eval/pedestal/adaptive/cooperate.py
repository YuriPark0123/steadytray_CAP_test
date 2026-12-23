"""Opposing fingertip contacts, free objects, MuJoCo only. No external forces."""
from dataclasses import dataclass
from scipy.spatial.transform import Rotation
from grips import mj, np, TaskFailure
from gait import ease
from reflex import GripFeedback


class PathError(TaskFailure):
    """A path is inadmissible. Only preflight failures allow replanning."""


def contacts(r, d):
    hands = set()
    landed = False
    m = r.m
    for a, b in d.contact.geom:
        if m.geom_contype[b] == 2:
            a, b = b, a
        obj = m.geom_bodyid[b]
        if m.geom_contype[a] == 2:
            name = m.body(m.geom_bodyid[a]).name
            if obj == r.tray_b or b in (r.block, r.desk_id):
                raise PathError('obstacle contact ' + name+' '+m.geom(b).name+' '+str(d.geom_xpos[a].round(3)))
            if obj == r.obj_b:
                side,_,part = name.partition('_')
                if side not in ('left','right') or part.split('_')[0] not in ('index','middle','ring','pinky'):
                    raise PathError('unexpected object contact ' + name)
                hands.add(side)
        if {m.geom_bodyid[a], obj} == {r.tray_b, r.obj_b}:
            landed = True
    return len(hands), landed


@dataclass
class Route:
    segments: list
    worst: float = 0.

    def joint(self, label, start, end, seconds):
        n = round(seconds/.02)
        self.segments.append((label, [start+(end-start)*ease(i/n) for i in range(1,n+1)]))


def build(r, can, tray, program, pitch, lean, offset):
    opening, squeeze, lift_mm = program.opening, program.squeeze, sum(program.lifts)
    home = r.q_des.copy()
    obj = can['pos']
    dest = tray['pos']
    top = can['top'][2]
    radius = can['radius']
    dz = tray['surface_z'] - top + can['height']
    if not (.04 < dz < .13 and dest[1]-obj[1] > .15 and lift_mm/1000 > dz+.039):
        raise PathError('no clearance over tray rim')
    route = Route([])
    via = home.copy()
    via[15:22] = [.82,.42,.56,-.42,0,0,0]
    ready = home.copy()
    ready[15:22] = [.72,.48,.56,-.82,0,0,0]
    up = ready.copy()
    up[15:22] = [-.20,.24,0,-.45,0,0,0]
    up[22:] = [-.20,-.24,0,-.45,0,0,0]
    route.joint('elbow',home,via,1.5)
    route.joint('ready',via,ready,1.6)
    route.joint('raise',ready,up,1.8)

    # Per-wrist pose from the detected object and the opposed finger planes.
    def solve(point, seed):
        x,y,z,angle,gap,yaw = point
        q = seed.copy()
        q[12] = yaw
        q[14] = home[14] - lean*np.clip((y-obj[1])/(dest[1]-obj[1]),0.,1.)
        R = Rotation.from_euler('y',angle,degrees=True).as_matrix()
        targets = {hand: (np.array([x,y,z])+R@[-.188,sign*gap,0], R)
                   for hand,sign in [('left',1),('right',-1)]}
        q,e = r.wrist_ik(targets,q,iters=35)
        if not np.isfinite(q).all() or not e <= .0015:
            raise PathError('dual wrist IK')
        route.worst = max(route.worst,e)
        return q

    pre = np.array([*obj[:2],top-.008, pitch,radius+.022+opening*.001,-.34])
    pre[1] -= .003
    pre[2] += .018
    high = pre.copy()
    high[2] += .054
    seed = ready.copy()
    for i in range(2):
        seed[15+i*7:22+i*7] = [0,.25*(1-2*i),0,-.4,0,.6,0]
    over = solve(high,seed)
    route.joint('over',up,over,2.5)

    def stroke(label,start,end,seconds,bow=0.):
        n = round(seconds/.02)
        q = route.segments[-1][1][-1]
        seq = []
        for i in range(1,n+1):
            w = ease(i/n)
            point = start+(end-start)*w
            point[0] += bow*np.sin(np.pi*w)
            next_q = solve(point,q)
            if np.max(np.abs(q-next_q)) > .055:
                raise PathError('discontinuous joint path')
            q = next_q
            seq.append(q)
        route.segments.append((label,seq))

    stroke('descend',high,pre,1.3)
    closed = pre.copy()
    closed[1] = obj[1]
    closed[2] = top-.003
    closed[4] = radius+.022-squeeze*.001
    near = pre.copy()
    near[2] = top+.003
    near[4] = radius+.026
    stroke('descend',pre,near,.5)
    stroke('grip',near,closed,1.2)
    lift = closed.copy()
    lift[0] += .045
    lift[2] += lift_mm*.001+.004
    lift[3] -= 1.
    last = closed
    for fraction in np.cumsum(program.lifts)/lift_mm:
        waypoint = closed + (lift-closed)*fraction
        # Take up compliance at a short proof lift, without adding to the final rise.
        waypoint[2] += .008*(1-fraction)
        seconds = max(.7,2*(waypoint[2]-last[2])/(lift[2]-closed[2]))
        stroke('lift',last,waypoint,seconds)
        last = waypoint
    place = lift.copy()
    place[:2] = dest[:2]+[.09,0]
    place[-1] = .18
    stroke('transfer',lift,place,3.,.03)
    land = place.copy()
    land[:2] = dest[:2]-[offset,.0045]  # release drift measured on 94 and 100 mm cylinders
    land[2] = closed[2]+dz+.003
    stroke('lower',place,land,1.76)
    free = land.copy()
    free[4] = radius+.05
    stroke('release',land,free,1.)
    # Lift apart and retract. Do not swing either arm through the placed object.
    far = free.copy()
    far[0] += .07
    far[2] += .043
    far[3] -= 8
    stroke('clear',free,far,1.2)
    route.joint('withdraw',route.segments[-1][1][-1],up,2.3)
    # Fold both elbows away from the desk before the walking controller
    # requests home. Directly lowering the right ready pose crosses the edge.
    mirror = np.array([1,-1,-1,1,-1,1,-1])
    ready[22:] = ready[15:22]*mirror
    via[22:] = via[15:22]*mirror
    route.joint('ready',up,ready,1.8)
    route.joint('elbow',ready,via,1.6)
    route.joint('home',via,r.home_q,1.5)
    fk = mj.MjData(r.m)
    fk.qpos[:] = r.d.qpos
    for label,seq in route.segments:
        for q in seq:
            fk.qpos[r.qadr] = q
            mj.mj_forward(r.m,fk)
            try:
                count,_ = contacts(r,fk)
            except PathError as exc:
                raise PathError(f'{label} {exc}') from exc
            if count and label in ('elbow','ready','raise','over','descend'):
                raise PathError('early contact '+label)
    return route


def plan(r, can, tray, program):
    failures = []
    for pitch,lean,offset in [(28,.15,.010),(28,.155,.010),(29,.152,.007),(29,.14,.004)]:
        try:
            route = build(r,can,tray,program,pitch,lean,offset)
        except PathError as exc:
            failures.append(str(exc))
            continue
        return route, dict(pitch=pitch,lean=lean,offset=offset,worst_ik=route.worst,rejected=failures)
    raise PathError('no whole path '+str(failures))


def inward(r, q, meters):
    """Small opposing fingertip position offsets. No object force commands."""
    jac=np.zeros((3,r.m.nv))
    for side,sign in [('left',-1),('right',1)]:
        arm=r.arms[side]
        b=arm['body']
        tip=r.d.xpos[b]+r.d.xmat[b].reshape(3,3)[:,0]*.188
        mj.mj_jac(r.m,r.d,jac,None,tip,b)
        J=jac[:,arm['dof']]
        delta=J.T@np.linalg.solve(J@J.T+.001*np.eye(3),[0.,sign*meters,0.])
        idx=arm['idx']
        q[idx]=np.clip(q[idx]+np.clip(delta,-.012,.012),r.q_lo[idx],r.q_hi[idx])


def execute(r, route, events, program, *, feedback=False, disturb=None):
    regulator=GripFeedback(feedback)
    tips=[r.m.body(side+'_'+finger+'_touch_link').id for side in ('left','right')
          for finger in ('middle','ring')]
    expected = iter(np.cumsum(program.lifts))
    start = r.d.xpos[r.obj_b,2]
    stable = lost = 0
    released = False
    for label,seq in route.segments:
        r.phase = label
        row = dict(kind='motion',phase=label,t=r.d.time,peak_tilt=0.,both_samples=0,samples=0)
        events.append(row)
        for q in seq:
            r.q_des[:] = q
            for _ in range(2):
                if disturb:
                    disturb(r,label,row["samples"])
                if regulator.bias:
                    r.q_des[:]=q
                    inward(r,r.q_des,regulator.bias)
                r.step(.01)
                count,landed = contacts(r,r.d)
                tilt = np.degrees(np.arccos(np.clip(r.d.xmat[r.obj_b,8],-1,1)))
                stable = stable+1 if count==2 else 0
                lost = lost+1 if count<2 else 0
                row.update(peak_tilt=max(row['peak_tilt'],tilt),both_samples=row['both_samples']+int(count==2),
                           samples=row['samples']+1,stable_ms=10*stable,landed=landed,
                           rise_mm=1000*(r.d.xpos[r.obj_b,2]-start),end=r.d.time)
                relative_mm=1000*(r.d.xpos[r.obj_b,2]-np.mean(r.d.xpos[tips,2]))
                was_active=regulator.correction
                regulator.sample(label,relative_mm,count==2)
                row.update(peak_drop_mm=float(regulator.peak),squeeze_mm=round(1000*regulator.bias,3))
                if regulator.correction and not was_active:
                    row['adjusted_at']=r.d.time
                if released and not landed:
                    raise TaskFailure('lost tray support while withdrawing')
                if not tilt<10:
                    raise TaskFailure('upright contract lost')
                if label in ('lift','transfer','lower') and lost>=3 and not (label=='lower' and landed):
                    raise TaskFailure('bilateral support lost')
                if count and label not in ('grip','lift','transfer','lower','release'):
                    raise TaskFailure('unexpected contact '+label)
        print(row,flush=True)
        if label=='grip' and stable*10<program.check_ms:
            raise TaskFailure('both contacts required before lift')
        if label=='lift':
            goal = next(expected)
            row['expected_mm'] = int(goal)
            if row['rise_mm']<max(140 if goal==sum(program.lifts) else .5*goal,goal-10) or stable<5:
                raise TaskFailure('lift verification')
        if label=='lower' and not landed:
            raise TaskFailure('tray support required before release')
        if label=='release' and (count or not landed):
            raise TaskFailure('release not confirmed')
        if label=='release':
            released = True
