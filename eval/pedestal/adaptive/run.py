"""Simulated adaptive grasp, release, and optional conditional transport. One process per trial."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from grips import (C, CarrySkills, TaskFailure, attempt, configure, init, mj, np, scene, size)
from selector import PRESETS, ProgramError, check, inspect, selector
import cooperate
from program import compile_calls, InvalidProgram
from perception import object_from_tag, tray_from_tag

CASES = dict(stuck_thumb=(80,150,20,False),weak_thumb=(80,150,20,False),upsize=(80,150,20,False),swap=(80,150,20,False),wide=(80,150,20,False), slim=(46,130,35,False), carton=(62,145,45,True),
             small=(54,130,35,False), oversize=(100,150,50,False), large=(94,150,50,False), beyond=(112,150,50,False))


def clean(obj):
    return json.loads(json.dumps(obj, allow_nan=False, default=lambda x:x.tolist()))


def observe(api):
    r=api.robot
    obs=size(api)
    can=api.approach("can")
    obs.update(stationary=bool(r.standing_support()),reachable={},approach_checked={},
               position_mm=(can['pos']*1000).round(1).tolist(), tilt_deg=round(float(can['tilt_deg']),2))
    # Kinematic screening of both segments against modeled desk and pedestal.
    fk=mj.MjData(r.m)
    for key,(_,_,angle,_) in PRESETS.items():
        try:
            plan=api.plan_side_grasp(can,approach_deg=angle)
        except TaskFailure:
            obs['reachable'][key]=obs['approach_checked'][key]=False
            continue
        obs['reachable'][key]=bool(plan.ik_err<.01)
        clear=True
        q=r.q_des.copy()
        fk.qpos[:]=r.d.qpos
        for pose in (plan.pregrasp,plan.grasp):
            target,_,_=r.ik(pose.pos,pose.R,q0=q,iters=300)
            for joint in np.linspace(q,target,12):
                fk.qpos[r.qadr]=joint
                mj.mj_forward(r.m,fk)
                for a,b in fk.contact.geom:
                    if b in (r.desk_id,r.block):a,b=b,a
                    if a in (r.desk_id,r.block) and r.m.geom_contype[b]==2:clear=False
            q=target
        obs['approach_checked'][key]=clear
    return clean(obs),can


def prepare_exchange(api,folder,shape):
    # Compile meshes before inference so replacing an object does not stall
    # the online observer. Restore the active perception model until the swap.
    from types import SimpleNamespace
    from chain import setup
    width,height,grams,box=shape
    opts=SimpleNamespace(**dict(vars(api.robot.opt),width_mm=width,height_mm=height,grams=grams,box=box))
    try:
        return init(opts,folder/'next.xml')
    finally:
        setup(api.robot.opt)


def swap_target(api,folder,new):
    """Injected external replacement at rest. Preserve robot, desk, tray, clock and all joint states."""
    from chain import setup
    old=api.robot
    if not api.clear_for_recovery() or old.phase!='inference':
        raise TaskFailure("fixture can only be exchanged while idle")
    (folder/'sim.xml').rename(folder/'before.xml')
    (folder/'next.xml').rename(folder/'sim.xml')
    setup(new.opt)
    height=new.opt.height_mm
    mask=mj.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mj.mj_stateSize(old.m,mask))
    assert len(state)==mj.mj_stateSize(new.m,mask)
    mj.mj_getState(old.m,old.d,state,mask)
    mj.mj_setState(new.m,new.d,state,mask)
    idx=new.m.joint('object_free').qposadr[0]
    new.d.qpos[idx+2]+=(height-old.opt.height_mm)/2000
    mj.mj_forward(new.m,new.d)
    assert np.array_equal(old.d.qpos[:idx],new.d.qpos[:idx]) and new.d.time==old.d.time
    for attr in ('q_des','hand_des','hand_des_l','_steps','frames','timing','phase','cameras'):
        setattr(new,attr,getattr(old,attr))
    new.gait.target=old.gait.target.copy()
    old.close()
    api.robot=new
    return new


def sense(api,engine):
    obs,can=observe(api)
    tray=None
    if 'compose' in engine.registry.items:
        tray=api.detect('tray')
        obs.update(tray_mm=(tray['pos']*1000).round(1).tolist() if tray else None,
                   tray_half_mm=(tray['half_size']*1000).round(1).tolist() if tray else None,
                   hands=['left','right'])
    return obs,can,tray


def dispatch_program(plan, key, latest, events):
    """A new controller name must not let a failed wrap run twice."""
    generated=None
    if key=='compose':
        generated=compile_calls(plan['parameters'][key]['program'],latest)
        current=generated.wrap
    else:
        current=PRESETS[key][:3]
    if current and any(tuple(e.get('targets',()))==current for e in events if e["kind"]=="grip"):
        raise InvalidProgram("previously attempted wrap")
    return generated


def passive_change(api, before):
    """One RGB-D frame only, with no grasp configuration, approach or walk."""
    frame=api.robot.camera_frame()
    tags=api._det.detect(frame)
    if C.TAG_OBJECT_ID not in tags or C.TAG_TRAY_ID not in tags:
        return 'visibility'
    tag=tags[C.TAG_OBJECT_ID]
    try:
        geom=size(api,(frame,tag))
    except TaskFailure:
        return 'visibility'
    obj=object_from_tag(tag)
    tray=tray_from_tag(tags[C.TAG_TRAY_ID])
    if (geom['profile']!=before['profile'] or abs(geom['fit_mm']-before['fit_mm'])>4
            or abs(geom['fit_height_mm']-before['fit_height_mm'])>5):
        return 'geometry'
    if np.linalg.norm(obj['pos']*1000-before['position_mm'])>10 or obj['tilt_deg']>8:
        return 'object_pose'
    if before.get('tray_mm') and np.linalg.norm(tray['pos']*1000-before['tray_mm'])>5:
        return 'tray_pose'
    return ''


def monitor_wait(api,engine,event,events,replacement,pending,start):
    r=api.robot
    replay=engine.model.expected
    deadline=replay['wait_end'] if replay else None
    swap_at=engine.swap_time if engine.swap_time is not None else event["t"]+1.5
    sample_at=event["t"]+.30
    changed=0
    if engine.reactive:event["camera_checks"]=[]
    while (r.d.time+.001<deadline if replay else not pending.done()):
        if replacement and r.d.time+.0001>=swap_at:
            r=swap_target(api,*replacement)
            events.append(dict(kind='replacement',t=r.d.time))
            replacement=None
        if engine.reactive and r.d.time+.0001>=sample_at:
            # Never take a partial exposure at the end of a replay.
            if not replay or deadline-r.d.time>=r.opt.camera-.001:
                cause=passive_change(api,event["before"])
                event["camera_checks"].append(dict(t=r.d.time,change=cause))
                changed=changed+1 if cause else 0
                if changed>=2:
                    return cause
            sample_at+=.30
            continue
        dt=deadline-r.d.time if replay else time.monotonic()-start-(r.d.time-event['t'])
        if replacement:dt=min(dt,swap_at-r.d.time)
        if engine.reactive:dt=min(dt,sample_at-r.d.time)
        if dt>=.001:
            r.step(min(.02,dt))
        else:
            time.sleep(.001)
    if replay and replay.get("cancelled"):
        raise TaskFailure("recorded cancellation not observed")
    return ''


def decision(api, engine, events, prior, failure, replacement=None):
    r=api.robot
    r.phase="observe"
    obs,can,_=sense(api,engine)
    stamp=round(r.d.time*1000)
    ev=inspect(engine,stamp,obs,can,prior,bool(api.clear_for_recovery()))
    available=[k for k in engine.registry.items if not ev.blocked(k)]
    engine.feedback=dict(depth=obs,previous=failure,remaining_attempts=2-len(prior))
    event=dict(t=r.d.time,kind="decision",before=obs,available=available,previous=failure,blocked={k:[row["predicate"] for row in ev.blocked(k)] for k in engine.registry.items})
    events.append(event)
    r.phase="inference"
    start=time.monotonic()
    if engine.recorded is not None:
        expected=next(engine.recorded,None)
        if not expected:raise TaskFailure('no matching recorded decision')
        if (round(expected['t']*1000)!=stamp or expected['available']!=available or
                obs!=expected['before'] or failure!=expected['previous']):
            raise TaskFailure('replay evidence differs')
        engine.model.expected=expected
    engine.model.cancel.clear()
    cause=''
    with ThreadPoolExecutor(1) as pool:
        pending=pool.submit(engine.decide,{},[],ev,"retry" if prior or failure else "start")
        try:
            cause=monitor_wait(api,engine,event,events,replacement,pending,start)
        finally:
            if cause or not pending.done():
                engine.model.cancel.set()
        if cause:
            event.update(discarded=True,cancelled=cause,wait_end=api.robot.d.time,
                         wall_s=round(time.monotonic()-start,3))
    if cause:
        if failure or prior or cause=='visibility':
            raise TaskFailure('scene unstable during planning: '+cause)
        return decision(api,engine,events,prior,dict(outcome="cancelled before motion",change=cause))
    r=api.robot
    try:
        ids,plan=pending.result()
    except ProgramError as exc:
        if not available:raise
        event.update(rejected=str(exc),raw=engine.model.result["answer"],wait_end=r.d.time,
                     wall_s=round(time.monotonic()-start,3),model=engine.model.result["model"])
        if any("raw" in e for e in events[:-1]):raise
        retry=dict(failure or {"outcome":str(exc)})
        retry["request"]="Invalid decision. Reissue valid JSON. Close program array and every nested array."
        return decision(api,engine,events,prior,retry)
    event.update(wait_end=r.d.time,wall_s=round(time.monotonic()-start,3),plan=plan)
    if available:
        event.update(model=engine.model.result["model"],client=engine.model.result['client'])
    key,after=check(plan,engine,ev)
    # Never dispatch a proposal from the old frame. Recompute size, IK, path and contact status.
    r.phase="recheck"
    latest,target,tray=sense(api,engine)
    new=inspect(engine,round(1000*r.d.time),latest,target,prior,bool(api.clear_for_recovery()))
    event.update(rechecked=latest)
    moved=obs.get('tray_mm') and (not tray or np.linalg.norm(np.subtract(obs['tray_mm'],latest['tray_mm']))>5)
    if (moved or new.blocked(key) or latest['profile']!=obs['profile']
            or abs(latest['fit_mm']-obs['fit_mm'])>4
            or abs(latest['fit_height_mm']-obs['fit_height_mm'])>5
            or np.linalg.norm(target['pos']-can['pos'])>.01):
        event.update(discarded=True,rechecked_at=r.d.time)
        if failure is not None:raise TaskFailure('repeated scene change')
        return decision(api,engine,events,prior,dict(outcome='scene changed; old decision discarded before motion'))
    route=None
    try:
        generated=dispatch_program(plan,key,latest,events)
        if failure and "opposition failed" in failure["outcome"] and not (generated and generated.pads):
            raise InvalidProgram("unavailable thumb required by wrap")
        if generated and generated.pads:
            route,summary=cooperate.plan(r,target,tray,generated)
            event['path']=summary
    except (InvalidProgram,cooperate.PathError) as exc:
        event.update(rejected=str(exc))
        if failure or prior:raise
        return decision(api,engine,events,prior,dict(outcome=str(exc),rejected=plan['parameters'][key]))
    event.update(dispatch=r.d.time)
    return key,after,target,generated,route


def placement(api):
    tags,_=api._observe()
    if C.TAG_OBJECT_ID not in tags or C.TAG_TRAY_ID not in tags:
        raise TaskFailure('missing placement observation')
    tray=tray_from_tag(tags[C.TAG_TRAY_ID])
    obj=object_from_tag(tags[C.TAG_OBJECT_ID])
    height=float(obj['pos'][2]-C.OBJECT['half_h']-tray['surface_z'])
    return dict(center_mm=round(float(np.linalg.norm(obj['pos'][:2]-tray['pos'][:2]))*1000,2),
                height_error_mm=round(height*1000,2), tilt_deg=round(float(obj['tilt_deg']),2))


def run(args):
    folder=args.out.resolve()
    if folder.exists():raise FileExistsError(folder)
    api=scene(folder,*CASES[args.case])
    r=api.robot
    source=json.loads((args.replay/'cap.json').read_text()) if args.replay else None
    if source:
        if source["fixture"]!=args.case:raise ValueError("wrong replay scene")
        args.task=source["task"]
    composition=source is None or source.get("composition",False)
    engine=selector(args.task,args.queue,composition)
    engine.reactive=source is None or source.get("reactive",False)
    engine.swap_time=next((e["t"] for e in source["events"] if e["kind"]=="replacement"),None) if source else None
    engine.recorded=iter(e for e in source["events"] if e["kind"]=="decision") if source else None
    events=[]
    report=dict(reactive=engine.reactive,composition=composition,task=args.task,fixture=args.case,events=events,placed=False,carry_requested=False)
    prior=[]
    failure=None
    reason=""
    replacement=None
    try:
        if args.case in ('swap','upsize'):
            replacement=prepare_exchange(api,folder,CASES["carton" if args.case=="swap" else "oversize"])
        if args.case in ('weak_thumb','stuck_thumb'):
            # Inject only an actuator limit. Observe the normal contact feedback.
            channel=1 if args.case=='weak_thumb' else 0
            r.m.actuator_ctrlrange[r.act_hand[channel],1]=.04
            events.append(dict(kind="thumb_limit",t=r.d.time,channel=channel,rad=.04))
        for i in range(2):
            key,after,can,generated,route=decision(api,engine,events,prior,failure,
                                   (folder,replacement) if i==0 and replacement is not None else None)
            r=api.robot
            prior.append(key)
            if route:
                cooperate.execute(r,route,events,generated,feedback=engine.reactive)
                break
            wrap,thumb,angle=generated.wrap if generated else PRESETS[key][:3]
            configure(wrap,thumb)
            r.phase=key
            mark=len(api.trace)
            result=attempt(api,can,i+1,angle,monitor=engine.reactive)
            support=[q["out"] for q in api.trace[mark:] if q["fn"]=="grasp_support"]
            events.append(dict(t=r.d.time,kind="grip",key=key,outcome=result,support=support,targets=[wrap,thumb,angle]))
            if result=='lifted':
                break
            failure=dict(policy=key,outcome=result,contact=support[-1] if support else None,
                         hand_withdrawn=True)
            if composition:failure["targets"]=[wrap,thumb,angle]
            if i==1:raise TaskFailure('grasp retry exhausted')
            r.phase='withdraw'
            api.go_ready()
        r.phase='place'
        if not route:CarrySkills(api).place_can('center')
        view=placement(api)
        events.append(dict(t=r.d.time,kind="placement",**view))
        if not (view['center_mm']<=20 and view['tilt_deg']<10 and abs(view['height_error_mm'])<20):
            raise TaskFailure('placement not confirmed')
        report['placed']=True
        if after=='carry_if_verified':
            report['carry_requested']=True
            if view['center_mm']+5>15:raise TaskFailure('center interval outside receiver contract')
            r.phase='align'
            api.align_to_tray()
            r.step(.2)
            view=placement(api)
            events.append(dict(t=r.d.time,kind="aligned",**view))
            if not (view['center_mm']+5<=15 and view['tilt_deg']<10 and abs(view['height_error_mm'])<20
                    and r.standing_support() and bool(api.clear_for_recovery())):
                raise TaskFailure('receiver preconditions missing')
        r.phase='placed'
        r.step(.3)
    except (TaskFailure,ProgramError,ValueError,TimeoutError,RuntimeError) as exc:
        reason=str(exc)
        print("STOP",reason,flush=True)
    finally:
        r=api.robot
        if replacement is not None and replacement is not r:replacement.close()
        state=np.empty(mj.mj_stateSize(r.m,mj.mjtState.mjSTATE_INTEGRATION))
        mj.mj_getState(r.m,r.d,state,mj.mjtState.mjSTATE_INTEGRATION)
        np.savez_compressed(folder/'cap.npz',q=r.frames,time=[t for t,_ in r.timing],
                            stage=[p for _,p in r.timing],state=state,steps=r._steps,goal=r.q_des,
                            hand=r.hand_des,hand_l=r.hand_des_l,gait=r.gait.target)
        report.update(opts=vars(r.opt),phase=r.phase,stop=reason,t=r.d.time,trace=api.trace)
        (folder/'cap.json').write_text(json.dumps(clean(report),ensure_ascii=False,indent=1))
        print("RESULT",prior,report["placed"],r.phase,reason)
        (folder/'inputs.json').write_text(json.dumps(engine.model.inputs,ensure_ascii=False,indent=1))
        r.close()
    if reason:raise SystemExit(1)
    if report['carry_requested']:
        from transport import carry
        result=carry(folder,enabled=engine.reactive)
        if result['stop'] or result['max_abs_y_mm']>100 or abs(result['yaw'])>30:
            raise SystemExit('transport not verified')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('case',choices=list(CASES))
    p.add_argument('out',type=Path)
    source=p.add_mutually_exclusive_group()
    source.add_argument('--queue',type=Path)
    source.add_argument('--replay',type=Path,help="Recheck recorded evidence and reproduce the original inference waits without a model")
    p.add_argument('--task',default='물체 모양에 맞게 집어서 트레이 중앙에 세워 놓고 마쳐.')
    run(p.parse_args())
