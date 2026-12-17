"""Continuous MuJoCo clock, async RGB-D + tag scan, two online Astra calls, asynchronous 50 Hz JIT/SDK loop."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from time import monotonic as now, sleep
import argparse, json, tempfile, traceback, copy, os
import cv2, numpy as np, mujoco
from transfer import C,K,TaskFailure,carry_scene,G1CarrySim,CarryAPI,CarrySkills,TagDetector,CRC,unitree_hg_msg_dds__LowCmd_,object_observation,check_scene
from carry_robot import CarrySample
from gait import Floating, WalkingAPI
import policy_orchestrator as orch
import language_carry
from run_chain import layout
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
instruction='캔을 잡아서, 트레이에 올려놓고, 트레이 손잡이를 잡아서 들어올리고, 캔을 넘어뜨리지 않고 이동해라.'

class Camera:
    def __init__(self,xml,out):
        self.r=G1CarrySim(xml,stand=C.STAND)
        self.det=TagDetector()
        self.out=out
        self.snap(0,0.,self.r.d.qpos.copy(),self.r.m.geom_pos[self.r.desk_id],now())

    def snap(self,i,t,q,desk,submitted):
        r=self.r
        r.d.qpos[:]=q
        r.m.geom_pos[r.desk_id]=desk
        mujoco.mj_forward(r.m,r.d)
        f=r.camera_frame()
        f.cam_pos = f.cam_pos - np.array([q[0],q[1],0.])
        st=now()
        tags=self.det.detect(f)
        finish=now()
        f._processed=tags
        points={}
        for k,tag in tags.items():
            p=f.cam_R.T@(tag.pos-f.cam_pos)
            pt=f.K@np.array([p[0],-p[1],-p[2]])
            points[str(k)]=(pt[:2]/pt[2]).round(1).tolist()
        if i>=0:
            if not cv2.imwrite(str(self.out/f'{i:05d}.jpg'),f.rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,92]):
                raise IOError("camera image not written")
        return f, dict(i=i,sim=t,points=points,detect_ms=1000*(finish-st),sensor_compute_ms=1000*(finish-submitted),
                       submitted=submitted,finish=finish)

class CachedTags:
    def detect(self,frame):
        return copy.deepcopy(frame._processed)

class Paced(Floating,G1CarrySim):
    def init(self,xml,out):
        self.cam_thread=ThreadPoolExecutor(1)
        self.brain=ThreadPoolExecutor(1)
        self.language=ThreadPoolExecutor(1)
        self.sensor=self.cam_thread.submit(Camera,xml,out/'cam').result()
        self.brain.submit(lambda:0).result()
        self.msg=unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_machine=5
        self.crc=CRC()
        self.crc.Crc(self.msg)
        self.prepare_policy()
        self.images=[];self.events=[];self.lags=[];self.poses=[];self.packets=[];self.cam_requests=[]
        self.next_frame=0
        self.inbox=deque()
        self.image=None
        self.obs=None
        self.current=-1
        self.future=None
        # Heap cleanup before timing, never midway through the 2 ms servo.
        import gc
        gc.collect()
        gc.disable()
        self.t0=now()

    def tick_camera(self):
        t=self._steps*self.dt
        if t+1e-9>=self.next_frame/30:
            i=self.next_frame
            self.next_frame+=1
            submitted=now()
            self.inbox.append((submitted,self.cam_thread.submit(self.sensor.snap,i,t,
                self.d.qpos.copy(),self.m.geom_pos[self.desk_id].copy(),submitted)))
        # A virtual 30 ms sensor delivery floor includes the measured render and detection time.
        while self.inbox and self.inbox[0][1].done() and now()-self.inbox[0][0]>=.030:
            f,v=self.inbox.popleft()[1].result()
            v['received']=now()-self.t0
            v['submitted']-=self.t0;v['finish']-=self.t0
            self.images.append(v)
            self.image=f;self.current=v['i']
            tags=f._processed
            if C.TAG_OBJECT_ID in tags:
                self.obs=(v,object_observation(tags[C.TAG_OBJECT_ID],f))

    def camera_frame(self):
        self.sync()
        if self.image is None or now()-self.t0-self.images[-1]['sim']>.075:
            raise TaskFailure("camera unavailable or older than 75 ms")
        self.cam_requests.append([self.d.time,self.current])
        return self.image

    def start_policy(self):
        f=self.camera_frame()
        check_scene(f._processed,f)
        self.drive=None
        self.start=self.d.time
        super().start_policy()

    def predict(self,q,dq,quat,omega,cmd,obs,w,bias,t):
        begin=now()
        action,goal=self.P['pr'].compute_policy_action(
            policy=self.P['policy'],frame_stack=self.fs,qj=q,dqj=dq,quat=quat,omega=omega,
            cmd=cmd,previous_action=self.action,config=self.cfg,object_obs=obs,
            policy_type='distillation',encoder_frame_stack=self.efs)
        inferred=now()
        target=np.asarray(goal,float).copy()
        target[self.elbows]-=self.elbow_bias
        kp=np.array(self.cfg.kps,float);kd=np.array(self.cfg.kds,float);tau=np.zeros(29)
        for side,a in self.arms.items():
            ix=a['idx']
            target[ix]=(1-w)*self.arm_cmd[side]+w*target[ix]
            kp[ix]=w*kp[ix]+(1-w)*self.kp[ix]
            kd[ix]=w*kd[ix]+(1-w)*self.kd[ix]
            tau[ix]=(1-w)*bias[ix]
        for i,m in enumerate(self.msg.motor_cmd[:29]):
            m.mode=1
            m.q=float(target[i]);m.dq=0.
            m.kp=float(kp[i]);m.kd=float(kd[i]);m.tau=float(tau[i])
        self.msg.crc=self.crc.Crc(self.msg)
        msg=type(self.msg).deserialize(self.msg.serialize())
        if msg.crc!=self.crc.Crc(msg): raise TaskFailure('CRC mismatch')
        drive=np.array([[m.q,m.dq,m.kp,m.kd,m.tau] for m in msg.motor_cmd[:29]]).T
        if not np.isfinite(drive).all(): raise TaskFailure('invalid packet')
        return drive,action,dict(infer_ms=1000*(inferred-begin),compute_ms=1000*(now()-t))

    def _ctrl(self):
        self.tick_camera()
        if self.mode=='cap':
            return super()._ctrl()
        d=self.d
        for pair in d.contact.geom:
            if self.desk_id in pair:
                g=pair[0] if pair[1]==self.desk_id else pair[1]
                if self.m.geom_contype[g]==2:
                    self.desk_contacts.add(self.m.body(self.m.geom_bodyid[g]).name)
        if self.future and self.future.done():
            self.drive,self.action,metrics=self.future.result()
            self.packets[-1].update(metrics,applied=self.d.time,apply_wall=now()-self.t0)
            self.future=None
        if self._pstep%self._dec==0:
            if self.future is not None: raise TaskFailure("policy exceeded 20 ms")
            if not self.obs: raise TaskFailure('no can observation')
            v,obs=self.obs
            age=1000*(now()-self.t0-v['sim'])
            if age>75: raise TaskFailure(f"can observation age {age:.1f} ms")
            st=self.state()
            row=CarrySample(round(float(d.time),3),st['tray_tilt'],st['obj_tilt'],st['obj_in_tray'],st['tray_z'],
                           st['pelvis_z'],st['can_on_tray'],st['post_contacts'],st['pelvis_xy'])
            self.log.append(row)
            if not row.stable() or self.desk_contacts: raise TaskFailure('unstable or robot at desk')
            self.packets.append(dict(t=d.time,wall=now()-self.t0,frame=v['i'],age_ms=age,w=self.arm_w,**st))
            self.future=self.brain.submit(self.predict,d.qpos[self.qadr].astype('f'),d.qvel[self.vadr].astype('f'),
                d.qpos[3:7].astype('f'),d.qvel[3:6].astype('f'),self.cmd.copy(),obs.copy(),self.arm_w,
                d.qfrc_bias[self.vadr].copy(),now())
        self._pstep+=1
        if self.drive is not None:
            q,dq,kp,kd,tau=self.drive
            d.ctrl[self.act_robot]=kp*(q-d.qpos[self.qadr])+kd*(dq-d.qvel[self.vadr])+tau
        d.ctrl[self.act_hand]=self.hand_des
        d.ctrl[self.act_hand_l]=self.hand_des_l

    def advance(self,n):
        for _ in range(n):
            until=self.t0+(self._steps+1)*self.dt-now()
            if until>0: sleep(until)
            self._ctrl()
            mujoco.mj_step(self.m,self.d)
            self._steps+=1
            wall=now()-self.t0
            self.lags.append(wall-self.d.time)
            if self._steps%5==0:
                self.poses.append((wall,self.d.time,self.d.qpos.copy(),self.m.geom_pos[self.desk_id].copy(),
                      self.current,self.mode,self.caption,self.state(),len(self.packets)))
    def sync(self):
        lag=int((now()-self.t0)/self.dt)-self._steps
        if lag>0: self.advance(lag)

    def step(self,seconds):
        if self.mode=='cap':self.sync()
        self.advance(max(1,round(seconds/self.dt)))

    def wait_for(self,api,phase,request):
        self.sync()
        t=now(); start=self.d.time
        future=self.language.submit(request)
        checks=0
        while not future.done():
            self.advance(5)
            if phase=='recovery':
                if not api.clear_for_recovery():
                    raise TaskFailure("unstable while requesting recovery")
                checks+=1
            if phase=='preparation':
                ob=api.handoff_observation()
                if not (ob['base_supported'] and ob['controller']=='cap' and ob['can_on_tray'] and
                        ob['desk_clear'] and not any(ob['post_contacts']) and not api.holding and not api.held):
                    raise TaskFailure("conditions changed while planning")
                checks+=1
        api._log('inference_clock',phase,dict(wall_s=now()-t,sim_start=start,sim_end=self.d.time,checks=checks))
        return future.result()

    def finish(self,out):
        self.cam_thread.submit(self.sensor.r.close).result()
        for thread in [self.cam_thread,self.brain,self.language]: thread.shutdown()
        wall,sim,q,desk,cam,mode,caption,state,packet=zip(*self.poses)
        np.savez_compressed(out/'states.npz',wall=wall,sim=sim,q=q,desk=desk,cam=cam,mode=mode,caption=caption,
                            packet=packet,tilt=[s['obj_tilt'] for s in state],z=[s['tray_z'] for s in state],
                            positions=[s['pelvis_xy'] for s in state],contacts=[s['post_contacts'] for s in state],
                            lag=self.lags)
        self.close()

class Agent(WalkingAPI,CarryAPI):
    def replan(self,evidence):
        import astra_llm
        prompt = """The execution monitor interrupted CaP before a risky reach.
Choose one recovery for the current instruction. If empty and stable with
a bounded correction <= 0.10 m, return only walk_then_reobserve().
This invokes the footstep controller, waits for double support and rechecks
the can before resuming CaP. Lateral only if the desk edge is unknown.
Otherwise return only stop(). Never supply parameters.
""" + json.dumps(evidence,allow_nan=False)
        answer = self.robot.wait_for(self,'recovery',lambda:astra_llm.generate(
            prompt,instruction,self.meta["model"]))
        code = answer["text"].strip()
        self.meta["orchestration"]["decisions"].append(dict(source="execution_monitor",
            model_call=True,observation=evidence,code=code,accepted=code=="walk_then_reobserve()"))
        return "walk_then_reobserve" if code=="walk_then_reobserve()" else "stop"

    def plan_async(self,fn,*args,**kwargs):
        # Heavy IK search operates on frozen measurements while the main loop
        # continues to hold the last joint command under gravity and contact.
        r=self.robot
        model=copy.copy(r)
        model.d=copy.copy(r.d)
        model._ik_d=copy.copy(r._ik_d)
        shadow=copy.copy(self)
        shadow.robot=model
        shadow.trace=[]
        start=now()
        job=r.language.submit(fn,shadow,*args,**kwargs)
        while not job.done(): r.advance(1)
        self.trace.extend(shadow.trace)
        self._log('ik_compute',fn.__name__,dict(ms=(now()-start)*1000))
        return job.result()

    def plan_side_grasp(self,*args,**kw):
        return self.plan_async(CarryAPI.plan_side_grasp,*args,**kw)

    def plan_place(self,*args,**kw):
        return self.plan_async(CarryAPI.plan_place,*args,**kw)

    def _approach_path(self,*args,**kw):
        return self.plan_async(CarryAPI._approach_path,*args,**kw)

    def _log(self,fn,args,result):
        super()._log(fn,args,result)
        self.trace[-1].update(sim=self.robot.d.time,wall=now()-self.robot.t0)
        if fn not in ('detect','tactile','is_grasped','move_palm','wait'):
            print(round(self.robot.d.time,3),fn,str(args)[:55],str(result)[:160],flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--start-side',type=float,default=0.)
    parser.add_argument('--start-back',type=float,default=0.)
    parser.add_argument('--seed',type=int)
    a=parser.parse_args()
    scene=layout(a)
    out=HERE/a.name
    (out/'cam').mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        xml=carry_scene.build(tmp+'/scene.xml',obj_pos=scene['obj_pos'],tray_pos=scene['tray_pos'],
                            tray_yaw=scene['tray_yaw'],offset=scene['offset'])
        r=Paced(xml,stand=C.STAND,render_camera=False)
        api=Agent(r);api._det=CachedTags()
        r.init(xml,out)
        ok=False;err=None;meta={}
        try:
            code,meta=r.wait_for(api,'planning',lambda:language_carry.generate(instruction,None,out/'generated','astra'))
            api.meta=meta
            print(code,flush=True)
            r.step(.5)
            ok,err=orch.execute(api,CarrySkills(api),meta,handoff='contract',
                           wait_prepare=lambda f:r.wait_for(api,'preparation',f))
        except Exception as e:
            err=str(e);traceback.print_exc()
        wall=now()-r.t0
        import gc
        gc.enable()
        end=r.state()
        success=bool(ok and r.mode=='policy' and r.packets and end['can_on_tray'] and min(end['post_contacts'])
                     and not r.desk_contacts and end['pelvis_xy'][0]<-.2)
        report=dict(walks=r.walks,monitor=r.monitor,success=success,error=err,wall=wall,sim=r.d.time,final=end,layout=scene,
                    program=meta,trace=api.trace,frames=r.images,commands=r.packets,reads=r.cam_requests,
                    lag_ms=np.percentile(np.array(r.lags)*1000,[50,95,99,100]).tolist())
        print('RESULT',success,err,wall,r.d.time,end,report['lag_ms'],flush=True)
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=1,default=str))
        r.finish(out)
        return success
if __name__=='__main__':
    raise SystemExit(0 if main() else 1)
