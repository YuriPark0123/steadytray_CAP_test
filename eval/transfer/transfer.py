"""Offline CaP -> G1 SteadyTray transfer. SDK messages are only decoded into MuJoCo."""
import argparse, json, tempfile
from collections import deque
from pathlib import Path
import numpy as np
import mujoco
import carry_config as K
import task_config as C
import carry_scene
from carry_robot import G1CarrySim
from carry_api import CarryAPI
from api import TaskFailure
from field_handoff import object_observation, check_scene
from perception import TagDetector
from language_carry import CarrySkills
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC

class TransferSim(G1CarrySim):
    def begin(self, opt):
        self.opt = opt
        self.rows = []
        self.delay = opt.latency / 1000
        self.observations = deque()
        self.det = TagDetector()
        self.missed = self.captures = 0
        self.latest = None
        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_machine = 5
        self.next_frame = self.d.time
        self.prepare_policy()
        if not opt.contract:
            self.step(.12)

    def camera(self):
        now = self.d.time
        if now + 1e-8 >= self.next_frame:
            self.next_frame += 1/30
            f = self.camera_frame()
            tags = self.det.detect(f)
            self.captures += 1
            if C.TAG_OBJECT_ID in tags:
                self.observations.append((now, object_observation(tags[C.TAG_OBJECT_ID], f), tags, f))
            else:
                self.missed += 1
        while self.observations and self.observations[0][0] + self.delay <= now + 1e-8:
            self.latest = self.observations.popleft()

    def start_policy(self):
        self.age()
        check_scene(self.latest[2], self.latest[3])
        self.start = self.d.time
        self.prev = self.d.qpos[self.qadr].copy()
        super().start_policy()
        self.gap = round(self.opt.gap / (self.dt*1000))
        print("released base at", self.start, flush=True)

    def age(self):
        if self.latest is None:
            raise TaskFailure("no received can observation")
        if self.d.time-self.latest[0] > .0750001:
            raise TaskFailure(f"can observation too old: {1000*(self.d.time-self.latest[0]):.0f} ms")
        return round((self.d.time-self.latest[0])*1000, 3)

    def _infer(self, fs, efs, action):
        if self.mode == "cap":
            return super()._infer(fs, efs, action)
        self.age()
        d = self.d
        return self.P["pr"].compute_policy_action(
            policy=self.P["policy"], frame_stack=fs, qj=d.qpos[self.qadr].astype(np.float32),
            dqj=d.qvel[self.vadr].astype(np.float32), quat=d.qpos[3:7].astype(np.float32),
            omega=d.qvel[3:6].astype(np.float32), cmd=self.cmd, previous_action=action, config=self.cfg,
            object_obs=self.latest[1], policy_type='distillation', encoder_frame_stack=efs)

    def packet(self):
        kp, kd = np.array(self.cfg.kps,float), np.array(self.cfg.kds,float)
        tau = np.zeros(29)
        ix = self.arm_indices
        w = self.arm_w
        kp[ix] = w*kp[ix]+(1-w)*self.kp[ix]
        kd[ix] = w*kd[ix]+(1-w)*self.kd[ix]
        tau[ix] = (1-w)*self.d.qfrc_bias[self.vadr[ix]]
        for i, motor in enumerate(self.msg.motor_cmd[:29]):
            motor.mode = 1
            motor.q, motor.dq = float(self.target[i]), 0.
            motor.kp, motor.kd, motor.tau = float(kp[i]), float(kd[i]), float(tau[i])
        self.msg.crc = self.crc.Crc(self.msg)
        decoded = type(self.msg).deserialize(self.msg.serialize())
        if decoded.crc != self.crc.Crc(decoded):
            raise TaskFailure("command CRC mismatch")
        v = np.array([[m.q,m.dq,m.kp,m.kd,m.tau] for m in decoded.motor_cmd[:29]])
        if not np.isfinite(v).all():
            raise TaskFailure("invalid motor targets")
        self.drive = v.T
        st = self.state()
        delta = abs(self.drive[0]-self.prev)
        self.prev = self.drive[0].copy()
        self.rows.append(dict(t=round(self.d.time-self.start,3),age_ms=self.age(),
            step_rad=round(float(delta.max()),4),joint=self.names[delta.argmax()],
            arm_w=round(w,3),**st))
        if not self.log[-1].stable() or self.desk_contacts:
            raise TaskFailure("balance, grip, can or desk contact")

    def _ctrl(self):
        if hasattr(self,'observations'):
            self.camera()
        if self.mode == "cap":
            return super()._ctrl()
        for pair in self.d.contact.geom:
            if self.desk_id in pair:
                g = pair[0] if pair[1]==self.desk_id else pair[1]
                if self.m.geom_contype[g]==2:
                    self.desk_contacts.add(self.m.body(self.m.geom_bodyid[g]).name)
        if self.gap:
            self.gap -= 1
            self.d.ctrl[self.act_robot] = 0.
            return
        if self._pstep % self._dec == 0:
            if self.opt.direct:
                self.arm_w = 1.
            self._policy_tick()
            self.packet()
        self._pstep += 1
        q,dq,kp,kd,tau = self.drive
        self.d.ctrl[self.act_robot] = kp*(q-self.d.qpos[self.qadr])+kd*(dq-self.d.qvel[self.vadr])+tau
        self.d.ctrl[self.act_hand] = self.hand_des
        self.d.ctrl[self.act_hand_l] = self.hand_des_l

def trial(a):
    with tempfile.TemporaryDirectory() as tmp:
        if a.full:
            from run_chain import layout
            scene = layout(a)
            xml=carry_scene.build(tmp+'/scene.xml',obj_pos=scene["obj_pos"],tray_pos=scene["tray_pos"],
                                  tray_yaw=scene["tray_yaw"],offset=scene["offset"])
        else:
            xml=carry_scene.build(tmp+'/scene.xml',tray_pos=(K.CARRY_TRAY_X,0),obj_pos=(K.CARRY_TRAY_X,0),tray_yaw=0)
        r=TransferSim(xml,stand=C.STAND,record=bool(a.video))
        r.record = False
        if not a.full:
            r.d.qpos[r.m.joint('object_free').qposadr[0]+2] += K.TRAY_THICK
        mujoco.mj_forward(r.m,r.d)
        api=CarryAPI(r)
        err=None
        try:
            r.prepare_policy()
            r.step(.5)
            if a.contract:
                import policy_orchestrator as orch
                from inference_clock import during_inference
                meta = json.loads(Path(a.contract).read_text())['program']
                plan = meta['orchestration'] = orch.compile_plan(meta['code'])
                if meta['backend'] != 'astra' or 'bridge' not in plan:
                    raise ValueError("need a saved Astra contract plan")
                original_grasp = api.grasp_handles
                def acquire():
                    original_grasp()
                    r.begin(a)
                api.grasp_handles = acquire
                ok, err = orch.execute(api, CarrySkills(api), meta, handoff="contract",
                    wait_prepare=lambda f:during_inference(api,"preparation",f))
                if not ok:
                    print(err,flush=True)
            else:
                if a.full:
                    api.pick_can()
                    CarrySkills(api).place_can("center")
                    api.align_to_tray()
                    print('can placed and tray aligned',flush=True)
                api.grasp_handles()
                api.check_handoff()
                print('grip', r.state(),flush=True)
                if a.video:
                    r.record = True
                    r.start_video(a.video)
                r.begin(a)
                api.lift_tray()
                print('lift', r.state(),flush=True)
                skills=CarrySkills(api)
                skills.back_away()
                skills.stop()
        except TaskFailure as ex:
            err=str(ex)
        finally:
            r.close()
        rows=getattr(r,'rows',[])
        end=r.state()
        dx=round(rows[0]['pelvis_xy'][0]-end['pelvis_xy'][0],3) if rows else 0
        res=dict(settings=vars(a),success=bool(not err and dx>.2 and end['can_on_tray'] and
                 min(end['post_contacts']) and not r.desk_contacts), error=err, desk=sorted(r.desk_contacts),
                 released=bool(r.mode=='policy' and not r.d.eq_active[r.weld]),
                 samples=len(rows),back_m=dx, camera_frames=getattr(r,'captures',0),missed=getattr(r,'missed',0),
                 peak_age_ms=max((x['age_ms'] for x in rows),default=None),
                 peak_tilt_deg=max((x['obj_tilt'] for x in rows),default=None),end=end)
        print(res,flush=True)
        if a.contract:
            res.update(program=meta, trace=api.trace)
        Path(a.out).write_text(json.dumps(dict(**res,rows=rows),indent=1,ensure_ascii=False,default=str)+'\n')
        return res['success']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--latency',type=int,default=30)
    p.add_argument('--gap',type=int,default=0)
    p.add_argument('--direct',action='store_true')
    p.add_argument('--video')
    p.add_argument('--out',required=True)
    p.add_argument('--full',action='store_true')
    p.add_argument('--seed',type=int)
    p.add_argument('--start-back',type=float,default=0.)
    p.add_argument('--start-side',type=float,default=0.)
    p.add_argument('--contract', help="replay initial Astra plan and call Astra for measured preparation")
    args=p.parse_args()
    if args.contract and (args.video or args.direct or not args.full):
        p.error("contract requires --full with normal blending and without --video")
    if not 0 <= args.gap <= 500 or not 0 <= args.latency <= 500 or args.gap%2:
        p.error('latency and gap must be 0..500 ms with a multiple of 2 ms for gap')
    if not args.full and (args.seed is not None or args.start_side or args.start_back):
        p.error('layout options require --full')
    raise SystemExit(0 if trial(args) else 1)
