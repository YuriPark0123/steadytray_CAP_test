"""MuJoCo only. Desk + movable stand, rimmed tray, free bottle. No robot IO."""
import sys,json,argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'eval/realtime')]
from trial import TestSim,TestAPI,CarrySkills
from transfer import C,K,carry_scene,TaskFailure
from trace_inputs import FIELD,CAPTURES
import grasp_config as G

def setup(opt):
    C.OBJECT.update(radius=getattr(opt, "width_mm", 80)/2000,
                    half_h=getattr(opt, "height_mm", 150)/2000,
                    mass=getattr(opt, "grams", 20)/1000)
    C.DESK.update(h=opt.desk,x0=opt.edge)
    C.TAG_SIZES[0]=carry_scene.B.TAG_OBJ['size']=.032
    C.TRAY_TAG_OFFSET=carry_scene.B.TRAY_TAG_OFFSET=(.044,getattr(opt,"tag",.079))
    K.HAND_X=opt.mount
    K.TRAY_THICK=opt.thick
    C.TRAY.update(half=(.175,.235,opt.thick/2))
    K.CARRY_TRAY_X=.37
    K.keepout_points=lambda *a:np.empty((0,2))
    K.HANDLE_MASS=.0
    K.PC=K.RIM; K.SLOT_H=K.CAP_T=0. # overhead clearance now determined by the rim
    G.PRESS=opt.press
    G.OFFSET_YZ=(getattr(opt,"vertical",0.),opt.offset)
    G.WRAP[2:]=G.SQUEEZE[2:]=[getattr(opt,"wrap",1.1)]*4
    G.SQUEEZE[1]=getattr(opt,"squeeze",.6)
    C.TRAY_XY=(opt.x,opt.y)
    C.OBJECT_XY=(opt.bx,opt.by)
    f=np.load(FIELD/f'shadow_20261221_{CAPTURES[opt.trace]}.npz')
    stand=np.median(f['q'][f['reject']==0],axis=0)
    for i,side in enumerate(['left','right']):
        for j,n in enumerate(('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')):
            C.STAND[side+'_'+n+'_joint']=float(stand[15+i*7+j])
    if opt.deep:
        for i,side in enumerate(['left','right']):
            for j,n in enumerate(('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')):
                C.STAND[side+'_'+n+'_joint']=float(stand[i*6+j])
        C.STAND['waist_pitch_joint']=float(stand[14])
    return stand

def build(opt,path):
    setup(opt)
    carry_scene.build(str(path),obj_pos=C.OBJECT_XY,tray_pos=C.TRAY_XY)
    tree=ET.parse(path);world=tree.find('worldbody')
    if getattr(opt,"soft",False):tree.find("option").set("noslip_iterations","0")
    if getattr(opt, "box", False):
        geom = world.find('body[@name="object"]/geom[@name="object_geom"]')
        radius, half = C.OBJECT["radius"], C.OBJECT["half_h"]
        geom.attrib.update(type="box", size=f"{radius} {radius} {half}", rgba=".18 .68 .80 1")
    tray=world.find('body[@name="tray"]')
    tray.set('pos',f'{opt.x} {opt.y} {opt.desk+.1003+opt.thick/2}')
    for g in list(tray.findall('geom')):
        if g.get('name').startswith(('right_','left_')):
            tray.remove(g)
        elif g.get('name')!='tray_tag':g.set('friction',f'{opt.mu} .005 .0001')
    for s in ['left','right']:
        # Compatibility IDs only. These geoms have neither mass nor collision.
        ET.SubElement(tray,'geom',name=s+'_post',type='sphere',size='.0001',mass='0',rgba='0 0 0 0',contype='0',conaffinity='0')
    st=ET.SubElement(world,'body',name='pedestal',pos=f'{opt.x} {opt.y} {opt.desk+.0501}')
    ET.SubElement(st,'freejoint',name='stand_free')
    ET.SubElement(st,'geom',name='stand',type='box',size='.09 .075 .05',mass=str(opt.block),rgba='.04 .64 .5 1',contype='1',conaffinity='3',condim='4',friction=f'{opt.mu} .005 .0001',solref='.004 1',solimp='.95 .99 .001')
    world.find('geom[@name="desk"]').set('friction',f'{opt.mu} .005 .0001')
    for body in world.iter('body'):
        if (getattr(opt,"soft",False) and ("wrist" in body.get("name","") or "elbow" in body.get("name",""))) or "_hand_" in body.get('name','') or any(x in body.get('name','') for x in ('thumb','index','middle','ring','pinky')):
            for g in body.findall('geom'):
                if g.get('contype')=='2':g.set('friction',f'{opt.mu} .005 .0001')
    tree.write(path)

class Sim(TestSim):
    def _ctrl(self):
        super()._ctrl()
        if self._steps%10==0:
            if self.d.eq_active[self.weld]:raise RuntimeError('weld')
            self.frames.append(self.d.qpos.copy())
            self.timing.append([self.d.time,self.phase])
            self.checks()
    def checks(self):
        d=self.d; m=self.m
        for a,b in d.contact.geom:
            if a==self.block or b==self.block:
                g=b if a==self.block else a
                if m.geom_contype[g]==2:raise TaskFailure('robot stand contact')
        if self.desk_contacts:raise TaskFailure('desk '+str(sorted(self.desk_contacts)))
    def camera_frame(self):
        frame=super().camera_frame()
        self.cameras+=1
        self.step(self.opt.camera)
        return frame

class API(TestAPI):
    def approach(self,name="can",tries=None):
        if name=="tray" and self.held and self.robot.opt.direct:
            self.move_palm_relative(dz=.07)
            info=self.detect("tray")
            if info is None:self.fail("tray not visible")
            return info
        return super().approach(name,tries)
    def go_ready(self):
        super().go_ready()
        if self.robot.opt.yaw:
            q=self.robot.q_des.copy();q[12]=self.robot.opt.yaw
            self.robot.move_joints(q,1.0)
    @staticmethod
    def _clear_spot(tray,spot):
        return (np.all(np.abs(spot-tray['pos'][:2])+.04+K.RIM<tray['half_size']) and
                np.linalg.norm(spot-tray['tag_xy'])>.08 and
                all(np.linalg.norm(p-spot)>.065 for p in tray['blocked']))
    def plan_place(self,tray,name='can',spot=None,clearance=-.003):
        # Measured systematic release bias from p3/b1/b4. No access to the simulated object pose.
        if spot is not None:
            bias=[self.robot.opt.px,self.robot.opt.py]
            if self.robot.opt.adapt and getattr(self,"seen_held",False):bias=[-.011,.012]
            spot=np.asarray(spot)+bias
        return super().plan_place(tray,name,spot,clearance)
    def _spots(self,tray):return [tray['pos'][:2]]
    def _log(self,fn,args,out):
        if fn=="register_held":self.seen_held=out["source"]=="vision"
        super()._log(fn,args,out)
        print(round(self.robot.d.time,3),fn,str(out)[:180],flush=True)

def init(opt,xml):
    build(opt,xml)
    r=Sim(str(xml),stand=C.STAND,policy_path=str(ROOT/'exported/policy_9999.pt'))
    r.block=r.m.geom('stand').id;r.frames=[];r.timing=[];r.phase='start';r.cameras=0;r.opt=opt
    if opt.field:
        r.kp[12:]=[120.]*3+2*[60.,60.,60.,50.,30.,30.,30.]
        r.kd[12:]=[3.]*3+2*[1.5,1.5,1.5,1.2,.8,.8,.8]
    assert np.allclose(r.m.body_mass[[r.tray_b,r.obj_b,r.m.body('pedestal').id]],[.640,C.OBJECT["mass"],opt.block])
    print('start',r.d.qpos[:7],r.d.body('object').xpos,r.names,flush=True)
    return r

def main(o):
    folder=HERE/o.name;folder.mkdir(exist_ok=True,parents=True)
    r=init(o,folder/'sim.xml')
    a=API(r)
    why=''
    try:
        r.step(.5)
        r.phase='pick'
        a.pick_can()
        r.phase='place'
        CarrySkills(a).place_can('center')
        r.phase='align'
        a.align_to_tray()
        r.phase='placed'
        r.step(.2)
    except TaskFailure as e:why=str(e)
    finally:
        print('end',r.phase,why,r.d.time,r.d.body('object').xpos,r.d.body('tray').xpos,r.d.body('pedestal').xpos,r.d.qpos[:3],flush=True)
        state=np.empty(mj.mj_stateSize(r.m,mj.mjtState.mjSTATE_INTEGRATION))
        mj.mj_getState(r.m,r.d,state,mj.mjtState.mjSTATE_INTEGRATION)
        np.savez_compressed(folder/'cap.npz',q=r.frames,time=[t for t,_ in r.timing],stage=[p for _,p in r.timing],state=state,steps=r._steps,goal=r.q_des,hand=r.hand_des,hand_l=r.hand_des_l,gait=r.gait.target)
        (folder/'cap.json').write_text(json.dumps(dict(opts=vars(o),phase=r.phase,stop=why,t=r.d.time,cameras=r.cameras,walks=r.walks,trace=a.trace),default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),indent=1))
        r.close()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    for k,v in dict(vertical=0.,wrap=1.1,squeeze=.6,tag=.079,yaw=0.,x=.39,y=.09,bx=.40,by=-.22,desk=.73,edge=.26,mount=.0415,mu=.50,block=.30,thick=.005,press=.014,offset=.02,camera=.06,px=.040,py=-.040).items():ap.add_argument('--'+k,type=float,default=v)
    ap.add_argument('--trace',default='224741')
    ap.add_argument('--field',action='store_true')
    ap.add_argument("--soft",action="store_true")
    ap.add_argument("--adapt",action="store_true")
    ap.add_argument("--direct",action="store_true")
    ap.add_argument('--deep',action='store_true')
    main(ap.parse_args())
