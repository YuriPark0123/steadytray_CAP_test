"""Re-render stored articulated poses. Camera/light changes only, no synthesized motion."""
from pathlib import Path
import sys
from functools import lru_cache
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'results'
FPS=25
W,H=928,520
SW,SH=636,426
@lru_cache(None)
def data(name):
    if name in ('online','opposition','open_check'):
        src=ROOT/name
        a=np.load(src/'cap.npz')
        t,q=a['time'],a['q']
        if name=='online':
            b=np.load(src/'transport.npz')
            t,q=np.r_[t,b['t']],np.vstack([q,b['q']])
    else:
        src=ROOT/'film'/name
        if name.startswith('grip'):
            a=np.load(src/'contact.npz')
            t,q=a['t'],a['q']
        else:
            a=np.load(src/'transport.npz')
            src=ROOT/'exchange'
            t,q=a['t']-a['t'][-1]+10,a['q']
    return src,t,q

def pose(name,sec):
    src,t,q=data(name)
    xml='before.xml' if name=='online' and sec<4.68 else 'sim.xml'
    return src/xml,q[np.argmin(abs(t-sec))]

class Camera:
    def __init__(self,w,h):
        self.w=w
        self.h=h
        self.r=None
        self.key=None
    def close(self):
        if self.r:self.r.close()
        self.r=None
    def frame(self,name,t,a):
        import mujoco as mj
        xml,q=pose(name,t)
        if self.key!=xml:
            self.close()
            # Softer floor and single shadow-casting key in the presentation render.
            from xml.sax.saxutils import escape
            source=xml.read_text().replace('@CAP_ROOT@', escape(str(ROOT.parents[3]), {'"':'&quot;'}))
            source=source.replace('rgb1="0.2 0.3 0.4"','rgb1="0.148 0.217 0.277"').replace('rgb2="0.1 0.2 0.3"','rgb2="0.135 0.203 0.265"').replace('markrgb="0.8 0.8 0.8"','markrgb="0.21 0.30 0.38"').replace('reflectance="0.1"','reflectance="0"').replace('texrepeat="5 5"','texrepeat="2 2"').replace('rgb1="0.3 0.5 0.7" rgb2="0 0 0"','rgb1="0.065 0.13 0.20" rgb2="0.17 0.26 0.33"')
            self.m=m=mj.MjModel.from_xml_string(source)
            m.vis.global_.offwidth=self.w
            m.vis.global_.offheight=self.h
            m.vis.quality.offsamples=2
            m.vis.quality.shadowsize=1024
            m.vis.rgba.haze[:]=[.14,.21,.265,1.]
            m.vis.rgba.fog[:]=[.14,.21,.265,1.]
            m.light_castshadow[:]=0
            m.light_castshadow[0]=1
            m.light_dir[0]=[.28,.35,-1]
            m.vis.headlight.diffuse[:]=.39
            self.r=mj.Renderer(m,self.h,self.w)
            self.d=mj.MjData(m)
            self.cam=mj.MjvCamera()
            self.key=xml
        m,d,cam=self.m,self.d,self.cam
        d.qpos[:]=q
        mj.mj_forward(m,d)
        cam.lookat[:]=a[:3]
        cam.distance,cam.azimuth,cam.elevation=a[3:]
        self.r.update_scene(d,camera=cam)
        return self.r.render()[:,:,::-1]

views={
 'wide':[.195,-.045,.915,1.53,131,-16],
 'obj':[.36,-.203,.838,.64,122,-30],
 'thumb':[.2,-.235,.905,.355,126,-20],
 'palm':[.2,-.235,.905,.355,203,-37],
 'both':[.397,-.218,.898,.63,172,-21],
 'across':[.39,-.057,.952,1.03,142,-27],
 'land':[.398,.083,.951,.74,155,-20],
 'align':[.175,.025,.713,2.12,123,-12],
 'under':[.322,.06,.85,1.08,142,-12],
 'lift':[.30,.06,.92,1.03,112,-7],
 'leave':[-.073,.056,.696,2.08,105,-10],
 'grip':[.43,-.177,.954,.52,163,-9],
 'carry':[.18,.065,.77,2.09,155,-11],
 'front':[.25,.063,.951,1.15,169,-14],
}
