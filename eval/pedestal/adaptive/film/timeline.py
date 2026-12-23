from shots import *
from dataclasses import dataclass

@dataclass
class Section:
    id: str
    names: tuple
    view: str
    start: float
    stop: float
    speed: float
    duration: float=0
    def __post_init__(self):
        self.n=round((self.duration if self.duration else (self.stop-self.start)/self.speed)*FPS)
    def tick(self,k):
        return self.start+(self.stop-self.start)*k/self.n

O=('online',)
B=('opposition',)
T=('open_check','opposition')
G=('grip0','grip1')
WALK=('walk0','walk1')
CUTS=[
 Section('start',O,'intro',37.1,41.1,1.25),
 Section('begin',O,'wide',0,3.18,1),
 Section('switch',O,'obj',3.18,5.24,.5),
 Section('cancel',O,'obj',5.24,16.98,4),
 Section('json',O,'wide',16.98,26.4,3),
 Section('reach',O,'wide',26.4,33.8,2),
 Section('test',O,'both',33.8,37.5,1),
 Section('lift',O,'both',37.5,39.26,.65),
 Section('transfer',O,'across',39.26,42.26,1),
 Section('place',O,'land',42.26,46.22,1.25),
 Section('retract',O,'wide',46.22,53.48,3),
 Section('align',O,'align',53.48,62.14,3),
 Section('under',O,'under',62.14,70.49,2.5),
 Section('handoff',O,'lift',70.49,74.49,1.25),
 Section('walk',O,'leave',74.49,80.49,1),
 Section('thumb',T,'thumb',8.22,9.02,.25),
 Section('again',T,'thumb',9.02,9.82,.25),
 Section('retry',B,'wide',9.82,17.84,3),
 Section('alt',B,'wide',17.84,25.24,2.5),
 Section('contact',B,'both',25.24,30.7,1.5),
 Section('altplace',B,'across',30.7,37.66,2),
 Section('altdone',B,'land',37.66,45.2,2.5),
 Section('grasp',G,'grip',14.7,16.5,.8),
 Section('pull',G,'grip',16.5,16.9,.1),
 Section('save',G,'grip',16.9,19.,.75),
 Section('recover',G,'grip',19.,22.,1),
 Section('gripdone',G,'grip',22.,22.,0,2.8),
 Section('force',WALK,'track',3.95,4.5,.25),
 Section('brake',WALK,'track',4.5,5.3,.25),
 Section('settle',WALK,'compare',5.3,10,1),
 Section('score',WALK,'compare',10.,10.,0,3.3),
 Section('end',(),'',0,0,0,6.4)]
def schedule():
    for c in CUTS:
        for k in range(c.n):
            yield c,k,c.tick(k)
def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)

def take(c,t,j):
    name=c.names[j]
    key=c.view
    if name=='open_check':t=10.98+min(t-8.22,.8)
    if name=='grip0':t=min(t,16.87)
    a=views.get(key)
    if key=='grip':
        w=smooth((t-15.98)/3)
        a=[.444+.04*w,-.220+.31*w,.947,.575+.17*w,169,-12-7*w]
        if t>19:
            a[0]-=.087*smooth((t-19)/1.8)
    if key=='track':
        a=[.322-.086*smooth((t-4)/1.5),.066,.965,.99,173,-10]
    if key=='compare':a=[-.095,.055,.711,2.12,111,-10]
    if key=='intro':a=[.35,-.066,.953,1.1,137+19*smooth((t-37.1)/4),-20]
    if key=='thumb':a=[.218,-.228,.926,.318,137,-29]
    if key=='both':
        h=smooth((t-(37.5 if name=='online' else 28.94))/1.76)
        a=[.397,-.218,.878+.112*h,.604,170,-19]
    if key=='obj':a=[.382,-.206,.819,.605,132,-32]
    if c.id=='walk':a=[-.035-.085*smooth((t-74.49)/6),.051,.694,2.11,108,-10]
    return name,t,a

if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    folder=Path(sys.argv[1]);folder.mkdir(parents=True,exist_ok=True)
    jobs=int(sys.argv[3]);job=int(sys.argv[2])
    # One render per frozen shot or repeated sample. Duplicates are resolved at compositing.
    cam=None
    shape=None
    seen={}
    try:
        for i,(c,k,t) in enumerate(schedule()):
            for j in range(len(c.names)):
                n,s,a=take(c,t,j)
                wh=(W,H) if len(c.names)==1 else (SW,SH)
                key=(n,round(s,6),tuple(a),wh)
                dest=folder/f'{i:05d}-{j}.jpg'
                if key in seen:continue
                seen[key]=dest
                if i%jobs!=job or (dest.exists() and cv2.imread(str(dest)) is not None):continue
                if wh!=shape:
                    if cam:cam.close()
                    cam=Camera(*wh)
                    shape=wh
                im=cam.frame(n,s,a)
                assert cv2.imwrite(str(dest),im,[cv2.IMWRITE_JPEG_QUALITY,96])
    finally:
        if cam:cam.close()
