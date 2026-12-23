"""Continue a successful CaP rollout in the same MuJoCo model. Simulation only."""
from chain import HERE, init, mj, np, TaskFailure, json
from types import SimpleNamespace
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
import sys,tempfile

sides=('left','right')
fingers=('index','middle','ring','pinky')
def ease(x):
    x=min(1.,max(0.,x))
    return x**3*(10-15*x+6*x*x)

def resume(case):
    path=HERE/case
    rep=json.loads((path/'cap.json').read_text())
    assert rep['phase']=='placed' and not rep['stop']
    o=SimpleNamespace(**rep['opts'])
    with tempfile.TemporaryDirectory() as td:r=init(o,td+'/sim.xml')
    s=np.load(path/'cap.npz')
    mj.mj_setState(r.m,r.d,s['state'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_forward(r.m,r.d)
    assert abs(r.d.time-rep['t'])<1e-6
    r._steps=int(s['steps']); r.q_des=s['goal']; r.gait.target=s['gait']
    r.hand_des=s['hand']; r.hand_des_l=s['hand_l']
    r.center=np.array([.37,0])+np.array([rep['trace'][-1]['out'][k] for k in ('dx','dy')])
    r.hands=[r.m.body(side+'_hand_base_link').id for side in sides]
    r.body_names=[r.m.body(b).name for b in r.m.geom_bodyid]
    return r

def solve(r,side,xyz,angle=-2,seed=None,yaw=0):
    s=1-2*side
    ix=r.qadr[15+7*side:22+7*side]; m=r.m
    if not hasattr(r,"scratch"):r.scratch=mj.MjData(m)
    d=r.scratch;d.qpos[:]=r.d.qpos
    hand=r.hands[side]
    orient=Rot.from_euler('zy',[s*yaw,angle],degrees=True).as_matrix()@np.array([[0,0,1],[0,-1,0],[1,0,0]])
    if seed is None:seed=np.array([0.,0.,0.,0.,-s*np.pi/2,0.,0.])
    def residual(q):
        d.qpos[ix]=q;mj.mj_kinematics(m,d)
        return np.r_[d.xpos[hand]-xyz,.15*Rot.from_matrix(d.xmat[hand].reshape(3,3)@orient.T).as_rotvec(),.002*(q-seed)]
    b=m.jnt_range[[m.joint(r.names[j]).id for j in range(15+side*7,22+side*7)]].T
    sol=least_squares(residual,seed,bounds=b,max_nfev=90)
    return sol.x,np.linalg.norm(residual(sol.x)[:6])

def path(r,x=.25,y=.149,angle=-2,z=.053,back=.08):
    xy=r.d.qpos[:2]+r.center-[.37,0]
    def point(t,h):
        return np.r_[xy+[x-back*min(1,t/.10),0],r.opt.desk+z+h]
    err=[];paths=[]
    for i in range(2):
        q=None;ingress=[];lift=[]
        for t in np.linspace(0,.314-y,13):
            q,e=solve(r,i,point(t,0)+[0,(1-2*i)*(y+t),0],angle,q)
            err.append(e);ingress.append(q)
        q=ingress[0]
        for h in np.linspace(0,.107,10):
            q,e=solve(r,i,point(0,h)+[0,(1-2*i)*y,0],angle,q)
            err.append(e);lift.append(q)
        paths.append(ingress[::-1]+lift)
    return np.concatenate(paths,axis=1),max(err)
def interp(seq,w):
    u=ease(w)*(len(seq)-1);i=min(int(u),len(seq)-2)
    return seq[i]+(u-i)*(seq[i+1]-seq[i])
def entry(r,route,wide=.8):
    home=r.q_des[15:].copy();spread=home.copy()
    spread[[1,8]]=[wide,-wide]
    spread[[4,11]]=[-1.55,1.55]
    r.phase='entry'
    r.hand_des[2:]=.95;r.hand_des_l[2:]=.95;r.step(.55)
    via=route[0].copy();via[[3,10]]-=.85;via[[1,8]]+=[.21,-.21]
    for start,end,dur in [ (home,spread,1.65),(spread,via,2.1),(via,route[0],1.2),(route[0],route[0],.35),(None,None,2.5)]:
        if dur==1.2:r.hand_des[:]=0;r.hand_des_l[:]=0
        n=round(dur/r.dt)
        for k in range(n):
            w=(k+1)/n
            r.q_des[15:]=interp(route[:13],w) if start is None else start+(end-start)*ease(w)
            r.step(r.dt)
            for a,b in r.d.contact.geom:
                if r.m.geom_bodyid[a]==r.tray_b:a,b=b,a
                if r.m.geom_bodyid[b]==r.tray_b and r.m.geom_contype[a]==2:
                    raise TaskFailure('entry '+r.body_names[a]+' '+r.m.geom(b).name)
if __name__=='__main__':
    r=resume(sys.argv[1]);route,err=path(r)
    print('IK',err,route[0],route[12],r.dt,r.kp)
    try:entry(r,route)
    finally:
        print('t',r.d.time,'hands',r.d.xpos[r.hands]-r.origin_xy())
        r.close()
