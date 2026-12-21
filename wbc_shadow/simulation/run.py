"""Isolated MuJoCo benchmark. Starts no SDK, robot controller or external DDS endpoints."""
import os
import sys
import json
import argparse
from ipc import pair
import cv2
import ctypes as C
import multiprocessing as mp
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from common import HERE, restore, Receiver, Gravity
from guard import prepare
from controller import WholeBodyQP, foot_planes
from workers import serve, wrist, policy, vision, recorder


class Config(C.Structure):
    _fields_ = ([(name,C.c_int*29) for name in ('q','v','act')]
        + [(name,C.c_int*2) for name in ('feet','hands','posts')]
        + [(name,C.c_int) for name in ('pelvis','tray','obj','desk','floor_id','plate','site','weld')]
        + [(name,C.c_double*29) for name in ('kp','kd','limit','goal','lo','hi','pk','pd')]
        + [('planes',C.c_double*(22*47)),('bounds',C.c_double*22),('height',C.c_double)])


def config(r,mm):
    p = Receiver()
    if r.names!=Gravity().names or r.m.nv!=69 or r.m.nq!=72 or r.m.nu!=41:
        raise ValueError('unexpected model')
    c = Config()
    c.q[:],c.v[:],c.act[:] = r.qadr,r.vadr,r.act_robot
    c.feet[:],c.hands[:],c.posts[:] = r.gait.feet,[a['body'] for a in r.arms.values()],r.post_ids
    c.pelvis,c.tray,c.obj,c.desk,c.floor_id = r.pelvis,r.tray_b,r.obj_b,r.desk_id,r.floor
    c.plate,c.site,c.weld = r.m.geom('tray_geom').id,r.m.site('d435_camera_frame').id,r.weld
    c.kp[:],c.kd[:],c.limit[:],c.goal[:] = r.kp,r.kd,r.tau_lim,r.q_des
    c.lo[:],c.hi[:],c.pk[:],c.pd[:] = p.lo,p.hi,p.kp,p.kd
    planes,bounds = foot_planes()
    c.planes[:],c.bounds[:],c.height = planes.ravel(),bounds,mm/1000.
    return c


def native():
    lib = C.CDLL(str(ROOT/'build/runtime.so'))
    head = [C.POINTER(Config),C.c_void_p,C.c_void_p]
    ptr = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.first_torque.argtypes = head+[ptr]
    lib.run_loop.argtypes = head+[C.POINTER(C.c_int),C.c_int,C.c_double,ptr,ptr,C.POINTER(C.c_int),C.c_int,ptr,C.c_int,C.c_int,C.c_double,ptr,C.c_double]
    return lib


def spawn(ctx,cpu,target,*args):
    parent,child = pair()
    proc = ctx.Process(target=target,args=(child,cpu,*args),daemon=True)
    proc.start()
    child.close()
    return proc,parent


def episode(scene,task,folder,cpus,fault,assist=0.,sensors="truth",recover=False,command_lag=0,
            fraction=0.,capture='222043',offset=0.,bias_deg=0.,initial_pitch=0.,continuity=0.):
    if sensors=='field':
        from trace_inputs import trace_inputs
        trace=trace_inputs(capture,offset,bias_deg)
    else:
        trace=np.zeros(1)
    extra = scene.startswith('heldout')
    name = scene+'_'+task
    grip = HERE.parent/('desk_lift/extra_grips' if extra else 'transfer_ab/grips')/(scene+'.npz')
    ref = json.loads((HERE/('holdout' if extra else 'approved')/(scene+'.json')).read_text())
    if not ref['approved'] or not ref['repeat_match'] or not ref['attempts'][-1]['gate']['simulated_handoff']:
        raise ValueError('missing simulation preview')
    r,api,bridge = restore(grip)
    children = []
    cv2.setNumThreads(1)
    ctx = mp.get_context('fork')
    try:
        prepare(r,api,bridge)
        if initial_pitch:
            from trace_inputs import pitch_grasp
            pitch_grasp(r,initial_pitch)
        cfg = config(r,ref['height_mm'])
        r.d.ctrl[r.act_hand] = r.hand_des
        r.d.ctrl[r.act_hand_l] = r.hand_des_l
        lib = native()
        args = C.byref(cfg),r.m._address,r.d._address
        first = np.empty(29)
        initial = WholeBodyQP(r,height=cfg.height)
        reference = initial.torque(0)
        cfg.goal[:] = initial.goal
        if lib.first_torque(*args,first):
            raise RuntimeError('native QP')
        error = float(np.max(abs(first-reference)))
        print(name,'initial torque difference',error,flush=True)
        if error>1.e-5:
            raise ValueError('native QP mismatch')
        # Workers are forked before any DDS entities or threads are created.
        video = folder/(name+'.avi')
        frames = ctx.RawArray("B",640*480*4)
        children.append(spawn(ctx,cpus[4],recorder,video,frames))
        rec = children[0][1]
        children.append(spawn(ctx,cpus[1],serve,policy,{'policy':200,'after-policy':1500,'blend-policy':1350,'walk-policy':2600}.get(fault,-1)))
        children.append(spawn(ctx,cpus[2],serve,wrist,r,cfg.height,sensors!="truth"))
        # The camera sends video through the parent end of the recorder socket.
        if rec.recv(32,5)!=b'ready':
            raise ValueError('recorder startup')
        children.append(spawn(ctx,cpus[3],serve,vision,rec,frames,{'camera':200,'after-camera':1500,'blend-camera':1350,'walk-camera':2600}.get(fault)))
        for _,channel in children[1:]:
            if channel.recv(32,5)!=b'ready':
                raise RuntimeError('worker startup')
        for _,s in children[1:]:
            os.set_blocking(s.rx,False)
        fds = (C.c_int*6)(*[fd for _,s in children[1:] for fd in (s.rx,s.tx)])
        log = np.zeros((4426,64))
        log.fill(0.)
        poses = np.zeros((443,72))
        poses.fill(0.)
        count = C.c_int()
        os.sched_setaffinity(0,{cpus[0]})
        obs = np.zeros((4426,16))
        obs.fill(0.)
        mode = MODES.index(sensors)
        status = lib.run_loop(*args,fds,task=='back',assist,log,poses,C.byref(count),mode,obs,int(recover),command_lag,fraction,trace,continuity)
        print(name,'status',status,'rows',count.value,flush=True)
    finally:
        for child,sock in reversed(children):
            try:
                sock.send(b'!')
            except OSError:
                pass
            child.join(timeout=2)
            if child.is_alive():
                child.terminate()
                child.join()
            sock.close()
        r.close()
    n = count.value
    np.savez_compressed(folder/(name+'.npz'),log=log[:n],qpos=poses[:(n+9)//10],status=status,
                        continuity=continuity,initial_pitch=initial_pitch,pitch_fraction=fraction,capture=capture,offset=offset,bias_deg=bias_deg,
                        sensing=obs[:n],mode=sensors,recover=recover,command_lag=command_lag,initial_error=error,assist=assist,mm=ref['height_mm'],workers=[p.exitcode for p,_ in children])
    return status


MODES = ['truth','encoders','noise','delay2','delay4','bad-imu','field']

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene')
    parser.add_argument('task',choices=['stand','back'])
    parser.add_argument('--cpus',type=int,nargs=5,default=[2,4,6,8,16])
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--fault',choices=['policy','camera','after-policy','after-camera','blend-policy','blend-camera','walk-policy','walk-camera'])
    parser.add_argument('--assist',type=float,default=float(os.getenv("STEADY_SIM_ASSIST","0.")))
    parser.add_argument('--sensors',choices=MODES,default=os.getenv('STEADY_SIM_SENSORS','truth'))
    parser.add_argument('--recover',action='store_true')
    parser.add_argument('--command-lag',type=int,choices=range(4),default=0,help='extra actuator queue in 2 ms ticks')
    parser.add_argument('--pitch-fraction',type=float,default=0.)
    parser.add_argument('--capture',choices=['221146','222043'],default='222043')
    parser.add_argument('--offset',type=float,default=0.)
    parser.add_argument('--bias-deg',type=float,default=0.)
    parser.add_argument('--initial-pitch',type=float,default=0.)
    parser.add_argument('--continuity',type=float,default=0.)
    args = parser.parse_args()
    if not 0<=args.continuity<=1 or (args.continuity and args.assist<=0):
        parser.error('continuity requires assist and a weight in [0,1]')
    if not 0<=args.pitch_fraction<=1 or (args.pitch_fraction and args.sensors=='truth'):
        parser.error('bounded pitch requires estimated sensors')
    if args.sensors!='field' and (args.offset or args.bias_deg or args.capture!='222043'):
        parser.error('capture options need --sensors field')
    if args.recover and (args.sensors=='truth' or args.assist<=0):
        parser.error('stationary hold requires sensors and assist')
    folder = args.out if not args.fault else args.out/args.fault
    folder.mkdir(exist_ok=True,parents=True)
    sys.exit(episode(args.scene,args.task,folder,args.cpus,args.fault,args.assist,args.sensors,args.recover,args.command_lag,
                     args.pitch_fraction,args.capture,args.offset,args.bias_deg,args.initial_pitch,args.continuity))
