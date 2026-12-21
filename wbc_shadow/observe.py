"""Read-only G1 diagnostics. No command transport. Offline replay never imports the SDK."""
import argparse
import ctypes as C
import json
from pathlib import Path
import re
import time

import mujoco as mj
import numpy as np

HERE=Path(__file__).resolve().parent
FIELDS=('q','dq','tau_est','quat','gyro')
SIZES=(29,29,29,4,3)
LABELS=['projection','invalid input','support uncertain','infeasible QP','effort limit','packet rejected','stationary drift']
PAYLOAD=1.342


class Observer:
    def __init__(self,payload):
        self.m=mj.MjModel.from_xml_path(str(HERE/'model.xml'))
        self.d=mj.MjData(self.m)
        with np.load(HERE/'config.npz',allow_pickle=False) as f:
            if str(f['version'])!=mj.__version__:
                raise ValueError('MuJoCo version mismatch')
            blob=f['config'].tobytes()
            self.joints=f['joints']
        if len(self.joints)!=29 or [self.m.joint(str(s)).qposadr[0] for s in self.joints]!=[
                j+7+11*(j>=22) for j in range(29)]:
            raise ValueError('unexpected joint order')
        self.lib=C.CDLL(str(HERE/'observer.so'))
        buf=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        self.lib.create.argtypes=[C.c_void_p,C.c_void_p,C.c_char_p,C.c_size_t]
        self.lib.create.restype=C.c_void_p
        self.lib.observe.argtypes=[C.c_void_p,buf,C.c_double,buf]
        self.lib.destroy.argtypes=[C.c_void_p]
        self.lib.destroy.restype=None
        self.handle=self.lib.create(self.m._address,self.d._address,blob,len(blob))
        if not self.handle:
            raise ValueError('configuration ABI or model mismatch')
        self.lib.set_loaded.argtypes=[C.c_void_p,C.c_int]
        self.lib.set_loaded.restype=None
        self.lib.set_loaded(self.handle,int(payload))

    def close(self):
        if self.handle:
            self.lib.destroy(self.handle)
            self.handle=None

    def step(self,x,dt):
        x=np.ascontiguousarray(x,dtype=np.float64)
        if not self.handle or x.shape!=(94,):
            raise ValueError('expected one 29-joint LowState')
        y=np.full(41,np.nan)
        status=self.lib.observe(self.handle,x,dt,y)
        if status:
            y[12:]=np.nan
        return status,y


def replay(path):
    with np.load(path,allow_pickle=False) as f:
        t=f['time']
        arrays=[f[k] for k in FIELDS]
        if t.ndim!=1 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or any(
                a.shape!=(len(t),n) for a,n in zip(arrays,SIZES)):
            raise ValueError('malformed trace')
        flags=f['reject'] if 'reject' in f else np.zeros(len(t),int)
        ticks=f['tick'] if 'tick' in f else np.full(len(t),-1)
        if flags.shape!=t.shape or ticks.shape!=t.shape:
            raise ValueError('malformed flags')
        for i,x in enumerate(np.column_stack(arrays)):
            yield t[i],ticks[i],x,flags[i]


def decode(msg,crc,last):
    tick=int(msg.tick)
    delta=1 if last is None else (tick-last)&0xffffffff
    if msg.crc!=crc.Crc(msg):
        return 1
    if msg.mode_pr!=0 or msg.mode_machine not in (2,5):
        return 2
    if not 0<delta<0x80000000:
        return 3
    if any(m.motorstate for m in msg.motor_state[:29]):
        return 4
    return 0


def live(interface,seconds):
    if not re.fullmatch('[a-zA-Z0-9_.-]{1,32}',interface):
        raise ValueError('invalid interface')
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    from unitree_sdk2py.utils.crc import CRC
    crc=CRC()
    ChannelFactoryInitialize(0,interface)
    reader=ChannelSubscriber('rt/lowstate',LowState_)
    reader.Init()
    last=None
    end=time.monotonic()+seconds
    try:
        while time.monotonic()<end:
            msg=reader.Read(timeout=.25)
            stamp=time.monotonic()
            if msg is None:
                continue
            reason=decode(msg,crc,last)
            if not reason:
                last=msg.tick
            x=np.array([getattr(m,k) for k in FIELDS[:3] for m in msg.motor_state[:29]]
                       +list(msg.imu_state.quaternion)+list(msg.imu_state.gyroscope),float)
            yield stamp,msg.tick,x,reason
    finally:
        reader.Close()


def record(stream,output,payload):
    if output.exists():
        raise FileExistsError(output)
    o=Observer(payload)
    rows=[]
    previous=None
    origin=None
    drift=False
    try:
        for t,tick,x,reject in stream:
            start=time.monotonic_ns()
            dt=.002 if previous is None else t-previous
            if reject:
                status,y=5,np.full(41,np.nan)
            else:
                status,y=o.step(x,dt)
                if status!=1:
                    if origin is None:
                        origin=y[10:12].copy()
                    # Stationary recording only. Latch the existing displacement
                    # warning even if estimated foot support later recovers.
                    drift |= bool(np.any(abs(y[10:12]-origin)>[.040,.035]))
                    if drift and not status:
                        status=6
                        y[12:]=np.nan
                    previous=t
                elif dt>.2:
                    # Never bridge long gaps with stale odometry.
                    o.close()
                    o=Observer(payload)
                    previous=None
            rows.append((t,tick,x,reject,status,y,drift,(time.monotonic_ns()-start)*1e-6))
    finally:
        o.close()
    if not rows:
        raise RuntimeError('no samples received')
    t,tick,x,reject,status,y,drift,ms=map(np.asarray,zip(*rows))
    values=dict(zip(FIELDS,np.split(x,[29,58,87,91],axis=1)))
    gap=np.diff(t)*1e3
    good=status==0
    valid=np.isfinite(y[:,0])
    info=dict(source_samples=len(rows),payload_kg=PAYLOAD if payload else 0,
              duration_s=float(t[-1]-t[0]),max_interval_ms=float(gap.max()) if len(gap) else None,
              intervals_over_4ms=int(sum(gap>4)),p99_observer_ms=float(np.percentile(ms,99)),
              counts={s:int(sum(status==i)) for i,s in enumerate(LABELS)},
              authorized=False)
    for name,mask in [('stationary_drift',drift),('support_uncertain',status==2)]:
        idx=np.flatnonzero(mask)
        if len(idx):
            info[name+'_s']=float(t[idx[0]]-t[0])
    if valid.any():
        info['median_estimated_N']=np.median(y[valid,:2],axis=0).tolist()
    if good.any():
        info['peak_projected_ankle_Nm']=float(abs(y[good,12:][:,[4,10]]).max())
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as f:
        np.savez_compressed(f,**values,time=t,tick=tick,reject=reject,status=status,
            drift_alarm=drift,foot_N=y[:,:2],foot_velocity_mismatch=y[:,2],support=y[:,3],base=y[:,4:7],
            com=y[:,7:10],relative_base=y[:,10:12],projection=y[:,12:],observer_ms=ms,
            joints=o.joints,summary=json.dumps(info))
    print(json.dumps(info,indent=2))
    return info


def complete_stream(report,seconds):
    return (report['source_samples']>=2 and report['duration_s']>=.9*seconds
            and report['intervals_over_4ms']==0
            and report['counts']['projection']==report['source_samples'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--replay',type=Path)
    g.add_argument('--interface')
    p.add_argument('--seconds',type=float,default=10.)
    p.add_argument('--loaded',action='store_true',help='assume full 1.342 kg payload for offline comparison')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not 0<a.seconds<=60 or (a.interface and a.loaded):
        p.error('live recording is bounded to 60 s and unloaded diagnostics')
    stream=replay(a.replay) if a.replay else live(a.interface,a.seconds)
    report=record(stream,a.out,a.loaded)
    if a.interface and not complete_stream(report,a.seconds):
        raise SystemExit('recorded with incomplete or suspect telemetry')
