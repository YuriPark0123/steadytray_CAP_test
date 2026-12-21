"""Read-only G1 diagnostics. No command transport. Offline replay never imports the SDK."""
import argparse
import gc
import ctypes as C
import json
from pathlib import Path
import re
import time
import sys

import mujoco as mj
import numpy as np

HERE=Path(__file__).resolve().parent
FIELDS=('q','dq','tau_est','quat','gyro')
SIZES=(29,29,29,4,3)
LABELS=['projection','invalid input','support uncertain','infeasible QP','effort limit','packet rejected','stationary drift']
PAYLOAD=1.342


def check_abi(lib, *, replay, field=False):
    expected = {'3.2.6': 326, '4.1.0': 4001000}.get(mj.__version__)
    if not expected or (not (field or replay) and mj.__version__ != '3.2.6'):
        raise ValueError('Unsupported MuJoCo version for this mode')
    try:
        version = lib.observer_mj_version
    except AttributeError as exc:
        raise ValueError('Observer is outdated, rebuild with matching MuJoCo') from exc
    version.argtypes = []
    version.restype = C.c_int
    if version() != expected or mj.mj_version() != expected or mj.mj_versionString() != mj.__version__:
        raise ValueError('MuJoCo ABI mismatch')
    if field and (replay or not hasattr(lib, 'field_step')):
        raise ValueError('Expected field controller build')
    if replay and not hasattr(lib, 'replay_desk'):
        raise ValueError('Expected an offline replay library')


class Observer:
    def __init__(self,payload,pitch_fraction=0.,reserve=False,*,library=None,field=False):
        self.lib=C.CDLL(str(library or HERE/('desk_controller.so' if field else 'observer.so')))
        check_abi(self.lib, replay=library is not None, field=field)
        self.m=mj.MjModel.from_xml_path(str(HERE/'model.xml'))
        self.d=mj.MjData(self.m)
        with np.load(HERE/'config.npz',allow_pickle=False) as f:
            # Config stores our numeric arrays, never mjModel or mjData.
            if str(f['version'])!='3.2.6':
                raise ValueError('Unexpected reference configuration')
            blob=f['config'].tobytes()
            self.joints=f['joints']
        if len(self.joints)!=29 or [self.m.joint(str(s)).qposadr[0] for s in self.joints]!=[
                j+7+11*(j>=22) for j in range(29)]:
            raise ValueError('unexpected joint order')
        buf=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        self.lib.create.argtypes=[C.c_void_p,C.c_void_p,C.c_char_p,C.c_size_t]
        self.lib.create.restype=C.c_void_p
        self.lib.observe.argtypes=[C.c_void_p,buf,C.c_double,buf]
        self.lib.observe_packet.argtypes=[C.c_void_p,buf,C.c_double,buf,buf]
        self.lib.destroy.argtypes=[C.c_void_p]
        self.lib.destroy.restype=None
        self.handle=self.lib.create(self.m._address,self.d._address,blob,len(blob))
        if not self.handle:
            raise ValueError('configuration ABI or model mismatch')
        self.lib.ankle_budget.argtypes=[]
        self.lib.ankle_budget.restype=C.c_double
        self.ankle_budget=self.lib.ankle_budget()
        self.lib.set_reserve.argtypes=[C.c_void_p,C.c_int]
        self.lib.set_reserve.restype=None
        self.lib.set_reserve(self.handle,int(reserve))
        self.lib.set_loaded.argtypes=[C.c_void_p,C.c_int]
        self.lib.set_loaded.restype=None
        self.lib.set_loaded(self.handle,int(payload))
        self.lib.set_posture.argtypes=[C.c_void_p,C.c_double]
        self.lib.set_posture.restype=C.c_int
        if not self.lib.set_posture(self.handle,pitch_fraction):
            self.close()
            raise ValueError('invalid pitch fraction')

    def close(self):
        if self.handle:
            self.lib.destroy(self.handle)
            self.handle=None

    def step(self,x,dt,packet=None):
        x=np.ascontiguousarray(x,dtype=np.float64)
        if not self.handle or x.shape!=(94,):
            raise ValueError('expected one 29-joint LowState')
        y=np.full(41,np.nan)
        if packet is None:
            status=self.lib.observe(self.handle,x,dt,y)
        else:
            pd=np.ascontiguousarray(packet,dtype=np.float64)
            if pd.shape!=(29,5):
                raise ValueError('expected 29 PD rows of q, dq, kp, kd, tau')
            status=self.lib.observe_packet(self.handle,x,dt,y,pd.ravel())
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


def decode(msg,crc,last,previous_crc=None):
    tick=int(msg.tick)
    delta=1 if last is None else (tick-last)&0xffffffff
    if msg.crc!=crc.Crc(msg):
        return 1
    if msg.mode_pr!=0 or msg.mode_machine not in (2,5):
        return 2
    # The G1 can deliver distinct messages in the same millisecond.
    if delta>=0x80000000 or (delta==0 and (previous_crc is None or msg.crc==previous_crc)):
        return 3
    if any(m.motorstate for m in msg.motor_state[:29]):
        return 4
    return 0


def sdk_messages(interface,seconds):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    ChannelFactoryInitialize(0,interface)
    reader=ChannelSubscriber('rt/lowstate',LowState_)
    reader.Init()
    try:
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            msg=reader.Read(timeout=.25)
            if msg is not None:
                yield time.monotonic(),msg
    finally:
        reader.Close()


def recording_reader(participant,topic):
    # Only for the recorder. A controller must not consume a backlog as fresh state.
    from cyclonedds.sub import DataReader
    from cyclonedds.qos import Policy,Qos
    return DataReader(participant,topic,qos=Qos(Policy.History.KeepLast(4)))


def read_messages(reader,seconds):
    from cyclonedds.util import duration
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        # take_one constructs a WaitSet and a condition on every SDK read.
        # Reuse them until idle. Timestamp each message before CRC and packing.
        for msg in reader.take_iter(timeout=duration(milliseconds=50)):
            stamp=time.monotonic()
            if stamp>=end:
                return
            yield stamp,msg


def raw_frames(reader,seconds):
    """Record immutable CDR only. Never pass this backlog to a controller."""
    from cyclonedds.core import WaitSet,ReadCondition,SampleState,InstanceState,ViewState
    from cyclonedds.util import duration
    # The same binding used by DataReader.take in the SDK's CycloneDDS.
    from cyclonedds._clayer import ddspy_take
    condition=ReadCondition(reader,ViewState.Any|InstanceState.Alive|SampleState.NotRead)
    wait=WaitSet(reader.participant)
    wait.attach(condition)
    idle=duration(milliseconds=50)
    end=time.monotonic()+seconds
    received=0
    limit=int(seconds*2000)+100
    while time.monotonic()<end:
        items=ddspy_take(condition._ref,1)
        stamp=time.monotonic()
        if isinstance(items,int):
            raise RuntimeError(f'DDS take failed ({items})')
        if not items:
            wait.wait(idle)
            continue
        data,info=items[0]
        if stamp>=end:
            break
        if not info.valid_data or not 0<len(data)<=4096 or received>=limit:
            raise RuntimeError('invalid or excessive G1 state data')
        received+=1
        yield stamp,bytes(data)


def deferred_messages(reader,seconds):
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    frames=list(raw_frames(reader,seconds))
    for stamp,raw in frames:
        yield stamp,LowState_.deserialize(raw)


def dds_messages(interface,seconds,method):
    from cyclonedds.domain import Domain,DomainParticipant
    from cyclonedds.topic import Topic
    from unitree_sdk2py.core.channel_config import ChannelConfigHasInterface
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    config=ChannelConfigHasInterface.replace('$__IF_NAME__$',interface)
    domain=Domain(0,config)
    participant=DomainParticipant(0)
    topic=Topic(participant,'rt/lowstate',LowState_)
    reader=recording_reader(participant,topic)
    yield from method(reader,seconds)


def unpack(messages):
    from unitree_sdk2py.utils.crc import CRC
    crc=CRC()
    last=previous_crc=None
    for stamp,msg in messages:
        reason=decode(msg,crc,last,previous_crc)
        if not reason:
            last=msg.tick
            previous_crc=msg.crc
        motors=msg.motor_state[:29]
        x=np.array([m.q for m in motors]+[m.dq for m in motors]+[m.tau_est for m in motors]
                   +list(msg.imu_state.quaternion)+list(msg.imu_state.gyroscope),float)
        yield stamp,msg.tick,x,reason


def live(interface,seconds,reader='deferred'):
    if not re.fullmatch('[a-zA-Z0-9_.-]{1,32}',interface):
        raise ValueError('invalid interface')
    if reader=='sdk':
        yield from unpack(sdk_messages(interface,seconds))
    else:
        method={'persistent':read_messages,'deferred':deferred_messages}[reader]
        yield from unpack(dds_messages(interface,seconds,method))


def capture(stream):
    # Keep SDK samples out of the buffer. Do not execute QPs in the reader loop.
    enabled=gc.isenabled()
    try:
        gc.disable()
        return list(stream)
    finally:
        if enabled: gc.enable()


def record(stream,output,payload,pitch_fraction=0.,buffered=False,reader='offline'):
    if output.exists():
        raise FileExistsError(output)
    o=Observer(payload,pitch_fraction)
    rows=[]
    previous=None
    origin=None
    drift=False
    try:
        if buffered:
            stream=capture(stream)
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
                    o=Observer(payload,pitch_fraction)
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
    info=dict(source_samples=len(rows),reader=reader,pitch_fraction=pitch_fraction,payload_kg=PAYLOAD if payload else 0,
              duration_s=float(t[-1]-t[0]),max_interval_ms=float(gap.max()) if len(gap) else None,
              intervals_over_4ms=int(sum(gap>4)),p99_observer_ms=float(np.percentile(ms,99)),
              counts={s:int(sum(status==i)) for i,s in enumerate(LABELS)},
              authorized=False)
    accepted_ticks=tick[reject==0]
    if len(accepted_ticks)>1 and np.all(accepted_ticks>=0):
        delta=np.diff(accepted_ticks.astype(np.int64)) & 0xffffffff
        if np.all(delta<0x80000000):
            arrival=t[reject==0]
            # Relative variation only. Robot clock and host clock are not synchronized.
            skew=(arrival[1:]-arrival[0])*1000-np.cumsum(delta)
            info['tick_skew_span_ms']=float(np.ptp(np.r_[0.,skew]))
            info['same_tick_samples']=int(sum(delta==0))
            info['missed_ticks']=int(np.maximum(delta-1,0).sum())
            info['tick_coverage']=float((1+np.count_nonzero(delta))/(1+delta.sum()))
    if good.any():
        score=abs(y[good,12:][:,[4,10]]-x[good,58:87][:,[4,10]])
        info['ankle_abs_difference_median_Nm']=np.median(score,axis=0).tolist()
        info['ankle_abs_difference_peak_Nm']=score.max(axis=0).tolist()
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
            and report.get('tick_coverage',0.)>=.95
            and report['counts']['projection']==report['source_samples'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--replay',type=Path)
    g.add_argument('--interface')
    p.add_argument('--reader',choices=['deferred','persistent','sdk'],default='deferred')
    p.add_argument('--seconds',type=float,default=10.)
    p.add_argument('--loaded',action='store_true',help='assume full 1.342 kg payload for offline comparison')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pitch-fraction',type=float,default=0.,help='fraction of initial pitch to retain (0..1, capped at 2 deg)')
    a=p.parse_args()
    if not 0<a.seconds<=60 or (a.interface and a.loaded):
        p.error('live recording is bounded to 60 s and unloaded diagnostics')
    if not 0<=a.pitch_fraction<=1:
        p.error('pitch fraction must be between zero and one')
    if a.interface and a.reader=='deferred':
        try:
            from cyclonedds._clayer import ddspy_take
        except ImportError:
            print('Raw DDS unavailable. Using the SDK recording path.',file=sys.stderr)
            a.reader='sdk'
    stream=replay(a.replay) if a.replay else live(a.interface,a.seconds,a.reader)
    report=record(stream,a.out,a.loaded,a.pitch_fraction,buffered=bool(a.interface),
                  reader=a.reader if a.interface else 'offline')
    if a.interface and not complete_stream(report,a.seconds):
        raise SystemExit('recorded with incomplete or suspect telemetry')
