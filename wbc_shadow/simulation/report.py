"""Read-only analysis of the loop, worker and actuator traces. Times in ms."""
import argparse
import sys
import csv
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
REASONS = {0:'complete',1:'model',2:'dds startup',3:'camera startup',4:'late wake',
    5:'worker output',6:'raw target',7:'effort or speed',8:'stale camera',
    9:'camera send',10:'IK deadline',11:'handoff gate',12:'QP',13:'actor deadline',
    14:'actor send',15:'actor cadence',16:'stale actor',17:'torque',18:'DDS mismatch',
    19:'late publication',21:'desk',22:'support',23:'nonfinite',24:'payload or grip',
    25:'recontact',26:'clearance',27:'stationary balance',28:'base',29:'angles',30:'velocity',31:'assist config',32:'assist QP',
    33:'invalid observation',34:'support gate',35:'hold lost',36:'stationary hold only',37:'stale field sample',
    38:'backup unavailable',39:'braked to stand',40:'stop unconfirmed',41:'ankle reserve',42:'attitude gyro mismatch',
    43:'desk contact confirmed',44:'landing unconfirmed',45:'PD encoding',46:'simulated effort limit'}


def stats(a):
    a=np.asarray(a)
    if len(a)==0:
        return {}
    return {k:round(float(v),5) for k,v in zip(
        ('n','mean','p50','p95','p99','max'),[len(a),np.mean(a),*np.percentile(a,[50,95,99,100])])}


def metrics(z):
    published=z[z[:,23]>0]
    actor=z[z[:,24]>0]
    out={'wake':(z[:,19]-z[:,18])/1e6,
         'control_to_local_dds':(published[:,23]-published[:,18])/1e6,
         'period_dds':np.diff(published[:,23])/1e6,
         'period_actor':np.diff(z[z[:,45]>0,45])/1e6,
         'dds_local':(published[:,23]-published[:,22])/1e6,
         'qp':(published[:1300,21]-published[:1300,20])/1e6,
         'camera_age':z[z[:,44]>0,44],
         'physics':(published[:,46]-published[:,23])/1e6,
         'tag_error_mm':z[z[:,34]>0,43]}
    for i,key in [(24,'actor'),(29,'ik'),(34,'camera')]:
        rows=z[z[:,i]>0,i:i+5]
        assert np.all(np.diff(rows[:,:4],axis=1)>=0)
        if len(rows):
            assert np.all(rows[:,4]<np.flatnonzero(z[:,i]>0))
        for a,b,suffix in [(1,0,'queue'),(2,1,'compute'),(3,0,'consumed')]:
            out[key+'_'+suffix]=(rows[:,a]-rows[:,b])/1e6
    take=actor[(actor[:,28]>=1300)&(actor[:,23]>0)]
    out['actor_to_dds']=(take[:,23]-take[:,24])/1e6
    return out


def evaluate(path):
    with np.load(path,allow_pickle=False) as f:
        z=f['log']
        code=int(f['status'])
        workers=f['workers']
        err=float(f['initial_error'])
        mm=int(f['mm'])
        poses=f['qpos']
    scene,task=path.stem.rsplit('_',1)
    status=REASONS[code]
    t=metrics(z)
    out=dict(scene=scene,task=task,status=status,samples=len(z),height_mm=mm,qp_diff_Nm=err)
    if len(z) and z[:,47].max()>0:
        samples=z[(z[:,28]>=1250)&(z[:,28]<1300)]
        if len(samples):
            out.update(gate_speed_rad_s=float(samples[:,47].max()),
                       gate_support_margin_rad=float(samples[:,48].min()))
            if code==7 and samples[:,47].max()>.15:
                out['status']='joint speed'
    if code in (0,43) and task=='stand' and (code==43 or len(z)==1925):
        with np.load(path,allow_pickle=False) as f:
            if 'desk' not in f or not f['desk']: raise ValueError('unexpected short trace')
            if not (ROOT/'desk/audit.py').is_file():
                sys.path.insert(0, str(ROOT.parent))
            from desk.audit import check
            reason=int(f['sensing'][-1,11])
            task_key='normal' if code==0 else ('after' if reason==8 else 'blend')
            evidence=check(f,task_key)
        out.update(status='stationary handoff' if code==0 else 'desk contact confirmed',
                   peak_bottle_deg=evidence['bottle_deg'])
        return out,t
    if code not in (0,39):
        if len(z):
            out.update(last_tick_s=float(z[-1,0]),peak_bottle_deg=float(z[:,13].max()))
        return out,t
    assert np.isfinite(z).all() and np.isfinite(poses).all() and err<=1e-5 and not workers.any()
    assert len(z)==(4426 if task=='back' else 2926) and len(poses)==(len(z)+9)//10
    assert (np.diff(z[:,18])==2_000_000).all() and len(t['period_dds'])==len(z)-2
    assert t['control_to_local_dds'].max()<2 and np.all(z[:-1,46]>z[:-1,23])
    assert np.all(z[:,11]>=2) and z[:,12:14].max()<10 and z[:,14].max()<=15
    assert z[1300:,4].min()>=10 and z[1300:,10].max()==0 and np.all(z[1425:,17]==1)
    assert np.array_equal(z[z[:,24]>0,28],np.arange(0,len(z)-1,10))
    assert np.array_equal(z[z[:,29]>0,33],np.arange(0,1300,10))
    assert t['camera_age'].max()<=60 and t['period_actor'].mean()<=25 and t['period_actor'].max()<=40
    gate=z[(z[:,28]>=1250)&(z[:,28]<1300)]
    assert len(gate)==5 and (gate[:,40]==1).all() and gate[:,39].max()<=10
    settle=np.ptp(z[-250:,1:3],axis=0).max()
    travel=z[1300,1]-z[-1,1]
    if settle>20: out['status']='not settled'
    if code==39:
        onset=int(abs(z[-1,62]))
        assert task=='back' and 1930<=onset<=3430 and (z[onset:,62]==z[-1,62]).all()
        assert not z[:onset,62].any() and z[onset,63]>=5
        cmd=z[onset:-1,53]
        assert (cmd<=0.).all() and (np.diff(cmd)>=-1.e-10).all()
        assert not cmd[-250:].any() and (z[-250:-1,51:53]==1).all()
        out.update(late_worker="primary" if z[-1,62]>0 else "standby",brake_s=onset*.002,stop_delta_mm=z[onset,1]-z[-1,1],
                   cmd_zero_ms=2*int(np.flatnonzero(cmd==0.)[0]))
    if task=='back' and code==0 and travel<200: out['status']='short retreat'
    if task=='stand' and z[-1,3]<20: out['status']='low stand'
    out.update(retreat_mm=travel,last_half_s_range_mm=settle,hip_delta_Nm=gate[:,39].max(),
        peak_bottle_deg=z[:,13].max(),peak_shift_mm=z[:,14].max(),gap_mm=z[1300:,4].min(),
        left_ankle_target_deg=np.degrees(z[:,41].max()),right_ankle_target_deg=np.degrees(z[:,42].max()),
        peak_ankle_Nm=abs(z[:,15:17]).max(),max_dds_gap_ms=t['period_dds'].max(),
        actor_period_ms=t['period_actor'].mean(),p99_control_ms=np.percentile(t['control_to_local_dds'],99),
        max_control_ms=t['control_to_local_dds'].max(),max_cam_age_ms=t['camera_age'].max(),
        forward_pre_mm=z[1300:1926,1].max()-z[1300,1])
    if task=='back':
        out.update(forward_after_mm=z[1925:,1].max()-z[1925,1])
    return {k:round(float(v),5) if isinstance(v,float) else v for k,v in out.items()},t


def write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def field(path):
    with np.load(path,allow_pickle=False) as f:
        for name,columns in {
            'policy':['input','queue','compute','collect'],
            'dds':['pack_crc','write'],
            'gravity':['compensate'],
            'camera':['lock','frame_wait','copy','detect']}.items():
            x=f[name]
            if not len(x): continue
            offset=int(name in ('policy','dds'))
            y=x[:,offset:offset+len(columns)+1]
            if np.any(np.diff(y,axis=1)<0): raise ValueError(name+' timestamps')
            print(name,'spacing',stats(np.diff(y[:,0])/1e6))
            for j,key in enumerate(columns):
                print(name,key,stats((y[:,j+1]-y[:,j])/1e6))
            if name=='policy':
                print(name,'input_to_collect',stats((y[:,-1]-y[:,0])/1e6))


def main(folder):
    scenes=list(csv.DictReader((ROOT.parent/'summary.csv').open()))
    reports=[]
    timings=[]
    for r in scenes:
        for task in ('stand','back'):
            path=folder/(r['scene']+'_'+task+'.npz')
            out,t=evaluate(path)
            reports.append(out)
            if out['status']=='complete': timings.append(t)
    write(folder/'summary.csv',reports)
    print(Counter((x['task'],x['status']) for x in reports))
    if timings:
        metrics=[]
        for k in timings[0]:
            v=np.concatenate([x[k] for x in timings])
            metrics.append(dict(stage=k,**stats(v)))
        write(folder/'timing.csv',metrics)
        for r in metrics: print(r)
    for fault in ('policy','camera','after-policy','after-camera'):
        p=folder/fault/'center_730_back.npz'
        if p.exists():
            out,_=evaluate(p)
            print('fault',fault,out['status'],out['samples'])
            if out['status']!={'camera':'stale camera','policy':'actor deadline'}[fault.removeprefix('after-')]:
                raise RuntimeError('unexpected fault response')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?',default=ROOT/'pinned')
    parser.add_argument('--field',type=Path)
    parser.add_argument('--trial',type=Path)
    a=parser.parse_args()
    if a.field: field(a.field)
    elif a.trial:
        out,t=evaluate(a.trial)
        print(out)
        for k,v in t.items(): print(k,stats(v))
        sys.exit(0 if out['status']=='complete' else 1)
    else: main(a.folder)
