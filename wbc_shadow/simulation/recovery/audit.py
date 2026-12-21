"""Score the original attempt and any repeat separately. MuJoCo only."""
from pathlib import Path
import sys,csv
from collections import Counter
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from report import evaluate

def score(path):
    row,t=evaluate(path)
    with np.load(path,allow_pickle=False) as f:
        a,s=f['log'],f['sensing']
        status=int(f['status'])
        tick,lag=int(f['walk_tick']),int(f['command_lag'])
        assert int(f['backup'])>=0 and f['reserve'] and f['recover'] and f['fade']==1
        version=int(f.get('backup_ms',6))
        row.update(batch=path.relative_to(here).parts[0],test=path.relative_to(here).parts[1],trigger_ms=version,
                   walk_seconds=float(f.get('walk_seconds',3.)),imu_peak_deg=s[:,16].max() if s.shape[1]>16 else None,file=str(path.relative_to(here)),code=status,
                   fault=path.parent.name if len(path.relative_to(here).parts)==4 else '',
                   injected_tick=tick if path.parent.name in ('walk-policy','both-policy','standby-policy') else None,
                   delay_ms=int(f['delay_ms']) if path.parent.name in ('walk-policy','both-policy','standby-policy') else None,
                   actuator_lag_ms=lag*2,phase_s=float(f['offset']),wake_max_ms=max(a[:,19]-a[:,18])/1.e6)
    active=np.flatnonzero((a[:,23]>0)&(a[:,0]>=2.6)&(a[:,0]<3.85))
    if len(active):
        assert np.max(np.abs(a[active,59:61]))<18
        applied=active+1+lag
        applied=applied[applied<len(a)]
        if len(applied):
            ankle=np.abs(a[applied,15:17]).max()
            assert ankle<18
            row.update(prewalk_ankle_Nm=ankle,nominal_demand_Nm=np.abs(a[active,59:61]).max(),
                       reallocations=int(a[active,61].sum()))
    if status in (0,39):
        assert (s[:-1,12]<=4.).all() and (s[1300:1925,3]==1).all()
        assert (a[:-1,23]>0).all() and not a[-1,23]
        row.update(max_ankle_step_Nm=abs(np.diff(a[1300+lag:1427+lag,15:17],axis=0)).max(),
                   verified_pairs=int(a[-1,63]))
    if status==39:
        start=int(abs(a[-1,62]))
        assert not a[:start,62].any() and (a[start:,62]==a[-1,62]).all()
        assert np.min(a[start:,63])>=5 and a[start,63]==a[start-1,63]
        used=np.flatnonzero(a[:start+1,24]>0)[-1]
        request=int(a[used,28])
        assert request>=1930 and version<=2*(start-request)<=20
        if a[-1,62]>0: assert used==start
        assert np.all(a[start:-1,53]<=0.) and (s[-250:,3]==1).all()
        assert row['last_half_s_range_mm']<=20 and row['status']=='braked to stand'
        zero=start+np.flatnonzero(a[start:-1,53]==0)[0]
        returned=zero+np.flatnonzero(a[zero:-1,52]>0)[0]
        assert not a[zero:-1,53].any()
        assert (a[returned:-1,51:53]==1).all()
        assert returned-zero>=74 and len(a)-returned>=251
        assert abs(a[used,24]-a[request,45])<1.e6
        assert (a[start:,63]==a[start,63]).all()
        row.update(matched_injection=(request==tick and row['injected_tick'] is not None),
                   switch_ms=2*(start-request),warm_pairs=int(a[start,63]),
                   support_restored_ms=2*(returned-start),
                   worst_extra_back_mm=a[start,1]-a[start:,1].min(),
                   worst_extra_forward_mm=a[start:,1].max()-a[start,1],
                   switch_to_dds_ms=(a[start,23]-a[request,45])/1.e6,
                   switch_to_plant_ms=(a[start+lag,23]-a[request,45])/1.e6)
    elif status==0:
        assert not a[:,62].any()
    elif status==36:
        idx=np.flatnonzero(s[:,11])
        assert len(idx)==1001 and s[idx,3].all() and not a[idx,45].any()
    elif status==42:
        assert not a[-1,23] and s[-1,16]>.6
    elif status==41:
        assert not a[-1,23] and max(abs(a[-1,59:61]))>=18
        row.update(rejected_demand_Nm=max(abs(a[-1,59:61])))
    elif status in (4,8,13,38):
        assert not a[-1,23]
    return row

def main():
    rows=[score(p) for p in sorted(here.rglob('*.npz'))]
    with (here/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for name in sorted(set((r['batch'],r['test']) for r in rows)):
        rr=[r for r in rows if (r['batch'],r['test'])==name]
        print(name,dict(Counter(r['status'] for r in rr)))
        rr=[r for r in rr if r['code'] in (0,39)]
        for k in ('retreat_mm','switch_ms','switch_to_dds_ms','support_restored_ms','worst_extra_back_mm','worst_extra_forward_mm',
                  'peak_bottle_deg','peak_shift_mm','last_half_s_range_mm','prewalk_ankle_Nm','nominal_demand_Nm',
                  'max_ankle_step_Nm','peak_ankle_Nm','forward_pre_mm','max_control_ms','rejected_demand_Nm'):
            x=[r[k] for r in rr if k in r]
            if x: print(k,np.round([np.min(x),np.mean(x),np.max(x)],4))
    print('Total attempts',len(rows))
if __name__=='__main__': main()
