"""Audit both successful and interrupted runs. Matched geometry and sensor phase."""
import sys,csv
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from report import evaluate
from trace_inputs import trace_inputs

def audit(path):
    with np.load(path) as f:
        a,s=f['log'],f['sensing']
        status=int(f['status'])
        frac=float(f['pitch_fraction'])
        scene=path.stem[:-5]
        key=str(f['capture'])
        align=float(f['offset'])
        initial=float(f.get('initial_pitch',0.))
        code,_=evaluate(path)
        trace=trace_inputs(key,align)
        ok=a[:,23]>0
        assert np.allclose(s[ok,12],trace[:len(a)][ok,0]*1000) and np.all(s[ok,12]<=4)
        assert np.all(abs(s[:,13])<=2.0000001)
        if status==37:
            assert s[-1,12]>4 and not ok[-1]
        if status==36:
            on=np.where(s[:,11]>0)[0]
            assert len(on)==1001 and (s[on,3]==1).all() and not a[on,45].any()
            assert a[on,4].min()>10 and a[on,13].max()<10 and a[on,14].max()<=15
        if status==0:
            assert len(a)==4426 and code['status']=='complete'
            assert (s[1300:1925,3]==1).all() and a[3430:,52].max()==1
        row=dict(file=str(path.relative_to(here)),scene=scene,initial=initial,frac=frac,continuity=float(f.get('continuity',0.)),capture=key,
                 offset=align,ref_deg=s[0,13],status=code['status'],samples=len(a),
                 age_ms=max(s[:,12]),peak_deg=max(a[:,13]),shift_mm=max(a[:,14]),
                 ankle_Nm=abs(a[:,15:17]).max(),wake_ms=max(a[:,19]-a[:,18])*1e-6,
                 first_change_Nm=abs(a[1,15:17]-a[0,15:17]).max() if len(a)>1 and a[1,18] and a[1,0]>0 else None)
        if len(a)>1925:
            row.update(pre_walk_step_Nm=abs(np.diff(a[1300:1926,15:17],axis=0)).max(),
                       blend_step_Nm=abs(np.diff(a[1300:1427,15:17],axis=0)).max(),
                       blend_peak_Nm=abs(a[1301:1427,15:17]).max(),forward_mm=a[1300:1926,1].max()-a[1300,1],ankle_pre_Nm=abs(a[1300:1926,15:17]).max(),
                       clearance_mm=a[1300:,4].min(),hip_Nm=max(a[1250:1300,39]))
        if status==0:
            row.update(retreat_mm=code['retreat_mm'],settled_mm=code['last_half_s_range_mm'])
        return row

def main():
    rows=[]
    for name in ['pilot','trials','resumed','pitched','continuity','retry']:
        for path in sorted((here/name).rglob('*.npz')):
            rows.append(audit(path))
    with (here/'simulation.csv').open('w') as f:
        w=csv.DictWriter(f,lineterminator='\n',fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        for row in rows:
            w.writerow({k:round(float(v),6) if isinstance(v,float) else v for k,v in row.items()})
    for row in rows:
        if row['status']!='complete' or row['initial']:
            print(row['file'],row['status'],row['samples'],*[round(row.get(k) or -1,3) for k in ['first_change_Nm','ankle_Nm','peak_deg','forward_mm','ref_deg']])
    stats=[]
    for pitched in [False,True]:
        ix={}
        for row in rows:
            if row['status']=='complete' and bool(row['initial'])==pitched:
                group=ix.setdefault((row['scene'],row['initial'],row['offset']),{})
                group[(row['frac'],row['continuity'])]=row
        keys=[(0.,0.),(.65,0.),(.65,.4)]
        triples=[[row[k] for k in keys] for row in ix.values() if all(k in row for k in keys)]
        print('matched',pitched,len(triples))
        if not triples: continue
        for k in ['first_change_Nm','blend_step_Nm','pre_walk_step_Nm','blend_peak_Nm','ankle_pre_Nm','ankle_Nm','peak_deg','shift_mm','forward_mm','clearance_mm','retreat_mm','settled_mm']:
            values=np.array([[row[k] for row in group] for group in triples])
            print(k,'mean',values.mean(axis=0).round(3),'max',values.max(axis=0).round(3),
                  'min',values.min(axis=0).round(3),'reduced',int((values[:,2]<values[:,0]).sum()))
            for i,label in enumerate(['base','pitch','pitch_continuity']):
                stats.append(dict(pitched=pitched,n=len(triples),condition=label,metric=k,
                                  mean=values[:,i].mean(),minimum=values[:,i].min(),maximum=values[:,i].max(),
                                  lower_than_base=int((values[:,i]<values[:,0]).sum())))
    if stats:
        with (here/'aggregate.csv').open('w') as f:
            w=csv.DictWriter(f,lineterminator='\n',fieldnames=list(stats[0]))
            w.writeheader()
            w.writerows(stats)
if __name__=='__main__': main()
