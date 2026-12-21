"""Audit all attempts including terminated trials, using the actual simulated motor inputs."""
from pathlib import Path
import csv,sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from report import evaluate
from trace_inputs import trace_inputs

def score(path):
    meta,timing=evaluate(path)
    with np.load(path) as f:
        a,s=f['log'],f['sensing']
        assert f['mode']=='field'
        trace=trace_inputs(str(f['capture']),float(f['offset']))
        ok=a[:,23]>0
        np.testing.assert_allclose(s[ok,12],trace[:len(a)][ok,0]*1000)
        assert (s[ok,12]<=4.).all()
        assert np.max(abs(s[:,13]))<=2.000001
        status=int(f['status'])
        meta['fade_mode']=int(f.get('fade',0))
        if meta['fade_mode']:
            assert abs(s[0,13])>1 and np.all(s[875:,13]==0.) and np.all(np.diff(s[:876,13])<=1.e-9)
        if status==37:
            assert s[-1,12]>4 and not ok[-1]
        if status==36:
            on=np.flatnonzero(s[:,11])
            assert len(on)==1001 and (s[on,3]==1).all() and not a[on,45].any() and not a[on,53].any()
        meta.update(batch=path.relative_to(here).parts[0],variant=path.relative_to(here).parts[1],
                    capture=str(f['capture']),lag_ms=2*int(f['command_lag']),phase=float(f['offset']),
                    pitch=float(f['initial_pitch']),pitch_target=s[0,13],age_ms=s[:,12].max(),
                    first_step=None)
        lag=int(f['command_lag'])
        if len(a)>lag+1:
            meta['first_step']=abs(a[lag+1,15:17]-a[lag,15:17]).max()
        if not status and len(a)>1925:
            assert (s[1300:1925,3]==1).all() and (a[1300:1925,50]==.95).all()
            assert a[3430:,52].max()==1
            np.testing.assert_equal(s[1300:-1,14:16],a[1300:-1,15:17])
            # Column 15/16 on row k holds the effort applied before step k.
            ankle=a[:,15:17]
            blend=ankle[1300+lag:1427+lag]
            meta.update(blend_step=abs(np.diff(blend,axis=0)).max(),
                        blend_peak=abs(blend[1:]).max(),ankle_before=abs(ankle[1300:1926]).max(),
                        forward_from_start=a[:1926,1].max(),actor_to_dds_max=timing['actor_to_dds'].max())
        return meta

def main():
    rows=[score(p) for b in ('paired','stress','fade','lag4','settle','settle4','settle_stress','fade_stress','retry') for p in sorted((here/b).rglob('*.npz'))]
    with (here/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    pairs={}
    for r in rows:
        if r['batch'] in ('paired','fade','settle'):
            pairs.setdefault((r['scene'],r['phase'],r['pitch'],r['capture']),{})[r['variant']]=r
        else: print(r['batch'],r['variant'],r['scene'],r['status'],r.get('forward_pre_mm'),r.get('peak_bottle_deg'))
    assert len(pairs)==14
    for name in ('lag4','settle4'):
        cells=[r for r in rows if r['batch']==name]
        if cells:
            assert all(r['lag_ms']==4 and r['fade_mode']==(2 if name=='settle4' else 1) for r in cells)
            print(name,len(cells),'completed',sum(r['status']=='complete' for r in cells))
    assert all(set(g)=={'base','fixed','fade','settle'} and all(r['status']=='complete' for r in g.values()) for g in pairs.values())
    for k in ['first_step','blend_step','blend_peak','ankle_before','peak_ankle_Nm','forward_pre_mm','forward_after_mm','forward_from_start','peak_bottle_deg','peak_shift_mm','retreat_mm','gap_mm','max_control_ms','actor_to_dds_max','age_ms']:
        data=np.array([[g[v][k] for v in ['base','fixed','fade','settle']] for g in pairs.values()])
        print(k,'mean',data.mean(axis=0).round(3),'max',data.max(axis=0).round(3),'min',data.min(axis=0).round(3),'lower',(data[:,1:]<data[:,:1]).sum(axis=0))
if __name__=='__main__': main()
