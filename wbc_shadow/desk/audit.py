"""Separate original, revised and repeated batches. Plant scores are not controller observations."""
import csv
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
EXPECTED = {'normal':(0,None), 'before':(13,1300), 'lift':(13,210), 'blend':(13,1360), 'after':(8,None)}


def check(z, task):
    a, sense, b = z['log'], z['sensing'], z['bridge']
    rc = int(z['status'])
    result = dict(code=rc, ticks=len(a), passed=False)
    if not len(a):
        return result
    tripped = np.flatnonzero(sense[:, 11])
    event = int(tripped[0]) if len(tripped) else None
    reason = int(sense[event, 11]) if event is not None else 0
    result.update(trigger=reason, tick=event, lag_ms=2*int(z['command_lag']),
                  tray_deg=a[:, 12].max(), bottle_deg=a[:, 13].max(), bottle_mm=a[:, 14].max(),
                  ankle_Nm=abs(a[:, 15:17]).max(), pelvis_mm=abs(a[:, 6]).max(),
                  final_z_mm=a[-1, 3], contact_ticks=int(a[-1, 63]),
                  load_N=a[-100:, 10].mean(),
                  gate_range_mm=np.ptp(a[1201:1301, 3]) if len(a)>1300 else None)
    if rc not in (0,43):
        return result
    assert z['desk'] and z['recover'] and z['reserve'] and int(z['fade'])==1
    assert not z['workers'].any() and float(z['initial_error'])<1e-5
    assert b.shape==(len(a)-1,211) and sense.shape==(len(a),17)
    assert all(np.isfinite(v).all() for v in (a,sense,b,z['qpos']))
    assert np.all(np.diff(a[:,18])==2000000) and (a[:-1,23]>0).all() and not a[-1,23]
    cycles=(a[:-1,23]-a[:-1,18])/1.e6
    assert cycles.max()<2 and cycles.min()>0
    assert (sense[:,3]==1).all() and sense[:,12].max()<=4 and sense[:,16].max()<=.6
    assert np.min(a[:,11])>=2 and np.max(a[:,12:14])<10 and np.max(a[:,14])<=15
    assert abs(a[:,6]).max()<=40 and abs(a[:,7]).max()<=35
    assert np.max(abs(a[:,5]))<=3 and np.min(a[:,8:10])>0
    assert abs(a[:,15:17]).max()<18 and abs(b[:,[185,191]]).max()<18
    lag=int(z['command_lag'])
    np.testing.assert_allclose(b[lag+1:,152:181],b[:-lag-1,181:210],atol=1e-10,rtol=0)
    result.update(deadline_ms=cycles.max(), command_Nm=abs(b[:,[185,191]]).max(),
                  max_load_N=a[:,10].max(), peak_z_mm=a[:,3].max())
    if rc==0:
        assert event is None and len(a)==1925 and not b[:,210].any()
        assert a[1300:,4].min()>=10 and not a[1300:,10].any()
        assert result['gate_range_mm']<=2 and a[1425:,17].min()==1
    else:
        assert event is not None and 1<=event<1925
        assert not b[:event,210].any() and (b[event:,210]==1).all()
        assert (sense[event:,11]==reason).all() and not a[event:,45].any()
        assert not b[event:,123:152].any()
        assert (np.diff(a[event:-1,62])<=0).all() and a[-2,62]==0
        assert a[-1,63]>=100 and (a[-100:,10]>1).all() and abs(a[-100:,3]).max()<=3
        if not task.startswith('v4'):
            assert result['load_N']>=.75*1.342*9.81
        result.update(return_s=(len(a)-1-event)*.002)
    expected_tick = EXPECTED[task.removeprefix('v4_')]
    result['passed']=reason==expected_tick[0] and (expected_tick[1] is None or event==expected_tick[1])
    if task.endswith('after') and result['passed']:
        assert 1500<=event<1535 and a[event,44]>60 and lag==2
    return result


def score(p):
    batch = p.relative_to(ROOT).parts[0]
    task = 'normal' if batch == 'retry_normal' else batch.removeprefix('final_')
    with np.load(p,allow_pickle=False) as z:
        row = check(z,task)
    return dict(batch=batch,scene=p.stem.rsplit('_',1)[0],**row)


def summarize():
    rows=[]
    for p in sorted(ROOT.glob('*_*/*/**/*.npz')):
        if p.relative_to(ROOT).parts[0].startswith(('v4_','final_','retry_')):
            try:
                rows.append(score(p))
            except Exception:
                print('check failed', p)
                raise
    for batch in sorted({r['batch'] for r in rows}):
        subset=[r for r in rows if r['batch']==batch]
        print(batch,len(subset),sum(r['passed'] for r in subset),dict(Counter((r['code'],r.get('trigger')) for r in subset)))
    with (ROOT/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    summarize()
