"""Fit a single bounded pitch fraction on early, stationary data only."""
import sys,csv,json
import numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from observe import Observer,replay
field=here.parents[1]/'logs/wbc_shadow_live_1221'
out=here.parents[1]/'logs/shadow_replay'
out.mkdir(parents=True,exist_ok=True)
ids=['221146','222043']

def run(key,gain,samples):
    o=Observer(False,gain)
    prior=None
    rows=[]
    try:
        for t,tick,x,reject in samples:
            if reject: continue
            code,y=o.step(x,.002 if prior is None else t-prior)
            if code: raise RuntimeError((key,gain,t,code))
            prior=t
            rows.append([t-samples[0][0],y[16],y[22],x[62],x[68]])
    finally: o.close()
    return np.asarray(rows)

def metrics(key,gain,data,period):
    delta=data[:,1:3]-data[:,3:5]
    row=dict(key=key,fraction=gain,period=period,n=len(delta))
    for i,side in enumerate(['L','R']):
        for name,x in [('signed',np.median(delta[:,i])),('mae',np.mean(abs(delta[:,i]))),
                       ('med_abs',np.median(abs(delta[:,i]))),('p95',np.percentile(abs(delta[:,i]),95)),
                       ('peak',abs(delta[:,i]).max()),('virtual',np.median(data[:,1+i])),
                       ('measured',np.median(data[:,3+i]))]:
            row[side+'_'+name]=round(float(x),6)
    return row

def fit():
    samples={k:list(replay(field/f'shadow_20261221_{k}.npz')) for k in ids}
    scores={}; rows=[]
    for g in [0.,.25,.40,.45,.50,.55,.60,.65,.70,.75,.80,1.]:
        part=[]
        for k in ids:
            raw=samples[k]
            data=run(k,g,[r for r in raw if r[0]-raw[0][0]<3])
            part.append(metrics(k,g,data,'selection'))
        rows.extend(part)
        mae=np.array([[r['L_mae'],r['R_mae']] for r in part])
        if not g: baseline=mae
        if (mae<baseline).all(): scores[g]=float(mae.max())
        print(g,mae.round(3).ravel(),flush=True)
    gain=min(scores,key=scores.get)
    print('selected',gain,flush=True)
    for k in ids:
        for g in [0.,gain]:
            data=run(k,g,samples[k])
            if not g:
                z=np.load(field/f'shadow_20261221_{k}.npz')
                np.testing.assert_allclose(data[:,1:3],z['projection'][z['status']==0][:,[4,10]],atol=1e-8)
            for period,sub in [('late',data[data[:,0]>=3]),('full',data)]:
                row=metrics(k,g,sub,period);rows.append(row); print(row)
            np.savez_compressed(out/f'{k}_{g}.npz',data=data)
    with (out/'field.csv').open('w') as f:
        w=csv.DictWriter(f,lineterminator='\n',fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'choice.json').write_text(json.dumps(dict(fraction=gain,scores=scores),indent=2)+'\n')
if __name__=='__main__':fit()
