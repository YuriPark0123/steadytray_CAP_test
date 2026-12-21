"""Read real Handoff._record_transition columns. Offline projections only."""
from pathlib import Path
import argparse,json
import numpy as np
from observe import Observer,replay

def audit(path,loaded):
    with np.load(path,allow_pickle=False) as f:
        sent,command=f['sent'],f['command']
        if sent.dtype!=bool or sent.shape!=f['time'].shape or command.shape!=(len(sent),29,5):
            raise ValueError('invalid transition metadata')
    samples=list(replay(path))
    logs=[]
    for gain,reserve in [(0.,False),(.65,False),(0.,True),(.65,True)]:
        obs=Observer(loaded,gain,reserve)
        last=origin=stop=None
        rows=[]
        try:
            for i,(t,_,x,reject) in enumerate(samples):
                if not sent[i] or reject:
                    stop='unsent or rejected'
                    break
                pd=command[i]
                step=.002 if last is None else t-last
                code,y=obs.step(x,step,pd)
                if code:
                    stop=f'observer status {code}'
                    break
                if origin is None: origin=y[10:12].copy()
                drift=y[10:12]-origin
                if np.any(abs(drift)>[.040,.035]):
                    stop='displacement'
                    break
                effort=pd[:,2]*(pd[:,0]-x[:29])+pd[:,3]*(pd[:,1]-x[29:58])+pd[:,4]
                rows.append([t-samples[0][0],*effort[[4,10]],*y[[16,22]],*(1000*drift)])
                last=t
        finally: obs.close()
        if not rows: raise ValueError('no valid transition samples')
        logs.append((np.array(rows),stop))
    count=min(len(data) for data,_ in logs)
    a,b,c,d=[data[:count] for data,_ in logs]
    for data in (b,c,d):
        np.testing.assert_equal(a[:,:3],data[:,:3])
    # Continue the *offline* comparison after the first refusal, so the
    # original demand and later displacement warning remain visible.
    def gate(original,guarded):
        demand=abs(original[:,3:5]).max(axis=1)
        projected=abs(guarded[:,3:5]).max(axis=1)
        blocked=np.flatnonzero((demand>=obs.ankle_budget)|(projected>=obs.ankle_budget-1.e-6))
        cap=np.flatnonzero(demand>=19.-1.e-6)
        n=int(blocked[0]) if len(blocked) else count
        return dict(budget_Nm=obs.ankle_budget,accepted_prefix=n,
            refused_s=float(original[n,0]) if n<count else None,
            demand_at_refusal_Nm=original[n,3:5].tolist() if n<count else None,
            displacement_at_refusal_mm=original[n,5:7].tolist() if n<count else None,
            old_limit_s=float(original[cap[0],0]) if len(cap) else None,
            old_limit_hits=len(cap),
            prefix_peak_Nm=abs(guarded[:n,3:5]).max(axis=0).tolist() if n else None,
            including_refused_projection_peak_Nm=abs(guarded[:,3:5]).max(axis=0).tolist())
    return dict(authorized=False,loaded_assumption=loaded,samples=len(samples),sent=int(sent.sum()),
                compared=count,stop=next((why for data,why in logs if len(data)==count and why),None),
                stop_s=float(samples[count][0]-samples[0][0]) if count<len(samples) else None,
                median_interval_ms=float(1000*np.median(np.diff(a[:,0]))) if count>1 else None,
                pd_peak_Nm=abs(a[:,1:3]).max(0).tolist(),base_projection_peak_Nm=abs(a[:,3:5]).max(0).tolist(),
                corrected_projection_peak_Nm=abs(b[:,3:5]).max(0).tolist(),
                level_reference=gate(a,c),fixed_pitch_reference=gate(b,d))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    args=p.parse_args()
    print(json.dumps([audit(args.path,load) for load in (False,True)],indent=2))
