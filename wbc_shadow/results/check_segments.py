"""Re-initialize at different times in the last seven seconds, including the final partial second."""
from fit import *
if __name__=='__main__':
    rows=[]
    for key in ids:
        raw=list(replay(field/f'shadow_20261221_{key}.npz'))
        for i in range(3,10):
            part=[r for r in raw if i<=r[0]-raw[0][0]<i+1]
            if not part: raise RuntimeError(key)
            for g in (0.,.65):
                data=run(key,g,part)
                rows.append(metrics(key,g,data,i))
    with (out/'segments.csv').open('w') as f:
        w=csv.DictWriter(f,lineterminator='\n',fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for k in ['L_mae','R_mae','L_p95','R_p95']:
        diff=np.array([x[k] for x in rows]).reshape(-1,2)
        print(k,'improved',sum(diff[:,1]<diff[:,0]),'out of',len(diff),'mean',diff.mean(axis=0))
