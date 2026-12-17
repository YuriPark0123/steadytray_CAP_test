from timeline import Run
import numpy as np,sys,json
x=Run(sys.argv[1])
r=x.r
def stat(a):
    return np.round(np.percentile(a,[50,95,99,100]),4).tolist()
print('timing',r['wall'],r['sim'],r['lag_ms'],x.n)
m=dict(duration=r['wall'],sim=r['sim'],frames=x.n,physics_steps=len(x.s['lag']),
       camera_count=len(r['frames']),commands=len(r['commands']),elapsed_lag_ms=stat(x.s['lag']*1000))
for k in ('detect_ms','sensor_compute_ms'):
    m[k]=stat([z[k] for z in r['frames']])
for k in ('infer_ms','age_ms','compute_ms'):
    m[k]=stat([z[k] for z in r['commands']])
m['camera_delivery_ms']=stat([1000*(z['received']-z['submitted']) for z in r['frames']])
m['command_application_ms']=stat([1000*(z['apply_wall']-z['wall']) for z in r['commands']])
m['interval_ms']=stat(1000*np.diff([z['wall'] for z in r['commands']]))
m['peak_carry_tilt']=max(z['obj_tilt'] for z in r['commands'])
m['back_m']=round(r['commands'][0]['pelvis_xy'][0]-r['final']['pelvis_xy'][0],3)
m['yaw_deg']=r['final']['yaw_deg']
m['astra_sec']=[e['out']['wall_s'] for e in x.ev('inference_clock')]
m['preparation_checks']=x.prep['out']['checks']
m['peak_time']=float(x.s['lag'].argmax()*.002)
print(m)
print(x.chap)
print(x.dec['code'])
print('lens',len(x.s['sim']),len(x.s['cam']),len(x.s['q']))
for e in r['trace']:
    if e['fn'] in ('verify_lift','grasp_support','place_can','lift_tray','grasp_handles','inference_clock'):
        print(round(e['wall'],3),e['fn'],e['out'])
(x.path/'timing.json').write_text(json.dumps(m,indent=2))
