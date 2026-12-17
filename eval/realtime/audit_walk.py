"""Recompute sole clearance and trunk motion from captured joints, not desired steps."""
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import mujoco
from transfer import C,carry_scene

def audit(path):
    report=json.loads((path/'report.json').read_text())
    s=dict(np.load(path/'states.npz'))
    assert report['success'] and report['walks']
    assert np.max(np.ptp(s['desk'],axis=0))<1e-10
    scene=report['layout']
    C.DESK['h']=scene['desk_h']
    C.OBJECT.update(scene['obj'])
    with tempfile.TemporaryDirectory() as td:
        xml=carry_scene.build(td+'/m.xml',obj_pos=scene['obj_pos'],tray_pos=scene['tray_pos'],
                              tray_yaw=scene['tray_yaw'],offset=scene['offset'])
        m=mujoco.MjModel.from_xml_path(xml)
    d=mujoco.MjData(m)
    soles=[]
    for side in ('left','right'):
        body=m.body(side+'_ankle_roll_link').id
        ids=np.where((m.geom_bodyid==body)&(m.geom_type==mujoco.mjtGeom.mjGEOM_SPHERE))[0]
        assert len(ids)==4
        soles.append(ids)
    soles=np.array(soles)
    result=[]
    for w in report['walks']:
        rows=[]
        assert w['settled']
        for q in s['q'][(s['sim']>=w['start'])&(s['sim']<w['end'])]:
            d.qpos[:]=q
            mujoco.mj_fwdPosition(m,d)
            height=(d.geom_xpos[soles,2]-m.geom_size[soles,0]).min(axis=1)
            rows.append([*height,q[2],d.cam_xpos[0,2]])
        rows=np.array(rows)
        swings=np.sum(np.diff((rows[:,:2]>.008).astype(int),axis=0)==1,axis=0)
        samples=[e for e in report['monitor'] if w['start']<=e['t']<=w['end']]
        assert samples[-1]['stable_samples']>=10 and min(swings)>0
        result.append(dict(**w,samples=len(samples),swings=swings.tolist(),
            sole_max_mm=(rows[:,:2].max(axis=0)*1000).round(2).tolist(),
            pelvis_camera_range_mm=(np.ptp(rows[:,2:],axis=0)*1000).round(2).tolist(),
            min_fingers=min(len(e['fingers']) for e in samples) if w['holding'] else None,
            thumb_continuous=all('thumb' in e['fingers'] for e in samples) if w['holding'] else None))
    out=dict(walks=result,plan_waits=[dict(phase=e['args'],**e['out']) for e in report['trace']
              if e['fn']=='inference_clock'],back_m=round(report['commands'][0]['pelvis_xy'][0]-
              report['final']['pelvis_xy'][0],3),peak_can_deg=max(c['obj_tilt'] for c in report['commands']),
              yaw_deg=report['final']['yaw_deg'],elapsed_s=report['wall'],sim_s=report['sim'])
    (path/'walk_audit.json').write_text(json.dumps(out,indent=2))
    print(out)

if __name__=='__main__':
    audit(Path(__file__).parent/sys.argv[1])
