from timeline import Run
import mujoco,cv2,tempfile,sys,numpy as np,time
import carry_config,carry_scene
cv2.setNumThreads(1)
run=Run(sys.argv[1])
out=run.path/'view';out.mkdir(exist_ok=True)
layout=run.r['layout']
carry_config.C.DESK['h']=layout['desk_h']
carry_config.C.OBJECT.update(layout['obj'])
with tempfile.TemporaryDirectory() as td:
    xml=carry_scene.build(td+'/m.xml',obj_pos=layout['obj_pos'],tray_pos=layout['tray_pos'],
                          tray_yaw=layout['tray_yaw'],offset=layout['offset'])
    m=mujoco.MjModel.from_xml_path(xml)
m.vis.global_.offwidth=1280
m.vis.global_.offheight=840
m.vis.quality.offsamples=4
m.vis.quality.shadowsize=2048
d=mujoco.MjData(m)
cam=mujoco.MjvCamera()
desk=m.geom('desk').id
pel=m.body('pelvis').id
r=mujoco.Renderer(m,840,1280)
def mix(a,b,f):
    f=np.clip(f,0,1)
    u=f*f*(3-2*f)
    return np.array(a)*(1-u)+np.array(b)*u
def view(i):
    j=run.idx[i];s=run.s;t=run.t[i]
    d.qpos[:]=s['q'][j];d.time=s['sim'][j]
    m.geom_pos[desk]=s['desk'][j];mujoco.mj_forward(m,d)
    p=d.xpos[pel]
    # Keyframes reference the captured events. The cameras move but object poses stay untouched.
    if t<run.cap:
        v=mix([.235,-.035,.795,2.22,114,-13],[.26,-.055,.89,1.48,142,-23],t/run.cap)
    elif t<run.found:
        v=mix([.235,-.055,.82,1.8,130,-23],[.29,-.11,.88,1.34,141,-29],(t-run.cap)/(run.found-run.cap))
    elif t<run.rise:
        v=mix([.24,-.1,.89,1.36,130,-23],[.34,-.217,.837,.666,145,-31],
              (t-run.found)/(run.close-run.found))
    elif t<run.over:
        v=mix([.30,-.06,.87,1.43,126,-24],[.29,-.09,.87,1.12,148,-30],(t-run.rise)/(run.over-run.rise))
    elif t<run.place:
        v=mix([.31,-.11,.851,.88,156,-41],[.33,-.06,.852,.805,192,-35],(t-run.over)/(run.release-run.over))
        v=mix(v,[.29,-.055,.91,1.48,145,-26],(t-run.release)/(run.place-run.release))
    elif t<run.align:
        v=mix([.26,-.04,.875,1.49,120,-19],[.30,-.03,.84,1.25,150,-29],(t-run.place)/(run.align-run.place))
    elif t<run.policy:
        v=mix([.22,0,.878,1.70,133,-22],[.30,0,.814,.885,166,-36],(t-run.align)/8)
        v=mix(v,[.30,0,.814,.86,198,-31],(t-run.align-8)/4)
    else:
        v=mix([.27,0,.82,1.07,221,-26],[.18,0,.787,2.165,243,-12],(t-run.policy)/2.85)
        v[:2]+=p[:2]
        v[4]-=12*np.clip((t-run.walk)/5,0,1)
    if run.r.get("walks"):
        # Lock the external camera to the floor during all locomotion.
        if t<run.found or run.rise<=t<run.over or run.answer<=t<run.align:
            v=[.11,0,.68,2.26,32,-14]
        elif t>=run.policy:
            v=[-.28,0,.67,2.32,72,-10]
        elif t>=run.align:
            v=[.22,.04,.87,1.17,165,-27]
    cam.lookat[:]=v[:3];cam.distance,cam.azimuth,cam.elevation=v[3:]
    r.update_scene(d,cam)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=False
    return r.render()
try:
    times=[0,run.cap+2,run.close-.2,run.grab+.2,run.rise+.5,run.lower-.3,run.release-.5,run.place+1,
           run.align+3,run.align+8,run.grip,run.policy+1,run.walk+.2,run.walk+2.8,run.t[-1]]
    grid=[cv2.resize(view(min(len(run.t)-1,np.searchsorted(run.t,t))),(360,236),interpolation=cv2.INTER_AREA) for t in times]
    cv2.imwrite(str(run.path/'sheet.jpg'),np.vstack([np.hstack(grid[k:k+3]) for k in range(0,len(grid),3)])[:,:,::-1])
    if '--preview' not in sys.argv:
        for i in range(run.n):
            if i%300==0: print(i,run.n,flush=True)
            assert cv2.imwrite(str(out/f'{i:05d}.jpg'),view(i)[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
finally:
    r.close()
