"""Simulation-only CaP side grasps. Never attaches the object to the hand."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
FIELD = HERE.parent / "field"
sys.path.insert(0, str(FIELD))
from chain import init, G, C, API, TaskFailure, CarrySkills, mj
from field_pick import approach_open
from grasp_feedback import close_and_check, stable_touch
from perception import measure_object, cloud


def scene(folder, width, height, grams, box):
    opt = json.loads((FIELD/"l1/cap.json").read_text())["opts"]
    opt.update(width_mm=width, height_mm=height, grams=grams, box=box)
    folder.mkdir(parents=True, exist_ok=True)
    r = init(SimpleNamespace(**opt), folder/'sim.xml')
    api = API(r)
    r.step(.5)
    r.phase = 'observe'
    api.go_ready()
    return api


def measure(api,frame,tag):
    if tag is None:
        api.fail("missing object tag")
    info = measure_object(frame, tag)
    if info is None:
        api.fail("cannot estimate size")
    points = (cloud(frame,step=1)-tag.pos) @ tag.R
    radius = np.linalg.norm(points[:,:2],axis=1)
    side = (points[:,2] < -.016) & (points[:,2] > -info['height']+.016) & (radius < .075)
    rad = radius[side]
    if len(rad)<40:api.fail('insufficient side points')
    p = np.percentile(rad,[10,50,90])
    return dict(width_mm=round(2000*p[1],1),height_mm=round(info['height']*1000,1),
                spread_mm=round(1000*(p[2]-p[0]),2),points=len(rad))


def configure(wrap, squeeze, press=.014, offset=.02):
    G.WRAP[2:]=[wrap]*4
    G.SQUEEZE[2:]=[wrap]*4
    G.SQUEEZE[1]=squeeze
    G.PRESS=press
    G.OFFSET_YZ=(0.,offset)


def check_opposition(api):
    """Before approaching, test thumb travel without touching the object."""
    r=api.robot
    target=np.zeros(6)
    for trial in range(2):
        if any(r.tactile().values()):
            api.fail('unexpected contact at hand check')
        target[0]=.55
        r.set_hand(target.copy(),duration=.30)
        r.step(.1)
        actual=float(r.d.actuator_length[r.act_hand[0]])
        target[0]=0.
        r.set_hand(target.copy(),duration=.30)
        r.step(.1)
        api._log('opposition_check',trial+1,dict(goal_rad=.55,actual_rad=actual))
        if any(r.tactile().values()) or not abs(r.d.actuator_length[r.act_hand[0]])<.15:
            api.fail('open thumb not verified')
        if .4<=actual<=.7:
            return True
    return False


def attempt(api,can,trial,angle=None,monitor=False):
    r=api.robot
    if monitor and not check_opposition(api):
        return "right thumb opposition failed twice before approach; only open finger pads available"
    grip=api.plan_side_grasp(can, approach_deg=angle)
    if grip.ik_err>.01:api.fail('IK error')
    api.set_hand("open")
    if not approach_open(api,grip):
        return "early contact"
    api.set_hand("pre_grasp")
    if not close_and_check(api,trial):
        target=r.hand_des.copy()
        target[1]=0.
        r.set_hand(target, duration=.4)
        api.set_hand("pre_grasp")
        if not api.move_palm(grip.pregrasp,duration=1.):api.fail("retreat failed")
        api.set_hand("open")
        if any(r.tactile().values()):api.fail("object still touching hand")
        return "insufficient support"
    r.phase="lift"
    if not api.move_palm(grip.lift,duration=1.2):api.fail("lift path failed")
    touched=stable_touch(api,.3)
    seen=api.detect('can')
    rise=None if seen is None else float(seen['pos'][2]-can['pos'][2])
    ok="thumb" in touched and len(touched)>=3 and (rise is None or rise>=.05)
    api._log("verify_lift", trial, dict(touch=sorted(touched),rise_m=rise,accepted=ok))
    if not ok:api.fail("lift verification failed")
    api._register_from_detection('can',seen)
    return 'lifted'


def size(api, capture=None):
    # Estimate an effective side width from rendered depth. A flat face has
    # larger radial spread than an upright cylinder. Quantize to reduce jitter.
    if capture is None:
        frame = api.robot.camera_frame()
        tag = api._det.detect(frame).get(C.TAG_OBJECT_ID)
    else:
        frame,tag = capture
    obs = measure(api,frame,tag)
    obs["profile"] = "flat" if obs["spread_mm"] >= 5 else "round"
    width = obs["width_mm"] if obs["profile"]=="round" else obs["width_mm"]*.90
    obs["fit_mm"] = int(2*round((width+int(obs["profile"]=="round"))/2))
    obs["fit_height_mm"] = int(5*round(obs["height_mm"]/5))
    if capture is None:
        C.OBJECT.update(radius=obs["fit_mm"]/2000, half_h=obs["fit_height_mm"]/2000)
    return obs
