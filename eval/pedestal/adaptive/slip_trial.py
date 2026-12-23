"""Reproducible contact-load test. Perturbation is used only by this fixture."""
import json
import sys
from pathlib import Path
from run import scene, CASES, observe, cooperate, placement, compile_calls, TaskFailure, clean


def trial(folder,force,enabled,case="oversize",*,record=False):
    source=Path(__file__).parent/'results/exchange/cap.json'
    plan=next(e['plan'] for e in json.loads(source.read_text())['events'] if e.get('dispatch'))
    api=scene(folder,*CASES[case])
    r=api.robot
    events=[]
    report=dict(force=force,enabled=enabled,stop='',events=events)
    snapshots=[]
    def sample(robot):
        event=events[-1]
        snapshots.append((robot.d.time,robot.d.qpos.copy(),event.get("squeeze_mm",0.),
                          event.get("stable_ms",0),event.get("peak_drop_mm",0.)))
    def load(robot,phase,i):
        if record:sample(robot)
        robot.d.xfrc_applied[robot.obj_b,2]=-force if phase=='transfer' and 70<=i<85 else 0.
    try:
        obs,can=observe(api)
        trial=compile_calls(plan['parameters']['compose']['program'],obs)
        route,_=cooperate.plan(r,can,api.detect('tray'),trial)
        cooperate.execute(r,route,events,trial,feedback=enabled,disturb=load)
        r.step(.2)
        report.update(placement(api))
    except TaskFailure as exc:
        report['stop']=str(exc)
    finally:
        if record and snapshots:
            import numpy as np
            sample(r)
            t,q,bias,stable,peak=zip(*snapshots)
            np.savez_compressed(folder/"contact.npz",t=t,q=q,bias=bias,stable=stable,peak=peak)
        r.close()
        (folder/'load.json').write_text(json.dumps(clean(report),indent=1))


if __name__=='__main__':
    trial(Path(sys.argv[1]),float(sys.argv[2]),bool(int(sys.argv[3])),*sys.argv[4:])
