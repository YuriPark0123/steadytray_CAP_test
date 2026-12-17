"""Fast regression run without LLM or real-time pacing."""
import argparse
import json
from pathlib import Path
import tempfile
from transfer import C, G1CarrySim, CarryAPI, CarrySkills, carry_scene
from gait import Floating, WalkingAPI
from run_chain import layout
import policy_orchestrator as orch

class TestSim(Floating,G1CarrySim):
    pass

class TestAPI(WalkingAPI, CarryAPI):
    pass

def run(a):
    scene=layout(a)
    with tempfile.TemporaryDirectory() as td:
        r=TestSim(carry_scene.build(td+'/m.xml',obj_pos=scene["obj_pos"],tray_pos=scene["tray_pos"],
                         tray_yaw=scene["tray_yaw"],offset=scene["offset"]),stand=C.STAND)
        api=TestAPI(r)
        code=(Path(__file__).parent/'replay.txt').read_text()
        meta=dict(backend='plan',orchestration=orch.compile_plan(code))
        try:
            r.step(.5)
            ok,err=orch.execute(api,CarrySkills(api),meta)
            if not ok:
                print([(e['fn'],str(e['out'])[:105]) for e in api.trace[-10:]])
            print(r.walks)
            print('result',ok,err,round(r.d.time,3),r.state(),r.desk_contacts)
            if a.out:
                report=dict(success=ok,error=err,layout=scene,walks=r.walks,final=r.state(),
                            desk_contacts=sorted(r.desk_contacts),sim_time=r.d.time,
                            decisions=[e for e in api.trace if e['fn'] in (
                                'monitor_fault','recovery_decision','recovery_complete','verify_lift','policy_handoff')])
                Path(a.out).write_text(json.dumps(report,indent=2,default=str))
            return ok
        finally:
            r.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start-back',type=float,default=0.)
    p.add_argument('--start-side',type=float,default=-.06)
    p.add_argument('--seed',type=int)
    p.add_argument('--out')
    raise SystemExit(0 if run(p.parse_args()) else 1)
