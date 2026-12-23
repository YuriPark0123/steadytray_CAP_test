"""RoboBRIDGE-X decision boundary for known, bounded simulated grasps."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

import program
from threading import Event
from model_only import cancellable, publish

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"bridge_design"), str(HERE.parents[3]/"RoboBRIDGE-X/src")]
from registry_design import registry
from robobridge_x.harness.selection import Registry, Candidate
from robobridge_x.harness.orchestrator import Orchestrator, validate_decision
from robobridge_x.core.errors import ProgramError

# wrap, thumb flexion, approach angle. No model output is interpreted as code.
PRESETS = {
    "light_wrap": (.60, .45, 60, "Original gentle wrap for wide round containers. Narrow items may escape."),
    "narrow_wrap": (.92, .55, 60, "Deeper finger flexion on slender round items. Excess closure can tilt wide or angular objects."),
    "face_wrap": (.60, .45, 75, "Change approach angle and use a gentle wrap for a flat-sided item. Avoid concentrating pressure at corners."),
}
DESC = """You select a simulated right hand grasp and its downstream intent.
Read the observed depth profile and previous actual failure in feedback. Pick from the available alternatives.
All profiles approach with the thumb open and check stable support before lifting.
Use prior results only if relevant. Do not claim future success. Reason in Korean in under 60 characters.
For the selected id set parameters to {"after":"carry_if_verified"} for transport requests or {"after":"place"} for placement only.
Placement requires a verified grasp and tray. For transport, center error plus uncertainty must be <=15 mm
and a separate load transfer check must pass. The next controller is frozen SteadyTray with arm support.
Only use evidence ids from the current evidence. If no feasible grasp, stop."""


def choices(composition=False):
    base = registry().items["pick_bottle"].contract
    items=[]
    for key,(wrap,thumb,angle,note) in PRESETS.items():
        c=replace(base,id=key, controls=(key,), capability=note,
                  action_space=dict(base.action_space,api=key,angle_deg=angle,
                                    wrap_rad=wrap,thumb_rad=thumb),
                  adjustable_inputs={key:{"after":"place | carry_if_verified"}},
                  entry=(*base.entry, "size_supported", "untried", "shape_compatible"),
                  observations=(*base.observations,"size_supported","untried","shape_compatible"))
        items.append(Candidate(c,'controller',key))
    if composition:
        # Authoring a proposal does not authorize any motion. The compiled program
        # gets a separate geometry and contact contract before dispatch.
        c=replace(base,id="compose",controls=("compose",),resources=("arms","hands","waist"),
                  capability="Author a contact program from hand assignments and monitored strokes",
                  action_space={"calls":["pad","close","check","lift","wrap","place"]},
                  adjustable_inputs={"compose":{"program":"typed call list","after":"place | carry_if_verified"}},
                  entry=("hands_free","bottle_localized","tray_localized"),
                  maintain=("base_held",),exit=("placement_verified",),
                  observations=("hands_free","bottle_localized","tray_localized","base_held","placement_verified"),
                  failure_modes=(),notes="")
        items.append(Candidate(c,"controller","compose"))
    return Registry(items)


def inspect(engine, stamp, obs, can, prior, empty):
    engine.ep.steps = stamp
    width=obs['fit_mm']
    flat=obs['profile']=='flat'
    ok=44<=width<=84 and 115<=obs['fit_height_mm']<=160 and can['tilt_deg']<=8
    from robobridge_x.harness.selection import Evaluation
    ev=Evaluation(stamp)
    for key,item in engine.registry.items.items():
        if key=="compose":
            ev.conditions(item,dict(hands_free=empty,base_held=obs["stationary"],
                          bottle_localized=True,tray_localized=bool(obs.get('tray_mm'))),False)
            ev.add(key,'spatial','width',width,'mm','observed','rendered depth')
            continue
        compatible = {"light_wrap":True,"face_wrap":flat,"narrow_wrap":not flat and width<=62}[key]
        signals=dict(bottle_localized=True,bottle_reachable=obs['reachable'][key],
                     swept_path_clear=obs['approach_checked'][key],base_held=obs['stationary'],
                     thumb_clear=empty,hands_free=empty,untried=key not in prior,
                     size_supported=ok,shape_compatible=compatible)
        ev.conditions(item,signals,False)
        ev.add(key,'spatial','width',width,'mm','observed','rendered depth')
    ev.complete(engine.registry.items)
    return ev


def check(plan, engine, ev):
    allowed = [k for k in engine.registry.items if not ev.blocked(k)]
    ids=validate_decision(plan, engine.registry, allowed, ev.rows)
    if not ids:
        raise ProgramError(plan.get('stop','no feasible action'))
    if len(ids)!=1:
        raise ProgramError('one bounded grasp required')
    key=ids[0]
    params=plan['parameters'].get(key,{})
    fields={'after','program'} if key=='compose' else {'after'}
    if set(params)!=fields or params['after'] not in ('place','carry_if_verified'):
        raise ProgramError('invalid intent')
    return key,params['after']


class Model:
    def __init__(self, queue=None):
        self.queue=queue
        self.expected=None
        self.inputs=[]
        self.cancel=Event()

    def generate(self, parts, **kwargs):
        self.prompt,=parts
        self.inputs.append(json.loads(self.prompt.splitlines()[-1]))
        if self.expected is not None:
            self.result=dict(answer=self.expected.get("raw",json.dumps(self.expected.get("plan"))),model="recorded",client="offline")
        elif self.queue is None:
            self.result=cancellable(self.prompt,self.cancel.is_set)
        else:
            base=self.queue/uuid4().hex
            publish(base.with_suffix('.request'),dict(prompt=self.prompt))
            end=time.monotonic()+200
            reply=base.with_suffix('.reply')
            while not reply.exists():
                if self.cancel.is_set() or time.monotonic()>end:
                    publish(base.with_suffix(".cancel"),{})
                    raise TimeoutError("request cancelled or timed out")
                time.sleep(.015)
            self.result=json.loads(reply.read_text())
        if self.result.get('cancelled'):raise TimeoutError("request cancelled")
        if 'error' in self.result:raise RuntimeError(self.result['error'])
        return SimpleNamespace(text=self.result['answer'])


def selector(task, queue, composition=False):
    return Orchestrator(SimpleNamespace(steps=0,instruction=task,budget=180000),Model(queue),
                        registry=choices(composition),description=program.DESC if composition else DESC)
