"""Typed CaP instructions. A model supplies data, never Python or joint commands."""
from dataclasses import dataclass


class InvalidProgram(ValueError):
    pass


DESC = """You plan simulated tabletop manipulation. Use the observation, available arms,
tray geometry, previous failure and contracts. A blocked preset does not rule out a new contact plan.
Prefer a supported preset when sufficient. If wrapping failed and pad geometry fits, propose opposed pads instead of repeating a wrap. Otherwise reason about combining independent contacts.
Choose one available id. For a preset give {"after":"place"} or {"after":"carry_if_verified"}.
For compose give {"after":...,"program":[...]} under parameters.compose. The program is a list
of JSON arrays, one per call. Only the following interfaces exist. All numbers are integer mm.
- ["pad",hand,face] assigns one free hand's open fingers to one side of the object from above.
  Left reaches +y, right reaches -y. A pad alone cannot lift. Net lateral support must balance.
  Pads support round upright widths 80..102. Do not assume actual contact until verified.
- ["close",opening,squeeze] synchronizes assigned pads. Opening 5..8 clearance per side,
  squeeze 9..11 compliant travel per side. Use little clearance by a rim. Nominal squeeze 10.
- ["check",ms] verify sustained support for 100..300 ms after closing, before any lift.
- ["lift",mm] positive increments, up to three. Total 149..154, nominal 150 for this stand.
  Optional small test lift first. Each increment automatically checks measured rise and contacts.
- ["place","center"] transfers, lowers, checks tray support before release and retracts.
Alternatively ["wrap","right",angle_deg,flexion_mrad,thumb_mrad] is a custom single-hand
grasp with automatic close, check and lift (angle 60 or 75, flexion 600..920, thumb 450..550,
width 44..84, obey reach and profile limits), then place. Never mix pad and wrap.
After is carry_if_verified only on transport request. Placement alone uses place.
Carry requires center error plus uncertainty <=15 mm, verified load transfer and continuous arm support.
Never assume success. Explain in Korean within 80 characters. Stop if no feasible plan."""


@dataclass(frozen=True)
class Program:
    pads: tuple = ()
    opening: int = 0
    squeeze: int = 0
    check_ms: int = 0
    lifts: tuple = ()
    wrap: tuple = ()


def require(condition, reason):
    if not condition:
        raise InvalidProgram(reason)


def compile_calls(calls, obs):
    require(isinstance(calls,list) and 2<=len(calls)<=8 and
            all(isinstance(c,list) and c and type(c[0]) is str for c in calls), 'invalid call list')
    require(calls[-1]==['place','center'], 'must finish with verified center placement')
    width = obs['fit_mm']
    require(obs['stationary'] and 115<=obs['fit_height_mm']<=160 and obs['tilt_deg']<=8,
            'stationary base and known upright height required')
    if calls[0][0]=='wrap':
        require(len(calls)==2 and len(calls[0])==5 and calls[0][1]=='right', 'invalid wrap')
        angle,flex,thumb = calls[0][2:]
        require(all(type(x) is int for x in (angle,flex,thumb)) and angle in (60,75)
                and 600<=flex<=920 and 450<=thumb<=550, 'wrap out of bounds')
        key = 'light_wrap' if angle==60 else 'face_wrap'
        require(44<=width<=84 and obs['reachable'][key] and obs['approach_checked'][key]
                and (flex<=700 or (width<=62 and obs['profile']=='round'))
                and (angle==60 or obs['profile']=='flat'), 'unsupported wrap geometry')
        return Program(wrap=(flex/1000,thumb/1000,angle))
    require(80<=width<=102 and obs['profile']=='round', 'unsupported pad geometry')
    require(len(calls)>=6 and all(c in (['pad','left','+y'],['pad','right','-y']) for c in calls[:2])
            and calls[0]!=calls[1], 'opposed independent contacts required')
    close,check = calls[2:4]
    require(len(close)==3 and close[0]=='close' and all(type(x) is int for x in close[1:])
            and 5<=close[1]<=8 and 9<=close[2]<=11, 'invalid closure')
    require(len(check)==2 and check[0]=='check' and type(check[1]) is int
            and 100<=check[1]<=300, 'verify sustained support before lift')
    require(all(len(c)==2 and c[0]=='lift' and type(c[1]) is int and c[1]>=10 for c in calls[4:-1]),
            'invalid lift sequence')
    lifts = tuple(c[1] for c in calls[4:-1])
    require(149<=sum(lifts)<=154, 'insufficient rim clearance or excessive reach')
    return Program(tuple(sorted(c[1] for c in calls[:2])),close[1],close[2],check[1],lifts)
