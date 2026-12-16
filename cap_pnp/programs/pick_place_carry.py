# Program for: "Put the can on the tray, then pick up the tray by its handles and carry it away from the desk."
# Reference program written offline against prompts/cap_system.md + prompts/cap_carry.md (not produced by an LLM
# API call). Replayed with run_chain.py.

def grasp_can(attempt):
    can = approach('can')
    if can['tilt_deg'] > 15:
        fail(f"can is not upright ({can['tilt_deg']:.0f} deg)")
    plan = plan_side_grasp(can)
    set_hand('pre_grasp')
    if not move_palm(plan.pregrasp, duration=1.5):
        return False
    if not move_palm(plan.grasp, duration=1.2):
        return False
    set_hand('wrap')
    set_hand('squeeze')
    wait(0.2)
    if not is_grasped():
        set_hand('open')
        move_palm(plan.pregrasp, duration=1.0)
        return False
    if not move_palm(plan.lift, duration=1.2):
        fail("cannot lift can")
    wait(0.3)
    return is_grasped()


go_ready()
held = False
for attempt in range(2):
    if grasp_can(attempt):
        held = True
        break
    go_ready()
if not held:
    fail('could not grasp the can')

register_held('can')
tray = approach('tray')
place = plan_place(tray, 'can')
if not move_palm(place.above, duration=1.8):
    fail("cannot reach place pose")
# over the tray the can's tag is in view: measure how it sits in the hand now (it tilts while being carried) and
# plan again so that it is set down upright
register_held('can')
place = plan_place(tray, 'can', spot=place.spot)
if not move_palm(place.above, duration=1.2):
    fail("cannot reach place pose")
if not lower_until_contact(max_dist=0.12):
    fail('did not feel the tray while lowering the can')
release_object('can')
go_home()
if not on_tray('can', tray):
    fail('can is not standing on the tray')

# carry stage
align_to_tray()
grasp_tray()
steps = [dict(vx=-0.3, seconds=3.0),            # back away from the desk
         dict(yaw_rate=0.5, seconds=6.3),       # turn around
         dict(vx=0.5, seconds=5.0),             # walk away
         dict(seconds=2.0)]
for s in steps:
    if not carry_walk(**s):
        fail('lost balance, grip or can while carrying')
log('done: carried the tray away')
