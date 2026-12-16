# Program for: "Pick up the can from the desk with a side grasp and put it upright on the tray."
# Reference program written offline against prompts/cap_system.md (the server had no LLM API key, so it was not
# produced through cap.py's API backend). Replayed with --backend file.

def grasp_can(attempt):
    can = approach('can')          # walks closer first if the can is out of the arm's reach
    if can['tilt_deg'] > 15:
        fail(f"can is not upright ({can['tilt_deg']:.0f} deg)")
    plan = plan_side_grasp(can)
    log(f"attempt {attempt}: can at {np.round(can['pos'], 3).tolist()}, approach {plan.approach_deg:.0f} deg")
    set_hand('pre_grasp')
    if not move_palm(plan.pregrasp, duration=1.5):
        return False
    if not move_palm(plan.grasp, duration=1.2):
        return False
    set_hand('wrap')
    set_hand('squeeze')
    wait(0.2)
    if not is_grasped():
        log(f'attempt {attempt}: no grasp, tactile={tactile()}')
        set_hand('open')
        move_palm(plan.pregrasp, duration=1.0)
        return False
    move_palm(plan.lift, duration=1.2)
    wait(0.3)
    if not is_grasped():
        log(f'attempt {attempt}: can slipped during lift')
        return False
    return True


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
tray = approach('tray')            # the robot may have walked: fresh tray pose, walks again if out of reach
place = plan_place(tray, 'can')
log(f"placing at {np.round(place.spot, 3).tolist()}")
move_palm(place.above, duration=1.8)
if not lower_until_contact(max_dist=0.12):
    fail('did not feel the tray while lowering the can')
release_object('can')
go_home()

if not on_tray('can', tray):
    fail('can is not standing on the tray')
log('done: can is on the tray')
