# Program for: "Pick up the can (tag 0) from the desk with a side grasp, put it upright on the tray (tag 1) without
# touching anything else on the desk, then grip the tray by both handles and lift it into the carry pose."
# Reference program written offline against prompts/cap_system.md. Replayed with --backend file.

def grasp_can(attempt, obstacles):
    can = detect('can')
    if can is None:
        fail('can not visible')
    if can['tilt_deg'] > 15:
        fail(f"can is not upright ({can['tilt_deg']:.0f} deg)")
    plan = plan_side_grasp(can, obstacles=obstacles)
    log(f"attempt {attempt}: can at {np.round(can['pos'], 3).tolist()}, approach {plan.approach_deg:.0f} deg")
    set_hand('pre_grasp')
    if not move_palm(plan.pregrasp, duration=1.5):
        return False, plan
    plan = refine_grasp(plan)          # look again from 10 cm away (if in view) and correct the grasp pose
    if not move_palm(plan.grasp, duration=1.2):
        return False, plan
    set_hand('wrap')
    set_hand('squeeze')
    wait(0.2)
    if not is_grasped():
        log(f'attempt {attempt}: no grasp, tactile={tactile()}')
        set_hand('open')
        move_palm(plan.pregrasp, duration=1.0)
        return False, plan
    move_palm(plan.lift, duration=1.2)
    wait(0.3)
    if not is_grasped():
        log(f'attempt {attempt}: can slipped during lift')
        return False, plan
    return True, plan


def grasp_and_check(obstacles):
    """Grasp, then look at the can in the hand (the last 10 cm of the approach are outside the head camera's view)."""
    for attempt in range(3):
        ok, plan = grasp_can(attempt, obstacles)
        if ok:
            seen = inspect_held('can')
            if not seen['seen'] or (seen['tilt_deg'] <= 20 and seen['offset_err_mm'] <= 30):
                log(f"in hand: {seen}")
                return True
            log(f"can held badly ({seen}), putting it back and trying again")
            move_palm(plan.lift, duration=1.5)
            lower_until_contact(max_dist=0.15)
            release_object('can')
        else:
            set_hand('open')
        go_ready()
    return False


# ---- 1. can -> tray (right hand)
go_ready()
tray = detect('tray')
if tray is None:
    fail('tray not visible')
obstacles = detect_obstacles()
log(f'{len(obstacles)} other objects on the desk / tray')

if not grasp_and_check(obstacles):
    fail('could not grasp the can')

place = plan_place(tray, 'can', obstacles=obstacles)
log(f"placing at {np.round(place.spot, 3).tolist()}")
# carry the can high over the right handle post and come down above the spot (planned arm configurations)
if not approach_place(place):
    fail('could not reach above the place spot')
if not lower_until_contact(max_dist=0.12):
    fail('did not feel the tray while lowering the can')
release_object('can')
go_home()
if not on_tray('can'):
    fail('can is not standing on the tray')
log('can is on the tray')

# ---- 2. grip both handles and lift the tray into the carry pose
tray = detect('tray')
if tray is None:
    fail('tray not visible')
obstacles = detect_obstacles()
grip = plan_tray_grasp(tray, obstacles=obstacles)
go_ready_both()
gripped = grip_handles(grip)
if not gripped:
    log('handle grip failed, retrying once')
    set_hand('open', side='both')
    move_palms(left=grip.out['left'], right=grip.out['right'], duration=1.0)
    tray = detect('tray')
    grip = plan_tray_grasp(tray, obstacles=obstacles)
    gripped = grip_handles(grip)
if not gripped:
    fail('could not grip both handles')
if not lift_tray(0.04):
    fail('tray did not come up with the hands')
tilt = level_tray()
log(f'tray tilt after levelling: {tilt}')
move_tray_to(carry_tray_target())
tilt = level_tray()
if not on_tray('can'):
    fail('can fell over while lifting the tray')
log(f'done: tray in the carry pose, tilt {tilt}')
