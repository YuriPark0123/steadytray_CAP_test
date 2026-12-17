# Replayed on both the hardware backend and the RGB-D simulator.
guarded_pick()
tray, place = approach('tray', with_plan=True)            # the robot may have walked: fresh tray pose, walks again if out of reach
log(f"placing at {np.round(place.spot, 3).tolist()}")
if not is_grasped() or not move_palm(place.above, duration=1.8) or not is_grasped():
    fail('lost grasp or could not reach the place pose')
if not lower_until_contact(max_dist=0.12):
    fail('did not feel the tray while lowering the can')
if not is_grasped():
    fail('lost grasp while lowering')
release_object('can')
go_home()

if not on_tray('can', tray):
    fail('can is not standing on the tray')
log('done: can is on the tray')
