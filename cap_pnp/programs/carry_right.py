# Offline example. "Place the can centrally, back away, turn right and take a short walk."
go_ready()
can = approach("can")
if can["tilt_deg"] > 15:
    fail("the can is tilted")
grip = plan_side_grasp(can)
set_hand("pre_grasp")
for target, duration in [(grip.pregrasp, 1.5), (grip.grasp, 1.2)]:
    if not move_palm(target, duration=duration):
        fail("unreachable grasp")
set_hand("wrap")
set_hand("squeeze")
wait(0.2)
if not is_grasped() or not move_palm(grip.lift, duration=1.2):
    fail("could not lift can")
wait(0.3)
if not is_grasped():
    fail("lost can")
register_held()
tray = approach("tray")
spot = tray["pos"][:2]
for duration in [1.8, 1.2]:
    place = plan_place(tray, spot=spot)
    if not move_palm(place.above, duration=duration):
        fail("cannot reach centre")
    if duration == 1.8:
        register_held()
if not lower_until_contact():
    fail("missing support")
release_object()
go_home()
if not on_tray("can", tray):
    fail("placement failed")
align_to_tray()
grasp_tray()
for vx, turn, duration in [(-0.3, 0, 3), (0, -0.5, 6.3), (0.35, 0, 3), (0, 0, 2)]:
    if not carry_walk(vx=vx, yaw_rate=turn, seconds=duration):
        fail("carry failed")
