# Offline example. "Place the can centrally, back away, turn right and take a short walk."
pick_can()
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
