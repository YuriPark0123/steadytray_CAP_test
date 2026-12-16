
Carry stage (after the can stands on the tray). The tray has two upright post handles in the corners nearest to the
robot. These functions are also available:

  pick_can() -> bool
      Detect, grasp, check and adjust the can, lift and register it. Raises TaskFailure on failure.
  align_to_tray() -> dict
      Walks until the tray is centred straight ahead at carry distance. Returns a fresh tray detection.
      Call it with the hand empty and after go_home().
  grasp_tray() -> bool
      Both hands move to the handles from the outside, the hands close, the walking policy takes over and
      the tray is lifted. Raises TaskFailure if the tray could not be lifted. After this call the arm functions
      (move_palm, set_hand, go_ready, ...) and walk()/approach() must NOT be used any more.
  carry_walk(vx=0.0, vy=0.0, yaw_rate=0.0, seconds=2.0) -> bool
      Walks while balancing the tray: vx forward m/s (-0.5..0.8), vy to the left m/s (-0.3..0.3), yaw_rate rad/s
      (left positive, -0.8..0.8). The robot stops after `seconds`. Returns False if it is no longer upright.
      The desk is right in front of the robot after grasp_tray(): walk backwards first.

For this simulation the right-hand rule applies to the can only. The two-handed stage is mandatory.
Use this order:
- Call pick_can() once, then tray = approach('tray').
- Use plan_place(tray) or specify spot as a world xy point near the centre, clear of the posts and tag.
  After moving above it, call register_held('can') again and replan with the same spot before lowering.
- After release_object(), go_home() and on_tray('can', tray), call align_to_tray(), then grasp_tray().
- Check every carry_walk() result. On loss of balance, either handle or the can, call fail().
  Back away for at least 3 seconds at vx=-0.3 before turning. Follow the requested route, then stop.
