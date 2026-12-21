"""Offline direction and arm torque comparison on the deploy model. No robot I/O.

Approximate each Revo2 as a rigid mass at the wrist subtree COM in the local
kinematics model. Keep the simulator's holders, tray, inertias and ideal tag
observations. This isolates gravity compensation, not the full service handoff.
"""
import argparse
import os
import struct
import sys
from types import SimpleNamespace

import mujoco
import numpy as np

from kin import Kin
import steady_handoff as st


def loaded_model(policy, kin):
    model = mujoco.MjModel.from_xml_path(os.path.join(st.ST_ROOT, policy.cfg.xml_path))
    model.opt.timestep = st.PUB_DT
    mujoco.mj_forward(kin.m, kin.d)
    for side in ["left", "right"]:
        name = side + "_wrist_yaw_link"
        i = kin.m.body(name).id
        wrist = model.body(name)
        wrist.mass[0] = kin.m.body_subtreemass[i]
        wrist.ipos[:] = kin.d.xmat[i].reshape(3, 3).T @ (kin.d.subtree_com[i] - kin.d.xpos[i])
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def simulate(model, policy, kin, get_pose, residual, ly, cold):
    d = mujoco.MjData(model)
    rb = SimpleNamespace(remote=bytearray(40), up_W=lambda: d.body("pelvis").xmat.reshape(3, 3)[2])
    controller = st.Handoff(rb, kin, None, policy, logger=lambda *_: None)
    policy.reset()
    policy.set_default(policy.default0[12:])
    action, target = np.zeros(29), policy.default.copy()
    trace = []
    for _ in range(5):
        mujoco.mj_step(model, d)
    if not cold:
        # Use a stationary sample for the observation history. The simulator
        # has no Unitree service or recorded standing targets to replay.
        q = d.qpos[7:36].copy()
        for _ in range(32):
            action, target = policy.step(q, np.zeros(29), d.qpos[3:7], np.zeros(3),
                                         np.zeros(3), policy.action_of(q), get_pose(d, model))
    steps = round(policy.cfg.control_dt / model.opt.timestep)
    for i in range(round(8 / policy.cfg.control_dt)):
        if i * policy.cfg.control_dt >= 2:
            struct.pack_into("<f", rb.remote, 20, ly)
        q, dq = d.qpos[7:36], d.qvel[6:35]
        if residual:
            tau = controller._arm_gravity(q)
        else:
            tau = np.clip(kin.gravity(q), -st.GRAV_MAX, st.GRAV_MAX)
            tau[:15] = 0
        for _ in range(steps):
            d.ctrl[:] = (target - q) * policy.kps - dq * policy.kds + tau
            mujoco.mj_step(model, d)
        rb.q, rb.dq, rb.quat, rb.gyro = q, dq, d.qpos[3:7], d.qvel[3:6]
        *inputs, _ = controller._inputs(action, True)
        action, target = policy.step(*inputs, get_pose(d, model))
        tilt = np.degrees(np.arccos(np.clip(d.body("plate").xmat[8], -1, 1)))
        trace.append([d.time, d.qpos[0], inputs[4][0], tilt, np.linalg.norm(rb.gyro)])
        if d.qpos[2] < .5 or not np.isfinite(target).all():
            raise RuntimeError("unstable simulation")
    t, x, vx, tilt, rate = np.array(trace).T
    start = np.searchsorted(t, 2.)
    print(f"{'residual' if residual else 'full':8s} ly={ly:+.1f} vx={vx[-1]:+.2f} "
          f"initial_dx={x[start]-x[0]:+.3f} m  subsequent_dx={x[-1]-x[start]:+.3f} m  "
          f"peak_plate={max(tilt):.2f} deg  mean_body_rate={rate.mean():.3f} rad/s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold", action="store_true", help="compare with empty policy history")
    args = parser.parse_args()
    P, K = st.Policy(), Kin()
    sys.path.insert(0, os.path.join(st.ST_ROOT, "deploy", "deploy_mujoco"))
    from deploy_mujoco import get_object_pose
    M = loaded_model(P, K)
    for axis in (-1., 0., 1.):
        for use_residual in (False, True):
            simulate(M, P, K, get_object_pose, use_residual, axis, args.cold)
