"""Compare a recorded handoff to a stationary deploy MuJoCo rollout. No robot I/O."""
import argparse
import csv
import sys
from pathlib import Path

import mujoco
import numpy as np

import steady_handoff as st
from kin import Kin


def standing_inputs(p):
    """Use the public deployment model, 0 command, 2 s settling then 8 s of samples."""
    sys.path.insert(0, str(Path(st.ST_ROOT) / "deploy/deploy_mujoco"))
    from deploy_mujoco import get_object_pose

    cfg = p.cfg
    m = mujoco.MjModel.from_xml_path(str(Path(st.ST_ROOT) / cfg.xml_path))
    m.opt.timestep = cfg.simulation_dt
    d = mujoco.MjData(m)
    p.set_default(p.default0[12:])
    p.reset()
    action, target = np.zeros(29), p.default.copy()
    samples = []
    for _ in range(5):
        mujoco.mj_step(m, d)
    for i in range(round(10 / cfg.control_dt)):
        for _ in range(round(cfg.control_dt / m.opt.timestep)):
            d.ctrl[:] = p.kps * (target - d.qpos[7:36]) - p.kds * d.qvel[6:35]
            mujoco.mj_step(m, d)
        action, target = p.step(d.qpos[7:36], d.qvel[6:35], d.qpos[3:7], d.qvel[3:6],
                                np.zeros(3), action, get_object_pose(d, m))
        if i * cfg.control_dt >= 2:
            if not np.isfinite(p.enc[-1]).all() or d.qpos[2] < .5 or d.body("plate").xmat[8] < .98:
                raise RuntimeError("기준 시뮬레이션 불안정")
            samples.append(p.enc[-1].copy())
    return np.stack(samples)


def features(p, trace):
    """Same scaling and permutation as policy_runner, including the recorded arm reference."""
    c = p.cfg
    idx = c.robot_to_policy
    return np.stack([p.pr.build_student_encoder_obs(
        gyro*c.ang_vel_scale, p.pr.get_gravity_orientation(quat), cmd,
        (q-ref)[idx]*c.dof_pos_scale, dq[idx]*c.dof_vel_scale, prev[idx],
        c.cmd_scale, c.num_actions, obj)
        for q, dq, quat, gyro, cmd, ref, prev, obj in zip(*(trace[key].astype(np.float32)
            for key in ("q", "dq", "quat", "gyro", "velocity", "reference", "previous_action", "object_obs")))])


def labels(cfg):
    return ([f"{group}.{ax}" for group in ("gyro", "gravity", "cmd") for ax in "xyz"]
            + [f"{group}.{joint}" for group in ("q_rel", "dq", "previous") for joint in cfg.policy_joints]
            + ["object." + name for name in ("x", "y", "z", "qw", "qx", "qy", "qz")])


def write_inputs(path, names, sim, real):
    if sim.shape[1] != len(names) or real.shape[1] != len(names) or not np.isfinite(real).all():
        raise ValueError("관측 차원 또는 저장값 오류")
    stats = np.column_stack([np.percentile(a, [1, 50, 99], axis=0).T for a in (sim, real)])
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy_input", "sim_p01", "sim_median", "sim_p99", "log_p01", "log_median", "log_p99"])
        for name, row in zip(names, stats):
            w.writerow([name, *row.round(6)])
    for i in [3, 4, 5, 9, 10, 17, 18, 19, 75, 96, 97, 98, 99, 100, 101, 102]:
        print(names[i], stats[i].round(4))


def write_motors(path, p, z):
    if "standing_pd" not in z:
        raise ValueError("기립 PD 명령이 저장된 steady_preflight.npz 필요")
    h = st.Handoff(None, Kin(), None, p)
    a = []
    for q, dq, packet, target in zip(z["q"], z["dq"], z["standing_pd"], z["target"]):
        grav = h._arm_gravity(q)
        hold, policy, required = st.torque_match(packet, q, dq, p, target, grav)
        a.append(np.column_stack([hold, policy, policy-hold, np.degrees(required), np.degrees(target)]))
    stats = np.median(a, axis=0)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["motor", "standing_Nm", "policy_full_Nm", "delta_Nm", "required_deg", "raw_target_deg",
                    "config_min_deg", "config_max_deg", "tau_est_Nm"])
        for i, name in enumerate(p.training_gravity.joints):
            limits = np.degrees([p.cfg.joint_limits_lower[i], p.cfg.joint_limits_upper[i]])
            tau = np.median(z["tau_est"][:, i]) if "tau_est" in z else np.nan
            w.writerow([name, *stats[i].round(5), *limits.round(5), tau if np.isfinite(tau) else ""])
            if abs(stats[i,2]) > 2 or i == st.PITCH:
                print(name, stats[i].round(2))


def replay(p, z):
    """Counterfactual on fixed recorded states, never applied to a controller."""
    if len(z["q"]) != st.HISTORY_FRAMES or not np.all(np.diff(z["frame"]) == 1):
        raise ValueError("재생에는 동일한 전환 시도의 연속 32프레임이 필요합니다")
    h = st.Handoff(None, Kin(), None, p)
    p.set_default(z["reference"][0, 12:])
    for variant in ("기록", "지지 토크 환산 이력 가정"):
        p.reset()
        for i in range(st.HISTORY_FRAMES):
            q, dq, packet = z["q"][i], z["dq"][i], z["standing_pd"][i]
            g = h._arm_gravity(q)
            hold, _, required = st.torque_match(packet, q, dq, p, z["target"][i], g)
            prev = z["previous_action"][i] if variant == "기록" else p.action_of(required)
            _, target = p.step(q, dq, z["quat"][i], z["gyro"][i], z["velocity"][i], prev, z["object_obs"][i])
        if variant == "기록":
            np.testing.assert_allclose(np.asarray(p.enc), features(p, z), atol=1e-6)
            np.testing.assert_allclose(target, z["target"][-1], atol=1e-5, rtol=1e-5)
        _, full, _ = st.torque_match(packet, q, dq, p, target, g)
        print(f"{variant} · 마지막 프레임 토크 차이 RMS {np.sqrt(np.mean((full-hold)**2)):.2f} Nm, "
              f"허리 pitch {np.degrees(target[st.PITCH]):+.2f}°, "
              f"기립 지지 필요 목표 {np.degrees(required[st.PITCH]):+.2f}°")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    p = st.Policy()
    with np.load(args.trace, allow_pickle=False) as z:
        sim, real = standing_inputs(p), features(p, z)
        print("정지 시뮬레이션과 전환 기록의 1·50·99 백분위 (진단용)", len(sim), len(real))
        write_inputs(args.out / "inputs.csv", labels(p.cfg), sim, real)
        write_motors(args.out / "motors.csv", p, z)
        replay(p, z)
