"""CaP stage 1: read-only perception check on the real robot.

Never publishes anything (no lowcmd / arm_sdk, no hand commands). It only:
  - subscribes to rt/lowstate to get the measured joint angles (or uses the model stand pose with --no-dds),
  - puts them into the CaP kinematic model -> head D435 pose by forward kinematics,
  - grabs RealSense colour frames and runs the same AprilTag code the CaP API uses,
  - prints can (ID0, 40 mm) / tray (ID1, 50 mm) poses in the CaP world frame (pelvis-centred).

Compare the printed numbers against a tape measure from the pelvis (x forward, y left, z up).

Usage:
  python cap_pnp/tools/cap_perception_check.py                 # auto-detect 192.168.123.x interface
  python cap_pnp/tools/cap_perception_check.py --net eth0 --save /tmp/x.png
  python cap_pnp/tools/cap_perception_check.py --no-dds        # robot off / no network: model stand pose
"""
import argparse, json, os, sys, time, subprocess
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAP = os.path.join(HERE, "..")
sys.path.insert(0, CAP)

import mujoco  # noqa: E402
import cv2  # noqa: E402
from timing_stats import FrameTiming, Timings  # noqa: E402
import task_config as C  # noqa: E402
from perception import CameraFrame, TagDetector, object_from_tag, tray_from_tag, measure_object, pitch_correction, apply_pitch  # noqa: E402


def detect_iface():
    out = subprocess.run(["ip", "-o", "-4", "addr"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "192.168.123." in line:
            return line.split()[1]
    return None


def support_tilt(frame, tag, height):
    from perception import support_normal
    normal = support_normal(frame, tag, height)
    if normal is None:
        return None
    return float(np.degrees(np.arccos(np.clip(normal[2], 0., 1.))))


def pose_summary(positions, reference=None):
    """Stationary-scene repeatability. Absolute error needs an independent tape measurement."""
    if not positions:
        return None
    xyz = np.asarray(positions)
    centre = np.median(xyz, axis=0)
    out = dict(n=len(xyz), median_xyz_m=centre.round(5).tolist(),
               p95_spread_mm=round(float(np.percentile(np.linalg.norm(xyz-centre, axis=1)*1000, 95)), 2))
    if reference is not None:
        out["bias_xyz_mm"] = ((centre-np.asarray(reference))*1000).round(2).tolist()
        out["bias_mm"] = round(float(np.linalg.norm(centre-reference)*1000), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=None)
    ap.add_argument("--level-desk", action="store_true", help="independently level desk and 120 mm can")
    ap.add_argument("--no-dds", action="store_true")
    ap.add_argument("--n", type=int, default=0, help="number of frames (0 = until Ctrl-C)")
    ap.add_argument("--save", default=None, help="save the last annotated frame here")
    ap.add_argument("--timing-out", type=Path,
                    help="sample without the display sleep and save camera timing statistics (requires --n)")
    ap.add_argument("--reference-can", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="independently measured can centre in metres, pelvis x/y and floor z")
    args = ap.parse_args()
    if args.reference_can and (not args.timing_out or not np.isfinite(args.reference_can).all()):
        ap.error("--reference-can requires finite metres and --timing-out")
    if args.timing_out and args.n <= 0:
        ap.error("--timing-out requires a positive --n")
    timing = Timings() if args.timing_out else None
    can_seen = 0
    positions = {"can": [], "tray": []}
    tilts = []
    angles, pitch = [], None
    misses = worst_gap = can_sized = tray_measured = unknown_clock = 0

    from robot import G1Revo2Sim
    kin = G1Revo2Sim(os.path.join(CAP, "assets", "scene.xml"), stand=C.STAND, record=False, render_camera=False)
    m, d = kin.m, kin.d
    q = np.array(kin.q_des, dtype=float)

    if not args.no_dds:
        from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        net = args.net or detect_iface()
        if net is None:
            sys.exit("no 192.168.123.x interface; pass --net or use --no-dds")
        ChannelFactoryInitialize(0, net)
        got = {"n": 0}

        def on_state(msg):
            for i in range(29):
                q[i] = msg.motor_state[i].q
            got["n"] += 1
        sub = ChannelSubscriber("rt/lowstate", LowState_); sub.Init(on_state, 10)
        t0 = time.time()
        while got["n"] == 0 and time.time() - t0 < 3.0:
            time.sleep(0.05)
        if got["n"] == 0:
            sys.exit(f"no rt/lowstate on {net}")
        print(f"[dds] lowstate on {net} (read only)")
    else:
        print("[no-dds] using the model stand pose for the camera")

    import pyrealsense2 as rs
    pipe = rs.pipeline(); cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    for attempt in range(3):                      # first frames after opening are often lost
        prof = pipe.start(cfg)
        try:
            pipe.wait_for_frames(5000); break
        except RuntimeError:
            print("[rs] no frame yet, restarting pipeline"); pipe.stop()
    else:
        sys.exit("RealSense gives no frames (replug / reboot)")
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
    print(f"[rs] fx={intr.fx:.1f} fy={intr.fy:.1f} cx={intr.ppx:.1f} cy={intr.ppy:.1f}")
    for _ in range(15):
        pipe.wait_for_frames(5000)

    align = rs.align(rs.stream.color)
    dscale = prof.get_device().first_depth_sensor().get_depth_scale()
    det = TagDetector()
    cam = m.camera("head_d435").id
    pel = m.body("pelvis").id
    k = 0
    try:
        while args.n == 0 or k < args.n:
            loop_start = time.monotonic()
            frames = pipe.wait_for_frames(5000)
            if timing is not None:
                stamp = FrameTiming.from_rgbd(frames, rs)
                wait_ms = (time.monotonic() - loop_start) * 1000
            fs = align.process(frames)
            rgb = np.asanyarray(fs.get_color_frame().get_data()).copy()
            depth = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * dscale
            d.qpos[kin.qadr] = q; mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            pos, R = d.cam_xpos[cam].copy(), d.cam_xmat[cam].reshape(3, 3).copy()
            frame = CameraFrame(rgb=rgb, K=K, cam_pos=pos, cam_R=R, depth=depth)
            if args.level_desk:
                if pitch is None:
                    tag = det.detect(frame).get(C.TAG_OBJECT_ID)
                    angle = None if tag is None else pitch_correction(frame, tag, .120)
                    if angle is None or not abs(angle) <= np.deg2rad(2):
                        sys.exit("check desk level, can visibility and mount")
                    angles.append(angle)
                    if len(angles) < 3:
                        continue
                    if np.ptp(angles) > np.deg2rad(.25):
                        sys.exit("unstable camera pitch estimate")
                    pitch = float(np.median(angles))
                    print(f"pitch correction {np.degrees(pitch):+.3f} deg")
                frame = apply_pitch(frame, pitch)
                R = frame.cam_R
            if timing is not None:
                unknown_clock += int(stamp.age_at_receive is None)
                timing.samples["wait_for_frames"].append(wait_ms)
            start = time.monotonic()
            obs = det.detect(frame)
            if timing is not None:
                timing.record("tag_compute", start)
                stamp.record_age(timing, "tag_scan")
            pz = d.xpos[pel]
            line = [f"cam z={pos[2]:.3f}"]
            if 0 in obs:
                start = time.monotonic()
                ms = measure_object(frame, obs[0])
                if ms is not None:
                    C.OBJECT["radius"], C.OBJECT["half_h"] = ms["radius"], ms["height"] / 2
                o = object_from_tag(obs[0]); p = o["pos"] - pz * [1, 1, 0]
                can_seen += 1
                misses = 0
                if timing is not None:
                    can_sized += int(ms is not None)
                    positions["can"].append(p)
                    timing.record("size_compute", start)
                    stamp.record_age(timing, "can_pose")
                    if ms is not None:
                        tilt = support_tilt(frame, obs[0], ms["height"])
                        if tilt is not None:
                            tilts.append(tilt)
                line.append("can size " + (f"D={2000 * ms['radius']:.0f}mm H={1000 * ms['height']:.0f}mm" if ms else "n/a"))
                line.append(f"CAN xyz=({p[0]:+.3f},{p[1]:+.3f},{o['pos'][2]:.3f}) top_z={o['top'][2]:.3f} "
                            f"tilt={o['tilt_deg']:.0f}deg m={obs[0].margin:.0f}")
            else:
                misses += 1
                worst_gap = max(worst_gap, misses)
            if 1 in obs:
                start = time.monotonic()
                t = tray_from_tag(obs[1], frame); p = t["pos"] - pz * [1, 1, 0]
                if timing is not None:
                    positions["tray"].append(p)
                    timing.record("tray_compute", start)
                    stamp.record_age(timing, "tray_pose")
                    tray_measured += int(bool(t.get("measured")))
                hs = t["half_size"] * 2000
                line.append(f"TRAY xyz=({p[0]:+.3f},{p[1]:+.3f},{t['surface_z']:.3f}) yaw={np.degrees(t['yaw']):+.0f}deg "
                            f"size={hs[0]:.0f}x{hs[1]:.0f}mm{' (cut by image edge)' if t.get('cut_by_image_edge') else ''} "
                            f"obstacles={len(t.get('blocked', []))} {'depth' if t.get('measured') else 'CONFIG'}")
            if det.size_ratio:
                line.append("tag size x" + ",".join(f"{v:.2f}" for v in det.size_ratio.values()))
            if len(line) == 1:
                line.append("no tag")
            if timing is None or k == 0 or (k+1) % 30 == 0:
                print(" | ".join(line), flush=True)
            if args.save:
                img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if 1 in obs and "mask" in t:
                    img[t["mask"]] = (0.5 * img[t["mask"]] + [0, 127, 0]).astype(np.uint8)
                for tid, t in obs.items():
                    pc = R.T @ (t.pos - pos)                  # MuJoCo cam frame -> pixel
                    u = K[0, 0] * pc[0] / -pc[2] + K[0, 2]; v = -K[1, 1] * pc[1] / -pc[2] + K[1, 2]
                    cv2.circle(img, (int(u), int(v)), 6, (0, 0, 255), 2)
                    cv2.putText(img, f"id{tid}", (int(u) + 8, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imwrite(args.save, img)
            k += 1
            if timing is None:
                time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        if timing is not None:
            report = dict(frames=k, pitch_correction_deg=None if pitch is None else float(np.degrees(pitch)),
                          can_seen=can_seen, tray_seen=len(positions["tray"]),
                          can_sized=can_sized, tray_measured=tray_measured, max_can_miss_frames=worst_gap,
                          unknown_clock_frames=unknown_clock, measured_joints=not args.no_dds,
                          support_tilt_samples=len(tilts),
                          support_tilt_deg=round(float(np.median(tilts)), 3) if tilts else None,
                          can=pose_summary(positions["can"], args.reference_can),
                          tray=pose_summary(positions["tray"]), timing=timing.report())
            args.timing_out.parent.mkdir(exist_ok=True, parents=True)
            args.timing_out.write_text(json.dumps(report, indent=2) + "\n")
            print(report)


if __name__ == "__main__":
    main()
