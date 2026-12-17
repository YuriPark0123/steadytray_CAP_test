"""Rehearse the post handoff without publishing DDS commands. Default is MuJoCo.
The explicit --grip-test is a fingers-only bench check with a stationary, supported tray.
"""
import argparse
import json
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import mujoco
import carry_config as K
import carry_scene
import task_config as C
from carry_robot import G1CarrySim
from field_handoff import Shadow, check_scene, grip_test
from perception import TagDetector
from real_robot import G1Revo2Real, Revo2Adapter
from timing_stats import FrameTiming
from api import TaskFailure


def live_stream(stack, iface, twin):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    ChannelFactoryInitialize(0, iface)
    # Deliberately use the dry-run constructor: no arm publisher, no hand connection.
    reader = G1Revo2Real(iface, dry_run=True, twin=twin)
    reader.read_only = True
    stack.callback(reader.close)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    reader._have_state.clear()
    sub.Init(reader._on_state, 10)
    stack.callback(sub.Close)
    if not reader._have_state.wait(3.):
        raise TaskFailure("missing DDS joint feedback")

    def read():
        frame = reader.camera_frame()
        return reader.policy_state, frame, reader.last_frame_timing
    return read


def run(args):
    with ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        xml = carry_scene.build(tmp+'/scene.xml', tray_pos=(K.CARRY_TRAY_X,0),
                                obj_pos=(K.CARRY_TRAY_X,0), tray_yaw=0)
        sim = G1CarrySim(xml,stand=C.STAND,render_camera=not args.iface)
        stack.callback(sim.close)
        sim.d.qpos[sim.m.joint("object_free").qposadr[0]+2] += K.TRAY_THICK
        mujoco.mj_forward(sim.m,sim.d)
        model = Shadow(sim)
        det = TagDetector()
        if args.iface:
            read = live_stream(stack,args.iface,sim)
        else:
            sim.step(.5)
            if not args.arms_down:
                from carry_api import CarryAPI
                api = CarryAPI(sim)
                api.grasp_handles()
                api.check_handoff()

            def read():
                sim.step(.034)
                frame = sim.camera_frame()
                stamp = FrameTiming()
                stamp.age_at_receive = 0.  # simulated image available now
                state = (time.monotonic(), sim.d.qpos[sim.qadr], sim.d.qvel[sim.vadr],
                         sim.d.qpos[3:7], sim.d.qvel[3:6])
                return state, frame, stamp

        def sample():
            state, frame, stamp = read()
            tags = det.detect(frame)
            result = model.check(state, tags, frame, stamp)
            tray, _ = check_scene(tags,frame)
            if args.iface:
                sim.d.qpos[sim.qadr] = state[1]
                mujoco.mj_forward(sim.m, sim.d)
            targets = sim.wrist_targets(tray["pos"],tray["yaw"])
            errors = [np.linalg.norm(sim.d.xpos[sim.arms[k]["body"]]-p)
                      for k,(p,_) in targets.items()]
            result["wrist_error_mm"] = np.round(np.array(errors)*1000,2).tolist()
            angles = []
            for k, (_, R) in targets.items():
                wrist = sim.d.xmat[sim.arms[k]["body"]].reshape(3, 3)
                angles.append(np.degrees(np.arccos(np.clip((np.trace(R.T @ wrist)-1)/2, -1, 1))))
            result["wrist_error_deg"] = np.round(angles, 2).tolist()
            if not args.iface:
                truth = sim.P["get_object_pose"](sim.d,sim.m,C.OBJECT["half_h"])
                obs = np.array(result["object_obs"])
                result["xyz_error_mm"] = round(1000*float(np.linalg.norm(obs[:3]-truth[:3])),2)
                result["angle_error_deg"] = round(float(np.degrees(2*np.arccos(np.clip(abs(obs[3:]@truth[3:]),0,1)))),2)
            return result

        rows = [sample() for _ in range(args.n)]
        out = dict(source="real" if args.iface else "mujoco", samples=rows, whole_body_commands=0)
        if args.grip_test:
            def verify():
                row = sample()
                if max(row["wrist_error_mm"]) > 10 or max(row["wrist_error_deg"]) > 5:
                    raise TaskFailure("both wrists must already be aligned within 10 mm and 5 degrees")
            verify()
            hands = []
            for side, port, slave in (("left",args.left_port,args.left_id),("right",args.right_port,args.right_id)):
                hand = Revo2Adapter(port, slave, side=side)
                if hand.sdk is None:
                    raise TaskFailure("no hand SDK")
                stack.callback(hand.close)
                hand.TOUCH_THRESHOLD = args.touch_threshold
                hands.append(hand)
            if input("Fingers will move. Tray fully supported and both wrists steady? Type GRIP: ") != "GRIP":
                raise TaskFailure("cancelled")
            out["counts"] = grip_test(hands, verify)
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iface", help="read G1 state + D435 instead of MuJoCo")
    p.add_argument("--n",type=int,default=5)
    p.add_argument("--out",type=Path)
    p.add_argument("--arms-down",action="store_true", help="MuJoCo negative control before grasp")
    p.add_argument("--grip-test",action="store_true")
    for side in ("left","right"):
        p.add_argument(f"--{side}-port")
        p.add_argument(f"--{side}-id",type=lambda x:int(x,0))
    p.add_argument("--touch-threshold",type=int)
    a = p.parse_args()
    if a.n < 1:
        p.error("--n must be positive")
    if a.grip_test and not (a.iface and a.left_port and a.right_port and
                            Path(a.left_port).resolve()!=Path(a.right_port).resolve() and
                            a.left_id and a.right_id and (a.touch_threshold or 0)>0):
        p.error("grip test requires iface, distinct ports, IDs and calibrated threshold")
    report = run(a)
    if a.out:
        a.out.parent.mkdir(exist_ok=True,parents=True)
        a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(report["source"],report["samples"][-1],report.get("counts"))
