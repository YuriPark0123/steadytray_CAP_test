"""Export only sensor-equivalent channels and public events from legacy simulator logs."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
FIELD = HERE.parent / "field"
EXPORT = HERE / "data" / "sensors"
EXTRA = ("four3", "four4", "four6", "fourpad3", "fourpad4", "fourpad6")
KEYS = [(f"l{i}", "cap" if i == 6 else "index24") for i in range(1, 9)]
KEYS += [("l3", v) for v in EXTRA]
COMPARE = [(f"l{i}", "lateral") for i in (1,2,3,4,5,7,8)]
COMPARE += [("l3", k) for k in ("load4","load5","load6","rubber4","rubber5","rubber6","resist","padhook")]


def public_events(trace, lag):
    for e in trace:
        # gt.sim_t is the recorder clock. No object state or success flag exported.
        t = round(1000 * e["gt"]["sim_t"])
        fn, arg, result = e["fn"], e["args"], e["out"]
        item = dict(at=t, event=fn)
        if fn == "detect" and arg in ("can", "tray"):
            item.update(target=arg, detected=result is not None, captured=t-lag)
            if result is not None:
                item.update(xy=result["pos"][:2], epoch=result["_epoch"])
                if arg == "can":
                    item["tilt"] = result["tilt_deg"]
        elif fn == "plan_side_grasp" and isinstance(result, dict) and "ik_err" in result:
            item["ik_m"] = result["ik_err"]
        elif fn == "set_hand":
            item["posture"] = arg
        elif fn == "view_search":
            item["request"] = [result["dx"], result["dy"]]
        elif fn not in ("go_ready", "release_object", "go_home", "align_to_tray"):
            continue
        yield item


def export(case, variant):
    folder = FIELD / case
    src = json.loads((folder / "cap.json").read_text())
    lag = round(1000*src["opts"]["camera"])
    model = mj.MjModel.from_xml_path(str(folder / "sim.xml"))
    fk = mj.MjData(model)
    # The first 29 body joints plus actuated finger joints, excluding coupled joints.
    addr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    assert model.nq == 79 and model.joint("tray_free").qposadr[0] == 58
    digits = ["thumb_metacarpal", "thumb_proximal", "index_proximal",
              "middle_proximal", "ring_proximal", "pinky_proximal"]
    hands = np.array([model.joint(f"{s}_{f}_joint").qposadr[0]
                      for s in ("left", "right") for f in digits])
    assert set(hands).issubset(addr)
    ankles = [model.body(s+"_ankle_roll_link").id for s in ("left", "right")]
    records = []
    segments = [("cap", "time")]
    if variant != "cap":
        segments.append((variant, "t"))
    for name, clock in segments:
        with np.load(folder / (name+".npz"), allow_pickle=False) as f:
            # Only quaternion (IMU proxy), joint angles and time. Never export pelvis XYZ.
            ts = np.rint(f[clock]*1000).astype(int)
            q = f["q"][:, 3:58]
        for t, enc in zip(ts, q):
            fk.qpos[:3] = 0
            fk.qpos[3:58] = enc
            mj.mj_kinematics(model, fk)
            ankles_xy = fk.xpos[ankles, :2]
            records.append(dict(t=int(t), fingers_deg=np.rad2deg(fk.qpos[hands]).round(5).tolist(),
                                base_rel_feet_mm=(-1000*ankles_xy.mean(axis=0)).round(4).tolist(),
                                feet_diff_mm=(1000*(ankles_xy[0]-ankles_xy[1])).round(4).tolist()))
    assert all(a["t"] < b["t"] for a,b in zip(records,records[1:]))
    # Control schedule, from carry.entry durations. No measured lift-off time.
    start = round(1000*src["t"]) if variant != "cap" else None
    result = dict(lag_ms=lag, start_entry=start, events=list(public_events(src["trace"], lag)), samples=records)
    EXPORT.mkdir(exist_ok=True, parents=True)
    (EXPORT/f"{case}-{variant}.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    for pair in KEYS + COMPARE:
        export(*pair)
    print(len(KEYS + COMPARE), "sensor projections")
