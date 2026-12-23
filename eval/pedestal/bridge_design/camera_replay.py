"""Offline RGB-D resampling of saved poses. No time integration or robot interface."""
from pathlib import Path
import json
import sys

import cv2
import mujoco as mj
import numpy as np
from perception import CameraFrame, TagDetector, intrinsics_from_fovy, C

HERE = Path(__file__).resolve().parent
FIELD = HERE.parent / "field"
C.TAG_SIZES[0] = .032
cv2.setNumThreads(1)


def measure(detector, renderer, model, scene, fk, pose):
    # Only the renderer gets a whole scene pose. Estimate camera and hand transforms
    # separately, with zero base translation and no dynamic object state.
    scene.qpos[:] = pose
    mj.mj_forward(model, scene)
    renderer.update_scene(scene, "head_d435")
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    fk.qpos[:3] = 0
    fk.qpos[3:58] = pose[3:58]
    mj.mj_kinematics(model, fk)
    mj.mj_camlight(model, fk)
    cam = model.camera("head_d435").id
    K = intrinsics_from_fovy(640, 480, model.cam_fovy[cam])
    frame = CameraFrame(rgb, K, fk.cam_xpos[cam], fk.cam_xmat[cam].reshape(3, 3), depth)
    tags = detector.detect(frame)
    out = dict(can=0 in tags, tray=1 in tags)
    if 0 in tags:
        z = tags[0].R[:, 2]
        bottle = tags[0].pos - z*.0756
        out.update(bottle_deg=float(np.degrees(np.arccos(np.clip(z[2], -1, 1)))))
    if 1 in tags:
        t = tags[1]
        # Printed up = tray forward, printed right = tray right.
        axes = t.R[:, [1, 0, 2]].copy()
        axes[:, 1] *= -1
        center = t.pos - axes @ [.044, .133, .0006]
        hands = np.array([fk.body(s + "_hand_base_link").xpos for s in ("left", "right")])
        out.update(tray_deg=float(np.degrees(np.arccos(np.clip(axes[2, 2], -1, 1)))),
                   hands_mm=(((hands-center) @ axes)[:, :2]*1000).round(3).tolist())
        if 0 in tags:
            rel = (bottle-center) @ axes
            out.update(center_mm=float(1000*np.linalg.norm(rel[:2])), height_mm=float(rel[2]*1000))
    return rgb, out


def render(case, variant):
    root = FIELD / case
    model = mj.MjModel.from_xml_path(str(root / "sim.xml"))
    assert model.nq == 79 and model.joint("tray_free").qposadr[0] == 58
    meta = json.loads((root / "cap.json").read_text())
    lag = round(1000 * meta["opts"]["camera"])
    scene, fk = mj.MjData(model), mj.MjData(model)
    detector = TagDetector()
    rows = []
    archives = [("cap", "time")]
    if variant != "cap":
        archives.append((variant, "t"))
    with mj.Renderer(model, 480, 640) as renderer:
        for name, clock in archives:
            with np.load(root / (name+".npz"), allow_pickle=False) as orig:
                poses, times = orig["q"], orig[clock]
            for i, (t, q) in enumerate(zip(times, poses)):
                tick = round(t*1000)
                local = tick - round(1000*meta["t"]) - 8350
                # 1 Hz / 2 Hz overview, 10 Hz through lift, gait and stopping.
                if name == "cap":
                    if i % 50 and not (tick >= 26000 and i % 10 == 0):
                        continue
                elif (local < 0 and i % 25) or (local >= 0 and local % 100):
                    continue
                rgb, out = measure(detector, renderer, model, scene, fk, q)
                rows.append(dict(captured=tick, available=tick+lag, **out))
                if case == "l1" and variant == "index24" and (tick in (3000, 27000, 35000) or local in (2600, 5000, 8000)):
                    cv2.imwrite(str(HERE / "data/views" / f"{tick}.jpg"), rgb[:, :, ::-1])
    key = f"{case}-{variant}"
    (HERE / "data" / (key+".json")).write_text(json.dumps(rows, allow_nan=False))
    print(key, len(rows), sum(r["tray"] and r["can"] for r in rows), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        render(*key.split("-"))
