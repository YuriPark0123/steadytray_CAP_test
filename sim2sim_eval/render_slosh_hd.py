"""HD video (1920x1080, 25 fps) of one eval_slosh.py episode: wide view + close-up of the water container.
Usage: python -I render_slosh_hd.py VARIANT SCEN EP OUT_PREFIX"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import eval_slosh as E

variant, scen, ep, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
p = E.parse(variant)
sp = E.slosh_params(p["D"], p["zeta"]) if p else None
arm = {"live": "policy SEES the floating tag", "blind": "policy sees a tag FIXED to the container (ignores the water)"}[p["arm"]] if p else ""
title = f"Ø {p['D'] * 100:g} cm water, damping {p['zeta'] * 100:g}% ({sp['f']:.1f} Hz)  |  {arm}" if p else "rigid cup"
CAMS = [dict(name="close", track="plate", offset=(0.0, 0.0, 0.08), distance=0.75, elevation=-28, azimuth=200),
        dict(name="wide", track="pelvis", offset=(0.2, 0, 0.2), distance=2.0, elevation=-16, azimuth=145)]
state = {}


def render(m, d, frames, cmd_at, pushes, fail, water):
    import mujoco, cv2
    if not state:
        state["r"] = mujoco.Renderer(m, 1080, 1920); state["cams"] = []
        for cs in CAMS:
            c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
            c.distance, c.elevation = cs["distance"], cs["elevation"]; state["cams"].append(c)
        state["frames"] = {cs["name"]: [] for cs in CAMS}
    cmd = cmd_at(d.time); pushing = any(0 <= d.time - tp < 0.4 for tp, _ in pushes)
    label = "walk forward 0.5 m/s" if cmd[0] > 0 else "stand"
    tilt = None
    mk = m.body("marker_vis").id if p else None
    if mk is not None and d.time >= E.T_RELEASE:
        tilt = float(np.degrees(np.arccos(np.clip(d.xmat[mk][8], -1, 1))))
    for cs, c in zip(CAMS, state["cams"]):
        bid = m.body(cs["track"]).id
        yaw = np.arctan2(d.xmat[m.body("pelvis").id][3], d.xmat[m.body("pelvis").id][0])
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        c.lookat[:] = d.xpos[bid] + Rz @ np.array(cs["offset"]); c.azimuth = cs["azimuth"] + np.degrees(yaw)
        state["r"].update_scene(d, c); img = state["r"].render().copy(); sc = 1.5
        put = lambda s, y, col=(255, 255, 255), k=0.9, th=2: cv2.putText(img, s, (30, y), cv2.FONT_HERSHEY_SIMPLEX, k * sc, col, int(th * sc), cv2.LINE_AA)
        put(title, 60)
        put("blue disc = water surface (1st slosh mode), white plate = floating 5 cm tag", 115, (255, 255, 160), 0.75)
        if d.time < E.T_RELEASE: put("water held still while the robot settles", 165, (255, 255, 160), 0.75)
        elif tilt is not None: put(f"tag tilt {tilt:4.1f} deg", 165, (160, 220, 255), 0.9)
        put(f"t = {d.time:4.1f} s   cmd: {label}", 1080 - 40)
        if pushing: put("PUSH!", 60 + 0, (255, 80, 80), 1.3, 3) if False else cv2.putText(img, "PUSH!", (1920 - 260, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (255, 80, 80), 4, cv2.LINE_AA)
        state["frames"][cs["name"]].append(img)


def save(frames):
    import imageio
    for name, fr in state["frames"].items():
        fr += [fr[-1]] * 25
        imageio.mimsave(f"{out}_{name}.mp4", fr, fps=25, quality=9, macro_block_size=8)


r = E.episode((variant, scen, ep, dict(render=render, save=save)))
print(variant, scen, ep, "success" if r["success"] else r["fail"], "Amax %.0f mm" % r["A_max_mm"])
