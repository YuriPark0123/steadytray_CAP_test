"""Reachable zone for the can (side grasp incl. pre-grasp and lift) and for the place spot, in the robot frame.
Output: results/reach_map.png + results/reach_map.json. Use it to mark the desk for the real robot.

    python cap_pnp/reach_map.py
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import task_config as C, grasp_config as G
from robot import G1Revo2Sim

zc = C.DESK["h"] + C.OBJECT["half_h"]
xs = np.round(np.arange(0.28, 0.56, 0.03), 3); ys = np.round(np.arange(-0.40, 0.23, 0.03), 3)
_sim = None


def _get_sim():
    global _sim
    if _sim is None:
        _sim = G1Revo2Sim(os.path.join(HERE, "assets", "scene.xml"), stand=C.STAND, record=False)
    return _sim


def grasp_row(i):
    sim = _get_sim(); x = xs[i]; row = []
    for j, y in enumerate(ys):
        best = 1.0
        for deg in (60, 45, 75, 30, 90, 100):
            a = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
            p, R = G.palm_target(np.array([x, y, zc]), a, C.OBJECT["radius"])
            q = sim.home_q; e = 0
            for t in (p - R[:, 0] * G.PREGRASP_BACKOFF, p, p + [0, 0, 0.10]):
                q, ep, er = sim.ik(t, R, q0=q, iters=300); e = max(e, ep + 0.05 * er)
            best = min(best, e)
            if best < 0.005:
                break
        row.append(best < 0.02)
    return row


R0 = G.side_grasp_frame((0.5, 0.866)); off = G.offset(C.OBJECT["radius"])


def place_row(i):
    sim = _get_sim(); x = xs[i]; row = []
    for j, y in enumerate(ys):
        ok = False
        for dyaw in (0, 15, -15, 30, -30):
            cz, sz = np.cos(np.radians(dyaw)), np.sin(np.radians(dyaw))
            R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]]) @ R0
            palm = np.array([x, y, C.DESK["h"] + 2 * C.TRAY["half"][2] + C.OBJECT["half_h"]]) - R @ off
            q, ep, _ = sim.ik(palm, R, q0=sim.home_q, iters=300)
            q2, ep2, _ = sim.ik(palm + [0, 0, 0.08], R, q0=q, iters=200)
            if ep + ep2 < 0.02:
                ok = True; break
        row.append(ok)
    return row


def plot(xs, ys, grasp, place, out=os.path.join(HERE, "results", "reach_map.png")):
    """Top view, robot frame: x forward = up in the image, y left = left in the image. 1 px = 2 mm."""
    import cv2
    s = 500; W = int((ys[-1] - ys[0] + 0.06) * s); H = int((xs[-1] - xs[0] + 0.06) * s)
    panels = []
    for M, title in ((grasp, "can centre: side grasp reachable"), (place, "place spot (can centre)")):
        img = np.full((H + 60, W + 20, 3), 255, np.uint8)
        px = lambda x, y: (int(10 + (ys[-1] + 0.03 - y) * s), int(50 + (xs[-1] + 0.03 - x) * s))
        h = 0.015
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                c = (90, 180, 90) if M[i][j] else (225, 225, 225)
                cv2.rectangle(img, px(x + h, y + h), px(x - h, y - h), c, -1)
        cv2.line(img, px(C.DESK["x0"], ys[-1] + 0.03), px(C.DESK["x0"], ys[0] - 0.03), (0, 0, 0), 2)
        cv2.circle(img, px(*C.OBJECT_XY), 8, (0, 140, 255), 2)
        cv2.rectangle(img, px(C.TRAY_XY[0] + 0.127, C.TRAY_XY[1] + 0.176), px(C.TRAY_XY[0] - 0.127, C.TRAY_XY[1] - 0.176), (0, 0, 220), 2)
        for x in np.arange(0.30, 0.56, 0.05):
            cv2.putText(img, f"x={x:.2f}", (W - 60, px(x, 0)[1] + 4), 0, 0.35, (60, 60, 60), 1)
        for y in np.arange(-0.40, 0.21, 0.10):
            cv2.putText(img, f"y={y:+.1f}", (px(0, y)[0] - 18, H + 50), 0, 0.35, (60, 60, 60), 1)
        cv2.putText(img, title, (10, 20), 0, 0.5, (0, 0, 0), 1)
        cv2.putText(img, "up = forward (x), left = robot left (y); black = desk edge", (10, 38), 0, 0.35, (80, 80, 80), 1)
        panels.append(img)
    cv2.imwrite(out, np.hstack(panels))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--plot-only":
    d = json.load(open(os.path.join(HERE, "results", "reach_map.json")))
    plot(np.array(d["x"]), np.array(d["y"]), d["grasp"], d["place"]); sys.exit(0)

from multiprocessing import Pool
with Pool(min(len(xs), 20)) as pool:
    grasp = np.array(pool.map(grasp_row, range(len(xs))))
    place = np.array(pool.map(place_row, range(len(xs))))
json.dump(dict(x=xs.tolist(), y=ys.tolist(), grasp=grasp.tolist(), place=place.tolist()),
          open(os.path.join(HERE, "results", "reach_map.json"), "w"))
plot(xs, ys, grasp, place)
print("grasp-reachable cells", int(grasp.sum()), "place-reachable cells", int(place.sum()))
