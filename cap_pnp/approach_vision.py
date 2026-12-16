"""Short-range stance cues for the known post tray in the simulated workcell."""
import numpy as np

import carry_config as K
import task_config as C
from perception import measure_support_edge


def post_pair(points):
    """Require two cap-sized clusters with the known spacing, height and alignment."""
    if points is None:
        return None
    z = C.DESK["h"] + K.TRAY_THICK + K.PC + K.SLOT_H + K.CAP_T
    caps = points[(points[:, 0] > .20) & (np.abs(points[:, 2] - z) < .007), :2]
    if len(caps) < 80:
        return None
    mid = np.mean(np.percentile(caps[:, 1], [2, 98]))
    halves = [caps[caps[:, 1] < mid], caps[caps[:, 1] >= mid]]
    centers = []
    for group in halves:
        if len(group) < 40:
            return None
        lo, hi = np.percentile(group, [2, 98], axis=0)
        if np.any(hi-lo < .025) or np.any(hi-lo > .075):
            return None
        centers.append((lo+hi)/2)
    dx, dy = centers[1] - centers[0]
    if abs(dx) > .035 or abs(dy - 2*K.POST_XY[1]) > .015:
        return None
    return np.mean(centers, axis=0) - [K.POST_XY[0] + K.CAP_C[0], 0.]


def front_edge(frame):
    if frame.depth is None:
        return None
    edge = measure_support_edge(frame, np.array([0., 0., C.DESK["h"]]), np.array([0., 0., 1.]))
    x = edge["edge_x"]
    if edge["edge_visible"] and x is not None and np.isfinite(x):
        return float(x) - .01  # allow for the inset of the depth percentile
    return None
