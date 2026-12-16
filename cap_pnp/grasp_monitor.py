"""Revo2 position-only grasp evidence. No hardware commands or effort assumptions."""
import numpy as np

from vendor.agentic_tactile_vla.config import CHANNEL_NAMES, SupervisorConfig
from vendor.agentic_tactile_vla.contact import ContactDetector
from vendor.agentic_tactile_vla.verdict import verdict_from_support


class GraspMonitor:
    """Create once per closing attempt, before wrap. Discard on release."""

    def __init__(self, joint_max):
        self.limit = np.asarray(joint_max, dtype=float)
        if self.limit.shape != (6,) or not np.isfinite(self.limit).all() or min(self.limit) <= 0:
            raise ValueError("expected six positive Revo2 joint limits")
        self.detector = ContactDetector(SupervisorConfig(use_effort=False))
        self.samples = 0

    def channels(self, radians):
        # The simulation orders thumb opposition before flexion. The detector uses SDK order.
        q = np.asarray(radians, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("invalid Revo2 position")
        return np.clip(q / self.limit, 0, 1)[[1, 0, 2, 3, 4, 5]]

    def sample(self, t, command, measured):
        self.detector.update(t, self.channels(command), self.channels(measured))
        self.samples += 1

    def report(self):
        count = self.detector.support_count
        fingers = [name for name, supported in zip(CHANNEL_NAMES, self.detector.latched) if supported]
        return dict(samples=self.samples, support=count, fingers=fingers,
                    verdict=verdict_from_support(count, self.detector.cfg).value)
