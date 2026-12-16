"""Wall-clock diagnostics. Keep aggregation and I/O outside the control path."""
from collections import defaultdict
import math
import time

import numpy as np


def summarize_ms(samples, period_ms=None):
    if not samples:
        return None
    p50, p95, p99 = np.percentile(samples, [50, 95, 99])
    result = dict(n=len(samples), p50_ms=round(float(p50), 4), p95_ms=round(float(p95), 4),
                  p99_ms=round(float(p99), 4), max_ms=round(float(max(samples)), 4))
    if period_ms is not None:
        result.update(period_ms=period_ms, over_period=sum(int(v > period_ms) for v in samples))
    return result


def frame_age_ms(frames, rs, now_s):
    """Age of the older of two host-timestamped RGB-D inputs. Unknown clocks stay unknown."""
    stamps = []
    for frame in frames:
        try:
            domain = frame.get_frame_timestamp_domain()
            if domain not in (rs.timestamp_domain.global_time, rs.timestamp_domain.system_time):
                return None
            stamp = frame.get_timestamp()
        except (RuntimeError, AttributeError):
            return None
        if not math.isfinite(stamp) or stamp <= 0 or stamp > now_s * 1000:
            return None
        stamps.append(stamp)
    return now_s * 1000 - min(stamps) if stamps else None


class Timings:
    def __init__(self):
        self.samples = defaultdict(list)

    def record(self, name, start):
        self.samples[name].append((time.monotonic() - start) * 1000)

    def report(self):
        return {k: summarize_ms(v) for k, v in self.samples.items()}


class FrameTiming:
    """Translate only a known host timestamp into a monotonic age at receipt."""

    def __init__(self):
        self.received = time.monotonic()
        self.age_at_receive = None

    @classmethod
    def from_rgbd(cls, frameset, rs):
        result = cls()
        host_now = time.time()
        result.age_at_receive = frame_age_ms(
            (frameset.get_color_frame(), frameset.get_depth_frame()), rs, host_now)
        return result

    def record_age(self, timing, event):
        elapsed = (time.monotonic() - self.received) * 1000
        if self.age_at_receive is None:
            timing.samples["receipt_to_" + event].append(elapsed)
        else:
            timing.samples["frame_to_" + event].append(elapsed + self.age_at_receive)
