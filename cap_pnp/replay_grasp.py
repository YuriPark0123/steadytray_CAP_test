"""Replay an AgenticTactileVLA Revo2 ramp CSV, offline, without a robot SDK."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from grasp_monitor import GraspMonitor
from vendor.agentic_tactile_vla.contact import ContactDetector
from vendor.agentic_tactile_vla.verdict import verdict_from_support

# The ramp CSV omits thumb opposition. It is ignored by the detector.
FINGERS = (None, "thumb", "index", "middle", "ring", "pinky")


def replay(path):
    def vector(row, key):
        return [float(row[f"{finger}_{key}"]) if finger else 0. for finger in FINGERS]

    reports = []
    with path.open(newline="") as stream:
        for attempt, rows in itertools.groupby(csv.DictReader(stream), lambda r: r["attempt"]):
            # Log positions are already normalized. Each ADJUST starts a new history.
            monitor = GraspMonitor(np.ones(6))
            # Upstream logs contain baseline-relative effort. Never assume simulator
            # torque or Touch force has the same units as this logged signal.
            with_effort = ContactDetector()
            with_effort.begin_adjust(np.zeros(6))
            previous = None
            for row in rows:
                command = vector(row, "cmd")
                # Measurements precede the current tick's command (upstream replay_logs.py).
                t, issued, measured = float(row["t"]), previous or command, vector(row, "q")
                monitor.sample(t, issued, measured)
                effort = np.array(vector(row, "taudev"))[[1, 0, 2, 3, 4, 5]]
                with_effort.update(t, monitor.channels(issued), monitor.channels(measured), effort)
                previous = command
            reports.append(dict(attempt=int(attempt), **monitor.report(),
                                with_effort=verdict_from_support(with_effort.support_count).value))
    return dict(source=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                attempts=len(reports), samples=sum(r["samples"] for r in reports),
                position_only=dict(Counter(r["verdict"] for r in reports)),
                with_effort=dict(Counter(r["with_effort"] for r in reports)), reports=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    print(json.dumps(replay(parser.parse_args().csv), indent=2))
