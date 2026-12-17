"""Wall-paced MuJoCo steps while a blocking language request runs off the simulation thread."""
from concurrent.futures import ThreadPoolExecutor, wait
import time

from api import TaskFailure


def during_inference(api, phase, request):
    """Only the main thread touches MuJoCo. Never apply an answer after a failed hold."""
    r = api.robot
    started = float(r.d.time)
    entry = dict(phase=phase, sim_start=round(started, 4), checks=0, max_lag_ms=0.)
    previous = r.caption
    r.caption = "LLM: " + phase
    invalid = None
    steps = 0
    # Stop the clock at worker completion, including exceptions, even if the main thread is busy.
    end = []
    def ask():
        try:
            return request()
        finally:
            end.append(time.monotonic())

    with ThreadPoolExecutor(max_workers=1) as worker:
        t0 = time.monotonic()
        future = worker.submit(ask)
        try:
            stride = max(1, round(.01/r.dt))
            while True:
                if not future.done():
                    wait([future], timeout=max(0., t0 + (steps+stride)*r.dt - time.monotonic()))
                finished = future.done()
                elapsed = (end[0] if finished else time.monotonic()) - t0
                due = round(elapsed/r.dt)
                while steps < due:
                    n = min(stride, due - steps)
                    r.step(n*r.dt)
                    steps += n
                    if invalid is None and phase == "preparation":
                        obs = api.handoff_observation()
                        entry["checks"] += 1
                        if not (obs["base_supported"] and obs["controller"] == "cap"
                                and obs["can_on_tray"] and obs["desk_clear"]
                                and not any(obs["post_contacts"]) and not api.holding and not api.held):
                            invalid = TaskFailure("preparation state changed while waiting for model")
                            entry["rejected_at"] = round(float(r.d.time), 4)
                            r.caption = "Handoff blocked"
                    if invalid is None and phase == "handoff":
                        try:
                            obs = api.check_handoff()
                            entry["checks"] += 1
                            entry["min_links"] = min(entry.get("min_links", 999), *obs["post_contacts"])
                            entry["max_can_tilt_deg"] = max(entry.get("max_can_tilt_deg", 0), obs["can_tilt_deg"])
                        except TaskFailure as exc:
                            invalid = exc
                            entry["rejected_at"] = round(float(r.d.time), 4)
                            r.caption = "Handoff blocked"
                lag = (time.monotonic() - t0 - steps*r.dt)*1000
                entry["max_lag_ms"] = max(entry["max_lag_ms"], round(lag, 2))
                if finished:
                    break
            if invalid is not None:
                raise invalid
            return future.result()
        finally:
            r.caption = previous
            entry.update(steps=steps, sim_end=round(float(r.d.time), 4),
                         wall_s=round((end[0] if end else time.monotonic()) - t0, 5),
                         sim_s=round(float(r.d.time) - started, 5))
            api._log("inference_clock", phase, entry)
