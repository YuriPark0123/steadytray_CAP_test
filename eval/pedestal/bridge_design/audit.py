"""Join retrospective labels only after the policy evidence has been computed."""
import csv
import json
from collections import Counter

from contract_profiles import snapshot
from registry_design import registry
from replay import HERE, DATA, replay, FINGER_WARN_DEG, VIEW_WARN_MM

REPORT = HERE / "report"
LABELS = HERE.parent / "field"


def first(series, key, threshold):
    return next((r["ms"] for r in series if r.get(key, 0) > threshold), None)


def labels(key, zero):
    case, variant = key.split("-")
    folder = LABELS / case
    info = json.loads((folder / (variant+".json")).read_text())
    if variant == "cap":
        return dict(outcome=info["stop"], end=round(info["t"]*1000))
    return dict(outcome=info["stop"] or "pass", end=zero+round(info["end"]*1000),
                drift=round(info["drift"], 3), lateral_mm=round(info["dy"], 2))


def evaluate_all():
    # Neither the case identifier nor any evaluation label reaches the selector.
    runs = {}
    for p in sorted((DATA / "sensors").glob("*.json")):
        source = json.loads(p.read_text())
        raw = replay(source, [], augmented=False)
        row = dict(archive=raw)
        frames = json.loads((DATA / p.name).read_text())
        row["camera"] = replay(source, frames, augmented=True)
        runs[p.stem] = row
    return runs


def summarize(runs):
    table, sensitivity = [], []
    for name, modes in runs.items():
        audit = modes["camera"]
        zero, series = audit["zero"], audit["series"]
        actual = labels(name, zero)
        modes["evaluation"] = actual
        def ahead(field, limit):
            t = first(series, field, limit)
            return None if t is None else actual["end"]-t
        stop = next((c["measurements"] for c in audit["checks"] if c["reason"]=="check_stop"), {})
        m = dict(case=name, **actual, camera="camera" in modes, opening_deg=audit["max_opening"],
                 finger_ms=first(series, "opening", FINGER_WARN_DEG),
                 paired_ms=first(series, "paired", FINGER_WARN_DEG),
                 view_ms=first(series, "motion", VIEW_WARN_MM), max_view_mm=audit["max_motion"],
                 stop_proxy_mm=stop.get("sway"), stop_proxy=stop.get("settling"))
        if actual["outcome"] == "drift":
            m.update(advance_ms=ahead("opening", FINGER_WARN_DEG),
                     paired_advance_ms=ahead("paired", FINGER_WARN_DEG),
                     view_advance_ms=ahead("motion", VIEW_WARN_MM))
        table.append(m)
        for mode in ("archive","camera"):
            if mode not in modes:
                continue
            stream = modes[mode]["series"]
            if not any("opening" in r for r in stream):
                continue
            for field in (["opening","paired"] if mode=="archive" else ["motion"]):
                for limit in ([5,8,10,15] if field=="motion" else [.3,.5,.7,.9]):
                    trigger = first(stream, field, limit)
                    sensitivity.append(dict(case=name, field=field, limit=limit,
                                            drift=actual["outcome"]=="drift",
                                            alert=trigger is not None,
                                            lead=None if trigger is None else actual["end"]-trigger))
    stats = []
    for field, limit in sorted({(z['field'],z['limit']) for z in sensitivity}):
        rows = [z for z in sensitivity if z["field"]==field and z["limit"]==limit]
        bad = [z for z in rows if z["drift"]]
        other = [z for z in rows if not z["drift"]]
        leads = [z["lead"] for z in bad if z["alert"] and z["lead"]>0]
        stats.append(dict(signal=field, threshold=limit, stopped=len(bad), early=len(leads),
                          other=len(other), other_alerts=sum(z["alert"] for z in other),
                          lead_min=min(leads,default=None),lead_max=max(leads,default=None)))
    return table,stats


def dump_csv(name, rows):
    with (REPORT/name).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    REPORT.mkdir(exist_ok=True)
    runs = evaluate_all()
    table,stats = summarize(runs)
    dump_csv("outcomes.csv", table)
    dump_csv("sensitivity.csv", stats)
    delays = []
    for signal, field in [("opening","advance_ms"), ("paired","paired_advance_ms"),
                          ("motion","view_advance_ms")]:
        stopped = [r for r in table if r["outcome"] == "drift"]
        for extra in (0, 20, 40, 60, 80, 100):
            lead = [r[field]-extra for r in stopped if r[field] is not None and r[field] > extra]
            delays.append(dict(signal=signal, extra_ms=extra, early=len(lead), total=len(stopped),
                               min_remaining_ms=min(lead,default=None), max_remaining_ms=max(lead,default=None)))
    dump_csv("delay.csv", delays)
    counts = {}
    for mode in ("archive", "camera"):
        counts[mode] = Counter(c["choice"] for r in runs.values() if mode in r for c in r[mode]["checks"])
    review = snapshot(registry())
    (REPORT/"contracts.json").write_text(json.dumps(review, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    data = dict(runs=runs, table=table, sensitivity=stats, counts=counts,
                contracts=review["contracts"], contract_digest=review["digest"])
    output = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    (REPORT/"decisions.json").write_text(output)
    template=HERE/"dashboard.html"
    if template.is_file():
        (REPORT/"index.html").write_text(template.read_text().replace("__AUDIT__",output.replace("<",r"\u003c")))
    print(len(table),"records",counts)


if __name__=="__main__":
    main()
