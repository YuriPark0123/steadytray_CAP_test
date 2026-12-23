"""Build a standalone comparison from one full stress run or disjoint run groups."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE/'report'
sys.path.insert(0, str(HERE.parent/'field'))
from stress import CASES, EXTRA, DELAY, SETTINGS, TIMING


def collect(dirs):
    expected = {(k,v) for k,_,_ in CASES for v in SETTINGS}
    expected.update((k,v) for k,_,_ in EXTRA for v in ("fixed","combined"))
    expected.update((k,"combined") for k,_,_ in DELAY)
    expected.update((k,v) for k,_,_ in TIMING for v in ("fixed","combined"))
    rows, traces = {}, {}
    for folder in dirs:
        with (folder/'stress.csv').open() as f:
            for row in csv.DictReader(f):
                key, variant = pair = (row["event"],row["variant"])
                if pair in rows or pair not in expected:
                    raise ValueError(pair)
                row["onset_s"] = float(key.split("_")[0][5:])/10 if key.startswith("onset") else 5.1
                rows[pair] = row
                name = key+"_"+variant
                data = np.loadtxt(folder/(name+'.csv'), delimiter=',',skiprows=1)
                data = data[data[:,0] >= 4]
                row["forward_mm"] = round(1000*(data[:,6].max()-data[0,6]),3) if len(data) else ""
                if variant not in ("fixed","combined") or key.startswith(('lag','onset')):
                    continue
                # The first column is time from walk request in ms, then signed Y and slip in mm.
                t = (data[:,0]-4)*1000
                y = (data[:,7]-data[0,7])*1000
                series = np.column_stack([t,y,data[:,9]])
                points = np.unique(np.r_[np.arange(0,len(t),5),len(t)-1,np.argmax(abs(y)),np.argmax(data[:,9])])
                traces.setdefault(key,{})[variant] = series[points].round(2).tolist()
    if rows.keys() != expected:
        raise ValueError(expected - rows.keys())
    return rows,traces


def build(dirs):
    rows,traces = collect(dirs)
    REPORT.mkdir(exist_ok=True, parents=True)
    main = [k for k,_,_ in CASES]
    extra = [k for k,_,_ in EXTRA]
    with (REPORT/'stress.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
    timing = [k for k,_,_ in TIMING]
    for events in (main,extra,timing):
        for variant in SETTINGS:
            group = [rows[k,variant] for k in events if (k,variant) in rows]
            if group:
                print(variant,len(group),*(sum(int(r[s]) for r in group) for s in ('passed','corridor')))
    delays = [rows[k,'combined'] for k,_,_ in DELAY]
    paired = {k:{v:rows[k,v] for v in ('fixed','combined')} for k in main+extra}
    by_time = [{v: rows[k,v] for v in ("fixed","combined")} for k in timing]
    payload = json.dumps(dict(traces=traces, trials=paired, delays=delays, timing=by_time),
                         ensure_ascii=False,allow_nan=False,separators=(',',':'))
    html = (HERE/'stress.html').read_text().replace('__PAYLOAD__',payload.replace('<',r'\u003c'))
    (REPORT/'stress.html').write_text(html)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dirs',type=Path,nargs='+')
    build(p.parse_args().dirs)
