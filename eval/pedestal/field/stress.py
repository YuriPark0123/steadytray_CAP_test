"""Run the same pre-existing post-CaP states with matched simulated perturbations."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FEEDBACK = ['--feedback', '--turn', '3', '--gain', '7', '--speed', '.35', '--tail', '.5']
SETTINGS = {
    'fixed': [],
    'feedback': FEEDBACK,
    'combined': ['--pad', '.9', '--stiff', '.85', *FEEDBACK],
    'support': ['--pad', '.9', '--stiff', '.85'],
    'steer': ['--pad', '.9', '--stiff', '.85', '--feedback', '--turn', '1.5', '--tail', '.5'],
}
CASES = [('nominal'+str(i), i, []) for i in (1,2,3,4,5,7,8)] + [
    ('push_front4', 3, ['--force', '4']), ('push_front6', 3, ['--force', '6']),
    ('side_left', 1, ['--push', '3']), ('side_right', 1, ['--push', '-3']),
    ('glitch', 5, ['--dropout', '.32']), ('occlusion', 2, ['--dropout', '.8']),
    ('delay8', 7, ['--lag','4']), ('delay14', 8, ['--lag','7']),
    ('mixed1', 2, ['--dropout', '.4', '--lag', '4','--push','-2']),
    ('mixed2', 3, ['--dropout', '.3', '--push', '2', '--force', '3']),
    ('mixed3', 8, ['--dropout', '.6', '--lag', '5','--force','4']),
]

# Development-only stress combinations added after choosing the gains.
EXTRA = [
    ('late_side', 7, ['--lag', '6', '--push', '-3', '--dropout', '.48']),
    ('loaded_cross', 4, ['--force', '4', '--push', '2', '--lag', '4']),
    ('long_loss', 5, ['--dropout', '1.2', '--force', '3']),
    ('diagonal', 8, ['--push', '-3', '--force', '5']),
    ('reverse', 2, ['--force', '-4', '--push', '1.5', '--dropout', '.25']),
    ('large_lag', 1, ['--lag', '10', '--dropout', '.32']),
]


DELAY = [('lag%d_ms_l%d' % (2*n,i),i,['--lag',str(n),'--dropout','.32'])
         for i in (1,3,4,5) for n in (2,4,6,7,8,9,10,11,12)]


TIMING = [('onset%d_l%d' % (t,i),i,['--onset',str(t/10),'--force','4','--push',str(y),
                                     '--dropout','.32','--lag','6'])
          for i,y in ((3,2),(5,-2)) for t in (28,41,57,68,74,86)]


def run(job):
    out, key, i, event, variant = job
    name = key+'_'+variant
    cmd = ['bash', 'eval/realtime/run.sh', str(HERE/'perturb.py'), 'l'+str(i), name, str(out),
           *event, *SETTINGS[variant]]
    with (out/(name+'.log')).open('w') as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    trial = json.loads((out/(name+'.json')).read_text())
    assert trial['mode'] == name and trial['case'] == 'l'+str(i)
    passed = not trial['stop']
    route = passed and trial['max_abs_y_mm'] <= 100 and abs(trial['yaw']) <= 30
    print(name, trial['stop'] or 'pass', flush=True)
    row = dict(event=key, state=i, variant=variant, passed=int(passed), corridor=int(route),
               stop=trial['stop'] or 'pass')
    for k in ('end','dx','dy','max_abs_y_mm','yaw','drift','tilt','bottle','shift',
              'settle_mm','odom_error_y_mm','force','push','lag_ms','dropout'):
        row[k] = round(trial[k],3) if k in trial else ''
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--group', choices=('all','first','second','extra','delay','timing'), default='all')
    p.add_argument('--workers', type=int, default=9)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    jobs = []
    if args.group in ('all','first','second'):
        for k,i,ev in CASES:
            for v in SETTINGS:
                group = 'second' if v in ('feedback','combined') else 'first'
                if args.group in ('all',group):
                    jobs.append((out,k,i,ev,v))
    if args.group in ('all','extra'):
        jobs.extend((out,k,i,ev,v) for k,i,ev in EXTRA for v in ('fixed','combined'))
    if args.group in ('all','delay'):
        jobs.extend((out,k,i,ev,'combined') for k,i,ev in DELAY)
    if args.group in ('all','timing'):
        jobs.extend((out,k,i,ev,v) for k,i,ev in TIMING for v in ('fixed','combined'))
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, jobs))
    with (out/'stress.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
