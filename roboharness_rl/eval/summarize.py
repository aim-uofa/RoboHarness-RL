"""Summary of a LiteHarness evaluation batch: per task successes, overall rate, calls / decisions / minutes per episode.
python -m roboharness_rl.eval.summarize JOBS RUNS_DIR[,RUNS_DIR...] SINCE_UTC(YYYYmmddTHHMMSSZ) [TITLE]  -> stdout
Matches each job line (task seed tag) to a run in RUNS_DIR started at or after SINCE with that task and seed: the k job
lines of one (task, seed) (an RL pool repeats every seed, tags r0..r<k-1>) get that seed's newest k runs, one each (so a
rerun still wins over a stale run); job lines beyond the runs are NO_RUN."""
import collections, glob, json, os, statistics as st, sys
from pathlib import Path
from .admission import admission_reasons
jobs_f, runs_dir, since = sys.argv[1:4]; title = sys.argv[4] if len(sys.argv) > 4 else ''
def _task(name):
    return f"{name.split('/')[0]}-t{int(name.split('/')[1]):02d}" if '/' in name else name
jobs = [[_task(p[0]), p[1]] for p in (l.split()[:2] for l in open(jobs_f) if l.strip() and not l.startswith('#'))]
run_task = lambda t: '%s-t%02d' % (t.split('/')[0], int(t.split('/')[1])) if '/' in t else t
runs = collections.defaultdict(list)
for d in sorted(sum((glob.glob(os.path.join(x, '*--*')) for x in runs_dir.split(',')), []),
                key=lambda x: os.path.basename(x).split('--')[-1]):
    ts = os.path.basename(d).split('--')[-1]
    if ts < since: continue
    try:
        p = json.load(open(os.path.join(d, 'plan.json')))
    except Exception:
        continue
    seed = p.get('seed', p.get('environment', {}).get('seed') if isinstance(p.get('environment'), dict) else None)
    if seed is None:
        import re; m = re.search(r'"seed": *(\d+)', json.dumps(p)); seed = int(m.group(1)) if m else None
    task = p.get('task')
    if not isinstance(task, str): continue
    runs[(run_task(task), int(seed) if seed is not None else None)].append(d)
copies = collections.Counter((run_task(t), int(s)) for t, s in jobs)
assigned = {k: v[-copies[k]:] for k, v in runs.items() if k in copies}
rows, by_task = [], collections.defaultdict(lambda: [0, 0, 0])
raw_completed = 0
for t, s in jobs:
    d = assigned[(run_task(t), int(s))].pop(0) if assigned.get((run_task(t), int(s))) else None
    if d is None:
        rows.append((t, s, 'NO_RUN', None, None, None)); by_task[t][2] += 1; continue
    try:
        stt = json.load(open(os.path.join(d, 'status.json')))
        if not isinstance(stt, dict): stt = {}
    except (OSError, ValueError):
        stt = {}
    raw_done = os.path.exists(os.path.join(d, 'result.json'))
    raw_completed += raw_done
    reasons = admission_reasons(Path(d)) if raw_done else []
    done = raw_done and not reasons
    ok = done and stt.get('official_success') is True
    t0 = os.stat(os.path.join(d, 'plan.json')).st_mtime
    mins = ((stt.get('updated_unix_s') or t0) - t0) / 60
    end = ('SUCCESS' if ok else (stt.get('termination') or 'failed')) if done else (
        'INVALID_EVIDENCE:' + ','.join(reasons) if raw_done else 'NOT_FINISHED')
    rows.append((t, s, end, stt.get('model_calls'), stt.get('decisions'), round(mins, 1)))
    by_task[t][0] += ok; by_task[t][1] += done; by_task[t][2] += (not done)
n = len(jobs); succ = sum(v[0] for v in by_task.values()); fin = sum(v[1] for v in by_task.values())
print(f'# {title}'.rstrip())
if n and fin == n:
    print(f'success {succ}/{n} = {100*succ/n:.1f}%   (valid {fin}/{n})')
else:
    print(f'success rate withheld (valid {fin}/{n}; successful valid {succ}; raw result files {raw_completed}/{n})')
calls = [r[3] for r in rows if r[3] is not None]; mins = [r[5] for r in rows if r[5] is not None]
if calls: print(f'model calls/episode: mean {st.mean(calls):.1f} median {st.median(calls)} max {max(calls)}')
if mins: print(f'minutes/episode: mean {st.mean(mins):.1f} median {st.median(mins):.1f} max {max(mins):.1f}')
print('ends:', dict(collections.Counter(r[2] for r in rows)))
print('\nper task (success / valid / invalid or unfinished):')
for t in sorted(by_task): print(f'  {t:28s} {by_task[t][0]}/{by_task[t][1]}  invalid_or_unfinished {by_task[t][2]}')
print('\nper episode: task seed end calls decisions minutes')
for r in rows: print('  ' + ' '.join(str(x) for x in r))
