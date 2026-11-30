"""Convert an evaluated LiteHarness batch into replay rows for scripts/internal/train_rl_replay.sh.

For every job line (task seed [tag]) the newest finished LiteHarness run started at or after SINCE with that task and seed
is matched to its proxy record (the backend recording tag under one of the RECORD dirs) and converted with
roboharness_rl.rl.episode_rows into OUT/<task>__s<seed>/<run id>.json.

    python -m roboharness_rl.rl.build_replay_rows JOBS --runs DIR[,DIR...] --since YYYYmmddTHHMMSSZ \
        --record runs/liteharness/<name>/rec --out runs/rl/rows_<name> [--group task]

--group seed (default): one directory per (task, seed), the GRPO group = repeated episodes of one initial state.
--group task: all seeds of a task go under <task>__s<lowest seed>, so the GRPO group = that task's episodes across
seeds (task-level baseline). Use it when every (task, seed) was run once, e.g. an evaluation batch replayed as a smoke.
Prints one line per episode and a summary of the converter checks (all mismatch counts should be 0)."""
import argparse, collections, glob, json, os, re, sys

from liteharness.runtime import recording_tag
from roboharness_rl.rl.episode_rows import build_episode

ap = argparse.ArgumentParser()
ap.add_argument("jobs"); ap.add_argument("--runs", required=True); ap.add_argument("--since", required=True)
ap.add_argument("--record", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--group", choices=["seed", "task"], default="seed")
ap.add_argument("--all-runs", action="store_true", help="every finished run of a job since --since (RL groups: the "
                "same (task, seed) run N times), not only the newest")
a = ap.parse_args()

def _task(name):
    return f"{name.split('/')[0]}-t{int(name.split('/')[1]):02d}" if "/" in name else name
jobs = [[_task(p[0]), p[1]] for p in (l.split()[:2] for l in open(a.jobs) if l.strip() and not l.startswith("#"))]
runs = {}


INFRA = {"trusted_fault", "operator_interrupt"}
skipped_infra = []
for d in sorted(sum((glob.glob(os.path.join(x, "*--*")) for x in a.runs.split(",")), []),
                key=lambda x: os.path.basename(x).split("--")[-1]):
    if os.path.basename(d).split("--")[-1] < a.since or not os.path.exists(os.path.join(d, "result.json")):
        continue
    try:
        term = json.load(open(os.path.join(d, "result.json"))).get("termination")
    except Exception:
        term = None
    if term in INFRA:
        skipped_infra.append(f"{os.path.basename(d)}: {term}")
        continue
    try:
        p = json.load(open(os.path.join(d, "plan.json")))
    except Exception:
        continue
    seed = p.get("seed")
    if seed is None:
        m = re.search(r'"seed": *(\d+)', json.dumps(p)); seed = int(m.group(1)) if m else None
    if a.all_runs:
        runs.setdefault((p.get("task"), seed), []).append(d)
    else:
        runs[(p.get("task"), seed)] = d
expected = collections.Counter((t, int(s)) for t, s in jobs)
incomplete = []
for key, count in expected.items():
    selected = runs.get(key)
    actual = len(selected or []) if a.all_runs else int(selected is not None)
    required = count if a.all_runs else 1
    if actual != required:
        incomplete.append(f"{key[0]} {key[1]}: expected {required} finished runs, found {actual}")
if incomplete:
    sys.exit("Incomplete replay batch; refusing partial groups:\n" + "\n".join(incomplete))

low = {}
for t, s in jobs:
    low[t] = min(low.get(t, int(s)), int(s))
tot = collections.Counter(); n_ep = n_rows = n_succ = 0; missing = []
seen_jobs = set()
for t, s in jobs:
    if a.all_runs and (t, s) in seen_jobs:
        continue
    seen_jobs.add((t, s))
    ds = runs.get((t, int(s)))
    if not ds:
        missing.append(f"{t} {s}: no finished run"); continue
    for d in (ds if a.all_runs else [ds]):
        rid = os.path.basename(d); tag = recording_tag(rid)
        rec = next((r for r in a.record.split(",") if os.path.exists(os.path.join(r, tag, "calls.jsonl"))), None)
        if rec is None:
            missing.append(f"{t} {s}: no record for {tag}"); continue
        ep = build_episode(d, rec, tag, t, int(s))
        gdir = f"{t}__s{low[t] if a.group == 'task' else int(s)}"
        out = os.path.join(a.out, gdir, rid.split("--")[0].rsplit("-", 1)[-1] + ".json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(ep, open(out, "w"))
        for k, v in ep["checks"].items():
            tot[k] += v
        n_ep += 1; n_rows += ep["n_calls"]; n_succ += ep["success"]
        pt = [r["n_prompt_tokens"] for r in ep["rows"]]; rt = [r["n_response_tokens"] for r in ep["rows"]]
        print(f"{t} {s} reward {ep['reward']:.0f} rows {ep['n_calls']} prompt max {max(pt) if pt else 0} "
              f"resp max {max(rt) if rt else 0} checks {ep['checks']} <- {rec}/{tag}")
print(f"\nepisodes {n_ep}/{len(jobs)} (successes {n_succ}), rows {n_rows}, groups {len(glob.glob(os.path.join(a.out, '*__s*')))}")
print("checks total:", dict(tot))
for m in missing:
    print("MISSING", m)
for s in skipped_infra:
    print("SKIPPED (infrastructure fault, not trained)", s)
if missing or n_ep != len(jobs):
    sys.exit("Incomplete replay conversion; refusing training with missing episodes or records")
