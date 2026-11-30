"""Deterministic task scheduling for Appendix D.4 of arXiv:2611.32016v1.

Only completed earlier rounds contribute evidence. State is written per round so
repeating an interrupted round starts from the same queue and observations.
"""
import argparse
from collections import OrderedDict
import json
from pathlib import Path


def initial_queue(pool):
    lines = [line.split()[:2] for line in pool.read_text().splitlines() if line.strip() and not line.lstrip().startswith('#')]
    unique = list(dict.fromkeys((t, int(s)) for t, s in lines))
    if pool.read_text().splitlines()[0].strip() == '# ordered':
        return [list(pair) for pair in unique]
    by_task = OrderedDict()
    for task, seed in unique:
        by_task.setdefault(task, []).append(seed)
    return [[t, seeds[i]] for i in range(max(map(len, by_task.values()), default=0)) for t, seeds in by_task.items() if i < len(seeds)]


def row_task(task):
    return f"{task.split('/')[0]}-t{int(task.split('/')[1]):02d}" if '/' in task else task


def ingest(state, out, previous_round, group_size):
    """Accept complete groups only; an incomplete group is neither solved nor failed."""
    if previous_round < 1:
        return
    jobs = out / f'pool_s{previous_round}.txt'
    pairs = dict.fromkeys(tuple(line.split()[:2]) for line in jobs.read_text().splitlines() if line.strip())
    for task, seed in pairs:
        paths = sorted((out / f'rows_s{previous_round}' / f'{row_task(task)}__s{seed}').glob('*.json'))
        if len(paths) != group_size:
            continue
        episodes = [json.loads(p.read_text()) for p in paths]
        successes = sum(e['success'] is True for e in episodes)
        state['history'].setdefault(task, []).append({'round': previous_round, 'successes': successes})


def advance(state, round_number, benchmark, pairs=12, group_size=8):
    queue = state['queue']
    boundary = 15 if benchmark == 'robotwin' else 12
    if round_number == boundary:
        # Remove tasks whose latest two complete groups both had zero successes.
        removed = {t for t, h in state['history'].items() if len(h) >= 2 and all(x['successes'] == 0 for x in h[-2:])}
        queue[:] = [pair for pair in queue if pair[0] not in removed]
        state['removed'] = sorted(removed)
    cycle = len({t for t, _ in queue})
    for task, history in state['history'].items():
        last = history[-1]
        if last['successes'] != group_size or last['round'] <= state['deferred'].get(task, 0):
            continue
        index = next((i for i, p in enumerate(queue) if p[0] == task), None)
        if index is not None:
            pair = queue.pop(index)
            queue.insert(min(index + cycle, len(queue)), pair)
            state['deferred'][task] = last['round']
    weighted = benchmark == 'libero' and round_number >= 12
    if weighted and pairs != 12:
        raise ValueError('The paper LIBERO stage requires exactly 12 pairs (8 hard + 4 easy)')
    selected = []
    quotas = [('hard', 8), ('easy', 4)] if weighted else [('all', pairs)]
    for category, count in quotas:
        for _ in range(count):
            index = next((i for i, p in enumerate(queue) if p not in selected and
                          (category == 'all' or (p[0].startswith(('libero_goal_', 'libero_10_')) == (category == 'hard')))), None)
            if index is None:
                raise ValueError(f'Not enough distinct pairs for {category} quota')
            pair = queue.pop(index)
            selected.append(pair)
    queue.extend(selected)
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pool', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--round', type=int, required=True)
    ap.add_argument('--benchmark', choices=['robotwin', 'libero'], required=True)
    ap.add_argument('--pairs', type=int, default=12)
    ap.add_argument('--group-size', type=int, default=8)
    a = ap.parse_args()
    if a.round < 1 or a.group_size < 2 or a.pairs < 1:
        ap.error('round/pairs must be positive and group-size at least 2')
    if a.round == 1:
        state = {'queue': initial_queue(a.pool), 'history': {}, 'deferred': {}, 'removed': []}
    else:
        state = json.loads((a.out / f'schedule_s{a.round-1}.json').read_text())
    if a.benchmark == 'libero':
        if any(not 11 <= int(s) <= 49 for _, s in state['queue']):
            ap.error('LIBERO RL must use initial states 11-49')
    else:
        splits = json.loads((Path(__file__).resolve().parents[2] / 'configs/seeds.json').read_text())
        if any(t not in splits or s not in splits[t]['rl'] for t, s in state['queue']):
            ap.error('RoboTwin RL pool must use released rl seeds')
    ingest(state, a.out, a.round - 1, a.group_size)
    selected = advance(state, a.round, a.benchmark, a.pairs, a.group_size)
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = ''.join(f"{t} {s} {t.replace('/', '_t')}__s{s}__r{c}\n" for t, s in selected for c in range(a.group_size))
    for filename, content in [(f'pool_s{a.round}.txt', jobs), (f'schedule_s{a.round}.json', json.dumps(state, indent=2)+'\n')]:
        target = a.out / filename
        tmp = target.with_suffix(target.suffix + '.tmp')
        tmp.write_text(content); tmp.replace(target)
    print(f'round {a.round}: {len(selected)} pairs, {a.group_size} episodes each; removed {len(state["removed"])} tasks')


if __name__ == '__main__':
    main()
