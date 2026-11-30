"""Per-mini-batch load balancing across data-parallel ranks (knob ``mb_balance``, needs actor.shuffle=False).

verl balances the whole batch across ranks; each rank then cuts its share into mini-batches, which can differ ~2x in
tokens, and FSDP's per-layer collectives wait for the longest rank (with ~10k-token turn rows, NCCL waits dominated
the update micro-batch). Instead: shuffle the batch once (random mini-batch composition), cut it into mini-batches of
rows_per_mb rows, and deal each mini-batch's rows to the ranks greedily by workload (longest first, exactly
rows_per_mb / dp rows per rank). Rank r's chunk is its share of mini-batch 0, 1, ...; with actor.shuffle=False its k-th
mini-batch is its share of global mini-batch k, so every mini-batch's loss (token-mean over its rows) is unchanged.
"""

import random

from roboharness_rl.rl.config import knob


def applies(config, n_rows: int, dp_size: int, logging_prefix: str) -> bool:
    rows_per_mb = config.actor_rollout_ref.actor.ppo_mini_batch_size * config.actor_rollout_ref.rollout.n
    return (knob("mb_balance") == 1 and logging_prefix == "global_seqlen" and not config.actor_rollout_ref.actor.shuffle
            and n_rows % rows_per_mb == 0 and rows_per_mb % dp_size == 0)


def minibatch_balanced_partitions(workload_lst, dp_size: int, rows_per_mb: int, seed: int) -> list[list[int]]:
    per_rank = rows_per_mb // dp_size
    order = list(range(len(workload_lst)))
    random.Random(seed).shuffle(order)
    partitions = [[] for _ in range(dp_size)]
    for k in range(len(order) // rows_per_mb):
        group = sorted(order[k * rows_per_mb:(k + 1) * rows_per_mb], key=lambda i: -float(workload_lst[i]))
        bins = [[0.0, []] for _ in range(dp_size)]
        for i in group:
            b = min((b for b in bins if len(b[1]) < per_rank), key=lambda b: b[0])
            b[0] += float(workload_lst[i])
            b[1].append(i)
        for r in range(dp_size):
            partitions[r] += bins[r][1]
    return partitions
