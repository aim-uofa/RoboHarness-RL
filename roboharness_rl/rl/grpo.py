"""GRPO for multi-output agent loops (one training row per model call) in the V1 trainer.

Trainer hooks (verl/trainer/ppo/v1/trainer_base.py, when algorithm.adv_estimator=roboharness_grpo):
  compute_and_filter  after the reward, BEFORE old_log_prob: advantages over the whole sampled batch, then rows with
                      zero advantage are cleared from TransferQueue and left out of the batch, so mini-batches consist
                      of rows with a learning signal (group statistics use all rows)
  apply_advantages    in _compute_advantage: writes the stored advantages and removes zero-advantage rows from the loss
"""


import collections
import json
import os

import numpy as np
import torch
import transfer_queue as tq
from transfer_queue import KVBatchMeta
from verl.protocol import DataProto

from roboharness_rl.rl.config import knob

ESTIMATOR = "roboharness_grpo"
SUCCESS_REWARD = 10.0
TASK_SCALE_RANGE = (0.25, 4.0)


def group_advantages(values, groups, episodes=None):
    """value - the mean of its group: over the group's episodes when `episodes` (one id per value) is given, else over
    its rows; a group of one keeps its value."""
    by = collections.defaultdict(list)
    if episodes is None:
        for v, g in zip(values, groups):
            by[g].append(v)
    else:
        seen = set()
        for v, g, e in zip(values, groups, episodes):
            if e not in seen:
                seen.add(e)
                by[g].append(v)
    return np.array([v - (float(np.mean(by[g])) if len(by[g]) > 1 else 0.0) for v, g in zip(values, groups)],
                    dtype=np.float64)


def apply_invalid_penalty(adv_e, rows, coef: float, cap: float) -> int:
    """Subtract coef * SUCCESS_REWARD from the advantage of every row whose tool call was refused or junk (in place),
    the penalised rows of one episode capped at cap * SUCCESS_REWARD in total (earliest rows first). GiGPO
    (verl-agent ray_trainer.apply_invalid_action_penalty) does the same on the step's last response token. Returns
    the number of penalised rows."""
    if coef <= 0:
        return 0
    per_episode = {}
    count = 0
    for j in sorted(range(len(rows)), key=lambda j: (rows[j]["ep"], rows[j]["turn"])):
        r = rows[j]
        if not r["invalid"]:
            continue
        spent = per_episode.get(r["ep"], 0.0)
        if spent + coef > cap + 1e-9:
            continue
        adv_e[j] -= coef * SUCCESS_REWARD
        per_episode[r["ep"]] = spent + coef
        count += 1
    return count


def task_scales(rows):
    """task -> multiplier of the advantage (see task_adv_norm above), from the episodes of the batch."""
    eps = {}
    for r in rows:
        eps.setdefault(r["ep"], (r["uid"], r["task"], r["ep_success"]))
    by_group = collections.defaultdict(list)
    for uid, _, success in eps.values():
        by_group[uid].append(float(success))
    values = collections.defaultdict(list)
    for uid, task, success in eps.values():
        values[task].append(SUCCESS_REWARD * (float(success) - float(np.mean(by_group[uid]))))
    std_all = float(np.std([v for vs in values.values() for v in vs]))
    scales = {}
    for task, vs in values.items():
        std = float(np.std(vs))
        scales[task] = float(np.clip(std_all / std, *TASK_SCALE_RANGE)) if task is not None and std > 1e-6 else 1.0
    return scales


def compute_grpo(data, batch_keys, extra_fields, task_adv_norm=False):
    """Fills data.batch['advantages'] / ['returns'] (token level, broadcast over the response mask). Returns metrics."""
    n_all = len(batch_keys)
    rows = []
    for i, key in enumerate(batch_keys):
        uid, session, index = key.rsplit("_", 2)
        if uid.startswith("pad"):
            continue
        ef = extra_fields[i] if isinstance(extra_fields[i], dict) else {}
        rows.append({"i": i, "uid": uid, "ep": f"{uid}_{session}", "success": bool(ef.get("roboharness_success", False)),
                     "task": ef.get("roboharness_task"), "reward": ef.get("roboharness_reward"),
                     "invalid": bool(ef.get("roboharness_invalid", False)), "turn": int(ef.get("roboharness_turn", 0) or 0)})
    eps = collections.defaultdict(list)
    for r in rows:
        eps[r["ep"]].append(r)
    for ep_rows in eps.values():
        success = any(r["success"] for r in ep_rows)


        shaped = [r["reward"] for r in ep_rows if isinstance(r.get("reward"), (int, float))]
        value = float(shaped[0]) if shaped else float(success)
        for r in ep_rows:
            r.update(score=SUCCESS_REWARD * value, ep_success=success)
    n = len(rows)
    by_episode = str(knob("group_mean")) != "row"
    adv_e = group_advantages([r["score"] for r in rows], [r["uid"] for r in rows],
                             [r["ep"] for r in rows] if by_episode else None)
    invalid_rows = apply_invalid_penalty(adv_e, rows, float(knob("invalid_penalty")), float(knob("invalid_cap")))
    scales = task_scales(rows) if task_adv_norm else {}


    ep_w = {}
    if str(knob("episode_weight")) == "episode" and eps:
        mean_rows = n / len(eps)
        ep_w = {ep: mean_rows / len(ep_rows) for ep, ep_rows in eps.items()}
    adv = np.zeros(n_all, dtype=np.float64)
    for j, r in enumerate(rows):
        adv[r["i"]] = scales.get(r["task"], 1.0) * ep_w.get(r["ep"], 1.0) * adv_e[j]
    mask = data.batch["response_mask"]
    scores = torch.tensor(adv, dtype=mask.dtype if mask.dtype.is_floating_point else torch.float32,
                          device=mask.device).unsqueeze(-1) * mask
    data.batch["advantages"] = scores
    data.batch["returns"] = scores
    return {"roboharness_grpo/rows": n, "roboharness_grpo/padding_rows": n_all - n, "roboharness_grpo/episodes": len(eps),
            "roboharness_grpo/successes": sum(1 for e in eps.values() if e[0]["ep_success"]),
            "roboharness_grpo/adv_abs_mean": float(np.mean(np.abs(adv_e))) if n else 0.0,
            "roboharness_grpo/invalid_rows": float(invalid_rows),
            "roboharness_grpo/valid_call_ratio": 1.0 - (sum(1 for r in rows if r["invalid"]) / n if n else 0.0),
            "roboharness_grpo/episode_weight_min": min(ep_w.values()) if ep_w else 1.0,
            "roboharness_grpo/episode_weight_max": max(ep_w.values()) if ep_w else 1.0,
            **({"roboharness_grpo/task_scale_min": min(scales.values()), "roboharness_grpo/task_scale_max": max(scales.values()),
                "roboharness_grpo/tasks": len(scales)} if scales else {})}


def is_enabled(config) -> bool:
    return str(config.algorithm.adv_estimator) == ESTIMATOR


def compute_and_filter(batch: KVBatchMeta, config, global_steps: int, metrics: dict):
    """Advantages over the whole sampled batch; returns (batch without zero-advantage rows, advantage per key).
    The dropped rows are cleared from TransferQueue. verl's padding rows get advantage 0."""

    assert not config.algorithm.use_kl_in_reward, "algorithm.use_kl_in_reward is not supported with roboharness GRPO"
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                           select_fields=["uid", "response_mask", "rm_scores"])
    data = DataProto(batch=data.to_padded_tensor())
    ef = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
    extra_fields = ef["extra_fields"]
    extra_fields = extra_fields.tolist() if hasattr(extra_fields, "tolist") else list(extra_fields)
    metrics.update(compute_grpo(data, batch.keys, extra_fields, task_adv_norm=bool(knob("task_adv_norm"))))
    mask = data.batch["response_mask"].float()
    adv_row = (data.batch["advantages"].float() * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    keep = [i for i in range(len(batch)) if abs(float(adv_row[i])) > 1e-8]
    if not keep:
        keep = list(range(len(batch)))
    adv_map = {batch.keys[i]: float(adv_row[i]) for i in keep}
    kept = set(keep)
    dropped = [k for i, k in enumerate(batch.keys) if i not in kept]
    if dropped:
        tq.kv_clear(keys=dropped, partition_id=batch.partition_id)
    metrics["roboharness_grpo/rows_in_loss"] = sum(1 for i in keep if abs(float(adv_row[i])) > 1e-8)
    metrics["roboharness_grpo/rows_dropped"] = len(dropped)
    kept_adv = [float(adv_row[i]) for i in keep if abs(float(adv_row[i])) > 1e-8]

    metrics["roboharness_grpo/adv_kept_mean"] = float(np.mean(kept_adv)) if kept_adv else 0.0
    if knob("dump_adv"):
        os.makedirs(knob("dump_adv"), exist_ok=True)
        with open(os.path.join(knob("dump_adv"), f"filter_step{global_steps}.json"), "w") as f:
            json.dump({"all": {k: float(adv_row[i]) for i, k in enumerate(batch.keys)}, "kept": adv_map,
                       "extra_fields": extra_fields}, f, default=str)
    return (KVBatchMeta(partition_id=batch.partition_id, keys=[batch.keys[i] for i in keep],
                        tags=[batch.tags[i] for i in keep], fields=batch.fields, extra_info=batch.extra_info), adv_map)


def apply_advantages(data: DataProto, keys, adv_map: dict, global_steps: int, metrics: dict) -> None:
    """Token-level advantages/returns from the stored per-row values; rows with zero advantage are removed from the
    loss by zeroing response_mask (loss) and loss_mask (token-mean denominator), so their tokens do not dilute the
    token-mean or get the entropy term."""
    assert adv_map is not None, "compute_and_filter must run before apply_advantages"
    rm = data.batch["response_mask"]
    adv_row = torch.tensor([adv_map.get(k, 0.0) for k in keys], dtype=torch.float32, device=rm.device)
    data.batch["advantages"] = adv_row.unsqueeze(-1) * rm.to(torch.float32)
    data.batch["returns"] = data.batch["advantages"]
    if knob("dump_adv"):
        with open(os.path.join(knob("dump_adv"), f"update_step{global_steps}.json"), "w") as f:
            json.dump({"keys": list(keys), "adv_row": adv_row.tolist(), "resp_tokens": rm.sum(-1).tolist()}, f)
    keep = (data.batch["advantages"].abs().sum(dim=-1) > 1e-8).to(rm.dtype)
    data.batch["response_mask"] = rm * keep.unsqueeze(-1)
    data.batch["loss_mask"] = data.batch["response_mask"]
    metrics["roboharness_grpo/rows_in_loss_final"] = int(keep.sum().item())
