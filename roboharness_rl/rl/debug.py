"""Opt-in measurement dumps used by the correctness/speed checks (knobs ``mb_timing``, ``mb_metrics``; off = empty)."""

import contextlib
import json
import os
import time

import torch

from roboharness_rl.rl.config import knob


@contextlib.contextmanager
def micro_batch_timer(micro_batch, micro_batch_idx: int, forward_only: bool):
    """Wall time and token count of one micro-batch -> <mb_timing>/rank<r>.tsv (time, stage, index, tokens, seconds)."""
    out = knob("mb_timing")
    if not out:
        yield
        return
    torch.cuda.synchronize()
    t0 = time.time()
    yield
    torch.cuda.synchronize()
    try:
        ids = micro_batch["input_ids"]
        ntok = int(ids.offsets()[-1]) if getattr(ids, "is_nested", False) else int(ids.numel())
    except Exception:
        ntok = -1
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"rank{torch.distributed.get_rank()}.tsv"), "a") as f:
        f.write(f"{time.time():.1f}\t{'fwd' if forward_only else 'train'}\t{micro_batch_idx}\t{ntok}\t"
                f"{time.time() - t0:.3f}\n")


def _num(x):
    if hasattr(x, "aggregate"):
        try:
            return float(x.aggregate())
        except Exception:
            x = getattr(x, "value", x)
    if hasattr(x, "value") and not isinstance(x, (int, float)):
        x = x.value
    if isinstance(x, (list, tuple)):
        xs = [_num(y) for y in x]
        return sum(xs) / max(len(xs), 1)
    if hasattr(x, "detach"):
        return float(x.detach().float().mean().item())
    return float(x)


def write_mini_batch_metrics(metrics: dict, batch_idx: int) -> None:
    """Per optimizer step metrics of this rank -> <mb_metrics>/rank<r>.jsonl (drift diagnosis: step 1 vs later)."""
    out = knob("mb_metrics")
    if not out:
        return
    try:
        row = {"it": batch_idx}
        for k, v in (metrics or {}).items():
            if any(t in k for t in ("ppo_kl", "kl_loss", "clipfrac", "entropy", "grad_norm", "pg_loss")):
                try:
                    row[k] = _num(v)
                except Exception:
                    row[k] = repr(v)[:80]
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"rank{torch.distributed.get_rank()}.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception as e:
        print(f"roboharness mb_metrics failed: {e!r}", flush=True)


def reference_gap(batch, metrics: dict) -> None:
    """max |ref_log_prob - old_log_probs| over response tokens (knob ref_adapter): exactly 0 at step 1, where the
    reference adapter equals the trained one and both forwards use the same path (top-p nucleus included)."""
    import transfer_queue as tq

    d = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                        select_fields=["ref_log_prob", "old_log_probs", "response_mask"]).to_padded_tensor()
    m = d["response_mask"].bool()
    gap = (d["ref_log_prob"] - d["old_log_probs"]).abs()[m]
    metrics["roboharness/ref_old_logprob_absmax"] = float(gap.max()) if gap.numel() else 0.0
    metrics["roboharness/ref_old_logprob_absmean"] = float(gap.mean()) if gap.numel() else 0.0


_GRAD_DUMPS = 0


def dump_grads(module) -> None:
    """Knob dump_grad: the gradient of every trainable parameter (gathered if sharded), flattened in name order, fp32,
    -> <dump_grad>/grad_<k>.pt on rank 0 ({"names", "sizes", "flat"}); called before clipping / the optimizer step."""
    global _GRAD_DUMPS
    out = knob("dump_grad")
    if not out:
        return
    names, sizes, parts = [], [], []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        g = p.grad
        if g is None:
            continue
        if hasattr(g, "full_tensor"):
            g = g.full_tensor()
        names.append(name); sizes.append(g.numel()); parts.append(g.detach().float().reshape(-1).cpu())
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        os.makedirs(out, exist_ok=True)
        torch.save({"names": names, "sizes": sizes, "flat": torch.cat(parts) if parts else torch.zeros(0)},
                   os.path.join(out, f"grad_{_GRAD_DUMPS}.pt"))
        print(f"roboharness dump_grad: {len(names)} tensors, {sum(sizes)} values -> {out}/grad_{_GRAD_DUMPS}.pt", flush=True)
    _GRAD_DUMPS += 1
