"""Approx-KL early stop of the policy update (knob ``kl_stop``; 0 = off).

Within one update (one training step), after each mini-batch's backward and BEFORE its optimizer step: if the mean
approx-KL (verl's actor/ppo_kl = mean(old_log_prob - log_prob), measured before this step's update) of the last 3
mini-batches exceeds the threshold, this step is not applied and the remaining mini-batches are skipped.
A rank's value is verl's mean over its micro-batches and ranks are averaged (mini-batches are token-balanced across
ranks, see balance.py), which is close to the exact global token mean and the same on every rank, so all ranks stop
at the same mini-batch.
"""

import torch
import torch.distributed as dist

from roboharness_rl.rl.config import knob
from roboharness_rl.rl.debug import _num

WINDOW = 3


class KLStop:
    def __init__(self):
        self.recent, self.stopped = [], False

    def reset(self):
        self.recent, self.stopped = [], False

    def check(self, metrics: dict, group=None) -> bool:
        """True if this mini-batch's optimizer step must be skipped (and the update stopped)."""
        threshold = knob("kl_stop")
        if threshold <= 0 or "actor/ppo_kl" not in (metrics or {}):
            return False
        kl = torch.tensor([_num(metrics["actor/ppo_kl"])], dtype=torch.float64, device=torch.cuda.current_device())
        if dist.is_initialized():
            dist.all_reduce(kl, group=group)
            kl /= dist.get_world_size(group=group)
        self.recent = (self.recent + [float(kl.item())])[-WINDOW:]
        self.stopped = len(self.recent) == WINDOW and sum(self.recent) / WINDOW > threshold
        return self.stopped
