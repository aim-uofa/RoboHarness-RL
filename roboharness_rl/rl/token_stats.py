"""Per-token sampling log-prob/entropy with bounded vocabulary workspaces (used by model.logprob_entropy).

Every token retains the original temperature, top-p masking, sampled-token
inclusion and entropy. Checkpointing avoids retaining chunk-sized vocabulary
activations across backward; the model's raw BF16 logits remain unchanged.
"""
import torch
from torch.utils.checkpoint import checkpoint


def _stats(logits, labels, temperature, top_p, need_entropy):
    logits = logits.float() / temperature
    if top_p < 1.0:
        with torch.no_grad():
            sorted_logits, order = logits.sort(dim=-1, descending=True)
            probs = sorted_logits.softmax(dim=-1)
            drop_sorted = (probs.cumsum(dim=-1) - probs) >= top_p
            drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
            drop.scatter_(-1, labels.unsqueeze(-1), False)
        logits = logits.masked_fill(drop, -1e4)
    logp_all = torch.log_softmax(logits, dim=-1)
    logp = logp_all.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    if need_entropy:
        return logp, -(logp_all.exp() * logp_all).sum(-1)
    return logp


def token_stats_from_logits(logits, labels, temperature, top_p, need_entropy, chunk_size=128):
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    pieces, entropies = [], []
    for start in range(0, labels.shape[-1], chunk_size):
        chunk = logits[:, start:start+chunk_size]
        target = labels[:, start:start+chunk_size]
        args = (chunk, target, temperature, top_p, need_entropy)
        if torch.is_grad_enabled() and chunk.requires_grad:
            value = checkpoint(_stats, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            value = _stats(*args)
        if need_entropy:
            pieces.append(value[0]); entropies.append(value[1])
        else:
            pieces.append(value)
    logp = torch.cat(pieces, dim=-1)[0]
    entropy = torch.cat(entropies, dim=-1)[0] if need_entropy else None
    return logp, entropy
