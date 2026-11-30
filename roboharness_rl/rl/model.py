"""Model-side pieces of the roboharness training forward (FSDP engine + Qwen3.5 fused lm_head).

response_positions     knob ``resp_only_lm``: the fused lm_head/log-prob/entropy is evaluated only at the positions
                       whose outputs are read back (no_padding_2_padding takes values[seq_end - resp_len - 1 :
                       seq_end - 1] of every sample); every other position is masked out of loss, metrics and log-probs
                       anyway and per position the computation is unchanged. With the full sequence (~10k prompt tokens
                       per turn row vs a few hundred reply tokens) the vocab softmax/entropy and its backward took
                       ~45 % of an update micro-batch.
load_reference_adapter knob ``ref_adapter``: a frozen copy of the initial (SFT) adapter as adapter "ref"; the KL
                       reference is then the SFT policy (verl's LoRA default, disable_adapter, is the base model).
                       Activation switches only the LoRA layers' active adapter for the forward (PEFT set_adapter would
                       also flip requires_grad); merges for vLLM / LoRA export / the optimizer only see "default".
logprob_entropy        log-prob/entropy at those positions; with knob ``train_top_p`` < 1 under the rollout SAMPLING
                       distribution (temperature + top-p nucleus, sampled token always kept): with the full softmax,
                       negative advantages push mass into the tail the sampler never draws from, and the policy drifts
                       far more per update than the sampled distribution shows.
"""

import contextlib

import torch

from roboharness_rl.rl.config import knob

REF = "ref"


def response_positions(micro_batch, total_len: int, device):
    """Flat indices of the response-predicting positions of a packed (remove-padding) micro-batch, or None."""
    if not (knob("resp_only_lm") == 1 and "prompts" in micro_batch.keys() and "responses" in micro_batch.keys()
            and micro_batch["prompts"].is_nested and micro_batch["responses"].is_nested):
        return None
    prompt_lens = micro_batch["prompts"].offsets().diff().tolist()
    resp_lens = micro_batch["responses"].offsets().diff().tolist()
    ends, acc = [], 0
    for a, b in zip(prompt_lens, resp_lens):
        acc += a + b
        ends.append(acc)
    if acc != total_len:
        return None
    return torch.cat([torch.arange(e - r - 1, e - 1) for e, r in zip(ends, resp_lens)]).to(device)


def check_training_stats_path(on_response_path: bool) -> None:
    """train_top_p < 1 is only implemented on the response-position path (fused kernels, remove-padding, no sequence
    parallelism, Qwen3.5 torch backend); anywhere else the full softmax would be used silently, undoing the fix."""
    if knob("train_top_p") < 1.0 and not on_response_path:
        raise RuntimeError("roboharness train_top_p < 1 needs the response-position path (use_fused_kernels=True, "
                           "use_remove_padding=True, no ulysses SP, resp_only_lm=1); "
                           "refusing the full-softmax fallback")


def logprob_entropy(hidden_states, vocab_weights, labels, temperature, positions, fused_linear_for_ppo):
    """(log_probs, entropy) of shape (1, T), filled at ``positions`` and 0 elsewhere."""
    top_p = knob("train_top_p")
    T = hidden_states.shape[1]
    zeros = torch.zeros_like(positions)
    if top_p < 1.0:
        from roboharness_rl.rl.token_stats import token_stats_from_logits

        sel_logits = hidden_states[:, positions] @ vocab_weights.t()
        sel_lp, sel_ent = token_stats_from_logits(sel_logits, labels[:, positions], float(temperature), top_p,
                                                  True, chunk_size=128)
        log_probs = sel_lp.new_zeros(1, T).index_put((zeros, positions), sel_lp.reshape(-1).float())
        entropy = sel_lp.new_zeros(1, T).index_put((zeros, positions), sel_ent.reshape(-1).float())
        return log_probs, entropy
    sel_lp, sel_ent = fused_linear_for_ppo.forward(
        hidden_states=hidden_states[:, positions],
        vocab_weights=vocab_weights,
        input_ids=labels[:, positions],
        temperature=temperature,
    )
    log_probs = sel_lp.new_zeros(1, T).index_put((zeros, positions), sel_lp.reshape(-1))
    entropy = sel_ent.new_zeros(1, T).index_put((zeros, positions), sel_ent.reshape(-1))
    return log_probs, entropy


def load_reference_adapter(module) -> None:
    path = knob("ref_adapter")
    if not path:
        return
    module.load_adapter(path, adapter_name=REF, is_trainable=False)
    for name, p in module.named_parameters():
        if f".{REF}." in name:
            p.requires_grad_(False)
    print(f"roboharness: reference adapter '{REF}' loaded from {path}", flush=True)


def has_reference_adapter(module) -> bool:
    return bool(knob("ref_adapter")) and REF in getattr(module, "peft_config", {})


@contextlib.contextmanager
def use_adapter(module, name: str):
    """Forward with LoRA adapter ``name`` active (layers' active adapter only; requires_grad untouched)."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    layers = [m for m in module.modules() if isinstance(m, BaseTunerLayer)]
    saved = [m._active_adapter for m in layers]
    for m, old in zip(layers, saved):
        m._active_adapter = [name] if isinstance(old, list) else name
    try:
        yield
    finally:
        for m, old in zip(layers, saved):
            m._active_adapter = old
