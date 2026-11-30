"""roboharness_rl.rl: RL of the student VLM on recorded LiteHarness episodes with verl (GRPO), one training row per model call.

Everything RL-specific lives in this package; the verl core files only carry short hooks marked ``roboharness``
(third_party/verl/roboharness_rl.patch):
  config.py       knobs (hydra block ``roboharness.*`` -> Ray runtime_env), read with ``knob(name)``
  replay_agent_loop.py  ReplayAgentLoop: recorded LiteHarness episodes (roboharness_rl/rl/episode_rows.py) replayed as per-call rows
  episode_rows.py     LiteHarness run directory + proxy records -> one row per model call, LiteHarness's official verdict as reward
  grpo.py         GRPO advantages + zero-advantage row filter    <- trainer/ppo/v1/trainer_base.py
  balance.py      per-mini-batch rank balancing                  <- trainer/ppo/v1/trainer_base.py (_balance_batch)
  kl_stop.py      approx-KL early stop of the update             <- workers/engine/base.py, workers/engine_workers.py
  lora_export.py  LoRA adapter export after every step           <- trainer/ppo/v1/trainer_base.py, engine_workers.py
  model.py        response-only fused lm_head, top-p training stats, frozen reference adapter
                                                                 <- workers/engine/fsdp/transformer_impl.py,
                                                                    models/transformers/qwen3_5.py
  token_stats.py  chunked log-prob/entropy under temperature + top-p
  debug.py        opt-in per-micro-batch timing / per-step metrics <- engine, workers/engine_workers.py
Other hooks: trainer/constants_ppo.py (runtime_env), trainer/ppo/core_algos.py (token-mean of an empty mini-batch),
FSDP engine applies model.lora.dropout to a loaded adapter.
"""
