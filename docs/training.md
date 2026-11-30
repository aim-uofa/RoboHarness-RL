# Reinforcement learning

Defaults follow `configs/defaults.sh` (Table A7–A8, Appendix D.4). Start from the corresponding SFT
checkpoint (`MODEL0`); a compatible rank-16, alpha-32 zero-delta LoRA adapter is initialized automatically
by `roboharness_rl.rl.init_lora_zero` unless `ADAPTER0` is specified.
The vision encoder is frozen. Teacher collection and SFT training are outside this release.

```bash
mkdir -p runs
python -m roboharness_rl.eval.make_jobs --split rl > runs/train_pool.txt
OUT=runs/rl/paper POOL=runs/train_pool.txt MODEL0=/path/to/sft-model bash scripts/train_rl.sh
```

For LIBERO use `--split rl --libero 11-49` and `LITEHARNESS_ENV=libero`.
The scheduler selects 12 pairs and creates 8 rollout jobs per pair. Supply one copy per pair in the
input pool. A `# ordered` header preserves an explicitly chosen pool order; otherwise tasks are interleaved.
Round-specific pool files and scheduler state make interrupted rounds reproducible.

The shared defaults set 25 rounds, 512 rows/update, LR 3e-5 (LIBERO 5e-5 from round 16), and the
paper's penalties and budgets. `PPO_MINI` counts prompts in verl; multiplied by N=8, 64 means 512 rows.
Stage pruning (RoboTwin round 15 / LIBERO round 12), solved-task deferral, and LIBERO weighted sampling (8 Goal/Long + 4 Spatial/Object from round 12) are implemented in `roboharness_rl/rl/paper_schedule.py`.
A round with no informative complete group stops explicitly rather than training on discarded data.

Training rollouts use temperature 1.0 without top-p or top-k truncation. `SAMPLING` is an explicit
override; clear evaluation-specific overrides before starting a training shell.
Replay conversion requires completed plan/status/result records, a boolean official verdict,
no auxiliary failures and a non-empty agent trace for every episode. When `evaluation.json`
is present, its status must be `valid`. Missing or extra planned episodes, missing proxy records, and invalid evidence stop
conversion before optimization. Token reconstruction is checked separately during replay.

Set GPU layout with `NGROUPS`, `SLOTS_PER_GPU`, `VLLM_GPUS`, `PERC_GPU`, `NSIM`, and `TRAIN_GPUS`.
`VERL_SOURCE_ROOT` optionally points to an existing compatible patched verl checkout.
`DATALOADER_WORKERS` defaults to 0: the trainer reads its small task/state metadata pool
in-process. This is separate from `NUM_WORKERS`, which controls parallel replay reconstruction.
`EVAL_EVERY` and `EVAL_POOL` enable monitoring. For clean evaluation also set
`EVAL_TASK_CONFIG=demo_clean` and `EVAL_EPISODE_NAMES` with unseen instructions.

Optional LIBERO render checks require `STEP_RENDER_CHECK=1` and `RENDER_CHECK_SCRIPT`; the script
must emit `card N: PASS`. Machine-specific checks are otherwise disabled.

Runtime data contains local paths and model interactions. Keep runs, logs, replay rows, adapters,
model checkpoints and shell resume state outside any source export. Resume only your own trusted runs.
