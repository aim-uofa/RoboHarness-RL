# Evaluation

Paper protocol: RoboTwin has 50 tasks, five clean and five randomized states per task (250 per condition).
LIBERO-Pro has 80 task cells and ten states per cell (800 episodes). The reported model is round 25.

```bash
mkdir -p runs
python -m roboharness_rl.eval.make_jobs --split published_eval > runs/randomized_jobs.txt
MODEL=/path/to/merged-model bash scripts/evaluate.sh runs/randomized_jobs.txt randomized
python -m roboharness_rl.eval.make_jobs --split clean_eval > runs/clean_jobs.txt
TASK_CONFIG=demo_clean MODEL=/path/to/merged-model bash scripts/evaluate.sh runs/clean_jobs.txt clean
python -m roboharness_rl.eval.make_jobs --split clean_eval --libero 1-10 > runs/libero_jobs.txt
LITEHARNESS_ENV=libero MODEL=/path/to/libero-model bash scripts/evaluate.sh runs/libero_jobs.txt libero
```

Clean evaluation uses the unseen instructions in `configs/clean_episode_names.json` by default (override via `LITEHARNESS_EPISODE_NAMES`).
For RoboTwin, set `LITEHARNESS_QUALIFICATION_DIR` to a directory containing
`<collection>/seed-manifests/<task>.json`. Versioned qualification records must match
the task, seed, scene configuration and simulator revision, with a valid manifest hash
and successful per-seed reset/oracle evidence. A randomized-scene record cannot qualify
a clean-scene run. Supported historical records are checked in their original form;
unknown versioned formats are rejected.
Both rollout and evaluation use the model-call budgets in Table A8: RoboTwin 80 by default with
11 task-specific exceptions, LIBERO 200. Both use an 80-action limit and at most 24 images.
Evaluation sampling is temperature 0.7, top-p 0.8, top-k 20; thinking is disabled.

Results are in `runs/liteharness/<name>/SUMMARY.txt`. All planned episodes remain in the
success-rate denominator. Only completed episodes with valid completion records count as admitted results.
Missing, unfinished or invalid runs keep the batch incomplete and its success rate withheld. For repeated runs of a task/state,
the summary uses the newest runs matching the requested number of copies.
Preserve effective settings with the recorded plan and results. Runtime workspaces, images and model responses are local
artifacts and are excluded from the source release.
## Evidence admission

The batch summary reads `plan.json`, `status.json` and `result.json` as JSON objects.
Both status and result must be completed, with matching boolean official verdicts, a non-empty
result run ID (matching status when present), no auxiliary failures and a non-empty
`agent-events.jsonl`. If `evaluation.json` exists, its status must be `valid`.
It reports a success rate only when all planned episodes pass. Partial and invalid batches
show counts with the rate withheld.
Auxiliary failures require review. This check is read-only and does not repair legacy runs.


Every finished episode writes a lightweight `evaluation.json` with `schema`, `run_id`,
`status` (`valid` or `invalid`), `reasons`, `official_success`, `state` and `termination`.
The evaluator checks completion records without artifact hashing, read-only sealing or
leaderboard archives. Synthetic quickstart episodes have `official_success: null` and can
pass runtime evaluation; they are excluded from benchmark summaries and RL admission,
which require an official boolean verdict. Provider request/response artifacts and the
`agent-events.jsonl` recording format remain unchanged.

Launch preflight checks provider configuration and reachability with one small text request.
It does not run a vision qualification suite. Resource profiles still select local GPU slots;
concurrency is managed by the calling training or evaluation script. Each episode gets a
private scratch directory that its supervisor removes after evaluation. RoboTwin can reuse
an admitted seed manifest or qualify an explicit task with a sequential expert scan.
