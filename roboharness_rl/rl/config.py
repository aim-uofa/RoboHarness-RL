"""roboharness knobs: one table, set from the hydra block ``roboharness.*`` (e.g. ``+roboharness.train_top_p=0.95``).

They are read in every process (trainer, FSDP engine workers, agent-loop workers), so they travel the way verl ships
its own process-wide switches (VERL_FULL_DETERMINISM, ...): the driver turns the config block into environment
variables of the Ray runtime_env (``runtime_env_vars``, called from trainer/constants_ppo.get_ppo_ray_runtime_env) and
code reads them with ``knob(name)``. A variable already set in the launching shell is kept (as verl does).
"""

import os


KNOBS = {

    "train_top_p": ("ROBOHARNESS_TRAIN_TOP_P", 1.0, float,
                    "log-prob/entropy under the rollout sampling distribution (temperature + top-p nucleus); "
                    "set to the rollout top_p (0.95). 1.0 = full softmax (verl default)"),
    "resp_only_lm": ("ROBOHARNESS_RESP_ONLY_LM", 1, int,
                     "fused lm_head/log-prob/entropy only at the positions that are read back (response tokens)"),
    "mb_balance": ("ROBOHARNESS_MB_BALANCE", 0, int,
                   "balance every mini-batch's rows across dp ranks (needs actor.shuffle=False)"),
    "ref_adapter": ("ROBOHARNESS_REF_ADAPTER", "", str,
                    "frozen LoRA adapter loaded as 'ref' and used as the KL reference (instead of the base model)"),
    "kl_stop": ("ROBOHARNESS_KL_STOP", 0.0, float,
                "stop the update when the mean approx-KL of the last 3 mini-batches exceeds this (e.g. 0.03)"),

    "stall_penalty": ("ROBOHARNESS_STALL_PENALTY", 0.5, float,
                      'Reward penalty coefficient for excess read-only calls after a failed check; 0 disables it.'),
    "stall_cap": ("ROBOHARNESS_STALL_CAP", 160, int, 'Excess read-only calls at which the penalty saturates.'),
    "stall_free": ("ROBOHARNESS_STALL_FREE", 4, int, "read-only calls after a failed check that are not penalised (a look is fine)"),

    "episode_weight": ("ROBOHARNESS_EPISODE_WEIGHT", "episode", str, 'episode: equal weight per episode; token: plain token mean over all rows.'),
    "group_mean": ("ROBOHARNESS_GROUP_MEAN", "episode", str, 'episode: baseline over episodes; row: baseline over rows.'),
    "invalid_penalty": ("ROBOHARNESS_INVALID_PENALTY", 0.05, float, "a row whose tool call LiteHarness refused (unknown tool) or whose "
                        "tool name was junk loses invalid_penalty x SUCCESS_REWARD of advantage (GiGPO's invalid-action "
                        "penalty, coef 0.1 of the success reward there); 0 = off"),
    "invalid_cap": ("ROBOHARNESS_INVALID_CAP", 0.5, float, "per-episode ceiling of the summed invalid-call penalty, in units of "
                    "the success reward (0.5 = at most 10 penalised rows at 0.05)"),
    "task_adv_norm": ("ROBOHARNESS_TASK_ADV_NORM", 0, int, "episode advantages rescaled per task to the batch-wide spread "
                      "(roboharness_rl/rl/grpo.py task_scales; AgentRL arXiv 2510.04206 task-level advantage normalisation)"),
    "lora_export_dir": ("ROBOHARNESS_LORA_EXPORT_DIR", "", str, "dir: the LoRA adapter after every step (lora_step<N>)"),

    "dump_adv": ("ROBOHARNESS_DUMP_ADV", "", str, "dir: advantages per row before/after the zero-advantage filter"),
    "mb_metrics": ("ROBOHARNESS_MB_METRICS", "", str, "dir: per optimizer step metrics of every rank"),
    "mb_timing": ("ROBOHARNESS_MB_TIMING", "", str, "dir: per micro-batch wall time and tokens of every rank"),
    "dump_grad": ("ROBOHARNESS_DUMP_GRAD", "", str, 'Directory for flattened rank-zero gradients before each optimizer step.'),
}


def knob(name):
    var, default, typ, _ = KNOBS[name]
    value = os.environ.get(var)
    if value in (None, ""):
        return default
    if typ is int and value.lower() in ("true", "false"):
        return int(value.lower() == "true")
    return typ(value)


def runtime_env_vars(config) -> dict:
    """Environment variables for the Ray runtime_env from the hydra block ``roboharness``; unknown keys are an error."""

    env = {var: os.environ[var] for var, _, _, _ in KNOBS.values() if os.environ.get(var) not in (None, "")}
    block = config.get("roboharness") if config is not None and hasattr(config, "get") else None
    if not block:
        return env
    unknown = set(block) - set(KNOBS)
    if unknown:
        raise ValueError(f"unknown roboharness config keys {sorted(unknown)}; known: {sorted(KNOBS)}")
    env.update({KNOBS[k][0]: str(v) for k, v in block.items() if v is not None and os.environ.get(KNOBS[k][0]) is None})
    return env
