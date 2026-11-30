#!/bin/bash
set -u
source "$(dirname "$0")/env.sh"; roboharness_python_env
source "$ROBOHARNESS_ROOT/configs/defaults.sh" || exit $?
OUT=$(realpath -m "$1"); INIT=$2; ROWS=$(realpath "$3"); N=${N:-4}; STEPS=${STEPS:-1}
PROMPT_LEN=${PROMPT_LEN:-63488}; RESP_LEN=${RESP_LEN:-4096}; LR=${LR:-1.5e-5}
MAX_TOK=${MAX_TOK:-$((PROMPT_LEN + RESP_LEN))}; NUM_WORKERS=${NUM_WORKERS:-8}   # tokens per micro-batch per GPU (dynamic bsz packing); replay rebuild workers (CPU)
# This loader reads the small task/seed metadata pool, not replay images/rows.
# Avoid idle loader children surviving the trainer's early step-limit return.
DATALOADER_WORKERS=${DATALOADER_WORKERS:-0}
CKPT_DIR=${CKPT_DIR:-/tmp/roboharness-ckpt/$(basename "$OUT")}
mkdir -p "$OUT/logs"
export VLLM_NO_USAGE_STATS=1 RAY_DEDUP_LOGS=0 PYTHONPATH=$VERL_SOURCE_ROOT:$PYTHONPATH
export ROBOHARNESS_REPLAY_ROOT=$ROWS ROBOHARNESS_ROWS_PER_EPISODE=${ROWS_PER_EPISODE:-0} ROBOHARNESS_ROWS_SEED=${ROWS_SEED:-0}
export ROBOHARNESS_REPLAY_ROW_CONCURRENCY=${ROBOHARNESS_REPLAY_ROW_CONCURRENCY:-32}
log() { echo "$(date '+%F %T') [train_rl_replay] $*"; }
log "metadata loader workers $DATALOADER_WORKERS; replay workers $NUM_WORKERS"
trap '"$VERL_PY" -m ray.scripts.scripts stop --force > /dev/null 2>&1' EXIT

POOL_OUT=$("$VERL_PY" - "$ROWS" "$N" "$OUT" <<'PY'
import glob, json, os, sys
import pandas as pd
rows_dir, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
template = {"data_source": "roboharness_robotwin", "prompt": [{"role": "user", "content": "(replayed LiteHarness episode)"}],
            "ability": "robot", "reward_model": {"style": "rule", "ground_truth": ""}}
rows, skipped = [], []
min_n = int(os.environ.get("ROBOHARNESS_REPLAY_MIN_N", "4"))
counts = {d: len(glob.glob(os.path.join(d, "*.json"))) for d in sorted(glob.glob(os.path.join(rows_dir, "*__s*")))}
eligible = [c for c in counts.values() if c >= min_n]
if eligible and min(eligible) < n:
    print(f"pool: group size {n} -> {min(eligible)} (smallest eligible group)"); n = min(eligible)
drop_uniform = os.environ.get("ROBOHARNESS_REPLAY_DROP_UNIFORM", "1") != "0" and os.environ.get("ROBOHARNESS_TASK_ADV_NORM", "0") in ("", "0")
uniform, uniform_rows = [], 0
for d, c in counts.items():
    task, seed = os.path.basename(d).rsplit("__s", 1)
    if c < n:
        skipped.append(d); continue
    if drop_uniform:
        eps = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))[:n]]
        rewards = [float(e["reward"]) for e in eps]
        if max(rewards) - min(rewards) < float(os.environ.get("ROBOHARNESS_REPLAY_MIN_SPREAD", "0.05")):
            uniform.append(d); uniform_rows += sum(len(e["rows"]) for e in eps); continue
    rows.append({**template, "extra_info": {"task": task, "seed_index": int(seed), "resume": ""}})
if uniform:
    print(f"pool: excluded {len(uniform)} groups with reward spread below threshold")
if not rows:
    sys.exit(f"no (task, seed) under {rows_dir} has {n} episode files")
open(os.path.join(out, "pool_n.txt"), "w").write(str(n))
pd.DataFrame(rows).to_parquet(os.path.join(out, "replay_pool.parquet"))
open(os.path.join(out, "pool_groups.txt"), "w").write(str(len(rows)))
pd.DataFrame([{**template, "extra_info": {"task": "none", "seed_index": 1}}]).to_parquet(os.path.join(out, "val_dummy.parquet"))
succ = sum(json.load(open(f))["reward"] >= 0.5 for d in glob.glob(os.path.join(rows_dir, "*__s*")) for f in glob.glob(os.path.join(d, "*.json")))
tot = sum(len(glob.glob(os.path.join(d, "*.json"))) for d in glob.glob(os.path.join(rows_dir, "*__s*")))
print(f"pool: {len(rows)} groups x {n} episodes ({len(skipped)} initial states skipped, < {n} episodes); recorded episodes {tot}, successes {succ}")
PY
)
[ $? = 0 ] || { echo "$POOL_OUT"; exit 2; }
echo "$POOL_OUT"
NPOOL=$(echo "$POOL_OUT" | sed -n 's/^pool: \([0-9]*\) groups.*/\1/p')
N_EFF=$(echo "$POOL_OUT" | sed -n 's/^pool: group size [0-9]* -> \([0-9]*\).*/\1/p'); [ -n "$N_EFF" ] && { log "group size reduced to $N_EFF (lost episodes)"; N=$N_EFF; }
[ "${NPOOL:-0}" -ge 1 ] || { log "no groups in the pool (pool step said: $POOL_OUT)"; exit 2; }
BATCH=$NPOOL
G=${TRAIN_GPUS:-$NGPU}; [ "${G:-0}" -ge 1 ] || G=8
gcd() { local a=$1 b=$2; while [ $b -gt 0 ]; do set -- $b $(( a % b )); a=$1; b=$2; done; echo $a; }
D=$(( G / $(gcd $N $G) ))
MINI=$(( (${PPO_MINI:-4} + D - 1) / D * D ))
LORA_INIT=""; [ "$INIT" != none ] && LORA_INIT="actor_rollout_ref.model.lora_adapter_path=$INIT"
NROWS=$("$PY" - "$ROWS" <<'PY'
import glob, json, os, sys
cap = int(os.environ.get("ROBOHARNESS_ROWS_PER_EPISODE", "0") or 0)
print(sum(min(len(json.load(open(f)).get("rows", [])), cap) if cap else len(json.load(open(f)).get("rows", [])) for f in glob.glob(os.path.join(sys.argv[1], "*__s*", "*.json"))))
PY
)
log "groups $NPOOL, batch $BATCH, n $N, mini $MINI (= $((MINI * N)) rows per optimizer update; $NROWS recorded rows -> at most $(( (NROWS + MINI * N - 1) / (MINI * N) )) updates), gpus $G, prompt_length $PROMPT_LEN, response_length $RESP_LEN, init $INIT"

cd "$ROBOHARNESS_ROOT"
"$VERL_PY" -m verl.trainer.main_ppo \
  hydra.run.dir="$OUT/logs/hydra" hydra.job.chdir=False \
  algorithm.adv_estimator=roboharness_grpo algorithm.use_kl_in_reward=False \
  data.train_files="$OUT/replay_pool.parquet" data.val_files="$OUT/val_dummy.parquet" data.shuffle=False \
  data.train_batch_size=$BATCH data.max_prompt_length=$PROMPT_LEN data.max_response_length=$RESP_LEN \
  data.dataloader_num_workers=$DATALOADER_WORKERS \
  data.filter_overlong_prompts=False +data.apply_chat_template_kwargs.enable_thinking=False \
  ${MAX_PIXELS:+ +data.mm_processor_kwargs.size.longest_edge=$MAX_PIXELS +data.mm_processor_kwargs.size.shortest_edge=${MIN_PIXELS:-65536}} \
  actor_rollout_ref.model.path="$BASE_MODEL" $LORA_INIT \
  actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 actor_rollout_ref.model.lora.merge=True \
  "actor_rollout_ref.model.target_modules=[in_proj_a,o_proj,k_proj,in_proj_qkv,gate_proj,v_proj,in_proj_b,up_proj,out_proj,q_proj,down_proj,in_proj_z]" \
  "actor_rollout_ref.model.exclude_modules=.*visual.*" actor_rollout_ref.model.use_fused_kernels=True \
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=$LR \
  actor_rollout_ref.actor.ppo_mini_batch_size=$MINI actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOK \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_TOK actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$MAX_TOK \
  actor_rollout_ref.actor.ppo_epochs=1 actor_rollout_ref.actor.shuffle=${ACTOR_SHUFFLE:-True} \
  actor_rollout_ref.actor.policy_loss.loss_mode=vanilla actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.clip_ratio_c=3.0 actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF:-0.001} \
  actor_rollout_ref.actor.fsdp_config.forward_prefetch=True actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
  actor_rollout_ref.rollout.n=$N actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMP:-1.0} actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P:-1.0} \
  algorithm.rollout_correction.rollout_is=${ROLLOUT_IS:-token} algorithm.rollout_correction.rollout_is_threshold=${ROLLOUT_IS_THRESHOLD:-2.0} \
  actor_rollout_ref.rollout.prompt_length=$PROMPT_LEN actor_rollout_ref.rollout.response_length=$RESP_LEN \
  actor_rollout_ref.rollout.agent.num_workers=$NUM_WORKERS \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$ROBOHARNESS_ROOT/configs/agent_loop.yaml" \
  actor_rollout_ref.rollout.agent.default_agent_loop=roboharness_replay \
  trainer.logger=[console] trainer.project_name=roboharness trainer.experiment_name="$(basename "$OUT")" \
  trainer.n_gpus_per_node=$G trainer.nnodes=1 trainer.val_before_train=False trainer.test_freq=-1 \
  trainer.save_freq=1 trainer.max_actor_ckpt_to_keep=1 +actor_rollout_ref.actor.checkpoint.save_lora_only=True trainer.total_training_steps=$STEPS \
  +roboharness.lora_export_dir="$OUT" \
  trainer.default_local_dir="$CKPT_DIR" 2>&1 | tee "$OUT/verl.log"
rc=${PIPESTATUS[0]}
log "verl exit $rc"
grep -oE "roboharness_replay/prompt_(mismatch|too_long)[^,}]*|actor/ppo_kl[^,}]*|actor/pg_clipfrac[^,}]*|actor/entropy[^,}]*|roboharness_grpo/(rows|episodes|successes)[^,}]*" "$OUT/verl.log" | sort | uniq -c | tail -20

exit "$rc"
