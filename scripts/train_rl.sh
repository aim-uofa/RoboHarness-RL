#!/bin/bash
set -uo pipefail
if [ "${1:-}" = --help ]; then
  echo "Usage: OUT=... POOL=... MODEL0=... [ADAPTER0=...] bash scripts/train_rl.sh"
  exit 0
fi
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
source "$R/scripts/internal/env.sh"                                                # paths: .env of this machine, else defaults
source "$ROBOHARNESS_ROOT/configs/defaults.sh" || exit $?
export MERGE_PY=$VERL_PY PY=$VERL_PY                                        # merge and row building run in the training environment
[[ $VERL_PY == */* ]] && export VLLM=$(dirname "$VERL_PY")/vllm           # and so does vLLM
OUT=$(realpath -m ${OUT:?}); POOL=${POOL:?}; MODEL0=$(realpath ${MODEL0:?}); N=${N:-8}; STEPS=${STEPS:-6}; NGROUPS=${NGROUPS:-8}; SLOTS_PER_GPU=${SLOTS_PER_GPU:-12}
mkdir -p $OUT; CUR=$MODEL0; START_STEP=1
if [ -n "${ADAPTER0:-}" ]; then
  ADAPTER=$(realpath "$ADAPTER0")
elif [ -f "$OUT/lora_zero/adapter_config.json" ]; then
  ADAPTER="$OUT/lora_zero"
else
  PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m roboharness_rl.rl.init_lora_zero --base "$MODEL0" --out "$OUT/lora_zero" || exit 2
  ADAPTER="$OUT/lora_zero"
fi
[ -f $OUT/state ] && source $OUT/state
log() { echo "$(date -u '+%F %T') [rl_online] $*" | tee -a $OUT/loop.log; }
if grep -q '^place_a2b_' "$POOL" && [ -z "${LITEHARNESS_EPISODE_NAMES:-}" ]; then
  if [ -f "$ROBOHARNESS_ROOT/configs/train_episode_names.json" ]; then
    export LITEHARNESS_EPISODE_NAMES="$ROBOHARNESS_ROOT/configs/train_episode_names.json"
  else
    echo "Set LITEHARNESS_EPISODE_NAMES for seed-named RoboTwin tasks" >&2; exit 2
  fi
fi
export ROBOHARNESS_STALL_PENALTY=${ROBOHARNESS_STALL_PENALTY:-0} ROBOHARNESS_STALL_CAP=${ROBOHARNESS_STALL_CAP:-160} ROBOHARNESS_STALL_FREE=${ROBOHARNESS_STALL_FREE:-4}   # reward shaping (episode_rows.verdict)
SAMPLE_TEMP=${SAMPLE_TEMP:-1.0}; export SAMPLING=${SAMPLING:-temperature=$SAMPLE_TEMP,top_p=1.0,top_k=-1}
export ROLLOUT_TEMP=$SAMPLE_TEMP ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-1.0} ROLLOUT_IS=${ROLLOUT_IS:-token} ROLLOUT_IS_THRESHOLD=${ROLLOUT_IS_THRESHOLD:-2.0}
export ROBOHARNESS_EPISODE_WEIGHT=${ROBOHARNESS_EPISODE_WEIGHT:-episode} PPO_MINI=${PPO_MINI:-128} LR=${LR:-1.5e-5}
export LITEHARNESS_ENV=${LITEHARNESS_ENV:-robotwin}
if [ "$LITEHARNESS_ENV" = libero ]; then
  export LITEHARNESS_CONTEXT_PROFILE=${LITEHARNESS_CONTEXT_PROFILE:-student_libero_v1}; PROMPT_LEN=${PROMPT_LEN:-53248}
  BAD=$(awk '!/^#/ && NF >= 2 && $2 >= 1 && $2 <= 10' $POOL | head -3)
  [ -z "$BAD" ] || { echo "LIBERO pool $POOL holds evaluation states 1-10: $BAD" >&2; exit 2; }
else
  export LITEHARNESS_CONTEXT_PROFILE=${LITEHARNESS_CONTEXT_PROFILE:-student_v2}; PROMPT_LEN=${PROMPT_LEN:-45056}
fi
"$PY" -m roboharness_rl.rl.write_config $OUT rl pool="$(realpath -m $POOL)" model0="$MODEL0" adapter0="$ADAPTER" n="$N" steps="$STEPS" \
  start_step="${START_STEP:-1}" calls_per_turn="${CALLS_PER_TURN:-20}" reasks_per_turn="${REASKS_PER_TURN:-0}" budget="${BUDGET:-200}" groups="$NGROUPS" slots_per_gpu="$SLOTS_PER_GPU" \
  environment="${LITEHARNESS_ENV:-robotwin}" task_config="${TASK_CONFIG:-demo_clean}" context_profile="${LITEHARNESS_CONTEXT_PROFILE:-student_v2}" \
  vllm_gpus="${VLLM_GPUS:-}" episode_names="${LITEHARNESS_EPISODE_NAMES:-}" stall_penalty="$ROBOHARNESS_STALL_PENALTY" stall_cap="$ROBOHARNESS_STALL_CAP" stall_free="$ROBOHARNESS_STALL_FREE" \
  sampling="$SAMPLING" rollout_is="$ROLLOUT_IS" rollout_is_threshold="$ROLLOUT_IS_THRESHOLD" episode_weight="$ROBOHARNESS_EPISODE_WEIGHT" group_mean="${ROBOHARNESS_GROUP_MEAN:-episode}" task_budgets="${LITEHARNESS_TASK_BUDGETS:-}" ppo_mini="$PPO_MINI" lr="$LR" \
  pool_rotate="${POOL_ROTATE:-0}" kl_stop="${ROBOHARNESS_KL_STOP:-0}" entropy_min="${ENTROPY_MIN:-}" eval_every="${EVAL_EVERY:-0}" eval_pool="${EVAL_POOL:-}" eval_budget="${EVAL_BUDGET:-200}" eval_task_config="${EVAL_TASK_CONFIG:-demo_randomized}" mps="${MPS:-0}" || true
[ -f $OUT/curve.csv ] || echo "step,episodes,successes,rows,rows_in_loss,ppo_kl,entropy,probs_diff_mean,pg_loss,prompt_len_mean,sample_s,rows_s,train_s,merge_s,groups,signal_groups,stall_eps,error_calls,rows_per_ep,is_weight_mean,watchdog_kills" > $OUT/curve.csv
log "start: steps $START_STEP..$STEPS, pool $POOL ($(grep -vc '^#' $POOL) episodes), N $N, base $MODEL0, policy $CUR, adapter $ADAPTER"
for k in $(seq $START_STEP $STEPS); do
  NAME=$(basename $OUT)_s$k; T0=$(date +%s); SINCE=$(date -u +%Y%m%dT%H%M%SZ)
  STEP_POOL=$POOL
  if [ "${PAPER_SCHEDULE:-1}" = 1 ]; then
    STEP_POOL=$OUT/pool_s$k.txt
    PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m roboharness_rl.rl.paper_schedule --pool "$POOL" --out "$OUT" --round "$k" --benchmark "$LITEHARNESS_ENV" --pairs "$POOL_ROTATE" --group-size "$N" || exit 2
  elif [ "${POOL_ROTATE:-0}" -gt 0 ]; then
    STEP_POOL=$OUT/pool_s$k.txt
    $PY - $POOL $STEP_POOL $k $POOL_ROTATE $N <<'PY'
import collections, sys
pool, out, k, g, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
by_task = collections.OrderedDict()
for line in open(pool):
    parts = line.split()
    if not parts or parts[0].startswith("#"): continue
    by_task.setdefault(parts[0], [])
    if parts[1] not in by_task[parts[0]]: by_task[parts[0]].append(parts[1])
order = []   # task-interleaved: every task's first seed, then every task's second seed, ...
for i in range(max(len(v) for v in by_task.values())):
    for task, seeds in by_task.items():
        if i < len(seeds): order.append((task, seeds[i]))
if open(pool).readline().strip() == "# ordered":   # the file is already in rotation order: keep it
    order = [tuple(l.split()[:2]) for l in open(pool) if l.strip() and not l.startswith("#")]
start = (k - 1) * g % len(order)
chosen = [order[(start + j) % len(order)] for j in range(g)]
with open(out, "w") as f:
    for task, seed in chosen:
        for r in range(n): f.write(f"{task} {seed} {task.replace('/', '_t')}__s{seed}__r{r}\n")   # LIBERO "<suite>/<id>": no / in a tag
print(f"pool slice for step {k}: groups {start}..{start + g - 1} of {len(order)} -> {len(chosen) * n} episodes, {len(set(t for t, _ in chosen))} tasks")
PY
  fi
  for d in $OUT/sample_s$k $OUT/rows_s$k $OUT/train_s$k $OUT/merged_s$k $OUT/eval_s$k; do
    [ -e "$d" ] && { mv "$d" "$OUT/aborted_$(basename $d)_$(date -u +%H%M%S)"; log "step $k: moved leftover $(basename $d) of an interrupted attempt aside"; }
  done
  [ -f $OUT/go.env ] && { set -a; . $OUT/go.env; set +a; }
  if [ "$LITEHARNESS_ENV" = libero ] && [ "$k" -ge 16 ]; then export LR=$LIBERO_LATE_LR; fi
  if [ "$LITEHARNESS_ENV" = libero ] && [ "${STEP_RENDER_CHECK:-0}" != 0 ]; then
    for try in 1 2 3; do
      CARDS="$(seq -s' ' 0 $(( ${NSIM:-6} - 1 )))" TRIES=${CHECK_TRIES:-1} LANE_TIMEOUT=${CHECK_LANE_TIMEOUT:-120} bash "${RENDER_CHECK_SCRIPT:?set RENDER_CHECK_SCRIPT when STEP_RENDER_CHECK=1}" > $OUT/render_check_s${k}_try$try.log 2>&1
      GOOD=$(grep -oE '^card [0-9]+: PASS' $OUT/render_check_s${k}_try$try.log | awk '{print $2}' | tr -d : | sort -un | paste -sd' ')
      NGOOD=$(echo $GOOD | wc -w)
      [ "$NGOOD" -ge "${MIN_SIM_CARDS:-4}" ] && break
      log "step $k: render check try $try: only $NGOOD cards pass ($GOOD); $(grep -oE 'card [0-9]+: FAIL[^;]*' $OUT/render_check_s${k}_try$try.log | tail -1 | cut -c1-160)"
      [ $try = 3 ] && { log "step $k: fewer than ${MIN_SIM_CARDS:-4} usable simulation cards after 3 rounds, stopping before sampling"; exit 4; }
      sleep 600
    done
    export SIM_CARDS="$GOOD"; log "step $k: render check passed on cards [$SIM_CARDS] ($NGOOD of ${NSIM:-6}); $(grep -oE 'card [0-9]+: FAIL' $OUT/render_check_s${k}_try$try.log | sort -u | paste -sd' ' || true)"
  fi
  log "step $k: sampling with $CUR ($(grep -vc '^#' $STEP_POOL) episodes from $STEP_POOL)"
  MODEL=$CUR LITEHARNESS_OUT=$OUT/sample_s$k LITEHARNESS_CONTEXT_PROFILE=${LITEHARNESS_CONTEXT_PROFILE:-student_v2} TASK_CONFIG=${TASK_CONFIG:-demo_clean} LITEHARNESS_ENV=${LITEHARNESS_ENV:-robotwin} \
    NGROUPS=$NGROUPS SLOTS_PER_GPU=$SLOTS_PER_GPU CALLS_PER_TURN=${CALLS_PER_TURN:-20} REASKS_PER_TURN=${REASKS_PER_TURN:-0} BUDGET=${BUDGET:-200} \
    bash scripts/internal/groups.sh eval $STEP_POOL $NAME > $OUT/sample_s$k.log 2>&1 || { log "rollout failed"; exit 2; }
  T1=$(date +%s)
  ROOTS=$(for g in $(seq 0 $((NGROUPS-1))); do printf "%s," $OUT/sample_s$k/workspaces/g$g/$LITEHARNESS_RUNS_SUBDIR; done | sed 's/,$//')
  "$PY" -m roboharness_rl.rl.build_replay_rows $STEP_POOL --runs $ROOTS --since $SINCE --record $OUT/sample_s$k/rec --out $OUT/rows_s$k --all-runs > $OUT/rows_s$k.log 2>&1 || { log "row conversion failed"; exit 2; }
  grep -E "^episodes|^checks" $OUT/rows_s$k.log | tee -a $OUT/loop.log
  T2=$(date +%s)
  BASE_MODEL=$MODEL0 N=$N STEPS=1 PROMPT_LEN=$PROMPT_LEN RESP_LEN=4096 MAX_PIXELS=81920 MAX_TOK=${MAX_TOK:-81920} NUM_WORKERS=${NUM_WORKERS:-32} CKPT_DIR=/dev/shm/roboharness_ckpt/$NAME \
    bash scripts/internal/train_rl_replay.sh $OUT/train_s$k $ADAPTER $OUT/rows_s$k > $OUT/train_s$k.log 2>&1
  rc=$?; T3=$(date +%s); rm -rf /dev/shm/roboharness_ckpt/$NAME
  [ "$rc" = 0 ] || { log "training failed with exit $rc"; exit "$rc"; }
  [ -f $OUT/train_s$k/lora_step1/adapter_config.json ] || { log "step $k: verl rc=$rc, no adapter exported; see $OUT/train_s$k.log"; exit 3; }
  ADAPTER=$OUT/train_s$k/lora_step1
  CUDA_VISIBLE_DEVICES=${MERGE_GPU:-0} PYTHONPATH=$R $MERGE_PY -m roboharness_rl.rl.merge_lora --base $MODEL0 --adapter $ADAPTER --out $OUT/merged_s$k > $OUT/merge_s$k.log 2>&1 \
    || { log "step $k: merge failed; see $OUT/merge_s$k.log"; exit 4; }
  case "$CUR" in "$OUT"/merged_s[0-9]*) [ "$CUR" != "$MODEL0" ] && rm -rf -- "$CUR" ;; esac
  CUR=$OUT/merged_s$k; T4=$(date +%s)
  echo "CUR=$CUR; ADAPTER=$ADAPTER; START_STEP=$((k+1))" > $OUT/state
  $PY - $OUT $k $((T1-T0)) $((T2-T1)) $((T3-T2)) $((T4-T3)) <<'PY'
import re, sys
out, k, ts, tr, tt, tm = sys.argv[1], sys.argv[2], *sys.argv[3:7]
log = open(f"{out}/train_s{k}/verl.log").read()
m = re.search(r"step:1 - (.*)", log); metrics = {}
if m:
    for kv in m.group(1).split(" - "):
        if ":" in kv:
            key, _, val = kv.partition(":")
            try: metrics[key] = float(val)
            except ValueError: pass
rows = open(f"{out}/rows_s{k}.log").read()
ep = re.search(r"episodes (\d+)/\d+ \(successes (\d+)\), rows (\d+)", rows)
g = lambda key: metrics.get(key, float("nan"))
import collections, glob, json
groups = collections.defaultdict(list); err = 0; n_rows = []
for m in re.finditer(r"^(\S+) (\d+) reward (-?[0-9.]+) rows (\d+) .*?'rejected': (\d+), 'error_calls': (\d+)", rows, re.M):
    task, seed, rew, nr, rej, ec = m.groups(); rew = float(rew)
    groups[(task, seed)].append(rew); err += int(rej) + int(ec); n_rows.append(int(nr))
stall = sum(1 for f in glob.glob(f"{out}/rows_s{k}/*__s*/*.json") if float(json.load(open(f)).get("reward", 0)) < 0)
signal = sum(1 for v in groups.values() if len(set(v)) > 1)
kills = sum(open(f).read().count("WATCHDOG_KILLED") for f in glob.glob(f"{out}/sample_s{k}/g*/*.killed*.log"))
line = [k, ep.group(1) if ep else "", ep.group(2) if ep else "", ep.group(3) if ep else "", g("roboharness_grpo/rows_in_loss"), g("actor/ppo_kl"), g("actor/entropy"),
        g("training/rollout_probs_diff_mean"), g("actor/pg_loss"), g("prompt_length/mean"), ts, tr, tt, tm,
        len(groups), signal, stall, err, round(sum(n_rows) / max(len(n_rows), 1), 1),
        g("rollout_corr/rollout_is_mean"), kills]
open(f"{out}/curve.csv", "a").write(",".join(str(x) for x in line) + "\n")
print("curve:", ",".join(str(x) for x in line))
PY
  log "step $k done: sample $((T1-T0))s rows $((T2-T1))s train $((T3-T2))s merge $((T4-T3))s; next policy $CUR"
  ENT=$(tail -1 $OUT/curve.csv | cut -d, -f7)
  if [ -n "${ENTROPY_MIN:-}" ] && $PY -c "import sys; sys.exit(0 if float('$ENT') < float('$ENTROPY_MIN') else 1)" 2>/dev/null; then
    log "step $k: entropy $ENT < ENTROPY_MIN $ENTROPY_MIN: stopping for a human"; exit 5
  fi
  PREV_ENT=$(tail -2 $OUT/curve.csv | head -1 | cut -d, -f7)
  if [ -n "${ENTROPY_DROP_MAX:-}" ] && [ "$(grep -c . $OUT/curve.csv)" -ge 3 ] && $PY -c "import sys; sys.exit(0 if float('$PREV_ENT') - float('$ENT') > float('$ENTROPY_DROP_MAX') else 1)" 2>/dev/null; then
    log "step $k: entropy fell $PREV_ENT -> $ENT, more than ENTROPY_DROP_MAX $ENTROPY_DROP_MAX in one step: stopping for a human"; exit 5
  fi
  if [ "${EVAL_EVERY:-0}" -gt 0 ] && [ -n "${EVAL_POOL:-}" ] && [ $((k % EVAL_EVERY)) -eq 0 ]; then
    T5=$(date +%s); log "step $k: evaluating $CUR on $EVAL_POOL"
    SAMPLING= MODEL=$CUR LITEHARNESS_OUT=$OUT/eval_s$k LITEHARNESS_CONTEXT_PROFILE=${LITEHARNESS_CONTEXT_PROFILE:-student_v2} TASK_CONFIG=${EVAL_TASK_CONFIG:-demo_randomized} LITEHARNESS_ENV=${LITEHARNESS_ENV:-robotwin} \
      NGROUPS=$NGROUPS SLOTS_PER_GPU=$SLOTS_PER_GPU CALLS_PER_TURN=${CALLS_PER_TURN:-20} REASKS_PER_TURN=0 BUDGET=${EVAL_BUDGET:-200} LITEHARNESS_EPISODE_NAMES=${EVAL_EPISODE_NAMES:-} \
      bash scripts/internal/groups.sh eval $EVAL_POOL $(basename $OUT)_eval_s$k > $OUT/eval_s$k.log 2>&1
    EV=$(grep -m1 "^success" $OUT/eval_s$k/SUMMARY.txt 2>/dev/null)
    log "step $k eval: ${EV:-no summary} ($(( $(date +%s) - T5 )) s)"; echo "$k,${EV:-}" >> $OUT/eval.csv
  fi
  if [ -f $OUT/STOP_AFTER_STEP ]; then rm -f $OUT/STOP_AFTER_STEP; log "STOP_AFTER_STEP seen: ending after step $k"; exit 0; fi
done
log "RL_ONLINE_DONE"
