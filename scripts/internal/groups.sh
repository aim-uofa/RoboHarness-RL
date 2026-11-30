#!/bin/bash
set -u
MODE=${1:?eval}; JOBS=${2:?jobs file}; NAME=${3:?name}
[ "$MODE" = eval ] || { echo "Only eval (including RL rollout) is supported" >&2; exit 2; }
source "$(dirname "$0")/env.sh"
source "$ROBOHARNESS_ROOT/configs/defaults.sh" || exit $?
roboharness_python_env
serve_student() {
  export CUDA_VISIBLE_DEVICES=${2:-1} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VLLM_NO_USAGE_STATS=1
  export VLLM_USE_FLASHINFER_SAMPLER=0
  export VLLM_CACHE_ROOT=/tmp/roboharness-vllm-g${2:-1} TORCHINDUCTOR_CACHE_DIR=/tmp/roboharness-inductor-g${2:-1}
  exec "$VLLM" serve "$1" --served-model-name roboharness --host 127.0.0.1 --port ${3:-8063} \
    --gpu-memory-utilization ${GPU_UTIL:-0.85} --max-model-len ${MAX_LEN:-65536} --max-num-seqs ${MAX_SEQS:-32} --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser ${TOOL_PARSER:-qwen3_xml} \
    --limit-mm-per-prompt "{\"image\":${IMG_LIMIT:-24}}" --default-chat-template-kwargs '{"enable_thinking":false}' \
    ${MM_KWARGS:+--mm-processor-kwargs "$MM_KWARGS"} ${EXTRA_VLLM_ARGS:-}
}
export -f serve_student

create_workspace() (
  set -euo pipefail
  WS=$(realpath -m "${1:?workspace directory}")
  mkdir -p "$WS" || exit $?
  if [ "${LITEHARNESS_ENV:-robotwin}" = robotwin ]; then
    : "${LITEHARNESS_QUALIFICATION_DIR:?set LITEHARNESS_QUALIFICATION_DIR to qualified LiteHarness manifests}"
    [ -d "$LITEHARNESS_QUALIFICATION_DIR" ] || { echo "Qualification directory missing" >&2; exit 2; }
    Q=$WS/$LITEHARNESS_QUALIFICATION_SUBDIR
    mkdir -p "$Q" || exit $?
    cp -R "$LITEHARNESS_QUALIFICATION_DIR/." "$Q/" || exit $?
  fi
  printf '%s\n' "$WS"
)

H=$ROBOHARNESS_ROOT/scripts/internal; OUT=$(realpath -m "${LITEHARNESS_OUT:-$ROBOHARNESS_ROOT/runs/liteharness/$NAME}"); mkdir -p "$OUT/streams"   # LITEHARNESS_OUT: the RL loop's sample_s<k>
log() { echo "$(date -u '+%F %T') [$NAME] $*" | tee -a "$OUT/groups.log"; }
[ -f "$LITEHARNESS_ROOT/$LITEHARNESS_ENTRYPOINT" ] || { echo "Packaged LiteHarness runtime is missing" >&2; exit 2; }
if [ "${LITEHARNESS_ENV:-robotwin}" = robotwin ]; then
  [ -d "${LITEHARNESS_QUALIFICATION_DIR:-}" ] || { echo "Set LITEHARNESS_QUALIFICATION_DIR before launching RoboTwin" >&2; exit 2; }
fi
VP=; PP=; BPS=(); MPS_ON=0
cleanup() {
  for b in "${BPS[@]}"; do kill "$b" 2>/dev/null; done
  [ -n "$PP" ] && kill "$PP" 2>/dev/null
  for v in $VP; do [ "$v" = 0 ] && continue; kids=$(ps -o pid= --ppid "$v" 2>/dev/null); kill "$v" 2>/dev/null; sleep 15; kill -9 "$v" $kids 2>/dev/null; done
  if [ "${KEEP_PERCEPTION:-0}" = 1 ]; then log "perception services kept running (KEEP_PERCEPTION=1)"
  else for p in $(ps -eo pid,args -ww | awk '/[m]odel_services\.grounding_grasp/ {print $1}'); do kill "$p" 2>/dev/null; done; fi
  [ "${MPS_ON:-0}" = 1 ] && { echo quit | nvidia-cuda-mps-control; log "MPS daemon stopped"; }
  sleep 3; log "cleanup done; GPU memory: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
}
trap cleanup EXIT
fail() { log "FAILED: $*"; echo EVAL_DONE; exit 1; }
if [ "$MODE" = eval ]; then
  [ -f "${MODEL:?merged student model dir}/config.json" ] || fail "no model at $MODEL"
  _vg=${VLLM_GPUS:-}; VGS=(${_vg//,/ }); [ ${#VGS[@]} -gt 0 ] || VGS=(${VLLM_GPU:-$(( NGPU - 1 ))}); VG=${VGS[0]}   # VLLM_GPUS unset = one server (set -u)
  LOW=$(printf '%s\n' "${VGS[@]}" | sort -n | head -1)
  PERC_GPU=${PERC_GPU:-$(( LOW - 1 ))}; NSIM=${NSIM:-$PERC_GPU}   # small boxes: set PERC_GPU/NSIM/VLLM_GPUS by hand
  export LITEHARNESS_PROFILE=${LITEHARNESS_PROFILE:-qwen9b_proxy_v1} LITEHARNESS_CONTEXT_PROFILE=${LITEHARNESS_CONTEXT_PROFILE:-$([ "${LITEHARNESS_ENV:-robotwin}" = libero ] && echo student_libero_v1 || echo student_v2)} \
         LITEHARNESS_BUDGET_MAX_MODEL_CALLS=${BUDGET:-60} TASK_CONFIG=${TASK_CONFIG:-demo_randomized} \
         LITEHARNESS_MAX_MODEL_CALLS_PER_OBSERVATION=${CALLS_PER_TURN:-20} LITEHARNESS_MAX_REASKS_PER_OBSERVATION=${REASKS_PER_TURN:-0} \
         DEEPSEEK_BASE_URL=http://127.0.0.1:8070/v1 DEEPSEEK_LOW_API_KEY=student ROBOHARNESS_STUDENT_MODEL_ID=roboharness   # the proxy profile's env
fi
NG_=${NGROUPS:-8}; ENV_=${LITEHARNESS_ENV:-robotwin}; export LITEHARNESS_ENV=$ENV_
[ "$NSIM" -ge 1 ] || fail "no GPU left for simulation (configure at least one simulation GPU)"
if [ "$ENV_" = robotwin ]; then
  "$ROBOTWIN_PY" -c "import h5py" 2>/dev/null || { log "installing h5py into $ROBOTWIN_PY"; "$ROBOTWIN_PY" -m pip install -q h5py || fail "pip install h5py failed"; }
fi
if [ "$ENV_" = libero ]; then
  LP=$(sed -n 's/^LIBERO_PRO_PYTHON=//p' "$LITEHARNESS_ROOT/.env" 2>/dev/null | tail -1); LP=${LIBERO_PRO_PYTHON:-${LP:-}}
  [ -x "$LP" ] || fail "no LIBERO python at $LP (install the LIBERO python environment on this node first)"
fi
if [ -n "${HOSTS_DIR:-}" ]; then export LITEHARNESS_HOSTS_DIR=$(realpath "$HOSTS_DIR"); HOSTS=$LITEHARNESS_HOSTS_DIR/single-gpu.yaml; log "host profile from $HOSTS"; else HOSTS=$LITEHARNESS_ROOT/$LITEHARNESS_HOSTS_RELATIVE; fi
HC=$(grep -c "^  $ENV_-gpu[0-9]*:" "$HOSTS"); [ "$HC" -ge 1 ] || fail "no $ENV_ slots in $HOSTS"
[ "$NSIM" -le "$HC" ] || { log "$ENV_ slots exist for cards 0-$((HC-1)) only: $NSIM -> $HC simulation cards"; NSIM=$HC; }
export RUN_SET=$NAME RUN_STREAMS=$OUT/streams
export LITEHARNESS_EXECUTION_CAPTURE=${LITEHARNESS_EXECUTION_CAPTURE:-0}
export OMP_NUM_THREADS=${SIM_THREADS:-4} MKL_NUM_THREADS=${SIM_THREADS:-4} OPENBLAS_NUM_THREADS=${SIM_THREADS:-4}
SPG=${SLOTS_PER_GPU:-8}; SPGS=${SLOTS_PER_GPU_SHARED:-$SPG}; ALL=()
_shared() { [ "$MODE" = eval ] && printf '%s\n' "${VGS[@]}" | grep -qx "$1"; }
for g in ${SIM_CARDS:-$(seq 0 $((NSIM-1)))}; do i=0; lim=$SPG; _shared $g && lim=$SPGS; for k in "" b c d e f g h i j k l; do [ $i -ge "$lim" ] && break
  grep -q "^  $ENV_-gpu$g$k:" "$HOSTS" || { log "slot $ENV_-gpu$g$k is not in $HOSTS: skipped"; continue; }
  ALL+=("$ENV_-gpu$g$k"); i=$((i+1)); done; done
declare -a GS; for j in "${!ALL[@]}"; do g=$((j % NG_)); GS[$g]="${GS[$g]:-} ${ALL[$j]}"; done
TM=${LITEHARNESS_TASK_MINUTES:-$ROBOHARNESS_ROOT/runs/liteharness/task_minutes.json}
grep -v "^#" "$JOBS" | grep . > "$OUT/jobs_ordered.txt"
if [ -f "$TM" ]; then
  "$PY" - "$TM" "$OUT/jobs_ordered.txt" <<'PY'
import json, sys
tm = json.load(open(sys.argv[1])); p = sys.argv[2]
lines = [l for l in open(p).read().splitlines() if l.strip()]
lines.sort(key=lambda l: -float(tm.get(l.split()[0], 0)))   # stable: ties keep the file order
open(p, "w").write("\n".join(lines) + "\n")
PY
  log "jobs ordered longest task first ($TM)"
fi
awk -v n="$NG_" -v out="$OUT" '
  { key=$1" "$2; if (!(key in base)) { base[key]=nd; nd++ } g=(occ[key]+base[key])%n; occ[key]++; print > (out "/jobs_g" g ".txt") }' "$OUT/jobs_ordered.txt"
for g in $(seq 0 $((NG_-1))); do [ -f "$OUT/jobs_g$g.txt" ] || : > "$OUT/jobs_g$g.txt"; done
NJ=$(grep -v "^#" "$JOBS" | grep -c .)
log "$MODE: $NJ episodes, ${#ALL[@]} slots on $NSIM sim GPUs in $NG_ groups (perception GPU $PERC_GPU), LiteHarness $("$LITEHARNESS_PY" -m liteharness source-identity), profile $LITEHARNESS_PROFILE, config $TASK_CONFIG"
if [ "$MODE" = eval ]; then
  export MAX_LEN=${MAX_LEN:-110592} IMG_LIMIT=${IMG_LIMIT:-24} MM_KWARGS='{"max_pixels":81920}' MAX_SEQS=${MAX_SEQS:-80} GPU_UTIL=${GPU_UTIL:-0.92}
  UPS=""; VPS=(); _vu=${VLLM_UTILS:-}; VUS=(${_vu//,/ })
  for i in "${!VGS[@]}"; do port=$((8063 + i)); vlog=$OUT/vllm.log; [ $i -gt 0 ] && vlog=$OUT/vllm_$i.log
    UPS="${UPS:+$UPS,}http://127.0.0.1:$port/v1"
    if curl -s --max-time 3 http://127.0.0.1:$port/v1/models | grep -q roboharness; then VPS+=(0); log "vLLM on port $port already up: reused"; continue; fi
    GPU_UTIL=${VUS[$i]:-$GPU_UTIL} setsid nohup bash -c 'serve_student "$@"' serve_student "$MODEL" "${VGS[$i]}" $port > "$vlog" 2>&1 < /dev/null &
    VPS+=($!); done
  for i in "${!VGS[@]}"; do port=$((8063 + i)); [ "${VPS[$i]}" = 0 ] && continue
    for t in $(seq 1 90); do curl -s --max-time 3 http://127.0.0.1:$port/v1/models | grep -q roboharness && break
      kill -0 "${VPS[$i]}" 2>/dev/null || fail "vLLM on GPU ${VGS[$i]} exited during start-up"; sleep 10; done
    curl -s --max-time 3 http://127.0.0.1:$port/v1/models | grep -q roboharness || fail "vLLM on GPU ${VGS[$i]} not up after 15 min"; done
  [ "${KEEP_VLLM:-0}" = 1 ] || VP="${VPS[*]}"
  log "vLLM up on GPU ${VGS[*]} (ports 8063..$((8062 + ${#VGS[@]})); memory utilization ${VUS[*]:-$GPU_UTIL})"
  mkdir -p "$OUT/rec"
  setsid nohup "$PY" -m roboharness_rl.rl.recording_proxy proxy --port 8070 --upstream "$UPS" --record "$OUT/rec" \
    --model roboharness --thinking off --sampling "${SAMPLING:-temperature=0.7,top_p=0.8,top_k=20}" > "$OUT/proxy.log" 2>&1 < /dev/null &
  PP=$!; sleep 5
  curl -s --max-time 60 -X POST http://127.0.0.1:8070/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"roboharness","messages":[{"role":"user","content":"Reply OK."}],"max_tokens":8}' | grep -q '"content"' || fail "proxy did not answer"
  log "proxy up"
fi
"$PY" -m roboharness_rl.rl.write_config "$OUT" "$MODE" jobs_file="$(realpath -m "$JOBS")" episodes="$NJ" environment="$ENV_" \
  harness_profile="${LITEHARNESS_PROFILE:-}" context_profile="${LITEHARNESS_CONTEXT_PROFILE:-}" task_config="${TASK_CONFIG:-}" \
  model="${MODEL:-}" model_call_budget="${LITEHARNESS_BUDGET_MAX_MODEL_CALLS:-200}" task_budgets="${LITEHARNESS_TASK_BUDGETS:-}" \
  calls_per_turn="${LITEHARNESS_MAX_MODEL_CALLS_PER_OBSERVATION:-120}" reasks_per_turn="${LITEHARNESS_MAX_REASKS_PER_OBSERVATION:-0}" sampling="${SAMPLING:-}" vllm_gpus="${VGS[*]:-}" \
  episode_names="${LITEHARNESS_EPISODE_NAMES:-}" groups="$NG_" slots="${#ALL[@]}" backend_revision="$("$LITEHARNESS_PY" -m liteharness source-identity)" \
  || log "WARNING: could not write config.json"
if [ "$ENV_" = libero ]; then
  W=$( "$LITEHARNESS_PY" -m liteharness warmup "$OUT/curobo_warmup" 2>&1 | tail -n 1 )
  log "CuRobo warm-up: $W"; case $W in READY*) ;; *) fail "CuRobo warm-up failed";; esac
fi
if [ "${MPS:-0}" = 1 ]; then
  unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
  pgrep -x nvidia-cuda-mps >/dev/null || ( unset CUDA_VISIBLE_DEVICES; nvidia-cuda-mps-control -d ) || fail "MPS daemon did not start"
  MPS_ON=1; log "CUDA MPS on (default pipe directory)"
fi
START=$(date -u +%Y%m%dT%H%M%SZ); T0=$(date +%s); RUNS=""
WSROOT=${LITEHARNESS_WORKSPACES:-$OUT/workspaces}
_known=$(cat "$WSROOT"/g*/outputs/model-services/*.json 2>/dev/null | python3 -c "import sys,json,re; print(' '.join(str(json.loads(b).get('pid','')) for b in re.findall(r'\{.*?\n\}', sys.stdin.read(), re.S)))" 2>/dev/null)
for p in $(ps -eo pid,args -ww | awk '/[m]odel_services\.grounding_grasp/ {print $1}'); do
  case " $_known " in *" $p "*) ;; *) kill "$p" 2>/dev/null && log "stopped orphan perception service pid $p";; esac
done
for g in $(seq 0 $((NG_-1))); do
  WS=$(create_workspace "$WSROOT/g$g") || fail "workspace creation failed"; RUNS="${RUNS:+$RUNS,}$WS/$LITEHARNESS_RUNS_SUBDIR"
  ( export LITEHARNESS_WORKSPACE_ROOT=$WS B2_SAM_GPU=$PERC_GPU B2_GRASP_GPU=$PERC_GPU B2_SAM_PORT=$((18114+20*g)) B2_GRASP_PORT=$((18115+20*g)) \
           SLOTS="${GS[$g]# }" LOGDIR=$OUT/g$g LOCKDIR=/tmp/liteharness_slots_${NAME}_g$g
    exec bash "$H/batch.sh" "$OUT/jobs_g$g.txt" > "$OUT/batch_g$g.log" 2>&1 ) &
  BPS+=($!)
  [ "$ENV_" = libero ] && [ "${GROUP_GAP:-0}" != 0 ] && sleep "$GROUP_GAP"
  log "group $g: perception on GPU $PERC_GPU (ports $((18114+20*g))/$((18115+20*g))), $(echo ${GS[$g]} | wc -w) slots, $(grep -c . "$OUT/jobs_g$g.txt") jobs"
done
S1=$OUT/streams
while :; do alive=0; for b in "${BPS[@]}"; do kill -0 "$b" 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep ${POLL_S:-60}
  TO=$(cat "$S1"/*.jsonl 2>/dev/null | grep -c 'service request failed'); D=0
  for g in $(seq 0 $((NG_-1))); do D=$((D+$(grep -c ' done:' "$OUT/batch_g$g.log"))); done
  VQ=""
  if [ "$MODE" = eval ]; then
    VQ=$(for i in "${!VGS[@]}"; do curl -s --max-time 5 http://127.0.0.1:$((8063 + i))/metrics | grep -E '^vllm:num_requests_(running|waiting)' | awk '{printf "%s=%s ", $1, $2}' | sed -e 's/vllm:num_requests_//g' -e 's/{[^}]*}//g'; [ ${#VGS[@]} -gt 1 ] && printf '| '; done)
  fi
  log "progress: done $D/$NJ; per group $(for g in $(seq 0 $((NG_-1))); do printf '%s/%s ' $(grep -c ' done:' "$OUT/batch_g$g.log") $(grep -c . "$OUT/jobs_g$g.txt"); done); GPU util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr '\n' ' '); vLLM $VQ; perception timeouts $TO"
  [ "$TO" -gt 0 ] && log "WARNING: $TO perception service timeouts so far (lower SLOTS_PER_GPU or add groups)"
done
WALL=$(( ($(date +%s) - T0) / 60 )); log "all groups done in $WALL min"
{ "$PY" -m roboharness_rl.eval.summarize "$JOBS" "$RUNS" "$START" "$MODE $NAME: LiteHarness $("$LITEHARNESS_PY" -m liteharness source-identity), profile $LITEHARNESS_PROFILE, $TASK_CONFIG, $(date -u +%F)"
  echo "wall clock: $WALL min for $NJ episodes, ${#ALL[@]} slots in $NG_ groups; started $START"
  echo "perception service failures: $(cat "$S1"/*.jsonl 2>/dev/null | grep -o 'service request failed: [A-Za-z]*' | sort | uniq -c | tr '\n' ';')"
  echo "episode run dirs: $RUNS"
} > "$OUT/SUMMARY.txt" 2>&1
head -12 "$OUT/SUMMARY.txt"
echo EVAL_DONE
