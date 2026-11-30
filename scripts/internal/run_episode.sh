#!/bin/bash
T=$1; S=${2:?seed}; TAG=${3:-}
source "$(dirname "$0")/env.sh"
export PYTHONPATH="$ROBOHARNESS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ROBOHARNESS_STUDENT_MODEL_ID=${ROBOHARNESS_STUDENT_MODEL_ID:-roboharness}
[ -n "$TAG" ] && [ "${LITEHARNESS_PROFILE:-}" = qwen9b_proxy_v1 ] && export ROBOHARNESS_STUDENT_MODEL_ID=$TAG   # proxy files the calls under the tag
[ -s "${VK_ICD_FILENAMES:-}" ] || { [ -s /usr/share/vulkan/icd.d/nvidia_icd.json ] && export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json; }
export DEEPSEEK_LOW_API_KEY=${DEEPSEEK_LOW_API_KEY:-unused}     # LiteHarness requires the key variable of the profile to exist
L=${RUN_STREAMS:-$ROBOHARNESS_ROOT/runs/liteharness/${RUN_SET:-default}/streams}; mkdir -p "$L"
TS=${T//\//_}; J=$L/${TS}_s${S}${TAG:+_$TAG}.jsonl; : > "$J"   # the tag keeps repeated (task, seed) jobs apart (RL groups)
cd "$LITEHARNESS_ROOT"
if [ "${LITEHARNESS_ENV:-robotwin}" = libero ]; then SLOT=${LITEHARNESS_LIBERO_SLOT:-libero-gpu0}; CELL=(--env libero --task "$T" --seed "$S")
else SLOT=${LITEHARNESS_ROBOTWIN_SLOT:-robotwin-gpu0}; CELL=(--env robotwin --task "$T" --task-config "${TASK_CONFIG:-demo_randomized}" --seed "$S"); fi
echo "$(date -u +%T) start $T seed $S (slot $SLOT, ${LITEHARNESS_ENV:-robotwin}${TASK_CONFIG:+ $TASK_CONFIG}, profile ${LITEHARNESS_PROFILE:?})"
ERR=$L/${TS}_s${S}${TAG:+_$TAG}.stderr; FIFO=$(mktemp -u /tmp/liteharness_launch_XXXXXX); mkfifo "$FIFO"
setsid "$LITEHARNESS_PY" -m liteharness run "${CELL[@]}" --yes --confirm-launch --emit jsonl --provider-profile "$LITEHARNESS_PROFILE" < "$FIFO" > "$J" 2> "$ERR" &
LITEHARNESS_PID=$!
kill_tree() { kill -TERM -- -$LITEHARNESS_PID 2>/dev/null || kill -TERM $LITEHARNESS_PID 2>/dev/null; sleep 5; kill -KILL -- -$LITEHARNESS_PID 2>/dev/null || kill -KILL $LITEHARNESS_PID 2>/dev/null; }
exec 3> "$FIFO"; rm -f "$FIFO"
finish() { exec 3>&- 2>/dev/null; wait $LITEHARNESS_PID 2>/dev/null; rc=$?; echo "$(date -u +%T) liteharness run exit $rc for $T seed $S; end: $(grep -c '"op": "end"' "$J")"; echo LITEHARNESS_TASK_DONE; exit 0; }
n=0; while ! grep -q '"op": "queue"' "$J" && [ $n -lt 120 ]; do
  kill -0 $LITEHARNESS_PID 2>/dev/null || { echo "$(date -u +%T) liteharness run exited before listing the task: $(tail -n 1 "$ERR" | cut -c1-160)"; finish; }
  grep -q "execution resource profile is unavailable\|liteharness run: .*refused\|Traceback" "$ERR" 2>/dev/null && { echo "$(date -u +%T) liteharness run failed before listing the task; not waiting"; kill $LITEHARNESS_PID 2>/dev/null; finish; }
  sleep 5; n=$((n+1)); done; sleep 2
acked=0
for attempt in 1 2 3; do
  echo '{"id": "launch-1", "type": "prompt", "task": "task-1"}' >&3
  m=0; while ! grep -qE '"state": "launching"|"id": "launch-1"' "$J" && [ $m -lt 6 ]; do sleep 5; m=$((m+1)); done
  grep -qE '"state": "launching"|"id": "launch-1"' "$J" && { acked=1; break; }
  echo "$(date -u +%T) launch prompt not accepted (attempt $attempt)"
done
if [ $acked = 1 ]; then m=0; while ! grep -q '"id": "launch-1"' "$J" && [ $m -lt ${ACK_POLLS:-150} ] && kill -0 $LITEHARNESS_PID 2>/dev/null; do sleep 5; m=$((m+1)); done
  grep -q '"id": "launch-1"' "$J" || { echo "$(date -u +%T) launch accepted but not acknowledged within $(( ${ACK_POLLS:-150} * 5 )) s (preflight stuck?)"; acked=0; }; fi
if [ $acked = 0 ]; then echo "$(date -u +%T) launch not acknowledged: killing the session for $T seed $S"; kill $LITEHARNESS_PID 2>/dev/null; sleep 2; kill -9 $LITEHARNESS_PID 2>/dev/null; finish; fi
m=0; while ! grep -q '"run_root": "/' "$J" && [ $m -lt $(( ${LITEHARNESS_LAUNCH_START_S:-300} / 5 )) ]; do
  kill -0 $LITEHARNESS_PID 2>/dev/null || break; grep -q 'preflight: BLOCKED' "$J" && break
  if grep -q '"id": "launch-1"' "$J" && grep -A99 '"id": "launch-1"' "$J" | grep -q '"state": "idle"'; then
    echo "$(date -u +%T) launch failed, session idle again: $(grep -A99 '"id": "launch-1"' "$J" | grep -o '"state": "idle", "run_id": null, "message": "[^"]*"' | tail -1 | cut -c1-200)"; break; fi
  sleep 5; m=$((m+1)); done
if ! grep -q '"run_root": "/' "$J" && ! grep -q 'preflight: BLOCKED' "$J" && kill -0 $LITEHARNESS_PID 2>/dev/null; then
  echo "$(date -u +%T) launch not started: killing the session for $T seed $S"; kill $LITEHARNESS_PID 2>/dev/null; sleep 2; kill -9 $LITEHARNESS_PID 2>/dev/null; finish
fi
RR=$(grep -o '"run_root": "/[^"]*"' "$J" | head -1 | cut -d'"' -f4)
m=0; while [ -n "$RR" ] && [ ! -s "$RR/events.jsonl" ] && [ $m -lt $(( ${LITEHARNESS_RUN_EVENTS_S:-60} / 5 )) ]; do
  kill -0 $LITEHARNESS_PID 2>/dev/null || break; grep -q '"op": "end"' "$J" && break; sleep 5; m=$((m+1)); done
if [ -n "$RR" ] && [ ! -s "$RR/events.jsonl" ] && kill -0 $LITEHARNESS_PID 2>/dev/null && ! grep -q '"op": "end"' "$J"; then
  echo "$(date -u +%T) run produced no events ($(tail -n 1 "$RR/supervisor.log" 2>/dev/null | cut -c1-120)); launch not started: killing the session for $T seed $S"
  kill $LITEHARNESS_PID 2>/dev/null; sleep 2; kill -9 $LITEHARNESS_PID 2>/dev/null; finish
fi
IDLE_S=${LITEHARNESS_IDLE_S:-900}; MAX_S=${LITEHARNESS_MAX_EP_S:-5400}; T0=$(date +%s); last_size=-1; last_change=$T0
n=0; while ! grep -q '"op": "end"' "$J" && [ $n -lt 900 ]; do
  kill -0 $LITEHARNESS_PID 2>/dev/null || break
  grep -q 'preflight: BLOCKED' "$J" && { echo "$(date -u +%T) preflight BLOCKED for $T seed $S: not waiting"; kill_tree; break; }
  now=$(date +%s); size=$(( $(stat -c %s "$RR/events.jsonl" "$RR/agent-events.jsonl" "$J" "$ERR" 2>/dev/null | tr '\n' '+')0 ))
  [ "$size" != "$last_size" ] && { last_size=$size; last_change=$now; }
  if { [ -n "$RR" ] && [ $((now - last_change)) -ge "$IDLE_S" ]; } || [ $((now - T0)) -ge "$MAX_S" ]; then
    echo "$(date -u +%T) WATCHDOG_KILLED $T seed $S: no new events for $((now - last_change)) s, running $((now - T0)) s (run $RR; $(tail -n 1 "$RR/supervisor.log" 2>/dev/null | cut -c1-120))"
    kill_tree; break
  fi
  sleep 10; n=$((n+1)); done; sleep 5
finish
