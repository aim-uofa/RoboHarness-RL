#!/bin/bash
JOBS=${1:?jobs file}
source "$(dirname "$0")/env.sh"
L=${LOGDIR:?}; LK=${LOCKDIR:-/tmp/liteharness_slots_$$}; mkdir -p "$L" "$LK"
read -r -a SL <<< "${SLOTS:?}"; PAR=${#SL[@]}
RUNTASK=${RUNTASK:-$ROBOHARNESS_ROOT/scripts/internal/run_episode.sh}
one() {
  T=$1; S=$2; G=${3:-}; TS=${T//\//_}; read -r -a SL <<< "$SLOTS"   # TS: a LIBERO task <suite>/<id> in file names
  for attempt in 1 2 3 4 5 6 7; do
    for i in $(seq 0 $(( ${#SL[@]} - 1 ))); do
      exec 9>"$LK/$i.lock"
      if flock -n 9; then
        echo "$(date -u +%T) $T $S -> slot ${SL[$i]} (attempt $attempt)"
        TB=$(tr ',' '\n' <<< "${LITEHARNESS_TASK_BUDGETS:-}" | awk -F= -v t="$T" '$1 == t {print $2}')
        if [ "${CARD_GAP:-0}" != 0 ] && [[ ${SL[$i]} =~ -gpu([0-9]+) ]]; then
          exec 8>"/tmp/liteharness_cardgate_${RUN_SET:-batch}_${BASH_REMATCH[1]}.lock"; flock 8; ( sleep "$CARD_GAP"; flock -u 8 ) & exec 8>&-
        fi
        GG=${GLOBAL_GAP:-0}
        if [ "$GG" != 0 ]; then
          exec 7>"/tmp/liteharness_launchgate_${RUN_SET:-batch}.lock"; flock 7; ( sleep "$GG"; flock -u 7 ) & exec 7>&-
        fi
        env ${TB:+LITEHARNESS_BUDGET_MAX_MODEL_CALLS=$TB} LITEHARNESS_ROBOTWIN_SLOT=${SL[$i]} LITEHARNESS_LIBERO_SLOT=${SL[$i]} bash "$RUNTASK" "$T" "$S" "$G" > "$L/${TS}_s${S}${G:+_$G}.log" 2>&1
        if grep -q "rule=device_capacity" "${RUN_STREAMS:-$ROBOHARNESS_ROOT/runs/liteharness/${RUN_SET:-default}/streams}/${TS}_s${S}${G:+_$G}.stderr" 2>/dev/null; then
          echo "$(date -u +%T) $T $S: card full on ${SL[$i]}, retry in 60 s"; flock -u 9; exec 9>&-; sleep 60; continue 2
        fi
        if [ $attempt -le 3 ] && grep -q "exited before listing the task" "$L/${TS}_s${S}${G:+_$G}.log" 2>/dev/null; then
          echo "$(date -u +%T) $T $S: liteharness run refused the launch ($(grep -o 'liteharness run: [^;]*' "$L/${TS}_s${S}${G:+_$G}.log" | head -1 | cut -c1-90)), retry in 60 s"; mv "$L/${TS}_s${S}${G:+_$G}.log" "$L/${TS}_s${S}${G:+_$G}.refused$attempt.log"; flock -u 9; exec 9>&-; sleep 60; continue 2
        fi
        if [ $attempt -le ${BLOCKED_TRIES:-5} ] && grep -q "preflight BLOCKED" "$L/${TS}_s${S}${G:+_$G}.log" 2>/dev/null; then
          echo "$(date -u +%T) $T $S: preflight blocked on ${SL[$i]} ($(grep -o '\[FAIL\] [a-z_]*' "${RUN_STREAMS:-$ROBOHARNESS_ROOT/runs/liteharness/${RUN_SET:-default}/streams}/${TS}_s${S}${G:+_$G}.jsonl" 2>/dev/null | head -1)), retry in ${BLOCKED_RETRY_S:-15} s"; mv "$L/${TS}_s${S}${G:+_$G}.log" "$L/${TS}_s${S}${G:+_$G}.blocked$attempt.log"; flock -u 9; exec 9>&-; sleep ${BLOCKED_RETRY_S:-15}; continue 2
        fi
        if grep -qE "launch not (acknowledged|started): killing" "$L/${TS}_s${S}${G:+_$G}.log" 2>/dev/null; then
          echo "$(date -u +%T) $T $S: launch not acknowledged on ${SL[$i]}, retry in 10 s"; flock -u 9; exec 9>&-; sleep 10; continue 2
        fi
        if [ $attempt -le 2 ] && grep -q "WATCHDOG_KILLED" "$L/${TS}_s${S}${G:+_$G}.log" 2>/dev/null; then
          echo "$(date -u +%T) $T $S: killed by the watchdog on ${SL[$i]}, retry in 10 s"; mv "$L/${TS}_s${S}${G:+_$G}.log" "$L/${TS}_s${S}${G:+_$G}.killed$attempt.log"; flock -u 9; exec 9>&-; sleep 10; continue 2
        fi
        echo "$(date -u +%T) $T $S done: $(tail -n 2 "$L/${TS}_s${S}${G:+_$G}.log" | head -1)"
        flock -u 9; return
      fi
      exec 9>&-
    done
    echo "$(date -u +%T) $T $S: no free slot (attempt $attempt)"; sleep 60
  done
  echo "$(date -u +%T) $T $S: GAVE UP"
}
ports_up() { python3 - <<'PY'
import os, socket, sys
for p in (int(os.environ.get('B2_SAM_PORT', '18114')), int(os.environ.get('B2_GRASP_PORT', '18115'))):
    s = socket.socket(); s.settimeout(2)
    try: s.connect(('127.0.0.1', p))
    except Exception: sys.exit(1)
    finally: s.close()
PY
}
export -f one ports_up; export L LK SLOTS RUNTASK LITEHARNESS_ROOT RUN_SET RUN_STREAMS ROBOHARNESS_ROOT LITEHARNESS_TASK_BUDGETS LANE_GAP CARD_GAP GLOBAL_GAP BLOCKED_RETRY_S BLOCKED_TRIES
grep -v "^#" "$JOBS" | grep . | awk '{printf "%d %s %s%s\n", NR-1, $1, $2, ($3 != "" ? " " $3 : "")}' | xargs -P "$PAR" -L 1 bash -c '
  if [ $0 -gt 0 ]; then n=0; until ports_up || [ $n -ge 240 ]; do sleep 5; n=$((n+1)); done; sleep 20; [ $0 -lt '"$PAR"' ] && sleep $(( $0 * ${LANE_GAP:-2} )); fi
  one "$1" "$2" "$3"'
echo "$(date -u +%T) LITEHARNESS_BATCH_DONE"
