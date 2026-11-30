#!/bin/bash
set -euo pipefail
if [ "${1:-}" = --help ]; then
  echo "Usage: MODEL=/path/to/model bash scripts/evaluate.sh JOBS NAME"
  exit 0
fi
[ "$#" -eq 2 ] || { echo "Expected JOBS and NAME; use --help" >&2; exit 2; }
R=$(cd "$(dirname "$0")/.." && pwd)
cd "$R"
source "$R/scripts/internal/env.sh"
if [ "${LITEHARNESS_ENV:-robotwin}" = robotwin ] && [ "${TASK_CONFIG:-demo_randomized}" = demo_clean ] && [ -z "${LITEHARNESS_EPISODE_NAMES:-}" ]; then
  if [ -f "$R/configs/clean_episode_names.json" ]; then
    export LITEHARNESS_EPISODE_NAMES="$R/configs/clean_episode_names.json"
  else
    echo "Clean evaluation requires LITEHARNESS_EPISODE_NAMES with unseen instructions (Appendix A.1)" >&2
    exit 2
  fi
fi
exec bash "$R/scripts/internal/groups.sh" eval "$@"
