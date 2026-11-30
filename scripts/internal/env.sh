ROBOHARNESS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [ -f "$ROBOHARNESS_ROOT/.env" ]; then
  while IFS= read -r _l || [ -n "$_l" ]; do   # KEY=value lines; # comments and blank lines skipped; no expansion
    [[ $_l =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _k=${BASH_REMATCH[1]}; _v=${BASH_REMATCH[2]}; _v=${_v%\"}; _v=${_v#\"}; _v=${_v%\'}; _v=${_v#\'}
    [ -n "${!_k+x}" ] || export "$_k=$_v"
  done < "$ROBOHARNESS_ROOT/.env"
  unset _l _k _v
fi
BASE_MODEL=${BASE_MODEL:-${STUDENT_BASE:-$ROBOHARNESS_ROOT/models/Qwen3.5-9B}}   # Qwen/Qwen3.5-9B (STUDENT_BASE: older name)
LITEHARNESS_ROOT=$ROBOHARNESS_ROOT  # runtime source is always this release
ROBOTWIN_PY=${ROBOTWIN_PY:-python}       # simulator interpreter; set ROBOTWIN_PYTHON to the same environment
VERL_PY=${VERL_PY:-python}               # training python: torch, transformers, peft, vLLM, the patched verl
MERGE_PY=${MERGE_PY:-$VERL_PY}               # model merging (the same environment by default)
VLLM=${VLLM:-vllm}                       # vllm executable (serving the student)
PY=${PY:-python3}                        # any python 3.11+ with pillow + jinja2 (rows and summaries)
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l || true)}   # 0 on a machine without GPUs
export ROBOHARNESS_ROOT BASE_MODEL LITEHARNESS_ROOT ROBOTWIN_PY VERL_PY MERGE_PY VLLM PY NGPU

roboharness_python_env() {
  export PYTHONPATH=$ROBOHARNESS_ROOT${PYTHONPATH:+:$PYTHONPATH}
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
}

VERL_SOURCE_ROOT=${VERL_SOURCE_ROOT:-$ROBOHARNESS_ROOT/third_party/verl/src}
export VERL_SOURCE_ROOT

LITEHARNESS_PY=${LITEHARNESS_PY:-$PY}
export LITEHARNESS_PY

_layout=$(PYTHONPATH="$ROBOHARNESS_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m liteharness backend-env) || return $?
eval "$_layout"
unset _layout
