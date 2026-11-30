# Installation

Use a Linux source checkout and install with `python -m pip install -e .`.
The package includes `liteharness` and `roboharness_rl`, and installs the `liteharness` command.
Copy `.env.example` to `.env` and fill in local absolute paths.
Building a distribution requires setuptools 77 or newer. The wheel includes the
packaged prompt assets and the retained third-party license/notice files. This does
not select a license for the project's own code; that decision remains outstanding.

## Training environment

Prepare compatible CUDA, torch, vLLM, transformers, PEFT, Ray, FlashAttention and transfer_queue,
then run `bash scripts/setup_verl.sh`. `VERL_SOURCE_ROOT` can point to an existing patched checkout.
The reference environment used Python 3.12, CUDA 12.9, vLLM 0.29.0 and flash-attn 2.8.3;
these are source-recorded versions rather than a newly validated lock. The `train` extra is not a
complete GPU environment.

## Packaged harness and simulation dependencies

Use Python 3.11 or newer. Installing this release installs the full `liteharness` package.
`LITEHARNESS_PY` selects its Python interpreter; the shell launchers always use the runtime from this
release. Do not point `LITEHARNESS_ROOT` at an external harness checkout.

Configure `ROBOTWIN_ROOT` and `ROBOTWIN_PYTHON`, or `LIBERO_PRO_ROOT`, `LIBERO_PRO_DATA_ROOT`
and `LIBERO_PRO_PYTHON`. Set `CUROBO_ROOT` and `CUROBO_PYTHON` for motion planning.
Perception requires `B2_SAM_ROOT`, `B2_SAM_PYTHON`, `B2_SAM_CHECKPOINT`, `B2_GRASP_ROOT`,
`B2_GRASP_PYTHON`, `B2_GRASP_CHECKPOINT` and `B2_GRASP_CONFIG`. These are local installation
paths, never committed credentials. Runtime profiles retain the required simulator revisions and
model hashes. The RoboTwin planner payload and its installation helper are packaged at
`liteharness.environment.backends.robotwin.vendored_install`.

```bash
python -m liteharness doctor
python -m liteharness run --env robotwin --help
```

`doctor` checks Python, native imports and paper memory configuration, and reports the live source digest.
Use `python -m liteharness doctor --env robotwin` or `--env libero_pro` on a GPU node to check simulator interpreters and CUDA visibility.
No `.env` or Git metadata is required for CPU operation.

For RoboTwin, provide `LITEHARNESS_QUALIFICATION_DIR` with qualified manifest run directories;
these are registered in generated workspaces. Supply `LITEHARNESS_EPISODE_NAMES` for seed-named
training tasks and unseen clean evaluation instructions. For LIBERO set `LIBERO_PRO_PYTHON`.
GPU layout is configured by `NSIM`, `PERC_GPU`, `VLLM_GPUS`, `NGROUPS` and `SLOTS_PER_GPU`.
Use a dedicated allocated node: batch cleanup manages the runtime's perception, vLLM, Ray and optional
MPS processes, and is not isolated from unrelated workloads sharing the host.

The supported model protocol is `openai_compatible`.
