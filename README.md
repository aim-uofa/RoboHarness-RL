<div align="center">

<h1>RoboHarness-RL:<br>Agentic Reinforcement Learning for VLM-Based Robot Manipulation</h1>

<p>
  Liyang Li<sup>*</sup>,
  Mingyu Liu<sup>*</sup>,
  Xiaoman Li,
  Zhiyue Zhao,
  Jin-Chuan Shi,
  Canyu Zhao,<br>
  Haokai Zhang,
  Jinyuan Tian,
  Linhao Zhong,
  Hao Chen<sup>†</sup>,
  Chunhua Shen<sup>†</sup>
</p>

<p>
  Zhejiang University, State Key Lab of CAD &amp; CG<br>
  <sup>*</sup> Equal contribution. &nbsp;&nbsp; <sup>†</sup> Corresponding authors.
</p>

<p>
  <a href="https://aim-uofa.github.io/RoboHarness-RL/"><img src="https://img.shields.io/badge/%F0%9F%8C%90-Project%20Page-blue" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2611.32016"><img src="https://img.shields.io/badge/arXiv-2611.32016-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2611.32016"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-FFD21E" alt="Hugging Face Paper"></a>
  <a href="https://huggingface.co/RoboHarness-RL"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Models-FFD21E" alt="Hugging Face Models"></a>
</p>

</div>

<hr>

### Overview

Official code for **RoboHarness-RL: Agentic Reinforcement Learning for VLM-Based Robot Manipulation**.

**RoboHarness-RL** trains a compact open-weight vision-language model (**Qwen3.5-9B**) to solve long-horizon robotic manipulation tasks through perception, planning, and control tool calls—without relying on vision-language-action (VLA) or world action models. To enable efficient multi-turn RL, this repository provides **LiteHarness**, a self-contained agent runtime with compact hierarchical memory, together with replay-based multi-turn **GRPO** training (`veRL`) and benchmark evaluation on **RoboTwin 2.0** and **LIBERO-Pro**.

<p align="center">
  <img src="assets/teaser.png" alt="RoboHarness-RL teaser: teacher demonstrations, agentic RL, and benchmark gains" width="100%">
</p>

<hr>

### 📣 News

- `[2026.11.29]` Release of the **LiteHarness** runtime, multi-turn GRPO training pipeline, evaluation scripts, and [Hugging Face model checkpoints](https://huggingface.co/RoboHarness-RL).
- `[2026.11.24]` Our paper is available on [arXiv (2611.32016)](https://arxiv.org/abs/2611.32016) and the [Project Page](https://aim-uofa.github.io/RoboHarness-RL/).

<hr>

### Method

<p align="center">
  <img src="assets/framework.png" alt="RoboHarness-RL framework and LiteHarness hierarchical memory" width="100%">
</p>

**RoboHarness-RL** pairs a compact VLM (**Qwen3.5-9B**) with **LiteHarness**—which combines concise perception, planning, and control tool descriptions with bounded hierarchical memory—and trains the policy in two stages: SFT on frontier-model teacher demonstrations, followed by outcome-driven multi-turn **GRPO** from simulator interaction. Implementation details for replay-based training and scheduling are documented in [docs/training.md](docs/training.md).

<hr>

### Main Results

Success rates (%) with **Qwen3.5-9B** and **LiteHarness** (RoboTwin 2.0: 250 episodes/condition; LIBERO-Pro: 800 episodes across 8 Task/Swap suites):

| Stage | RoboTwin Clean | RoboTwin Randomized | LIBERO-Pro Spatial (T/S) | LIBERO-Pro Object (T/S) | LIBERO-Pro Goal (T/S) | LIBERO-Pro Long (T/S) | LIBERO-Pro Avg. |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base | 20.0 | 15.6 | 1.0 / 1.0 | 2.0 / 0.0 | 5.0 / 5.0 | 0.0 / 0.0 | 1.8 |
| SFT | 31.2 | 26.4 | 77.0 / 71.0 | 86.0 / 79.0 | 52.0 / 49.0 | 19.0 / 29.0 | 57.8 |
| **SFT + RL** | **44.0** | **38.0** | **95.0 / 81.0** | **86.0 / 86.0** | **83.0 / 71.0** | **42.0 / 42.0** | **73.3** |
| *RL Gain* | *+12.8* | *+11.6* | *+18.0 / +10.0* | *+0.0 / +7.0* | *+31.0 / +22.0* | *+23.0 / +13.0* | *+15.5* |

<hr>

### Model Checkpoints

| Benchmark | Base Model | Checkpoint |
| --- | :---: | --- |
| **RoboTwin 2.0** | Qwen3.5-9B | [RoboHarness-RL/RoboHarness-RL-Qwen3.5-9B-RoboTwin](https://huggingface.co/RoboHarness-RL/RoboHarness-RL-Qwen3.5-9B-RoboTwin) |
| **LIBERO-Pro** | Qwen3.5-9B | [RoboHarness-RL/RoboHarness-RL-Qwen3.5-9B-LIBERO-Pro](https://huggingface.co/RoboHarness-RL/RoboHarness-RL-Qwen3.5-9B-LIBERO-Pro) |

<hr>

### Repository Structure

```text
.
├── assets/                   # README figures (teaser & framework)
├── configs/                  # Shared RL/eval defaults, seed splits, veRL agent loop config
├── docs/                     # Detailed guides: installation, training, evaluation
├── liteharness/
│   ├── agent/                # Native session loop, hierarchical context/memory, providers, tools
│   ├── contracts/            # Action, pose, motion, geometry, and workspace schemas
│   ├── environment/          # Simulator RPC, RoboTwin 2.0 & LIBERO-Pro adapters, CuRobo controller
│   ├── orchestrator/         # Episode loop, CLI, launch/preflight, completion evaluation
│   └── policy/               # Student prompts, baked tool surfaces, robot profiles, task contracts
├── roboharness_rl/
│   ├── rl/                   # Replay reconstruction, GRPO, paper scheduler, proxy, LoRA merge
│   └── eval/                 # Job generators, completion admission, and batch summaries
├── scripts/                  # setup_verl.sh, train_rl.sh, evaluate.sh (+ internal helpers)
└── third_party/verl/         # Minimal patch on veRL (commit 8718ca30)
```

<hr>

### Installation

1. Install the Python package (Python 3.11+):

```bash
pip install -e .
```

2. Set up the patched `veRL` training dependency (for RL training):

```bash
bash scripts/setup_verl.sh
```

3. Verify the runtime and local environment:

```bash
python -m liteharness doctor
# On a GPU node with simulator environments configured:
python -m liteharness doctor --env robotwin
python -m liteharness doctor --env libero_pro
```

Simulator SDKs (**RoboTwin 2.0**, **LIBERO-Pro**), perception models (**SAM3**, **Contact-GraspNet**), **CuRobo**, and **Qwen3.5-9B** checkpoints are installed separately and configured via environment variables or `.env`. See [docs/installation.md](docs/installation.md) for the complete setup guide.

<hr>

### Quick Start

#### 1. CPU Smoke Check (Synthetic)

Verify the native agent loop without GPUs or simulator SDKs:

```bash
python -m liteharness run --env synthetic --task synthetic_pick_place --provider scripted --max-steps 5
```

#### 2. Evaluation

```bash
mkdir -p runs

# RoboTwin 2.0 (Randomized, 250 episodes)
python -m roboharness_rl.eval.make_jobs --split published_eval > runs/randomized_jobs.txt
MODEL=/path/to/merged-model bash scripts/evaluate.sh runs/randomized_jobs.txt randomized

# RoboTwin 2.0 (Clean with unseen instructions, 250 episodes)
python -m roboharness_rl.eval.make_jobs --split clean_eval > runs/clean_jobs.txt
TASK_CONFIG=demo_clean MODEL=/path/to/merged-model bash scripts/evaluate.sh runs/clean_jobs.txt clean

# LIBERO-Pro (800 episodes)
python -m roboharness_rl.eval.make_jobs --split clean_eval --libero 1-10 > runs/libero_jobs.txt
LITEHARNESS_ENV=libero MODEL=/path/to/libero-model bash scripts/evaluate.sh runs/libero_jobs.txt libero
```

See [docs/evaluation.md](docs/evaluation.md) for qualification, concurrency layout, and summary metrics.

#### 3. Multi-Turn RL Training

Start from an SFT checkpoint (`MODEL0`); the zero-delta LoRA adapter (rank 16, alpha 32) and RoboTwin seed-level instructions (`configs/train_episode_names.json`) are configured automatically:

```bash
# RoboTwin 2.0
python -m roboharness_rl.eval.make_jobs --split rl > runs/train_pool.txt
OUT=runs/rl/robotwin POOL=runs/train_pool.txt MODEL0=/path/to/sft-model bash scripts/train_rl.sh

# LIBERO-Pro
python -m roboharness_rl.eval.make_jobs --split rl --libero 11-49 > runs/libero_pool.txt
LITEHARNESS_ENV=libero OUT=runs/rl/libero POOL=runs/libero_pool.txt MODEL0=/path/to/libero-sft-model bash scripts/train_rl.sh
```

See [docs/training.md](docs/training.md) for GPU layout options, scheduling rules, and resume behavior.

<hr>

### Citation

If you find this work helpful for your research, please cite:

```bibtex
@article{li2026roboharness,
  title={RoboHarness-RL: Agentic Reinforcement Learning for VLM-Based Robot Manipulation},
  author={Li, Liyang and Liu, Mingyu and Li, Xiaoman and Zhao, Zhiyue and Shi, Jin-Chuan and Zhao, Canyu and Zhang, Haokai and Tian, Jinyuan and Zhong, Linhao and Chen, Hao and others},
  journal={arXiv preprint arXiv:2611.32016},
  year={2026}
}
```

<hr>

### Acknowledgments

We build upon and thank the open-source communities behind [ORA](https://haoailab.com/blogs/ora/), [RoboTwin 2.0](https://robotwin-platform.github.io/), [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO), [veRL](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm), [Qwen3.5](https://github.com/QwenLM/Qwen3), [SAM 3](https://github.com/facebookresearch/sam3), [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet), and [cuRobo](https://github.com/NVlabs/curobo).

<hr>

### License

RoboHarness-RL is released under the [Apache License 2.0](LICENSE).
Third-party software, model weights, and datasets are governed by their respective licenses.
