"""Initialize a zero-delta PEFT LoRA adapter (rank 16, alpha 32, B=0) from a merged checkpoint's safetensors headers.

Runs in <1s on CPU without loading model weights. Used automatically by ``scripts/train_rl.sh`` when ``ADAPTER0``
is omitted so round 1 starts at exact delta-W = 0 and ``lora_export.py`` has a matching PEFT adapter template.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
from pathlib import Path

TARGET_MODULES = [
    "in_proj_a",
    "o_proj",
    "in_proj_qkv",
    "up_proj",
    "gate_proj",
    "v_proj",
    "down_proj",
    "out_proj",
    "q_proj",
    "k_proj",
    "in_proj_z",
    "in_proj_b",
]
EXCLUDE_PATTERN = re.compile(r".*visual.*")


def _read_safetensors_shapes(model_dir: Path) -> dict[str, list[int]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        shard_files = sorted({model_dir / fname for fname in weight_map.values()})
    else:
        single = model_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json in {model_dir}")
        shard_files = [single]

    shapes: dict[str, list[int]] = {}
    for shard in shard_files:
        with shard.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hdr_len).decode("utf-8"))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            shapes[name] = list(info["shape"])
    return shapes


def init_lora_zero(
    base_model: Path,
    out_dir: Path,
    *,
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    seed: int = 0,
) -> int:
    import torch
    from safetensors.torch import save_file

    shapes = _read_safetensors_shapes(base_model)
    target_set = set(TARGET_MODULES)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    tensors: dict[str, torch.Tensor] = {}
    for name in sorted(shapes):
        if not name.endswith(".weight"):
            continue
        module_name = name[: -len(".weight")]
        leaf = module_name.rsplit(".", 1)[-1]
        if leaf not in target_set or EXCLUDE_PATTERN.match(module_name):
            continue
        shape = shapes[name]
        if len(shape) != 2:
            continue
        out_features, in_features = shape
        # PEFT default init: kaiming_uniform_(A, a=sqrt(5)), zeros_(B)
        bound = 1.0 / math.sqrt(in_features)
        a = torch.empty((rank, in_features), dtype=torch.float32).uniform_(-bound, bound, generator=gen)
        b = torch.zeros((out_features, rank), dtype=torch.float32)
        prefix = f"base_model.model.{module_name}"
        tensors[f"{prefix}.lora_A.weight"] = a
        tensors[f"{prefix}.lora_B.weight"] = b

    if not tensors:
        raise RuntimeError(f"No matching LoRA target modules found in {base_model}")

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})

    adapter_config = {
        "auto_mapping": None,
        "base_model_name_or_path": str(base_model),
        "bias": "none",
        "exclude_modules": None,
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": alpha,
        "lora_bias": False,
        "lora_dropout": dropout,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": rank,
        "revision": None,
        "target_modules": list(TARGET_MODULES),
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2) + "\n", encoding="utf-8"
    )
    return len(tensors)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a zero-delta PEFT LoRA starter adapter from a merged model.")
    parser.add_argument("--base", type=Path, required=True, help="Path to merged base/SFT model directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for the zero-delta LoRA adapter")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    n = init_lora_zero(
        args.base.resolve(),
        args.out.resolve(),
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        seed=args.seed,
    )
    print(f"init_lora_zero: wrote {n} tensors (rank={args.rank}, alpha={args.alpha}) to {args.out}")


if __name__ == "__main__":
    main()
