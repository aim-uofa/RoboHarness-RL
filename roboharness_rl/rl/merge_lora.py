"""Merge a LoRA checkpoint  into the base Qwen3.5 weights -> a standalone model dir for vLLM.

    python -m roboharness_rl.rl.merge_lora --base <base model dir> --adapter <ckpt/epoch-N> --out <merged dir>
Tokenizer/processor/chat-template files are copied from the base model so serving matches the base exactly.
"""
import argparse
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

COPY = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
        "preprocessor_config.json", "video_preprocessor_config.json", "generation_config.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageTextToText.from_pretrained(a.base, local_files_only=True, dtype=torch.bfloat16,
                                                        device_map={"": device})
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    if device != "cpu":
        model = model.to("cpu")
    a.out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(a.out, safe_serialization=True, max_shard_size="5GB")
    for name in COPY:
        if (a.base / name).exists():
            shutil.copy2(a.base / name, a.out / name)
    print(f"merged {a.adapter} -> {a.out}")


if __name__ == "__main__":
    main()
