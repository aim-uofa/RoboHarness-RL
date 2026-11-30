"""Per-step LoRA export (knob ``lora_export_dir``): after every update the trained adapter is written as a PEFT
adapter dir <lora_export_dir>/lora_step<N> (tensors from the training adapter "default", dtypes/names/shapes checked
against the initial adapter, the other files copied from it), small enough to keep every step for evaluation.
Full FSDP checkpoints stay at trainer.save_freq for resuming.
All ranks take part (each LoRA DTensor is all-gathered); rank 0 writes. A failure is logged, never raised."""

import os
import shutil

import torch.distributed as dist


def export_lora(module, out_dir: str, init_dir: str) -> None:
    from safetensors.torch import load_file, save_file

    full = {}
    for name, p in module.named_parameters():
        if "lora_" not in name or ".default." not in name:
            continue
        t = p.full_tensor() if hasattr(p, "full_tensor") else p.data
        if dist.get_rank() == 0:
            full[name.replace(".default.weight", ".weight")] = t.detach().float().cpu()
    if dist.get_rank() != 0:
        return
    try:
        base = load_file(os.path.join(init_dir, "adapter_model.safetensors"))
        if set(full) != set(base) or any(full[k].shape != base[k].shape for k in base):
            raise RuntimeError(f"LoRA layout mismatch: {len(full)} trained vs {len(base)} initial tensors")
        tmp = out_dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for f in os.listdir(init_dir):
            if f not in ("adapter_model.safetensors", "trainer_state.pt") and os.path.isfile(os.path.join(init_dir, f)):
                shutil.copy(os.path.join(init_dir, f), tmp)
        save_file({k: v.to(base[k].dtype).contiguous() for k, v in full.items()},
                  os.path.join(tmp, "adapter_model.safetensors"), metadata={"format": "pt"})
        shutil.rmtree(out_dir, ignore_errors=True)
        os.replace(tmp, out_dir)
    except Exception as e:
        print(f"roboharness lora export to {out_dir} failed: {e!r}", flush=True)
