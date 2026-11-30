"""verl agent loop that REPLAYS recorded LiteHarness episodes (roboharness_rl.rl.episode_rows output) as per-call training rows.

Offline half of the LiteHarness -> verl path (the online half submits a group of LiteHarness episodes to the rollout service and waits;
same row construction). Each dataset row (task, seed_index) consumes the next unused episode file for that initial
state from ROBOHARNESS_REPLAY_ROOT/<task>__s<seed>/*.json (a Ray actor keeps the cursor across agent-loop workers). Each
recorded call becomes one AgentLoopOutput: prompt ids are rebuilt from the call's exact LiteHarness request (messages + tools +
images) with verl's chat-template builder so the multimodal inputs line up, and compared with the token ids vLLM
reported at rollout (metric roboharness_replay/prompt_mismatch, like Agent Lightning's template/retoken mismatch); response
ids and logprobs are the recorded ones (never re-tokenized). Reward = LiteHarness's official verdict; advantages: GRPO
(roboharness_rl/rl/grpo.py, from the extra fields roboharness_success and roboharness_task).

Rows whose prompt exceeds rollout.prompt_length are dropped (counted in roboharness_replay/prompt_too_long): that is the
context-window problem the windowed LiteHarness context is for, made visible.
"""
from __future__ import annotations

import asyncio
import base64
import glob
import io
import json
import logging
import os
from typing import Any

import ray
from roboharness_rl.rl.replay_validation import require_prompt_match
from PIL import Image
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput

logger = logging.getLogger(__name__)
REPLAY_ROOT = os.environ.get("ROBOHARNESS_REPLAY_ROOT", "")


ROW_CONCURRENCY = int(os.environ.get("ROBOHARNESS_REPLAY_ROW_CONCURRENCY", "8"))


REPLAY_PROCS = int(os.environ.get("ROBOHARNESS_REPLAY_PROCS", "0") or 0)
DROP_MISMATCH = os.environ.get("ROBOHARNESS_REPLAY_DROP_MISMATCH", "0") == "1"


ROWS_PER_EPISODE = int(os.environ.get("ROBOHARNESS_ROWS_PER_EPISODE", "0") or 0)
ROWS_SEED = os.environ.get("ROBOHARNESS_ROWS_SEED", "0")


@ray.remote
class ReplayCursor:
    """Hands out each recorded episode file at most once per (task, seed)."""

    def __init__(self, root: str):
        self.root, self.used = root, set()

    def next(self, task: str, seed: int):
        files = sorted(glob.glob(os.path.join(self.root, f"{task}__s{seed}", "*.json")))
        for f in files:
            if f not in self.used:
                self.used.add(f)
                return f
        return None


def _vllm_tool_order(tools):
    """Tool definitions in the key order vLLM's OpenAI server renders them with (its pydantic models: type, function;
    name, description, parameters). LiteHarness's canonical request artifacts store keys sorted alphabetically, and the chat
    template serializes dicts in insertion order, so the rebuilt prompt had the same tokens in a different order
    ."""
    out = []
    for t in tools or []:
        fn = t.get("function") or {}
        f = {k: fn[k] for k in ("name", "description", "parameters") if k in fn}
        f.update({k: v for k, v in fn.items() if k not in f})
        item = {"type": t.get("type", "function"), "function": f}
        item.update({k: v for k, v in t.items() if k not in item})
        out.append(item)
    return out


def _to_verl_messages(messages):
    """OpenAI-style messages with image_url data URLs -> verl content parts with PIL images (decoded from the same
    JPEG bytes the harness sends to a served model)."""
    out = []
    for m in messages:


        extra = {k: v for k, v in m.items() if k not in ("role", "content")}
        if m.get("content") is None or isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m.get("content") or "", **extra})
            continue
        parts = []
        for p in m["content"]:
            if p.get("type") == "image_url":
                b = base64.b64decode(p["image_url"]["url"].split(",", 1)[1])
                parts.append({"type": "image", "image": Image.open(io.BytesIO(b)).convert("RGB")})
            else:
                parts.append({"type": "text", "text": p.get("text", "")})
        out.append({"role": m["role"], "content": parts, **extra})
    return out


def _vllm_tool_call_order(messages):
    """Assistant tool_calls in the key order vLLM renders them with (id, type, function: name, arguments)."""
    for m in messages:
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        calls = []
        for c in m["tool_calls"]:
            fn = dict(c.get("function") or {})
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"])
                except ValueError:
                    pass
            f = {k: fn[k] for k in ("name", "arguments") if k in fn}
            f.update({k: v for k, v in fn.items() if k not in f})
            item = {k: c[k] for k in ("id", "type") if k in c}
            item["function"] = f
            item.update({k: v for k, v in c.items() if k not in item})
            calls.append(item)
        m["tool_calls"] = calls
    return messages


def _load_json(path: str):
    with open(path) as f:
        return json.load(f)


def _image_bytes(messages) -> list[bytes]:
    """The JPEG bytes of every image of an OpenAI-style request, in message order (what _to_verl_messages decodes)."""
    out = []
    for m in messages:
        if isinstance(m.get("content"), list):
            for p in m["content"]:
                if p.get("type") == "image_url":
                    out.append(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]))
    return out


_PROC_BUILDER = None


def _proc_init(model_path: str, trust_remote_code: bool, hf_model_type, chat_template_kwargs, mm_processor_kwargs):
    """Runs once in every pool process: the same tokenizer, processor and Continuous Token builder as the agent-loop
    worker (verl.workers.config.model builds them the same way from the model path)."""
    global _PROC_BUILDER
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    from verl.utils.tokenizer import hf_processor, hf_tokenizer
    from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder
    tok = hf_tokenizer(model_path, trust_remote_code=trust_remote_code)
    proc = hf_processor(model_path, trust_remote_code=trust_remote_code)
    _PROC_BUILDER = create_continuous_token_builder(tok, hf_model_type=hf_model_type,
                                                    chat_template_kwargs=chat_template_kwargs or {},
                                                    mm_processor_kwargs=mm_processor_kwargs or {}, processor=proc)


def _proc_build(request_path: str):
    """Rebuild one row in a pool process: (prompt token ids, JPEG bytes of its images)."""
    req = _load_json(request_path)
    msgs = _vllm_tool_call_order(_to_verl_messages(req["messages"]))
    images = [p["image"] for m in msgs if isinstance(m.get("content"), list)
              for p in m["content"] if p.get("type") == "image"]
    prompt_ids = _PROC_BUILDER.build_initial_tokens(msgs, tools=_vllm_tool_order(req.get("tools")),
                                                    images=images or None, mm_inputs_out={})
    return list(prompt_ids), _image_bytes(req["messages"])


def _plain(kw):
    from omegaconf import OmegaConf
    if kw is None:
        return {}
    if OmegaConf.is_config(kw):
        return OmegaConf.to_container(kw, resolve=True)
    return {k: (OmegaConf.to_container(v, resolve=True) if OmegaConf.is_config(v) else v) for k, v in dict(kw).items()}


_POOL = None


def _shared_pool(model_cfg, data_cfg):
    """The process pool of this agent-loop worker process (created once; later agent loop instances reuse it)."""
    global _POOL
    if _POOL is not None:
        return _POOL
    import concurrent.futures
    import multiprocessing
    path = model_cfg.path
    trust = bool(model_cfg.get("trust_remote_code", False))
    hf_model_type = None
    try:
        from transformers import AutoConfig
        hf_model_type = AutoConfig.from_pretrained(path, trust_remote_code=trust).model_type
    except Exception as e:
        logger.warning(f"replay pool: could not read model_type from {path}: {e}")
    _POOL = concurrent.futures.ProcessPoolExecutor(
        max_workers=REPLAY_PROCS, mp_context=multiprocessing.get_context("spawn"), initializer=_proc_init,
        initargs=(path, trust, hf_model_type, _plain(data_cfg.get("apply_chat_template_kwargs", {})),
                  _plain(data_cfg.get("mm_processor_kwargs", {}))))
    logger.info(f"replay rebuild in a pool of {REPLAY_PROCS} processes per agent-loop worker (ROBOHARNESS_REPLAY_PROCS)")
    return _POOL


def _cursor(root: str):
    return ReplayCursor.options(name="roboharness_replay_cursor", namespace="roboharness", get_if_exists=True,
                                lifetime="detached").remote(root)


class ReplayAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length
        if not REPLAY_ROOT:
            raise RuntimeError("ROBOHARNESS_REPLAY_ROOT is not set (directory of <task>__s<seed>/*.json episode files)")


        builder = getattr(self, "continuous_token_builder", None)
        if builder is not None and getattr(builder, "mm_processor_kwargs", None):
            from omegaconf import OmegaConf
            kw = builder.mm_processor_kwargs
            builder.mm_processor_kwargs = OmegaConf.to_container(kw, resolve=True) if OmegaConf.is_config(kw) else\
                {k: (OmegaConf.to_container(v, resolve=True) if OmegaConf.is_config(v) else v) for k, v in dict(kw).items()}
        self.cursor = _cursor(REPLAY_ROOT)


        self.pool = _shared_pool(self.config.actor_rollout_ref.model, self.data_config) if REPLAY_PROCS > 0 else None

    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> list[AgentLoopOutput]:
        ei = kwargs.get("extra_info") or {}
        step = int(kwargs.get("global_steps", 0) or 0)
        task = ei["task"]
        seed = int(ei["seed_index"] if ei.get("seed_index") is not None else ei["trial"])
        path = await self.cursor.next.remote(task, seed)
        if path is None:
            raise RuntimeError(f"no unused recorded episode for {task} seed {seed} under {REPLAY_ROOT}")
        with open(path) as f:
            ep = json.load(f)
        if ROWS_PER_EPISODE and len(ep["rows"]) > ROWS_PER_EPISODE:
            import random
            keep = sorted(random.Random(f"{ROWS_SEED}:{os.path.basename(path)}").sample(range(len(ep["rows"])), ROWS_PER_EPISODE))
            ep["rows"] = [ep["rows"][i] for i in keep]
        sem = asyncio.Semaphore(ROW_CONCURRENCY if self.pool is None else 2 * REPLAY_PROCS)

        async def build_in_pool(row):
            async with sem:
                prompt_ids, jpegs = await self.loop.run_in_executor(self.pool, _proc_build, row["request_path"])
            mm = {"images": [Image.open(io.BytesIO(b)).convert("RGB") for b in jpegs]} if jpegs else {}
            if mm and len(prompt_ids) > self.prompt_length:
                return None
            return prompt_ids, mm

        async def build(row):
            if self.pool is not None:
                return await build_in_pool(row)
            req = await self.loop.run_in_executor(None, _load_json, row["request_path"])
            msgs = _vllm_tool_call_order(_to_verl_messages(req["messages"]))


            mm = {"images": [p["image"] for m in msgs if isinstance(m.get("content"), list)
                             for p in m["content"] if p.get("type") == "image"]}
            if not mm["images"]:
                mm = {}
            mm_inputs: dict[str, Any] = {}
            async with sem:
                try:
                    prompt_ids = await self.ct_build_initial_tokens(msgs, tools=_vllm_tool_order(req.get("tools")),
                                                                    images=mm.get("images"), mm_inputs_out=mm_inputs)
                except ValueError as e:
                    if "exceeding" not in str(e):
                        raise
                    return None
            return prompt_ids, mm

        built = await asyncio.gather(*(build(row) for row in ep["rows"]))
        outputs, mismatch, too_long = [], 0, 0
        for row, b in zip(ep["rows"], built):
            if b is None:
                too_long += 1
                continue
            prompt_ids, mm = b
            if prompt_ids != row["prompt_token_ids"]:
                if os.environ.get("ROBOHARNESS_REPLAY_STRICT_PROMPT", "1") == "1":
                    require_prompt_match(prompt_ids, row["prompt_token_ids"])
                mismatch += 1
                if DROP_MISMATCH:
                    continue
                rec = row["prompt_token_ids"]
                first = next((i for i, (a, b) in enumerate(zip(prompt_ids, rec)) if a != b), min(len(prompt_ids), len(rec)))
                if mismatch <= 2:
                    logger.warning(f"replay prompt mismatch: rebuilt {len(prompt_ids)} vs recorded {len(rec)} tokens, "
                                   f"first difference at {first}; rebuilt[{first}:{first+8}]={prompt_ids[first:first+8]} "
                                   f"recorded={rec[first:first+8]} ({row['request_path']})")
            if len(prompt_ids) > self.prompt_length:
                too_long += 1
                continue
            resp = list(row["response_token_ids"])[: self.response_length]
            lp = row.get("response_logprobs")
            outputs.append(AgentLoopOutput(
                prompt_ids=prompt_ids, response_ids=resp, response_mask=[1] * len(resp),
                response_logprobs=list(lp)[: len(resp)] if lp else None,
                multi_modal_data=mm, num_turns=2 * (len(outputs) + 1),
                metrics={"generate_sequences": 0.0, "tool_calls": 0.0, "num_preempted": -1},
                extra_fields={"turn_scores": [], "tool_rewards": [], "min_global_steps": step, "max_global_steps": step,
                              "roboharness_turn": row["idx"] + 1, "roboharness_truncated": bool(row.get("truncated")),
                              "roboharness_success": bool(ep.get("success", ep["reward"] >= 0.5)), "roboharness_task": task,
                              "roboharness_reward": float(ep["reward"]), "roboharness_invalid": bool(row.get("invalid")),
                              "roboharness_n_turns": len(ep["rows"]), "roboharness_out": ep["run_dir"]}))
        if not outputs:
            raise RuntimeError(f"replayed episode {path} has no usable rows (too long {too_long}, total {len(ep['rows'])})")
        reward = float(ep["reward"])
        outputs[-1].reward_score = reward
        outputs[-1].extra_fields["reward_extra_info"] = {"success": reward, "task_success": reward,
                                                         "n_turns": len(outputs)}
        for o in outputs:
            o.extra_fields["roboharness_replay/prompt_mismatch"] = mismatch
            o.extra_fields["roboharness_replay/prompt_too_long"] = too_long
        if mismatch or too_long:
            logger.warning(f"replay {path}: prompt mismatch {mismatch}, too long {too_long}, rows {len(outputs)}")
        return outputs
