"""LiteHarness episode (its run dir) + proxy record (roboharness_rl.rl.recording_proxy) -> per-call training rows.

An LiteHarness run records every model request exactly: agent-events.jsonl pairs provider_request (canonical request artifact:
{messages, tools, ...} under native/agent-artifacts) with provider_response (the parsed assistant message and the
provider's usage). The proxy records, per call, the token ids the policy actually saw and produced (vLLM
return_token_ids) and the response logprobs. The two are matched by order within one tag (one tag per LiteHarness process),
and every pair is checked: same assistant text and tool calls, and the harness's reported input token count equals the
proxy's prompt length (Polar's "token-faithful" invariant: trainable tokens are the sampled ones, never re-tokenized
text). Reward: LiteHarness's official verdict (official_verdict event, else result.json environment_status.reason).

    python -m roboharness_rl.rl.episode_rows RUN_DIR --record RECORD_DIR --tag TAG --task T --seed S --out episode.json

Output (one episode): {"task", "seed", "run_dir", "tag", "reward", "success", "n_calls", "checks": {...},
    "rows": [{"idx", "request_path", "tools_sha256", "prompt_token_ids", "response_token_ids", "response_logprobs",
              "finish_reason", "truncated", "n_prompt_tokens", "n_response_tokens"}]}
request_path is the LiteHarness artifact with the exact messages (images included) of that call, for the replay loop.
"""
from __future__ import annotations

import argparse
import json, re
import os
from typing import Any


def exchanges(run_dir: str) -> list[dict[str, Any]]:
    """[{request_path, request_event, model_call_id, response}] in call order (rejected provider outputs are kept, flagged)."""
    out, pending = [], {}
    with open(os.path.join(run_dir, "agent-events.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            if e["type"] == "provider_request":
                ref = e["payload"].get("canonical_request_ref") or {}
                pending[e.get("model_call_id")] = {"request_path": os.path.join(run_dir, ref.get("path", "")),
                                                   "request_event": e["payload"], "model_call_id": e.get("model_call_id")}
            elif e["type"] == "provider_response":
                item = pending.pop(e.get("model_call_id"), {"request_path": None, "request_event": None})
                item["response"] = e["payload"]
                out.append(item)
    return out


def proxy_calls(record_dir: str, tag: str) -> list[dict[str, Any]]:
    path = os.path.join(record_dir, tag, "calls.jsonl")
    with open(path) as f:
        calls = [json.loads(l) for l in f if l.strip()]
    calls.sort(key=lambda c: c["idx"])
    return calls


STRICT_TOOL_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
INVALID_TOOL_NAME = "invalid_tool_name"


def sanitize_tool_name(name: Any) -> str:
    """A tool name as LiteHarness saw it: junk names (template markup, newlines, CJK, dots) are replaced
    by the proxy with INVALID_TOOL_NAME so LiteHarness refuses them through the ordinary tool_unavailable path instead of
    tripping its cache-prefix check ."""
    name = "" if name is None else str(name)
    return name if STRICT_TOOL_NAME.fullmatch(name) else INVALID_TOOL_NAME


def refused_calls(run_dir: str) -> set[str]:
    """model_call_ids whose tool call LiteHarness refused as tool_unavailable (unknown or disabled tool name)."""
    out: set[str] = set()
    with open(os.path.join(run_dir, "agent-events.jsonl")) as f:
        for line in f:
            if '"tool_result"' not in line:
                continue
            e = json.loads(line)
            if e.get("type") != "tool_result" or e.get("payload", {}).get("ok", True):
                continue
            ref = e.get("artifact_ref") or {}
            try:
                with open(os.path.join(run_dir, str(ref.get("path", "")))) as g:
                    err = (json.load(g) or {}).get("error") or {}
            except (OSError, ValueError):
                continue
            if err.get("code") == "tool_unavailable" and e.get("model_call_id"):
                out.add(e["model_call_id"])
    return out


MUTATION_TOOLS = frozenset({"grasp_execute", "move_pose", "move_to", "recover_pose", "rotate_pitch", "rotate_wrist",
                            "set_gripper", "wait_ticks", "place_execute", "place_resume", "finish_episode"})


def stall_after_failed_check(run_dir: str, free: int = 4) -> dict[str, int]:
    """Read-only calls made after a check_task=false result without any world action, per run of them.

    Returns {"runs": number of such runs, "longest": longest run, "excess": sum over runs of max(0, run - free)}.
    A run starts at the first model call after a failed check and ends at the next world action (MUTATION_TOOLS) or
    the episode's end; later failed checks inside the run do not restart it (the policy can alternate
    check_task with vision_segment / vision_ground on one observation until the budget is spent)."""
    names, failed = [], []
    with open(os.path.join(run_dir, "agent-events.jsonl")) as f:
        for line in f:
            if '"provider_response"' not in line and '"tool_result"' not in line:
                continue
            e = json.loads(line)
            if e["type"] == "provider_response":
                calls = (e["payload"].get("message") or {}).get("tool_calls") or []
                names.append({((c.get("function") or {}).get("name")) for c in calls})
                failed.append(False)
            elif e["type"] == "tool_result" and e["payload"].get("name") == "check_task" and names:
                ref = e.get("artifact_ref") or {}
                path = os.path.join(run_dir, str(ref.get("path", "")))
                try:
                    with open(path) as g:
                        failed[-1] = json.load(g).get("task_success") is False
                except (OSError, ValueError):
                    pass
    runs, run, active = [], 0, False
    for tools, fail in zip(names, failed):
        if active:
            if tools & MUTATION_TOOLS:
                runs.append(run); active, run = False, 0
            else:
                run += 1
        if fail and not active:
            active, run = True, 0
    if active:
        runs.append(run)
    return {"runs": len(runs), "longest": max(runs) if runs else 0, "excess": sum(max(0, r - free) for r in runs)}


def verdict(run_dir: str) -> tuple[float, dict[str, Any]]:
    """(reward, info): 1.0 on LiteHarness's official success, else 0.0; minus the stall penalty when ROBOHARNESS_STALL_PENALTY > 0
    (roboharness_rl/rl/config.py): penalty * min(excess, cap) / cap, excess from stall_after_failed_check."""
    from roboharness_rl.rl.config import knob
    info: dict[str, Any] = {}
    with open(os.path.join(run_dir, "agent-events.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            if e["type"] == "official_verdict":
                info["official_verdict"] = e["payload"]
    try:
        with open(os.path.join(run_dir, "result.json")) as f:
            res = json.load(f)
        info["environment_status"] = res.get("environment_status")
        info["decisions"], info["model_calls"] = res.get("decisions"), res.get("model_calls")
    except FileNotFoundError:
        res = {}
    v = info.get("official_verdict") or {}
    success = v.get("task_success")
    if success is None:
        success = v.get("success")
    if success is None:
        success = (res.get("environment_status") or {}).get("reason") == "official_success"
    reward = 1.0 if success else 0.0
    penalty = float(knob("stall_penalty"))
    if penalty > 0:
        stall = stall_after_failed_check(run_dir, free=int(knob("stall_free")))
        cap = max(1, int(knob("stall_cap")))
        info["stall"] = stall
        info["stall_penalty"] = penalty * min(stall["excess"], cap) / cap
        reward -= info["stall_penalty"]
    return reward, info


def _tool_calls(msg: dict | None) -> list[tuple[str, str]]:
    out = []
    for tc in (msg or {}).get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        try:
            args = json.dumps(json.loads(args), sort_keys=True) if isinstance(args, str) else json.dumps(args, sort_keys=True)
        except Exception:
            args = str(args)
        out.append((sanitize_tool_name(fn.get("name", "")), args))
    return out


def _same_reply(harness_msg: dict | None, proxy_msg: dict | None) -> bool:
    a, b = harness_msg or {}, proxy_msg or {}
    return (a.get("content") or "") == (b.get("content") or "") and _tool_calls(a) == _tool_calls(b)


def build_episode(run_dir: str, record_dir: str, tag: str, task: str, seed: int) -> dict[str, Any]:
    from pathlib import Path
    from roboharness_rl.eval.admission import admission_reasons

    reasons = admission_reasons(Path(run_dir))
    if reasons:
        raise ValueError(f"Replay requires a valid episode: {run_dir}: {', '.join(reasons)}")
    ex, calls = exchanges(run_dir), proxy_calls(record_dir, tag)


    failed = sum(1 for c in calls if c.get("status") != 200 or c.get("error"))
    calls = [c for c in calls if c.get("status") == 200 and not c.get("error")]
    reward, info = verdict(run_dir)
    refused = refused_calls(run_dir)
    checks = {"n_exchanges": len(ex), "n_calls": len(calls), "reply_mismatch": 0, "prompt_len_mismatch": 0,
              "response_len_mismatch": 0, "no_token_ids": 0, "rejected": 0, "error_calls": failed}
    rows = []
    for k, (e, c) in enumerate(zip(ex, calls)):
        choice = (c.get("choices") or [{}])[0]
        resp = e.get("response") or {}
        if resp.get("accepted") is False:
            checks["rejected"] += 1
        if c.get("status") != 200 or c.get("error"):
            checks["error_calls"] += 1
        if not _same_reply(resp.get("message"), choice.get("message")):
            checks["reply_mismatch"] += 1
        p_ids, r_ids = c.get("prompt_token_ids"), choice.get("token_ids")
        if p_ids is None or r_ids is None:
            checks["no_token_ids"] += 1
            continue
        usage = c.get("usage") or {}
        harness_in = ((resp.get("usage") or {}).get("input_tokens"))
        if usage.get("prompt_tokens") not in (None, len(p_ids)) or (harness_in not in (None, len(p_ids))):
            checks["prompt_len_mismatch"] += 1
        if usage.get("completion_tokens") not in (None, len(r_ids)):
            checks["response_len_mismatch"] += 1
        raw_names = [((tc.get("function") or {}).get("name") or "") for tc in (choice.get("message") or {}).get("tool_calls") or []]
        junk = any(not STRICT_TOOL_NAME.fullmatch(str(n)) for n in raw_names)
        invalid_kind = "junk" if junk else ("refused" if e.get("model_call_id") in refused else None)
        rows.append({"idx": k, "request_path": e.get("request_path"), "tools_sha256": c["request"].get("tools_sha256"),
                     "invalid": invalid_kind is not None, "invalid_kind": invalid_kind,
                     "prompt_token_ids": p_ids, "response_token_ids": r_ids,
                     "response_logprobs": choice.get("logprobs"), "finish_reason": choice.get("finish_reason"),
                     "truncated": choice.get("finish_reason") == "length",
                     "n_prompt_tokens": len(p_ids), "n_response_tokens": len(r_ids)})
    official = (info.get("official_verdict") or {}).get("task_success")
    return {"task": task, "seed": int(seed), "run_dir": os.path.abspath(run_dir), "tag": tag, "reward": reward,
            "success": bool(official) if official is not None else reward >= 0.5,
            "n_calls": len(rows), "n_invalid": sum(1 for r in rows if r.get("invalid")),
            "verdict": info, "checks": checks, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--record", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ep = build_episode(a.run_dir, a.record, a.tag, a.task, a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(ep, f)
    print(json.dumps({k: ep[k] for k in ("task", "seed", "reward", "n_calls", "checks")}))


if __name__ == "__main__":
    main()
