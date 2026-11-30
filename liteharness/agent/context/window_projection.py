# SPDX-License-Identifier: Apache-2.0
# Modified extraction: integrated context projection and shared prompt profiles.
"""Hierarchical memory projection owned by the native context pipeline.

Derived and modified from ORA (Apache License 2.0); see third_party/NOTICE.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from liteharness.agent.composition.prompts import prompt_profiles


WINDOW_TAIL_FIELD = "window_exact_tail_action_steps"
WINDOW_DIGEST_FIELD = "window_digest_max_chars"
WINDOW_RECORD_SCHEMA = "liteharness.context-window-projection.v3"
MODEL_INPUT_CONTRACT = "historical_v1"
QUERY_FILTER_EVIDENCE_SCHEMA = "liteharness.window-query-filter-evidence.v1"
WINDOW_READ_ONLY_TAIL_FIELD = "window_read_only_tail_per_step"
WINDOW_OBS_MAX_FIELD = "window_observation_max_chars"
WINDOW_TOOL_DESC_FIELD = "window_tool_description_max_chars"
WINDOW_PARAM_DESC_FIELD = "window_tool_parameter_description_max_chars"
WINDOW_LEDGER_FIELD = "window_attempt_ledger_lines"
WINDOW_PREFIX_FIELD = "window_prefix_profile"
PREFIX_PROFILE_ENV = "LITEHARNESS_CONTEXT_PROFILE"
WINDOW_IMAGE_CAP = 24
IMAGES_OMITTED_NOTE = "[images omitted: superseded by a later step]"
DIGESTED_OBSERVATION_PREFIX = "[earlier"
OBSERVATION_PREFIX = '{"comparison"'
OBSERVATION_PREFIX_DEDUP = '{"current_actual"'
STUDENT_TOOL_DESC_CHARS = 400
STUDENT_PARAM_DESC_CHARS = 100
LEDGER_HEADER = "Failed attempts so far (a record kept by the harness, oldest first; not advice):"
LEDGER_SUCCESS_STATUSES = frozenset({"reached", "completed", "executed", "submitted", "success"})


OBSERVATION_DROP_KEYS = frozenset({
    "camera_geometry", "acceptance_checks", "acceptance_evidence_status", "synchronization",
    "command_preservation", "hold_controller", "planning_diagnostics", "topk_selection", "timings_s",
    "plan_validation", "trajopt_attempts", "errors", "candidate_outcomes", "motion_strategy", "executor",
    "interpolation_dt_s", "goalset_index", "used_graph", "valid_query", "inactive_arm_drift",
    "plan_artifact_recorded", "controller_tracking", "attempts", "path_steps", "instruction",
})


RESULT_DROP_KEYS = frozenset({
    "diagnostics", "perception_evidence", "image_mapping", "render_dimensions", "resampling", "source_dimensions",
    "crop_xyxy", "method", "inlier_point_count", "mask_pixel_count", "depth_inlier_fraction", "depth_valid_fraction",
    "largest_extent_axis_world", "middle_extent_axis_world", "smallest_extent_axis_world", "aabb_min_xyz_m",
    "aabb_max_xyz_m", "backend", "claim_boundary", "grounding_ref", "overlay",
})

TOOL_DESCRIPTION_DROP_SECTIONS = ("Does not", "On error")

ASSISTANT_CONTENT_CHARS = 300
ASSISTANT_ARGUMENT_CHARS = 300
STRING_VALUE_CHARS = 160
LIST_ITEMS = 3


KEEP_KEYS = frozenset({
    "status", "success", "task_success", "ok", "outcome", "reason", "message", "failure_code", "failure_stage", "physical_cause",
    "rejection_code", "refusal", "refused", "error_type", "action", "action_summary", "skill", "stage",
    "candidate_id", "target_ref", "observation_id", "rank", "backend_score", "score", "center_xyz_m",
    "extent_xyz_m", "bbox_xyxy", "support_z_m", "mid_height_z_m", "height_above_support_m", "aperture_m",
    "opening_m", "held", "holding", "verified", "lift_m", "lifted_m", "reached", "residual", "within_tolerance",
    "translation_m", "orientation_deg", "position_m", "orientation_xyzw", "arm", "camera", "text",
    "committed_sequence", "selected_variant_id", "farthest_reachable_fraction", "nearest_reachable_orientation",
    "remaining", "count", "name", "value", "values", "mark_count", "solved_count", "failed_count",
})

LIST_KEYS = frozenset({
    "candidates", "candidate_outcomes", "driving_stages", "acceptance_checks", "stage_summaries",
    "probed_stages", "arms", "targets", "outputs", "bindings", "points", "matches", "samples", "world_points",
    "results", "values_out", "candidate_previews",
    "marks",
})
MAX_DEPTH = 6


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def _scalar(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return _cut(value, STRING_VALUE_CHARS)
    return None


def _scalar_list(value: Sequence[Any]) -> list[Any] | None:
    out = []
    for item in value[:12]:
        if isinstance(item, (list, tuple)):
            inner = _scalar_list(item)
            if inner is None:
                return None
            out.append(inner)
        else:
            s = _scalar(item)
            if s is None and item is not None:
                return None
            out.append(s)
    return out


LIST_ITEMS_MEASURED = 8
_ITEM_DROP = frozenset({"method", "inlier_point_count", "mask_pixel_count", "depth_inlier_fraction",
                        "depth_valid_fraction", "largest_extent_axis_world", "middle_extent_axis_world",
                        "smallest_extent_axis_world", "aabb_min_xyz_m", "aabb_max_xyz_m", "render_dimensions",
                        "resampling", "source_dimensions", "crop_xyxy", "image_mapping", "valid_count",
                        "principal_axes_world", "principal_axis_world", "principal_extents_m",
                        "primary_component_fraction", "scope", "frame", "middle_extent_m", "largest_extent_m",
                        "smallest_extent_m", "mid_height_z_m", "support_z_m", "source_bbox_xyxy",
                        "overlay_sha256", "sha256", "mask_summary", "support_height_basis", "support_point_count",
                        "valid_depth_component_count", "valid_depth_point_count",


                        "error_message", "action_workspace_inside", "action_workspace_use", "colour_rgb",
                        "next_views", "views",
                        "quality_method", "quality_depth_m", "quality_max_support_deviation_m",
                        "quality_rejected_samples", "quality_supporting_samples", "quality_valid_samples",
                        "quality_window_radius_px", "source_index", "verification_distance_m"})


def _digest_item(item: Any, depth: int = 0) -> Any:
    'A measured list item (a point, a candidate, a stage): every scalar and short numeric list it carries,\n    provenance keys dropped, nested mappings one level deeper.'
    if not isinstance(item, Mapping):
        return _scalar(item) if not isinstance(item, (list, tuple)) else _scalar_list(item)
    out: dict[str, Any] = {}
    for raw_key, value in item.items():
        key = str(raw_key)
        if key in _ITEM_DROP:
            continue
        if isinstance(value, Mapping):
            if depth < 2:
                sub = _digest_item(value, depth + 1)
                if sub:
                    out[key] = sub
        elif isinstance(value, (list, tuple)):
            lst = _scalar_list(value)
            if lst is not None and len(json.dumps(lst)) <= 120:
                out[key] = lst
        else:
            out[key] = _scalar(value)
    return out


def digest(value: Any, depth: int = 0) -> Any:
    'The decision-relevant subset of a tool result, structure preserved, floats rounded.'
    if depth > MAX_DEPTH:
        return None
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if key in LIST_KEYS and isinstance(item, (list, tuple)):
                items = []
                for element in list(item)[:LIST_ITEMS_MEASURED]:
                    sub = _digest_item(element)
                    if sub not in (None, {}, []):
                        items.append(sub)
                if items:
                    out[key] = items
                continue
            if key in LIST_KEYS and isinstance(item, Mapping):
                sub = digest(item, depth + 1)
                if sub:
                    out[key] = sub
                continue
            if key in KEEP_KEYS:
                if isinstance(item, Mapping):
                    sub = digest(item, depth + 1)
                    if sub:
                        out[key] = sub
                elif isinstance(item, (list, tuple)):
                    lst = _scalar_list(item)
                    if lst is not None:
                        out[key] = lst
                else:
                    out[key] = _scalar(item)
                continue
            if isinstance(item, Mapping):
                sub = digest(item, depth + 1)
                if sub:
                    out[key] = sub
        return out
    if isinstance(value, (list, tuple)):
        return _scalar_list(value)
    return _scalar(value)


def _parse_json(text: Any) -> Any:
    if not isinstance(text, str):
        return None
    stripped = text.lstrip()
    if not stripped.startswith(("{", "[")):
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return None


_SALVAGE_STRING = re.compile(r'"(candidate_id|target_ref|observation_id|status|failure_code|rejection_code)":\s*"([^"]{1,120})"')
_SALVAGE_LIST = re.compile(r'"(center_xyz_m|bbox_xyxy|extent_xyz_m|position_m)":\s*\[([^\]]{1,200})\]')
_SALVAGE_NUMBER = re.compile(r'"(backend_score|rank|aperture_m|height_above_support_m)":\s*(-?[0-9.]+)')


def salvage(text: str) -> dict[str, Any]:
    'Key fields pulled by pattern from a cut preview (a JSON prefix that no longer parses).'
    out: dict[str, list[Any]] = {}
    for key, value in _SALVAGE_STRING.findall(text):
        out.setdefault(key, [])
        if value not in out[key] and len(out[key]) < LIST_ITEMS:
            out[key].append(value)
    for key, body in _SALVAGE_LIST.findall(text):
        try:
            values = [round(float(x), 3) for x in body.split(",")]
        except ValueError:
            continue
        out.setdefault(key, [])
        if len(out[key]) < LIST_ITEMS:
            out[key].append(values)
    for key, number in _SALVAGE_NUMBER.findall(text):
        try:
            value = round(float(number), 3)
        except ValueError:
            continue
        out.setdefault(key, [])
        if len(out[key]) < LIST_ITEMS:
            out[key].append(value)
    return {k: (v[0] if len(v) == 1 else v) for k, v in out.items()}


def digest_tool_result(content: Any, max_chars: int, source: Any = None) -> str:
    "A tool message's content as a cut JSON digest.\n\n    ``source`` is the canonical (not yet externalized) content when the caller has it; otherwise an externalized\n    result is digested from its preview, and a preview cut mid-JSON is salvaged by pattern."
    parsed = _parse_json(source) if isinstance(source, str) else source
    if not isinstance(parsed, (Mapping, list)):
        parsed = _parse_json(content) if isinstance(content, str) else content
    if isinstance(parsed, Mapping) and parsed.get("externalized") is True and isinstance(parsed.get("preview"), str):
        inner = _parse_json(parsed["preview"])
        preview = digest(inner) if isinstance(inner, (Mapping, list)) else salvage(parsed["preview"])
        rendered = json.dumps({"externalized": True, "observation_id": parsed.get("observation_id"),
                               "preview": preview}, ensure_ascii=False, separators=(",", ":"))
    elif isinstance(parsed, Mapping):
        rendered = json.dumps(digest(parsed), ensure_ascii=False, separators=(",", ":"))
    elif isinstance(parsed, list):
        rendered = json.dumps(_scalar_list(parsed), ensure_ascii=False, separators=(",", ":"))
    else:
        rendered = str(content) if content is not None else ""
    return _cut(rendered, max_chars)


def _first_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                return str(block.get("text", ""))
    return ""


def digest_observation(message: Mapping[str, Any]) -> str:
    "One line for an older step's observation: its actual sequence and the effect of the action it reports."
    body = _parse_json(_first_text(message))
    if not isinstance(body, Mapping):
        return "[earlier actual observation omitted]"
    current = body.get("current_actual") if isinstance(body.get("current_actual"), Mapping) else {}
    seq = current.get("actual_sequence")
    effect = body.get("last_action_effect") if isinstance(body.get("last_action_effect"), Mapping) else None
    head = f"[earlier step: actual_sequence {seq}]" if seq is not None else "[earlier step]"
    if not effect:
        return head + " observation body and images omitted."
    parts = []
    action = effect.get("action")
    if action:
        parts.append(f"last action {action}")
    summary = effect.get("action_summary")
    if isinstance(summary, str) and summary:
        parts.append(json.dumps(_cut(summary, STRING_VALUE_CHARS), ensure_ascii=False))
    status = effect.get("status")
    if status and not summary:
        parts.append(f"status {status}")
    for key in ("failure_code", "failure_stage", "physical_cause"):
        item = effect.get(key)
        if isinstance(item, str) and item and item != "unknown":
            parts.append(f"{key} {item}")
    return head + " " + ", ".join(parts) + ". Observation body and images omitted."


def compact_arguments(arguments: Any, limit: int) -> Any:
    "A folded tool call's arguments, shortened but still valid JSON (the Qwen chat template, and so vLLM, parse\n    every assistant tool call's arguments as an object; a string cut mid-JSON would break the student's own\n    requests). Strings are cut, floats rounded, long lists shortened; if still over ``limit`` only short top-level\n    values stay. Arguments that do not parse are returned unchanged."
    if not isinstance(arguments, str) or len(arguments) <= limit:
        return arguments
    parsed = _parse_json(arguments)
    if not isinstance(parsed, Mapping):
        return arguments

    def shrink(v: Any, depth: int = 0) -> Any:
        if isinstance(v, str):
            return _cut(v, 120)
        if isinstance(v, bool) or v is None or isinstance(v, int):
            return v
        if isinstance(v, float):
            return round(v, 4)
        if isinstance(v, (list, tuple)):
            items = [shrink(x, depth + 1) for x in list(v)[:12]]
            return items + (["…"] if len(v) > 12 else [])
        if isinstance(v, Mapping):
            return {str(k): shrink(x, depth + 1) for k, x in list(v.items())[:16]} if depth < 4 else {}
        return str(v)

    out = shrink(parsed)
    rendered = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    if len(rendered) > limit:
        out = {k: v for k, v in out.items() if len(json.dumps(v, ensure_ascii=False)) <= 80}
        rendered = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    return rendered


def _cut_sentence(text: str, limit: int) -> str:
    'Cut at a sentence end before ``limit`` when one lies past half of it; else a hard cut.'
    if limit <= 0 or len(text) <= limit:
        return text
    head = text[:limit]
    for mark in (". ", ".\n", "; "):
        k = head.rfind(mark)
        if k >= limit // 2:
            return head[: k + 1]
    return head[: max(0, limit - 1)] + "…"


def _drop_keys(value: Any) -> Any:
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            key = str(k)
            if key in OBSERVATION_DROP_KEYS:
                continue
            if key == "cameras" and isinstance(v, Mapping):
                out[key] = {cam: {"controlled_point_pixels": _drop_keys(spec.get("controlled_point_pixels"))}
                            for cam, spec in v.items() if isinstance(spec, Mapping) and "controlled_point_pixels" in spec}
                continue
            out[key] = _drop_keys(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_drop_keys(v) for v in value]
    return _scalar(value) if isinstance(value, float) else value


def slim_observation(message: Mapping[str, Any], max_chars: int) -> dict[str, Any]:
    'The observation message with its JSON body stripped of diagnostics (OBSERVATION_DROP_KEYS), floats rounded,\n    cut to ``max_chars`` (falling back to the digest); labels and images of the message stay.'
    item = copy.deepcopy(dict(message))
    content = item.get("content")
    if not isinstance(content, list) or not content:
        return item
    first = content[0]
    if not (isinstance(first, Mapping) and first.get("type") == "text"):
        return item
    body = _parse_json(first.get("text"))
    if not isinstance(body, Mapping):
        return item
    slim = _drop_keys(body)
    rendered = json.dumps(slim, ensure_ascii=False, separators=(",", ":"))
    if max_chars and len(rendered) > max_chars:
        rendered = json.dumps(digest(slim), ensure_ascii=False, separators=(",", ":"))
        rendered = _cut(rendered, max_chars)
    item["content"] = [{"type": "text", "text": rendered}, *content[1:]]
    return item


def _drop_result_keys(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _drop_result_keys(v) for k, v in value.items() if str(k) not in RESULT_DROP_KEYS}
    if isinstance(value, (list, tuple)):
        return [_drop_result_keys(v) for v in value]
    return round(value, 4) if isinstance(value, float) else value


def slim_result(message: Mapping[str, Any]) -> dict[str, Any]:
    'A kept tool result (inside the window, not folded) without provenance keys (RESULT_DROP_KEYS) and with floats\n    rounded to 0.1 mm; externalized previews and non-JSON contents are left as they are.'
    item = copy.deepcopy(dict(message))
    body = _parse_json(item.get("content"))
    if not isinstance(body, Mapping) or body.get("externalized") is True:
        return item
    item["content"] = json.dumps(_drop_result_keys(body), ensure_ascii=False, separators=(",", ":"))
    return item


def _trim_description(text: str, limit: int) -> str:
    parts = re.split(r"\n(?=[A-Z][A-Za-z /-]{1,40}:)", text)
    kept = []
    for part in parts:
        label = re.match(r"([A-Z][A-Za-z /-]{1,40}):", part)
        if label and label.group(1) in TOOL_DESCRIPTION_DROP_SECTIONS:
            continue
        kept.append(part)
    return _cut_sentence("\n".join(kept).strip(), limit)


def _trim_parameter_descriptions(schema: Any, limit: int) -> Any:
    if isinstance(schema, Mapping):
        out = {}
        for k, v in schema.items():
            if k == "description" and isinstance(v, str):
                out[k] = _cut_sentence(v, limit)
            else:
                out[k] = _trim_parameter_descriptions(v, limit)
        return out
    if isinstance(schema, list):
        return [_trim_parameter_descriptions(v, limit) for v in schema]
    return schema


def trim_tools(tools: Sequence[Mapping[str, Any]], desc_max: int, param_desc_max: int,
               rewrites: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    "Advertised tool definitions with shorter prose: a tool named in ``rewrites`` gets that text as its whole\n    description; otherwise the 'Does not' and 'On error' sections are dropped and the rest cut to ``desc_max``\n    characters. Every parameter description is cut to ``param_desc_max``. Names, types, enums, required lists and\n    bounds are untouched, so the Harness's own argument validation is unaffected."
    out = []
    for tool in tools:
        item = copy.deepcopy(dict(tool))
        fn = item.get("function")
        if isinstance(fn, dict):
            if rewrites and fn.get("name") in rewrites:
                fn["description"] = rewrites[fn["name"]]
            elif desc_max and isinstance(fn.get("description"), str):
                fn["description"] = _trim_description(fn["description"], desc_max)
            if param_desc_max and fn.get("parameters") is not None:
                fn["parameters"] = _trim_parameter_descriptions(fn["parameters"], param_desc_max)
        out.append(item)
    return out


def _exchanges(messages: Sequence[Mapping[str, Any]], start: int, end: int) -> list[list[int]]:
    'Message indexes of each exchange after the observation at ``start``: an assistant message and what follows\n    it up to the next assistant message. Messages before the first assistant message form their own group.'
    out: list[list[int]] = []
    current: list[int] | None = None
    for index in range(start + 1, end):
        if messages[index].get("role") == "assistant":
            current = [index]
            out.append(current)
        elif current is not None:
            current.append(index)
        else:
            out.append([index])
    return out


def _exchange_is_read_only(messages: Sequence[Mapping[str, Any]], exchange: Sequence[int],
                           mutation_tools: Sequence[str], lifecycle_tools: Sequence[str]) -> bool:
    head = messages[exchange[0]]
    if head.get("role") != "assistant":
        return False
    calls = head.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return False
    names = {((c.get("function") or {}).get("name") if isinstance(c, Mapping) else None) for c in calls}
    return not (names & set(mutation_tools)) and not (names & set(lifecycle_tools))


def _fold_message(item: dict[str, Any], max_chars: int, source_by_call_id: Mapping[str, Any] | None) -> dict[str, Any] | None:
    'One message of a folded exchange: assistant cut, tool digested, user feedback dropped (None).'
    role = item.get("role")
    if role == "assistant":
        content = item.get("content")
        if isinstance(content, str):
            item["content"] = _cut(content, ASSISTANT_CONTENT_CHARS)
        elif isinstance(content, list):
            item["content"] = _cut(" ".join(
                str(b.get("text", "")) for b in content if isinstance(b, Mapping) and b.get("type") == "text"
            ), ASSISTANT_CONTENT_CHARS)
        calls = item.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                fn = call.get("function") if isinstance(call, Mapping) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn["arguments"] = compact_arguments(fn["arguments"], ASSISTANT_ARGUMENT_CHARS)
        item.pop("reasoning_content", None)
        item.pop("_provider_continuation_state", None)
        return item
    if role == "tool":
        source = (source_by_call_id or {}).get(str(item.get("tool_call_id")))
        item["content"] = digest_tool_result(item.get("content"), max_chars, source=source)
        return item
    if role == "user":
        return None
    return item


def _compact_call(name: str, arguments: Any) -> str:
    "One short phrase for a tool call's arguments: arm and target for motions, candidate for grasps."
    args = _parse_json(arguments) if isinstance(arguments, str) else arguments
    if not isinstance(args, Mapping):
        return ""
    parts = []
    targets = args.get("targets")
    if isinstance(targets, Mapping):
        for arm, spec in targets.items():
            if isinstance(spec, Mapping):
                pos = spec.get("position_m") or spec.get("translation_m")
                if isinstance(pos, (list, tuple)) and len(pos) == 3 and all(isinstance(v, (int, float)) for v in pos):
                    kind = "delta " if "translation_m" in spec and "position_m" not in spec else ""
                    parts.append(f"{arm} -> {kind}({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
                elif spec.get("position_mode") == "hold_current":
                    parts.append(f"{arm} (orientation only)")
                else:
                    parts.append(str(arm))
            else:
                parts.append(f"{arm}={spec}")
    for key in ("candidate_id", "target_ref", "arm", "text", "camera"):
        if key in args and not isinstance(args[key], (Mapping, list)):
            parts.append(f"{key}={args[key]}")
    return _cut(", ".join(parts), 110)


def attempt_ledger(
    materialized: Sequence[Mapping[str, Any]], groups: Sequence[tuple[int, int]], *,
    mutation_tools: Sequence[str], max_lines: int,
) -> str:
    'Every failed action and every refused tool call of the episode so far, one line each.\n\n    The observation that opens group g reports the effect of the action proposed at the end of group g-1; refusals\n    are tool results carrying an ``error`` object. Successes are left out: the ledger is what the policy must not\n    repeat blindly, and it stays a few hundred tokens for a whole episode.'
    if max_lines <= 0 or len(groups) < 2:
        return ""
    mutation = set(mutation_tools)
    entries: list[str] = []
    for g in range(1, len(groups)):
        start_prev, end_prev = groups[g - 1]
        calls: dict[str, tuple[str, Any]] = {}
        last_mutation: tuple[str, Any] | None = None
        for i in range(start_prev, end_prev):
            m = materialized[i]
            if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
                for call in m["tool_calls"]:
                    fn = call.get("function") if isinstance(call, Mapping) else None
                    if not isinstance(fn, Mapping):
                        continue
                    calls[str(call.get("id"))] = (str(fn.get("name")), fn.get("arguments"))
                    if fn.get("name") in mutation:
                        last_mutation = (str(fn.get("name")), fn.get("arguments"))
            elif m.get("role") == "tool":
                body = _parse_json(m.get("content"))
                if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
                    err = body["error"]
                    name, arguments = calls.get(str(m.get("tool_call_id")), (str(m.get("name")), None))
                    detail = _compact_call(name, arguments)
                    msg = err.get("message")
                    entries.append(f"step {g - 1}: {name} {detail} refused: {err.get('code')}"
                                   + (f" ({_cut(str(msg), 90)})" if msg else ""))
        obs = _parse_json(_first_text(materialized[groups[g][0]]))
        eff = obs.get("last_action_effect") if isinstance(obs, Mapping) else None
        if isinstance(eff, Mapping):
            status, code = eff.get("status"), eff.get("failure_code")
            failed = bool(code) or (isinstance(status, str) and status not in LEDGER_SUCCESS_STATUSES)
            if failed:
                name, arguments = last_mutation if last_mutation else (str(eff.get("action")), None)
                detail = _compact_call(name, arguments)
                summary = eff.get("action_summary")
                entries.append(f"step {g - 1}: {name} {detail} -> "
                               + (_cut(str(summary), 110) if summary else str(status))
                               + (f" [{code}]" if code else ""))
    if not entries:
        return ""
    if len(entries) > max_lines:
        entries = [f"(… {len(entries) - max_lines} earlier failed attempts omitted)"] + entries[-max_lines:]
    return LEDGER_HEADER + "\n" + "\n".join("- " + e for e in entries)


def compact_static_facts(body: Mapping[str, Any]) -> dict[str, Any]:
    "The student's static facts: per camera its origin, world axes and image size; the end effectors' axes and"
    facts = body.get("round_static_facts", body) if isinstance(body, Mapping) else {}
    actual = facts.get("current_actual", {}) if isinstance(facts, Mapping) else {}
    cameras: dict[str, Any] = {}
    geometry = actual.get("camera_geometry", {}) if isinstance(actual, Mapping) else {}
    dims = actual.get("view_dimensions", {}) if isinstance(actual, Mapping) else {}
    for name, geo in (geometry.items() if isinstance(geometry, Mapping) else []):
        if not isinstance(geo, Mapping):
            continue
        entry: dict[str, Any] = {}
        origin = geo.get("camera_origin_world_m")
        if isinstance(origin, (list, tuple)):
            entry["origin_world_m"] = [round(float(v), 3) for v in origin]
        axes = geo.get("camera_axes_world")
        if isinstance(axes, Mapping):
            entry["axes_world"] = {k: [round(float(v), 2) for v in vec] for k, vec in axes.items()
                                   if isinstance(vec, (list, tuple))}
        dim = dims.get(name) if isinstance(dims, Mapping) else None
        if isinstance(dim, Mapping):
            entry["image_wh"] = [dim.get("width"), dim.get("height")]
        cameras[name] = entry
    robot = actual.get("public_robot_facts", {}) if isinstance(actual, Mapping) else {}
    effectors: dict[str, Any] = {}
    for arm, spec in (robot.get("end_effectors", {}).items() if isinstance(robot, Mapping) else []):
        if isinstance(spec, Mapping):
            axes = spec.get("axes")
            effectors[arm] = {"axes_world_at_start": {k: [round(float(v), 2) for v in vec] for k, vec in axes.items()}
                              if isinstance(axes, Mapping) else None}
    return {"static_facts": {"cameras": cameras, "end_effectors": effectors,
                             "conventions": {"positions": "world metres", "quaternions": "[x, y, z, w]",
                                             "pixels": "origin top-left, u right, v down",
                                             "gripper_opening": "normalized 0 closed .. 1 open"}}}


def apply_prefix_profile(messages: Sequence[Mapping[str, Any]], profile: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize the direct student prefix and compact round static facts.

    Already-bound student text and already-compact facts are idempotent.
    Source metadata remains available to request and evaluation evidence.
    """
    if profile not in prompt_profiles.PREFIX_PROFILES:
        raise ValueError(f"unknown prefix profile {profile!r}")
    system_text, rules_text = prompt_profiles.text(profile, "system"), prompt_profiles.text(profile, "rules")
    out: list[dict[str, Any]] = []
    replaced: dict[str, list[int]] = {"system": [], "rules": [], "static_facts": []}
    chars_before = chars_after = 0
    for message in messages:
        item = copy.deepcopy(dict(message))
        source = str(item.get("_context_source") or "")
        new_text = None
        if source == "harness_system":
            new_text, key = system_text, "system"
        elif source == "project_instructions":
            new_text, key = rules_text, "rules"
        elif source.startswith("round_static_facts"):
            body = _parse_json(_first_text(item))
            compact = (body if set(body) == {"static_facts"} else compact_static_facts(body)) if isinstance(body, Mapping) else None
            if compact is not None:
                new_text, key = json.dumps(compact, ensure_ascii=False, separators=(",", ":")), "static_facts"
                item = {"role": item.get("role", "user"), "content": item.get("content"),
                        "_context_source": source, **({"_protected_context": True} if item.get("_protected_context") else {})}
        if new_text is not None:
            content = item.get("content")
            chars_before += len(content) if isinstance(content, str) else len(json.dumps(content, ensure_ascii=False))
            item["content"] = new_text if isinstance(content, str) else [{"type": "text", "text": new_text}]
            chars_after += len(new_text)
            replaced[key].append(len(out))
        out.append(item)
    return out, {"prefix_profile": profile, "prefix_replaced": {k: len(v) for k, v in replaced.items()},
                 "prefix_chars_before": chars_before, "prefix_chars_after": chars_after}


def _protected(message: Mapping[str, Any]) -> bool:
    if message.get("_protected_context") is True or isinstance(message.get("_context_source"), str):
        return True
    return isinstance(message.get("_round_static_facts"), Mapping)


def is_observation(message: Mapping[str, Any]) -> bool:
    "A step's observation message, exact or digested, recognised by its text alone (wire messages carry no\n    metadata, and the SFT converter must see the same steps as the pipeline)."
    if message.get("role") != "user":
        return False
    head = _first_text(message).lstrip()
    return (head.startswith(OBSERVATION_PREFIX) or head.startswith(OBSERVATION_PREFIX_DEDUP)
            or head.startswith(DIGESTED_OBSERVATION_PREFIX))


def _is_digested_observation(message: Mapping[str, Any]) -> bool:
    return message.get("role") == "user" and _first_text(message).lstrip().startswith(DIGESTED_OBSERVATION_PREFIX)


def _image_count(message: Mapping[str, Any]) -> int:
    content = message.get("content")
    if not isinstance(content, list):
        return 0
    return sum(1 for b in content if isinstance(b, Mapping) and b.get("type") == "image_url")


def _without_images(message: Mapping[str, Any]) -> dict[str, Any]:
    item = copy.deepcopy(dict(message))
    content = item.get("content")
    if isinstance(content, list):
        item["content"] = [b for b in content if not (isinstance(b, Mapping) and b.get("type") == "image_url")] + [
            {"type": "text", "text": IMAGES_OMITTED_NOTE}]
    return item


def drop_collapsed_queries(messages: Sequence[Mapping[str, Any]], *, mutation_tools: Sequence[str],
                           lifecycle_tools: Sequence[str] = ("finish_episode",)) -> tuple[list[dict[str, Any]], int]:
    'Messages without the read-only exchanges (assistant query call and its results) of collapsed steps, those\n    whose observation is a digest line. Action exchanges and text-only turns of those steps stay. Returns the new\n    list and how many messages were dropped.'
    observations = [i for i, m in enumerate(messages) if is_observation(m)]
    drop: set[int] = set()
    for k, start in enumerate(observations):
        if not _is_digested_observation(messages[start]):
            continue
        end = observations[k + 1] if k + 1 < len(observations) else len(messages)
        for exchange in _exchanges(messages, start, end):
            if _exchange_is_read_only(messages, exchange, mutation_tools, lifecycle_tools):
                # Preserve the published input contract: the entire historical
                # exchange is removed, including a ledger placed in that span.
                drop.update(exchange)
    return [copy.deepcopy(dict(m)) for i, m in enumerate(messages) if i not in drop], len(drop)


def strip_images(messages: Sequence[Mapping[str, Any]], *, cap: int = WINDOW_IMAGE_CAP) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    "Inline images of tool feedback before the open step's observation are removed, then images are removed\n    oldest first (observations included) until at most ``cap`` remain. The record carries the signature of the\n    messages stripped (their first text, which names the call or the sequence), so a change can be declared."
    out = [copy.deepcopy(dict(m)) for m in messages]
    before = sum(_image_count(m) for m in out)
    observations = [i for i, m in enumerate(out) if is_observation(m)]
    open_from = observations[-1] if observations else 0
    stripped: list[str] = []
    for i in range(open_from):
        if out[i].get("role") == "user" and not is_observation(out[i]) and _image_count(out[i]):
            stripped.append(_first_text(out[i])[:80])
            out[i] = _without_images(out[i])
    total = sum(_image_count(m) for m in out)
    for i, m in enumerate(out):
        if total <= cap:
            break
        n = _image_count(m)
        if n:
            stripped.append(_first_text(m)[:80])
            out[i] = _without_images(m)
            total -= n
    return out, {"images_before": before, "images_after": total, "image_cap": cap,
                 "image_messages_stripped": len(stripped), "image_strip_signature": stripped}


def demote_extra_system(messages: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    'Every system message after the first message becomes a user message (same content).'
    out = [copy.deepcopy(dict(m)) for m in messages]
    n = 0
    for i, m in enumerate(out):
        if i and m.get("role") == "system":
            m["role"] = "user"
            n += 1
    return out, n


def collapse(
    messages: Sequence[Mapping[str, Any]], *, groups: Sequence[tuple[int, int]], through: int, max_chars: int,
    source_by_call_id: Mapping[str, Any] | None = None,
    fold_signature: Mapping[int, int] | None = None,
    mutation_tools: Sequence[str] = (), lifecycle_tools: Sequence[str] = (),
    observation_max_chars: int = 0, ledger_text: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    'Rewrite the history for the Provider.\n\n    * The oldest ``through`` completed ActionSteps collapse entirely (observation -> one line, tool results ->\n      digests, read-only feedback dropped, tool calls kept).\n    * Inside the window (the rest, including the open step), ``fold_signature[group index] = n`` folds the first\n      ``n`` read-only exchanges of that step the same way, so a step that queries many times keeps only its latest\n      queries exact; mutation exchanges and text-only turns stay.\n    * ``observation_max_chars`` > 0 slims every window observation body (``slim_observation``).\n\n    ``groups`` are the observation groups of ``messages`` (``_observation_groups``); the last group is the open\n    step. Returns the new message list and the manifest record; ``messages`` is not modified.\n    '
    keep_from_group = max(0, min(int(through), len(groups) - 1))
    collapsed_groups = groups[:keep_from_group]
    collapse_end = collapsed_groups[-1][1] if collapsed_groups else 0
    fold_signature = dict(fold_signature or {})
    folded_indexes: set[int] = set()
    for g in range(keep_from_group, len(groups)):
        n = int(fold_signature.get(g, 0))
        if n <= 0:
            continue
        start, end = groups[g]
        read_only = [ex for ex in _exchanges(messages, start, end)
                     if _exchange_is_read_only(messages, ex, mutation_tools, lifecycle_tools)]
        for ex in read_only[:n]:
            folded_indexes.update(ex)
    output: list[dict[str, Any]] = []
    before = after = 0
    dropped = 0
    folded_exchanges = sum(min(int(n), 10**6) for n in fold_signature.values())
    ledger_at = groups[keep_from_group][0] if (ledger_text and groups) else None
    for index, message in enumerate(messages):
        if ledger_at is not None and index == ledger_at:
            output.append({"role": "user", "content": [{"type": "text", "text": ledger_text}],
                           "_window_attempt_ledger": True})
        item = copy.deepcopy(dict(message))
        in_window = index >= collapse_end
        if (collapsed_groups and index < collapsed_groups[0][0]) or _protected(item):
            output.append(item)
            continue
        if in_window:
            if index in folded_indexes:
                size_before = len(json.dumps(item.get("content"), ensure_ascii=False))
                folded = _fold_message(item, max_chars, source_by_call_id)
                before += size_before
                if folded is None:
                    dropped += 1
                    continue
                after += len(json.dumps(folded.get("content"), ensure_ascii=False))
                output.append(folded)
            elif observation_max_chars and item.get("role") == "user" and isinstance(item.get("_observation"), Mapping):
                size_before = len(json.dumps(item.get("content"), ensure_ascii=False))
                item = slim_observation(item, observation_max_chars)
                before += size_before
                after += len(json.dumps(item.get("content"), ensure_ascii=False))
                output.append(item)
            elif observation_max_chars and item.get("role") == "tool":
                size_before = len(json.dumps(item.get("content"), ensure_ascii=False))
                item = slim_result(item)
                before += size_before
                after += len(json.dumps(item.get("content"), ensure_ascii=False))
                output.append(item)
            else:
                output.append(item)
            continue
        text_before = len(json.dumps(item.get("content"), ensure_ascii=False)) + len(
            json.dumps(item.get("tool_calls", ""), ensure_ascii=False))
        before += text_before
        role = item.get("role")
        if role == "user" and isinstance(item.get("_observation"), Mapping):
            item["content"] = [{"type": "text", "text": digest_observation(item)}]
        elif role in ("assistant", "tool", "user"):
            folded = _fold_message(item, max_chars, source_by_call_id)
            if folded is None:
                dropped += 1
                continue
            item = folded
        after += len(json.dumps(item.get("content"), ensure_ascii=False)) + len(
            json.dumps(item.get("tool_calls", ""), ensure_ascii=False))
        output.append(item)
    record = {
        "schema": WINDOW_RECORD_SCHEMA, WINDOW_DIGEST_FIELD: max_chars,
        "action_steps": len(groups), "collapsed_action_steps": len(collapsed_groups),
        "folded_read_only_exchanges": folded_exchanges, "fold_signature": {str(k): int(v) for k, v in fold_signature.items()},
        "dropped_messages": dropped, "collapsed_chars_before": before, "collapsed_chars_after": after,
        "attempt_ledger_chars": len(ledger_text),
    }
    return output, record


def desired_fold_signature(
    messages: Sequence[Mapping[str, Any]], groups: Sequence[tuple[int, int]], *, keep_from_group: int,
    read_only_tail: int, mutation_tools: Sequence[str], lifecycle_tools: Sequence[str],
) -> dict[int, int]:
    'Per window group: how many of its leading read-only exchanges are beyond the per-step read-only tail.'
    out: dict[int, int] = {}
    for g in range(keep_from_group, len(groups)):
        start, end = groups[g]
        n_ro = sum(1 for ex in _exchanges(messages, start, end)
                   if _exchange_is_read_only(messages, ex, mutation_tools, lifecycle_tools))
        n = max(0, n_ro - int(read_only_tail))
        if n:
            out[g] = n
    return out


def apply_window(view: Any, management: Mapping[str, Any] | None) -> dict[str, Any] | None:
    'Rewrite ``view.working`` (and ``view.tools``) in place when the management object carries the window fields.\n\n    Frontiers and epochs: the whole-step collapse frontier never passes the read-only aging frontier (L1/L2, which\n    moves in strides under v5+); the per-step read-only fold only grows. Whenever either advances the delivered\n    history changes, so the window announces its own projection epoch and transition record, as every lossless\n    rewrite does. With ``allow_transition`` off (a re-projection of the same step) both stay where they were.\n    Observation slimming and the tool-description trim are deterministic per message, so they never rewrite\n    history on their own.\n    '
    if not isinstance(management, Mapping) or WINDOW_TAIL_FIELD not in management:
        return None


    pipeline = view.pipeline
    tail = int(management[WINDOW_TAIL_FIELD])
    read_only_tail = int(management.get(WINDOW_READ_ONLY_TAIL_FIELD, 0) or 0)
    observation_max = int(management.get(WINDOW_OBS_MAX_FIELD, 0) or 0)
    desc_max = int(management.get(WINDOW_TOOL_DESC_FIELD, 0) or 0)
    param_desc_max = int(management.get(WINDOW_PARAM_DESC_FIELD, 0) or 0)
    import os
    profile = str(os.environ.get(PREFIX_PROFILE_ENV) or management.get(WINDOW_PREFIX_FIELD) or "").strip()
    if profile:
        desc_max = desc_max or STUDENT_TOOL_DESC_CHARS
        param_desc_max = param_desc_max or STUDENT_PARAM_DESC_CHARS
    previous = int(getattr(pipeline, "window_collapsed_action_step_count", 0))
    desired = min(int(view.active_eager_through), max(0, int(view.completed_count) - tail))
    through = desired if (view.allow_transition and desired > previous) else previous
    groups = _observation_groups(view.working)
    # Record semantic coverage independently. Historical rendering applies its
    # frontier directly to the remaining groups; changing that index convention
    # changes the model's input and belongs to a different input contract.
    offset = max(int(getattr(pipeline, "episode_checkpointed_action_step_count", 0)),
                 int(getattr(pipeline, "emergency_summarized_action_step_count", 0)))
    local_through = through
    keep_from_group = max(0, min(local_through, len(groups) - 1))
    keep_from_absolute = keep_from_group
    mutation_tools = tuple(getattr(pipeline, "mutation_tools", ()) or ())
    lifecycle_tools = tuple(getattr(pipeline, "window_lifecycle_tools", ()) or ("finish_episode",))
    previous_fold = {int(k): int(v) for k, v in dict(getattr(pipeline, "window_fold_signature", {}) or {}).items()}
    fold = {g: n for g, n in previous_fold.items() if g >= keep_from_absolute}
    if read_only_tail and view.allow_transition:
        wanted = desired_fold_signature(
            view.working, groups, keep_from_group=keep_from_group, read_only_tail=read_only_tail,
            mutation_tools=mutation_tools, lifecycle_tools=lifecycle_tools,
        )
        for g, n in wanted.items():
            absolute = g
            fold[absolute] = max(n, fold.get(absolute, 0))

    sources = {
        str(message.get("tool_call_id")): message.get("content")
        for message in view.materialized
        if message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str)
    }
    ledger_lines = int(management.get(WINDOW_LEDGER_FIELD, 0) or 0)
    previous_ledger = str(getattr(pipeline, "window_ledger_text", "") or "")
    ledger_text = previous_ledger
    if ledger_lines and view.allow_transition:
        ledger_text = attempt_ledger(view.materialized, _observation_groups(view.materialized),
                                     mutation_tools=mutation_tools, max_lines=ledger_lines)
    pre = view.size_snapshot()
    # Evidence only: preserve the L1-L6 inventory count before the window edits
    # the delivered request. The final manifest counts the delivered images.
    from .projection import _inline_image_count
    pre_window_inline_images = _inline_image_count(view.request_view)
    collapsed, record = collapse(
        view.working, groups=groups, through=local_through,
        max_chars=int(management[WINDOW_DIGEST_FIELD]), source_by_call_id=sources,
        fold_signature=fold,
        mutation_tools=mutation_tools, lifecycle_tools=lifecycle_tools,
        observation_max_chars=observation_max, ledger_text=ledger_text,
    )


    ledger_filter_evidence = None
    if profile:
        before_queries = collapsed
        collapsed, queries_dropped = drop_collapsed_queries(collapsed, mutation_tools=mutation_tools, lifecycle_tools=lifecycle_tools)
        delivered_ledger = next((str(m["content"][0]["text"]) for m in collapsed
                                 if m.get("_window_attempt_ledger")), "")
        if delivered_ledger != ledger_text:
            # A removed ledger is never claimed as delivered. Preserve the exact
            # pre-filter input so admission can replay and verify the removal.
            ledger_filter_evidence = pipeline.artifacts.put_json({
                "schema": QUERY_FILTER_EVIDENCE_SCHEMA,
                "messages": before_queries,
                "mutation_tools": list(mutation_tools),
                "lifecycle_tools": list(lifecycle_tools),
            }, kind="window_query_filter_input")
        collapsed, image_record = strip_images(collapsed, cap=WINDOW_IMAGE_CAP)
        collapsed, systems_demoted = demote_extra_system(collapsed)
    else:
        delivered_ledger = ledger_text
        n_images = sum(_image_count(m) for m in collapsed)
        queries_dropped, systems_demoted = 0, 0
        image_record = {"images_before": n_images, "images_after": n_images, "image_cap": 0,
                        "image_messages_stripped": 0, "image_strip_signature": []}
    record.update(image_record)
    record["model_input_contract"] = MODEL_INPUT_CONTRACT
    record["render_action_step_offset"] = 0
    record["delivered_attempt_ledger_chars"] = len(delivered_ledger)
    record["delivered_attempt_ledger_sha256"] = hashlib.sha256(delivered_ledger.encode("utf-8")).hexdigest()
    record["ledger_filter_evidence_ref"] = ledger_filter_evidence
    record["pre_window_inline_images"] = pre_window_inline_images
    record["collapse_frontier"] = through
    record["fold_signature"] = {str(g): n for g, n in fold.items()}
    if offset:
        record["semantic_action_step_offset"] = offset
    record["attempt_ledger_sha256"] = hashlib.sha256(ledger_text.encode("utf-8")).hexdigest()
    record["collapsed_query_messages_dropped"] = queries_dropped
    record["system_messages_demoted"] = systems_demoted
    image_signature = tuple(image_record["image_strip_signature"])
    previous_images = tuple(getattr(pipeline, "window_image_signature", ()) or ())
    if profile:
        collapsed, prefix_record = apply_prefix_profile(collapsed, profile)
        record.update(prefix_record)
    record[WINDOW_TAIL_FIELD] = tail
    record[WINDOW_READ_ONLY_TAIL_FIELD] = read_only_tail
    record[WINDOW_OBS_MAX_FIELD] = observation_max
    record["read_only_frontier"] = int(view.active_eager_through)
    if desc_max or param_desc_max:
        trimmed = trim_tools(view.tools, desc_max, param_desc_max, rewrites=prompt_profiles.tool_descriptions(profile))
        record["tools_chars_before"] = _json_bytes_of(list(view.tools))
        record["tools_chars_after"] = _json_bytes_of(trimmed)
        view.tools = trimmed
    rewritten = (through > previous or fold != {g: n for g, n in previous_fold.items() if g >= keep_from_absolute}
                 or ledger_text != previous_ledger or image_signature != previous_images)
    view.working = collapsed
    view.refresh_request()
    if rewritten:
        view.ensure_projection_epoch()
        pipeline.window_collapsed_action_step_count = through
        pipeline.window_fold_signature = dict(fold)
        pipeline.window_ledger_text = ledger_text
        pipeline.window_image_signature = image_signature
        view.transitions.append({
            "schema": "liteharness.context-projection-transition.v4",
            "kind": "window_collapse",
            "projection_epoch": pipeline.cache_epoch,
            "from_epoch": view.epoch_before,
            "to_epoch": pipeline.cache_epoch,
            "reasons": (["window_frontier_advanced"] if through > previous else []) + (
                ["read_only_fold_advanced"] if fold != previous_fold else []) + (
                ["attempt_ledger_changed"] if ledger_text != previous_ledger else []) + (
                ["images_stripped"] if image_signature != previous_images else []),
            "collapsed_action_steps_before": previous,
            "collapsed_action_steps_after": through,
            "fold_signature": {str(k): v for k, v in fold.items()},
            WINDOW_TAIL_FIELD: tail,
            "semantic_loss": True,
            "pressure_before": pre["pressure"], "pressure_after": view.pressure,
            "request_bytes_before": pre["request_bytes"], "request_bytes_after": _json_bytes_of(view.request_view),
        })
    record["estimated_input_tokens_after"] = view.pressure
    return record


def _json_bytes_of(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _observation_groups(messages):
    starts = [i for i, m in enumerate(messages) if m.get("role") == "user" and isinstance(m.get("_observation"), Mapping)]
    return [(start, starts[i + 1] if i + 1 < len(starts) else len(messages)) for i, start in enumerate(starts)]
