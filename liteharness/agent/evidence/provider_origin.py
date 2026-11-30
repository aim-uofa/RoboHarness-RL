"""Verify model authorship without changing the recorded or delivered messages.

Only exact tool-argument subtrees bound to an earlier, integrity-checked provider
response can be classified as model output. Every other subtree is scanned by
the existing privileged-field detector. Unsupported formats remain unproven.
"""
from __future__ import annotations

import copy
import hashlib
import json

CONTRACT_V1 = "liteharness.provider-tool-origin.v1"
CONTRACT = "liteharness.provider-tool-origin.v2"
PLAN_FIELD = "evidence_origin_contract"


def bound_origin_verifier(plan, events):
    """Select the new contract only when the plan and session agree.

    An unversioned historical trace keeps its original admission rules. Adding
    a flag to its plan is insufficient: the hashed session-start event must
    bind both the contract and the complete plan digest.
    """
    starts = [e for e in events if e.get("type") == "session_started"]
    claimed = PLAN_FIELD in plan
    marked = any(PLAN_FIELD in (e.get("payload") or {}) for e in starts)
    if not claimed and not marked:
        return None, []
    contract = plan.get(PLAN_FIELD)
    if contract not in (CONTRACT_V1, CONTRACT):
        return None, ["origin_contract:unsupported_or_missing"]
    portable = copy.deepcopy(plan)
    for key in ("plan_sha256", "plan_id", "confirmation_code"):
        portable.pop(key, None)
    source = plan.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("commit"), str):
        return None, ["origin_contract:plan_source"]
    portable["source"] = {"commit": source["commit"]}
    digest = hashlib.sha256(canonical_bytes(portable)).hexdigest()
    if plan.get("plan_sha256") != digest:
        return None, ["origin_contract:plan_hash"]
    scopes = set()
    errors = []
    if not starts:
        errors.append("origin_contract:missing_session")
    for event in starts:
        payload = event.get("payload") or {}
        scope = (event.get("run_id"), event.get("policy_session_id"))
        if (payload.get(PLAN_FIELD) != contract
                or payload.get("evidence_plan_sha256") != digest
                or not all(isinstance(v, str) and v for v in scope)
                or scope in scopes):
            errors.append("origin_contract:session_binding")
        scopes.add(scope)
    return (None if errors else OriginProof(scopes, contract=contract, events=events)), errors

# Imports of trajectory helpers are local to avoid a verifier import cycle.
def canonical_bytes(value):
    from .trajectory import canonical_bytes as encode
    return encode(value)


def _artifact_refs(value):
    from .trajectory import _artifact_refs as refs
    return refs(value)


def equal(a, b):
    return canonical_bytes(a) == canonical_bytes(b)


class OriginProof:
    def __init__(self, scopes, *, contract=CONTRACT_V1, events=()):
        self.scopes = frozenset(scopes)
        self.contract = contract
        self.projected_requests = {}
        for event in events:
            if event.get("type") == "provider_request":
                self.projected_requests.setdefault(event.get("causal_parent_id"), []).append(event)
        self.started = set()
        self.requests = {}
        self.request_aliases = {}
        self.responses = {}
        self.calls = {}
        self.proofs = []

    def _window_echo(self, event, artifacts, views, scope):
        """Classify only exact model arguments in the declared pre-filter proof.

        This is not a generic exemption for artifacts containing messages. The
        proof belongs to a historical window projection bound to one later
        provider request. Ledger deletion, tool classification and delivery are
        still checked by the existing window evidence verifier on original bytes.
        """
        from liteharness.agent.context.window_projection import (
            MODEL_INPUT_CONTRACT, QUERY_FILTER_EVIDENCE_SCHEMA, WINDOW_RECORD_SCHEMA,
        )
        payload = event.get("payload") or {}
        record = payload.get("window_projection") or {}
        ref = record.get("ledger_filter_evidence_ref")
        if ref is None:
            return
        if (scope not in self.started
                or (payload.get("context_management") or {}).get("schema") != "liteharness.native-context-management.v7"
                or record.get("schema") != WINDOW_RECORD_SCHEMA
                or record.get("model_input_contract") != MODEL_INPUT_CONTRACT
                or not record.get("prefix_profile")
                or not isinstance(ref, dict) or ref.get("kind") != "window_query_filter_input"):
            raise ValueError("window_origin_contract")
        matched = self.projected_requests.get(event["event_id"], [])
        if len(matched) != 1:
            raise ValueError("window_origin_request_count")
        request = matched[0]
        canonical_ref = (request.get("payload") or {}).get("canonical_request_ref") or {}
        wire_ref = request.get("artifact_ref") or {}
        if (request.get("seq", -1) <= event["seq"]
                or not isinstance(event.get("model_call_id"), str)
                or request.get("model_call_id") != event.get("model_call_id")
                or (request.get("run_id"), request.get("policy_session_id")) != scope
                or request.get("observation_step") != event.get("observation_step")
                or canonical_ref.get("kind") != "native_canonical_provider_request"
                or wire_ref.get("kind") != "native_provider_wire_request"
                or not isinstance(payload.get("exact_request_sha256"), str)
                or canonical_ref.get("sha256") != payload.get("exact_request_sha256")
                or not isinstance(payload.get("wire_request_sha256"), str)
                or wire_ref.get("sha256") != payload.get("wire_request_sha256")
                or wire_ref.get("sha256") != payload.get("provider_wire_request_sha256")):
            raise ValueError("window_origin_request_binding")
        proof = artifacts.get(ref.get("path"))
        if (not isinstance(proof, dict)
                or set(proof) != {"schema", "messages", "mutation_tools", "lifecycle_tools"}
                or proof["schema"] != QUERY_FILTER_EVIDENCE_SCHEMA
                or not isinstance(proof["messages"], list)
                or not all(isinstance(m, dict) for m in proof["messages"])
                or not isinstance(proof["mutation_tools"], list)
                or not all(isinstance(t, str) for t in proof["mutation_tools"])
                or proof["lifecycle_tools"] != ["finish_episode"]):
            raise ValueError("window_origin_proof_shape")
        seen = set()
        for mi, message in enumerate(views[ref["path"]]["messages"]):
            if message.get("role") != "assistant":
                continue
            for ti, tc in enumerate(message.get("tool_calls", [])):
                prior = self.calls.get(tc.get("id")) if isinstance(tc, dict) else None
                if prior and prior["scope"] == scope and equal(tc, prior["tool_call"]):
                    if tc["id"] in seen:
                        raise ValueError("window_origin_duplicate_echo")
                    seen.add(tc["id"])
                    tc["function"]["arguments"] = None
                    self.proofs.append({"event": event["event_id"], "kind": "window_query_filter_echo",
                        "artifact": ref["path"], "artifact_sha256": ref["sha256"],
                        "message_index": mi, "tool_index": ti, "origin": prior["event"]})

    def process(self, event, artifacts):
        """Return scanner views, retaining original objects and every raw hash."""
        payload = copy.deepcopy(event.get("payload"))
        views = copy.deepcopy(artifacts)
        kind = event["type"]
        call = event.get("model_call_id")
        scope = (event.get("run_id"), event.get("policy_session_id"))
        ref = event.get("artifact_ref") or {}
        raw = artifacts.get(ref.get("path"))
        if kind == "session_started":
            if scope not in self.scopes or scope in self.started:
                raise ValueError("session_identity")
            self.started.add(scope)
        elif kind == "context_projected" and self.contract == CONTRACT:
            self._window_echo(event, artifacts, views, scope)
        elif kind == "provider_request":
            if scope not in self.started or not isinstance(call, str) or call in self.requests:
                raise ValueError("request_identity")
            self.requests[call] = (event["event_id"], scope, event.get("observation_step"))
            # The provider reverses only aliases declared by the exact canonical
            # request. Bind that existing projection; never normalize arguments.
            from liteharness.agent.providers.tool_names import openai_tool_names, tool_alias
            canonical_ref = (event.get("payload") or {}).get("canonical_request_ref") or {}
            canonical = artifacts.get(canonical_ref.get("path"))
            self.request_aliases[call] = (
                openai_tool_names(canonical)
                if canonical_ref.get("kind") == "native_canonical_provider_request"
                and isinstance(canonical, dict) else {}
            )
            # A role label alone grants nothing. Only a byte-exact earlier
            # provider tool call, with the same id and scope, proves its origin.
            request_paths = {r["path"]: r["kind"] for r in list(_artifact_refs(event.get("artifact_ref")))
                             + list(_artifact_refs(event.get("payload")))
                             if r.get("kind") in {"native_provider_wire_request", "native_canonical_provider_request"}}
            for path, value in views.items():
                if path not in request_paths:
                    continue
                if not isinstance(value, dict):
                    continue
                for mi, message in enumerate(value.get("messages", [])):
                    if not isinstance(message, dict) or message.get("role") != "assistant":
                        continue
                    for ti, tc in enumerate(message.get("tool_calls", [])):
                        prior = self.calls.get(tc.get("id")) if isinstance(tc, dict) else None
                        expected = copy.deepcopy(prior["tool_call"]) if prior else None
                        if expected and request_paths[path] == "native_provider_wire_request":
                            expected["function"]["name"] = tool_alias(expected["function"]["name"])
                        if prior and prior["scope"] == scope and equal(tc, expected):
                            tc["function"]["arguments"] = None
                            self.proofs.append({"event": event["event_id"], "kind": "request_echo",
                                                "artifact": path, "message_index": mi,
                                                "tool_index": ti, "origin": prior["event"]})
        elif kind == "provider_response":
            request = self.requests.get(call)
            if request != (event.get("causal_parent_id"), scope, event.get("observation_step")):
                raise ValueError("response_request_binding")
            if call in self.responses:
                raise ValueError("duplicate_response")
            self.responses[call] = event["event_id"]
            message = payload.get("message", {})
            calls = message.get("tool_calls", [])
            if not calls:
                return payload, views
            # Complete nonstreaming chat-completions only. Unknown or rejected
            # formats retain the original scanner views and cannot prove origin.
            if (payload.get("accepted") is not True or message.get("role") != "assistant"
                    or payload.get("finish_reason") != "tool_calls"
                    or ref.get("kind") != "native_provider_wire_response"
                    or not isinstance(raw, list) or len(raw) != 1):
                return payload, views
            choices = raw[0].get("choices", [])
            if len(choices) != 1 or choices[0].get("finish_reason") != "tool_calls":
                raise ValueError("raw_choice_binding")
            raw_message = choices[0].get("message", {})
            projected_calls = copy.deepcopy(raw_message.get("tool_calls"))
            if isinstance(projected_calls, list):
                for tc in projected_calls:
                    name = tc["function"]["name"]
                    tc["function"]["name"] = self.request_aliases[call].get(name, name)
            if raw_message.get("role") != "assistant" or not equal(projected_calls, calls):
                raise ValueError("raw_tool_call_binding")
            for i, tc in enumerate(calls):
                tid = tc.get("id")
                if not isinstance(tid, str) or tid in self.calls or tc.get("type") != "function":
                    raise ValueError("tool_call_identity")
                function = tc["function"]
                try:
                    arguments = json.loads(function["arguments"])
                except (ValueError, TypeError):
                    continue
                if not isinstance(arguments, dict):
                    continue
                self.calls[tid] = {"tool_call": copy.deepcopy(tc), "arguments": arguments,
                                   "event": event["event_id"], "call": call, "scope": scope,
                                   "step": event.get("observation_step")}
                tc["function"]["arguments"] = None
                views[ref["path"]][0]["choices"][0]["message"]["tool_calls"][i]["function"]["arguments"] = None
                self.proofs.append({"event": event["event_id"], "kind": "provider_output",
                                    "tool_id": tid, "raw_sha256": ref.get("sha256")})
        elif kind == "tool_call_proposed":
            prior = self.calls.get(event.get("tool_call_id"))
            if prior is None:
                return payload, views
            if (prior["scope"] != scope or prior["call"] != call
                    or prior["step"] != event.get("observation_step")
                    or prior["event"] != event.get("causal_parent_id")
                    or prior["tool_call"]["function"]["name"] != payload.get("name")
                    or not equal(prior["arguments"], payload.get("arguments"))):
                raise ValueError("proposal_response_binding")
            payload["arguments"] = None
            self.proofs.append({"event": event["event_id"], "kind": "proposal",
                                "origin": prior["event"]})
        return payload, views

