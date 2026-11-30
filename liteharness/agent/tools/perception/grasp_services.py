"""Backend protocols and resident service transport and identity validation."""

from __future__ import annotations

import base64
import io
import math
import re
from typing import Any, Mapping, Protocol
from urllib.parse import urlsplit

from liteharness.agent.tools.lifecycle import artifact_errors as _errors


class PointSegmentationBackend(Protocol):
    backend_id: str
    backend_version: str

    def configuration(self) -> Mapping[str, Any]: ...

    def segment(
        self, *, rgb_u8: Any, depth_m: Any, point_uv: tuple[int, int],
    ) -> tuple[Any, Mapping[str, Any]]: ...


class BatchPointSegmentationBackend(Protocol):
    backend_id: str
    backend_version: str

    def configuration(self) -> Mapping[str, Any]: ...

    def segment_points(
        self, *, rgb_u8: Any, depth_m: Any, points_uv: list[list[int]],
    ) -> tuple[list[dict[str, Any]], Mapping[str, Any]]: ...


class TextGroundingBackend(Protocol):
    backend_id: str
    backend_version: str

    def configuration(self) -> Mapping[str, Any]: ...

    def ground(
        self, *, rgb_u8: Any, text: str, max_candidates: int,
    ) -> tuple[list[dict[str, Any]], Mapping[str, Any]]: ...


class GraspProposalBackend(Protocol):
    backend_id: str
    backend_version: str

    def configuration(self) -> Mapping[str, Any]: ...

    def propose(
        self, *, scene_points_camera_m: Any, target_points_camera_m: Any,
        camera_to_world: Any, target_ref: str,
        workspace_bounds_m: Mapping[str, list[float]], max_candidates: int,
        compiler_identity: Mapping[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], Mapping[str, Any]]: ...


def _loopback_endpoint(endpoint: str) -> str:
    parsed = urlsplit(endpoint.rstrip("/"))
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("model-service endpoint must be an unauthenticated loopback URL")
    return endpoint.rstrip("/")


def _encode_npy(value: Any) -> str:
    import numpy as np

    stream = io.BytesIO()
    np.save(stream, np.asarray(value), allow_pickle=False)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _decode_npy(value: Any) -> Any:
    import numpy as np

    if not isinstance(value, str):
        raise ValueError("model service returned a non-string array payload")
    try:
        raw = base64.b64decode(value, validate=True)
        return np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as exc:
        raise ValueError("model service returned an invalid array payload") from exc


def _verify_model_identity(
    received: Any, expected: Mapping[str, str],
) -> dict[str, Any]:
    if not isinstance(received, Mapping):
        raise _errors.service_identity_drift("model service omitted model identity", service="model")
    for key, value in expected.items():
        if received.get(key) != value:
            raise _errors.service_identity_drift(f"model service {key} differs from the qualified identity", service="model")
    return dict(expected)


def _require_ready_service(
    *, client: Any, endpoint: str, service: str,
    expected_model: Mapping[str, str],
) -> dict[str, Any]:
    import httpx

    try:
        response = client.get(f"{endpoint}/healthz")
        response.raise_for_status()
        health = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise _errors.http_failure(exc, service=service, what="service readiness") from exc
    if not isinstance(health, Mapping):
        raise _errors.service_identity_drift(f"{service} service returned malformed readiness", service=service)
    if (
        health.get("schema") != "liteharness.model-service.health.v1"
        or health.get("ready") is not True
        or health.get("service") != service
        or health.get("warmup_complete") is not True
        or health.get("load_count") != 1
    ):
        raise _errors.service_identity_drift(f"{service} service is not warm and singly loaded", service=service)
    _verify_model_identity(health.get("model"), expected_model)
    if not isinstance(health.get("instance_id"), str) or not health["instance_id"]:
        raise _errors.service_identity_drift(f"{service} service omitted its model instance identity", service=service)
    if not isinstance(health.get("adapter_sha256"), str) or not re.fullmatch(
        r"[0-9a-f]{64}", health["adapter_sha256"],
    ):
        raise _errors.service_identity_drift(f"{service} service omitted its adapter hash", service=service)
    started = health.get("started_unix_s")
    if not isinstance(started, (int, float)) or not math.isfinite(float(started)):
        raise _errors.service_identity_drift(f"{service} service omitted its start time", service=service)
    return dict(health)


def _normalize_expected_service_binding(
    binding: Mapping[str, Any], *, schema: str, endpoint: str,
) -> dict[str, Any]:
    value = dict(binding)
    required = {
        "schema", "tool_surface", "endpoint", "instance_id", "pid",
        "started_unix_s", "adapter_sha256", "model", "load_count",
        "warmup_complete", "qualification",
    }
    qualification = value.get("qualification")
    if (
        set(value) != required
        or value.get("schema") != schema
        or value.get("endpoint") != endpoint
        or not isinstance(value.get("tool_surface"), str)
        or not value["tool_surface"]
        or not isinstance(value.get("instance_id"), str)
        or not value["instance_id"]
        or not isinstance(value.get("pid"), int)
        or isinstance(value.get("started_unix_s"), bool)
        or not isinstance(value.get("started_unix_s"), (int, float))
        or not math.isfinite(float(value["started_unix_s"]))
        or not isinstance(value.get("adapter_sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", value["adapter_sha256"]) is None
        or not isinstance(value.get("model"), Mapping)
        or value.get("load_count") != 1
        or value.get("warmup_complete") is not True
        or not isinstance(qualification, Mapping)
        or qualification.get("status") != "passed"
        or not isinstance(qualification.get("sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", qualification["sha256"]) is None
        or isinstance(qualification.get("created_unix_s"), bool)
        or not isinstance(qualification.get("created_unix_s"), (int, float))
        or not math.isfinite(float(qualification["created_unix_s"]))
    ):
        raise ValueError("expected model-service binding is invalid")
    return value


def _require_bound_service_identity(
    *, health: Mapping[str, Any], binding: Mapping[str, Any], service: str,
) -> None:
    for field in (
        "instance_id", "started_unix_s", "adapter_sha256", "model",
        "load_count", "warmup_complete", "pid",
    ):
        if health.get(field) != binding.get(field):
            raise _errors.service_identity_drift(
                f"{service} runtime service differs from bound {field}", service=service,
            )


def _require_response_service_identity(
    *, result: Mapping[str, Any], binding: Mapping[str, Any] | None,
    service: str,
) -> dict[str, Any]:
    identity = result.get("service_identity")
    required = {
        "schema", "instance_id", "pid", "started_unix_s", "adapter_sha256",
    }
    if (
        not isinstance(identity, Mapping)
        or set(identity) != required
        or identity.get("schema")
        != "liteharness.model-service-response-identity.v1"
        or not isinstance(identity.get("instance_id"), str)
        or not identity["instance_id"]
        or not isinstance(identity.get("pid"), int)
        or isinstance(identity.get("started_unix_s"), bool)
        or not isinstance(identity.get("started_unix_s"), (int, float))
        or not math.isfinite(float(identity["started_unix_s"]))
        or not isinstance(identity.get("adapter_sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", identity["adapter_sha256"]) is None
    ):
        raise _errors.service_identity_drift(f"{service} response omitted its service instance identity", service=service)
    if binding is not None:
        for field in ("instance_id", "pid", "started_unix_s", "adapter_sha256"):
            if identity.get(field) != binding.get(field):
                raise _errors.service_identity_drift(
                    f"{service} response differs from bound {field}", service=service,
                )
    return dict(identity)
