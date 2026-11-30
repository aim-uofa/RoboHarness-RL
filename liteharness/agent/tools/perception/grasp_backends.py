"""Resident SAM3 and Contact-GraspNet API clients."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

from liteharness.agent.tools.lifecycle import artifact_errors as _errors
from liteharness.agent.tools.perception.grasp_compiler import PANDA_GRIP_SITE_COMPILER_IDENTITY
from liteharness.agent.tools.perception.grasp_artifacts import _canonical_hash
from liteharness.agent.tools.perception.grasp_contracts import (
    CONTACT_GRASPNET_MODEL_IDENTITY,
    GRASP_COMPILER_IDENTITIES,
    GROUNDING_REQUEST_MAX_CANDIDATES,
    SAM3_MODEL_IDENTITY,
)
from liteharness.agent.tools.perception.grasp_services import (
    _decode_npy,
    _encode_npy,
    _loopback_endpoint,
    _normalize_expected_service_binding,
    _require_bound_service_identity,
    _require_ready_service,
    _require_response_service_identity,
    _verify_model_identity,
)


@dataclass(frozen=True)
class Sam3ApiSegmenter:
    """Point-prompt SAM3 client for one already-warm loopback service."""

    endpoint: str = "http://127.0.0.1:8114"
    timeout_s: float = 30.0
    backend_id: str = "sam3_point_api"
    backend_version: str = "v1"
    expected_binding: Mapping[str, Any] | None = None
    _client: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        import httpx

        object.__setattr__(self, "endpoint", _loopback_endpoint(self.endpoint))
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("SAM3 service timeout must be positive")
        if self.expected_binding is not None:
            object.__setattr__(
                self, "expected_binding",
                _normalize_expected_service_binding(
                    self.expected_binding,
                    schema="liteharness.segmentation-service-binding.v1",
                    endpoint=self.endpoint,
                ),
            )
        object.__setattr__(
            self, "_client", httpx.Client(timeout=self.timeout_s),
        )

    def configuration(self) -> Mapping[str, Any]:
        return {
            "endpoint": self.endpoint,
            "timeout_s": self.timeout_s,
            "expected_model": dict(SAM3_MODEL_IDENTITY),
            "api_schema": "liteharness.model-service.segment-point.v1",
            "expected_binding_sha256": (
                None if self.expected_binding is None
                else _canonical_hash(self.expected_binding)
            ),
        }

    def close(self) -> None:
        self._client.close()

    def require_ready(self) -> dict[str, Any]:
        health = _require_ready_service(
            client=self._client, endpoint=self.endpoint,
            service="segmentation", expected_model=SAM3_MODEL_IDENTITY,
        )
        if self.expected_binding is not None:
            _require_bound_service_identity(
                health=health, binding=self.expected_binding, service="SAM3",
            )
        return health

    def segment(
        self, *, rgb_u8: Any, depth_m: Any, point_uv: tuple[int, int],
    ) -> tuple[Any, Mapping[str, Any]]:
        import cv2
        import httpx
        import numpy as np
        from PIL import Image

        rgb = np.asarray(rgb_u8, dtype=np.uint8)
        depth = np.asarray(depth_m)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
            raise ValueError("SAM3 requires aligned HxWx3 RGB and HxW depth")
        stream = io.BytesIO()
        Image.fromarray(rgb).save(stream, format="PNG")
        payload = {
            "schema": "liteharness.model-service.segment-point-request.v1",
            "image_png_base64": base64.b64encode(stream.getvalue()).decode("ascii"),
            "point_uv": list(point_uv),
        }
        if self.expected_binding is not None:
            self.require_ready()
        started = time.perf_counter()
        try:
            response = self._client.post(
                f"{self.endpoint}/v1/segment-point", json=payload,
            )
            response.raise_for_status()
            result = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise _errors.http_failure(exc, service="SAM3", what="service request") from exc
        roundtrip_ms = (time.perf_counter() - started) * 1000
        if result.get("schema") != "liteharness.model-service.segment-point.v1":
            raise _errors.service_identity_drift("SAM3 service response schema mismatch", service="SAM3")
        service_identity = _require_response_service_identity(
            result=result, binding=self.expected_binding, service="SAM3",
        )
        model = _verify_model_identity(result.get("model"), SAM3_MODEL_IDENTITY)
        mask = _decode_npy(result.get("mask_npy_base64")).astype(bool)
        if mask.shape != depth.shape:
            raise ValueError("SAM3 service mask shape differs from the source image")
        u, v = point_uv
        if not (0 <= u < mask.shape[1] and 0 <= v < mask.shape[0]):
            raise ValueError("SAM3 positive prompt is outside the source image")
        if not bool(mask[v, u]):
            raise ValueError("SAM3 service mask does not contain the positive prompt")
        component_count, labels = cv2.connectedComponents(
            mask.astype(np.uint8), connectivity=8,
        )
        prompt_label = int(labels[v, u])
        if component_count <= 1 or prompt_label == 0:
            raise ValueError("SAM3 service mask has no prompted foreground component")
        raw_pixel_count = int(np.count_nonzero(mask))
        raw_component_count = component_count - 1
        mask = labels == prompt_label
        prompt_component_pixel_count = int(np.count_nonzero(mask))
        service_metrics = result.get("metrics")
        if not isinstance(service_metrics, Mapping):
            raise ValueError("SAM3 service response lacks timing metrics")
        return mask, {
            "model": model,
            "_service_identity": service_identity,
            "model_score": float(result["score"]),
            "request_id": str(result["request_id"]),
            "mask_normalization": {
                "method": "positive_prompt_8_connected_component_v1",
                "raw_component_count": raw_component_count,
                "raw_pixel_count": raw_pixel_count,
                "prompt_component_pixel_count": prompt_component_pixel_count,
                "retained_fraction": (
                    prompt_component_pixel_count / raw_pixel_count
                ),
            },
            "latency_ms": {
                "roundtrip": roundtrip_ms,
                "service_queue": float(service_metrics["queue_ms"]),
                "service_inference": float(service_metrics["inference_ms"]),
                "service_total": float(service_metrics["total_ms"]),
            },
        }

    def segment_points(
        self, *, rgb_u8: Any, depth_m: Any, points_uv: list[list[int]],
    ) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
        """Fetch independent alternatives; host-side selection owns the total K."""
        import httpx
        import numpy as np
        from PIL import Image
        from liteharness.agent.tools.perception.segmentation_batch import validate_points

        rgb, depth = np.asarray(rgb_u8, dtype=np.uint8), np.asarray(depth_m)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
            raise ValueError("SAM3 requires aligned HxWx3 RGB and HxW depth")
        validate_points(points_uv, width=rgb.shape[1], height=rgb.shape[0])
        if self.expected_binding is not None:
            health = self.require_ready()
            if "segment_points_v1" not in health.get("capabilities", []):
                raise _errors.service_identity_drift("bound SAM3 service does not support batch point queries", service="SAM3")
        stream = io.BytesIO()
        Image.fromarray(rgb).save(stream, format="PNG")
        payload = {"schema": "liteharness.model-service.segment-points-request.v1",
                   "image_png_base64": base64.b64encode(stream.getvalue()).decode("ascii"),
                   "points_uv": points_uv}
        started = time.perf_counter()
        try:
            response = self._client.post(f"{self.endpoint}/v1/segment-points", json=payload)
            response.raise_for_status()
            result = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise _errors.http_failure(exc, service="SAM3", what="batch request") from exc
        if result.get("schema") != "liteharness.model-service.segment-points.v1":
            raise _errors.service_identity_drift("SAM3 batch response schema mismatch", service="SAM3")
        identity = _require_response_service_identity(result=result, binding=self.expected_binding, service="SAM3")
        model = _verify_model_identity(result.get("model"), SAM3_MODEL_IDENTITY)
        queries = result.get("queries")
        if not isinstance(queries, list) or len(queries) != len(points_uv):
            raise ValueError("SAM3 batch response lost query identities")
        raw_candidates, query_results = [], []
        for index, (query, point) in enumerate(zip(queries, points_uv)):
            if not isinstance(query, Mapping) or query.get("query_index") != index or query.get("point_uv") != point:
                raise ValueError("SAM3 batch response query identity drift")
            candidates, error = query.get("candidates"), query.get("error")
            if (not isinstance(candidates, list) or len(candidates) > 3
                    or error is not None and (not isinstance(error, Mapping) or candidates)):
                raise ValueError("SAM3 batch response has malformed candidates or failure")
            seen = set()
            for candidate in candidates:
                source_index, score = candidate.get("source_index"), candidate.get("score")
                if (type(source_index) is not int or source_index < 0 or source_index in seen
                        or type(score) not in (int, float) or not math.isfinite(score)):
                    raise ValueError("SAM3 batch candidate ordering/score is invalid")
                seen.add(source_index)
                mask = _decode_npy(candidate.get("mask_npy_base64"))
                if mask.shape != depth.shape or not np.isfinite(mask).all():
                    raise ValueError("SAM3 batch mask differs from the source image")
                raw_candidates.append({"query_index": index, "source_index": source_index,
                    "point_uv": point, "mask": mask.astype(bool), "backend_score": float(score)})
            query_results.append({"query_index": index, "point_uv": point,
                                  "raw_candidate_count": len(candidates),
                                  "error_code": "point_inference_failed" if error else None})
        metrics = result.get("metrics")
        if not isinstance(metrics, Mapping) or result.get("image_encodings") != 1:
            raise ValueError("SAM3 batch response lacks timing/encoding evidence")
        return raw_candidates, {"model": model, "_service_identity": identity,
            "request_id": str(result["request_id"]), "query_results": query_results,
            "image_encodings": 1,
            "latency_ms": {"roundtrip": (time.perf_counter() - started) * 1000,
                "service_queue": float(metrics["queue_ms"]),
                "service_inference": float(metrics["inference_ms"]),
                "service_total": float(metrics["total_ms"])}}

    def ground(
        self, *, rgb_u8: Any, text: str, max_candidates: int,
    ) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
        import httpx
        import numpy as np
        from PIL import Image

        rgb = np.asarray(rgb_u8, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("SAM3 text grounding requires one HxWx3 RGB image")
        prompt = text.strip() if isinstance(text, str) else ""
        if not 1 <= len(prompt) <= 120:
            raise ValueError("SAM3 text prompt must contain 1..120 characters")
        if (
            isinstance(max_candidates, bool)
            or not isinstance(max_candidates, int)
            or not 1 <= max_candidates <= GROUNDING_REQUEST_MAX_CANDIDATES
        ):
            raise ValueError(
                "SAM3 text grounding max_candidates must be in "
                f"[1,{GROUNDING_REQUEST_MAX_CANDIDATES}]"
            )
        stream = io.BytesIO()
        Image.fromarray(rgb).save(stream, format="PNG")
        payload = {
            "schema": "liteharness.model-service.ground-text-request.v1",
            "image_png_base64": base64.b64encode(stream.getvalue()).decode("ascii"),
            "text": prompt,
            "max_candidates": max_candidates,
        }
        if self.expected_binding is not None:
            self.require_ready()
        started = time.perf_counter()
        try:
            response = self._client.post(
                f"{self.endpoint}/v1/ground-text", json=payload,
            )
            response.raise_for_status()
            result = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise _errors.http_failure(exc, service="SAM3", what="text-grounding request") from exc
        roundtrip_ms = (time.perf_counter() - started) * 1000
        if result.get("schema") != "liteharness.model-service.ground-text.v1":
            raise _errors.service_identity_drift("SAM3 text-grounding response schema mismatch", service="SAM3")
        service_identity = _require_response_service_identity(
            result=result, binding=self.expected_binding, service="SAM3",
        )
        model = _verify_model_identity(result.get("model"), SAM3_MODEL_IDENTITY)
        masks = _decode_npy(result.get("masks_npy_base64")).astype(bool)
        scores = _decode_npy(result.get("scores_npy_base64")).astype(
            np.float64,
        ).reshape(-1)
        boxes = _decode_npy(result.get("boxes_xyxy_npy_base64")).astype(
            np.float64,
        )
        if masks.size == 0:
            masks = np.empty((0, rgb.shape[0], rgb.shape[1]), dtype=bool)
            boxes = np.empty((0, 4), dtype=np.float64)
        if (
            masks.ndim != 3
            or masks.shape[1:] != rgb.shape[:2]
            or boxes.ndim != 2
            or boxes.shape[1:] != (4,)
            or not len(masks) == len(scores) == len(boxes)
            or len(masks) > max_candidates
        ):
            raise ValueError("SAM3 text grounding returned unaligned candidates")
        candidates: list[dict[str, Any]] = []
        for source_index, (mask, score, box) in enumerate(
            zip(masks, scores, boxes, strict=True)
        ):
            if not np.all(np.isfinite(box)) or not math.isfinite(float(score)):
                raise ValueError("SAM3 text grounding returned non-finite values")
            if int(np.count_nonzero(mask)) < 1:
                continue
            clipped = [
                max(0, min(rgb.shape[1], int(round(float(box[0]))))),
                max(0, min(rgb.shape[0], int(round(float(box[1]))))),
                max(0, min(rgb.shape[1], int(round(float(box[2]))))),
                max(0, min(rgb.shape[0], int(round(float(box[3]))))),
            ]
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                raise ValueError("SAM3 text grounding returned an invalid box")
            candidates.append({
                "source_index": source_index,
                "mask": mask,
                "backend_score": float(score),
                "bbox_xyxy": clipped,
            })
        candidates.sort(
            key=lambda item: (-float(item["backend_score"]), item["source_index"])
        )
        for rank, candidate in enumerate(candidates):
            candidate["rank"] = rank
        service_metrics = result.get("metrics")
        if not isinstance(service_metrics, Mapping):
            raise ValueError("SAM3 text-grounding response lacks timing metrics")
        return candidates, {
            "model": model,
            "_service_identity": service_identity,
            "request_id": str(result["request_id"]),
            "returned_candidate_count": len(candidates),
            "latency_ms": {
                "roundtrip": roundtrip_ms,
                "service_queue": float(service_metrics["queue_ms"]),
                "service_inference": float(service_metrics["inference_ms"]),
                "service_total": float(service_metrics["total_ms"]),
            },
        }


@dataclass(frozen=True)
class ContactGraspNetApiProposer:
    """Contact-GraspNet client for one already-warm loopback service."""

    endpoint: str = "http://127.0.0.1:8115"
    timeout_s: float = 45.0
    forward_passes: int = 1
    hover_offset_m: float = 0.08
    maximum_aperture_m: float = 0.08
    raw_candidate_limit: int = 32
    backend_id: str = "contact_graspnet_api"
    backend_version: str = "v1"
    expected_binding: Mapping[str, Any] | None = None
    _client: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        import httpx

        object.__setattr__(self, "endpoint", _loopback_endpoint(self.endpoint))
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("Contact-GraspNet service timeout must be positive")
        if self.forward_passes != 1:
            raise ValueError("the first Contact-GraspNet treatment fixes one forward pass")
        if (
            isinstance(self.raw_candidate_limit, bool)
            or not isinstance(self.raw_candidate_limit, int)
            or not 1 <= self.raw_candidate_limit <= 32
        ):
            raise ValueError("Contact-GraspNet raw candidate limit must be in [1,32]")
        if self.expected_binding is not None:
            object.__setattr__(
                self, "expected_binding",
                _normalize_expected_service_binding(
                    self.expected_binding,
                    schema="liteharness.grasp-proposal-service-binding.v1",
                    endpoint=self.endpoint,
                ),
            )
        object.__setattr__(
            self, "_client", httpx.Client(timeout=self.timeout_s),
        )

    def configuration(self) -> Mapping[str, Any]:
        return {
            "endpoint": self.endpoint,
            "timeout_s": self.timeout_s,
            "forward_passes": self.forward_passes,
            "hover_offset_m": self.hover_offset_m,
            "maximum_aperture_m": self.maximum_aperture_m,
            "raw_candidate_limit": self.raw_candidate_limit,
            "expected_model": dict(CONTACT_GRASPNET_MODEL_IDENTITY),
            "api_schema": "liteharness.model-service.grasp-proposals.v1",
            "seed_policy": "canonical_scene_target_pointcloud_v1",
            "expected_binding_sha256": (
                None if self.expected_binding is None
                else _canonical_hash(self.expected_binding)
            ),
        }

    def close(self) -> None:
        self._client.close()

    def require_ready(self) -> dict[str, Any]:
        health = _require_ready_service(
            client=self._client, endpoint=self.endpoint,
            service="grasp_proposals",
            expected_model=CONTACT_GRASPNET_MODEL_IDENTITY,
        )
        if self.expected_binding is not None:
            _require_bound_service_identity(
                health=health, binding=self.expected_binding,
                service="Contact-GraspNet",
            )
        return health

    @staticmethod
    def _inside(point: Any, bounds: Mapping[str, list[float]]) -> bool:
        return all(
            float(bounds[axis][0]) <= float(point[index]) <= float(bounds[axis][1])
            for index, axis in enumerate(("x", "y", "z"))
        )

    def propose(
        self, *, scene_points_camera_m: Any, target_points_camera_m: Any,
        camera_to_world: Any, target_ref: str,
        workspace_bounds_m: Mapping[str, list[float]], max_candidates: int,
        compiler_identity: Mapping[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
        import httpx
        import numpy as np

        scene = np.ascontiguousarray(
            np.asarray(scene_points_camera_m, dtype=np.float32)
        )
        target = np.ascontiguousarray(
            np.asarray(target_points_camera_m, dtype=np.float32)
        )
        transform = np.asarray(camera_to_world, dtype=np.float64)
        if scene.ndim != 2 or scene.shape[1] != 3 or len(scene) < 16:
            raise ValueError("Contact-GraspNet requires an Nx3 scene point cloud")
        if target.ndim != 2 or target.shape[1] != 3 or len(target) < 16:
            raise _errors.TargetInsufficient("Contact-GraspNet requires an Nx3 target point cloud of at least 16 points")
        if transform.shape != (4, 4):
            raise ValueError("Contact-GraspNet requires one 4x4 camera-to-world transform")
        seed_identity = {
            "schema": "liteharness.grasp-inference-seed.v1",
            "scene": {
                "shape": list(scene.shape),
                "dtype": str(scene.dtype),
                "sha256": hashlib.sha256(scene.tobytes(order="C")).hexdigest(),
            },
            "target": {
                "shape": list(target.shape),
                "dtype": str(target.dtype),
                "sha256": hashlib.sha256(target.tobytes(order="C")).hexdigest(),
            },
        }
        inference_seed = int(_canonical_hash(seed_identity)[:8], 16)
        payload = {
            "schema": "liteharness.model-service.grasp-proposals-request.v1",
            "scene_points_npy_base64": _encode_npy(scene),
            "target_points_npy_base64": _encode_npy(target),
            # The policy-visible limit is applied only after embodiment
            # compilation.  Request a wider bounded backend pool so invalid
            # high-score proposals cannot hide a valid lower-ranked grasp.
            "max_candidates": self.raw_candidate_limit,
            "forward_passes": self.forward_passes,
            "seed": inference_seed,
        }
        if self.expected_binding is not None:
            self.require_ready()
        started = time.perf_counter()
        try:
            response = self._client.post(
                f"{self.endpoint}/v1/grasp-proposals", json=payload,
            )
            response.raise_for_status()
            result = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise _errors.http_failure(exc, service="Contact-GraspNet", what="service request") from exc
        roundtrip_ms = (time.perf_counter() - started) * 1000
        if result.get("schema") != "liteharness.model-service.grasp-proposals.v1":
            raise _errors.service_identity_drift("Contact-GraspNet service response schema mismatch", service="Contact-GraspNet")
        service_identity = _require_response_service_identity(
            result=result, binding=self.expected_binding,
            service="Contact-GraspNet",
        )
        model = _verify_model_identity(
            result.get("model"), CONTACT_GRASPNET_MODEL_IDENTITY,
        )
        poses = _decode_npy(result.get("poses_camera_npy_base64")).astype(np.float64)
        scores = _decode_npy(result.get("scores_npy_base64")).astype(np.float64).reshape(-1)
        openings = _decode_npy(
            result.get("openings_m_npy_base64"),
        ).astype(np.float64).reshape(-1)
        contacts = _decode_npy(
            result.get("contact_points_camera_npy_base64"),
        ).astype(np.float64)
        if poses.size == 0:
            poses = np.empty((0, 4, 4), dtype=np.float64)
            contacts = np.empty((0, 3), dtype=np.float64)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError("Contact-GraspNet returned malformed poses")
        if contacts.ndim != 2 or contacts.shape[1:] != (3,):
            raise ValueError("Contact-GraspNet returned malformed contact points")
        if not (len(poses) == len(scores) == len(openings) == len(contacts)):
            raise ValueError("Contact-GraspNet returned unaligned candidate arrays")
        if not all(
            np.isfinite(array).all()
            for array in (poses, scores, openings, contacts)
        ):
            raise ValueError("Contact-GraspNet returned non-finite candidate arrays")
        compiler = dict(
            compiler_identity or PANDA_GRIP_SITE_COMPILER_IDENTITY
        )
        if compiler.get("id") not in GRASP_COMPILER_IDENTITIES:
            raise ValueError("Contact-GraspNet compiler identity is unregistered")
        controlled_offset = float(
            compiler["source_origin_to_controlled_point_m"]
        )
        maximum_opening = float(
            compiler.get("maximum_opening_m", self.maximum_aperture_m)
        )
        candidates = []
        rejected = []
        for source_index, (pose_camera, score, opening) in enumerate(
            zip(poses, scores, openings, strict=True)
        ):
            pose_world = transform @ pose_camera
            source_origin = pose_world[:3, 3]
            jaw = pose_world[:3, 0]
            approach = pose_world[:3, 2]
            identity = {
                "target_ref": target_ref,
                "pose_world": np.round(pose_world, 9).tolist(),
                "opening_m": round(float(opening), 9),
                "backend": self.backend_id,
                "version": self.backend_version,
                "compiler": compiler["id"],
            }
            candidate_id = "grasp-" + _canonical_hash(identity)[:24]
            reasons = []
            jaw_norm = float(np.linalg.norm(jaw))
            approach_norm = float(np.linalg.norm(approach))
            if jaw_norm <= 1e-6 or approach_norm <= 1e-6:
                reasons.append("degenerate_gripper_axis")
            else:
                jaw = jaw / jaw_norm
                approach = approach / approach_norm
                if abs(float(np.dot(jaw, approach))) > 0.05:
                    reasons.append("non_orthogonal_gripper_axes")
            if reasons:
                rejected.append({"candidate_id": candidate_id, "reasons": reasons})
                continue
            controlled_point = source_origin + approach * controlled_offset
            source_pregrasp = source_origin - approach * self.hover_offset_m
            controlled_pregrasp = (
                controlled_point - approach * self.hover_offset_m
            )
            reasons = []
            if not math.isfinite(float(opening)) or not 0 < opening <= maximum_opening:
                reasons.append(
                    "aperture_exceeds_panda_limit"
                    if compiler["id"] == PANDA_GRIP_SITE_COMPILER_IDENTITY["id"]
                    else "aperture_exceeds_embodiment_limit"
                )
            if not self._inside(controlled_point, workspace_bounds_m):
                reasons.append("compiled_controlled_point_outside_workspace")
            if not self._inside(controlled_pregrasp, workspace_bounds_m):
                reasons.append(
                    "compiled_pregrasp_controlled_point_outside_workspace"
                )
            if reasons:
                rejected.append({"candidate_id": candidate_id, "reasons": reasons,
                                 "predicted_opening_m": float(opening) if math.isfinite(float(opening)) else None,
                                 "maximum_opening_m": maximum_opening,
                                 "limit_semantics": "compiler_admission_not_measured_physical_aperture"})
                continue
            candidates.append({
                "candidate_id": candidate_id,
                "source_index": source_index,
                "source_gripper_origin_xyz_m": [
                    float(item) for item in source_origin
                ],
                "source_pregrasp_origin_xyz_m": [
                    float(item) for item in source_pregrasp
                ],
                # Legacy public aliases retained for grasp.query consumers.
                # grasp.plan compiles only the explicit source-origin fields.
                "grasp_center_xyz_m": [float(item) for item in source_origin],
                "pregrasp_center_xyz_m": [
                    float(item) for item in source_pregrasp
                ],
                "approach_world": [float(item) for item in approach],
                "jaw_world": [float(item) for item in jaw],
                "gripper_opening_m": float(opening),
                "backend_score": float(score),
                "pose_convention": (
                    "contact_graspnet_panda_gripper_origin_opencv_v2"
                ),
                "checks": {
                    "workspace": "passed",
                    "aperture": "passed",
                    "ik": "not_checked",
                    "collision": "not_checked",
                },
                "execution_ready": False,
            })
        candidates.sort(
            key=lambda item: (-float(item["backend_score"]), item["candidate_id"])
        )
        candidates = candidates[:max_candidates]
        for rank, candidate in enumerate(candidates):
            candidate["rank"] = rank
        metrics = result.get("metrics")
        if not isinstance(metrics, Mapping):
            raise ValueError("Contact-GraspNet response lacks timing metrics")
        return candidates, {
            "model": model,
            "_service_identity": service_identity,
            "request_id": str(result["request_id"]),
            "scene_point_count": int(len(scene)),
            "target_point_count": int(len(target)),
            "returned_candidate_count": int(len(poses)),
            "raw_candidate_limit": self.raw_candidate_limit,
            "compiled_candidate_count": len(candidates),
            "inference_seed": inference_seed,
            "seed_policy": "canonical_scene_target_pointcloud_v1",
            "seed_identity_sha256": _canonical_hash(seed_identity),
            "_backend_input_regime": result.get("input_regime") if isinstance(result.get("input_regime"), Mapping) else None,
            "rejected": rejected,
            # Consumed by materialize_grasp_query and removed before the
            # policy-visible diagnostics projection.  These exact aligned
            # arrays make the learned proposal reproducible without exposing
            # an additional policy authority.
            "_canonical_backend_output": {
                "poses_camera": poses,
                "scores": scores,
                "contact_points_camera": contacts,
                "openings_m": openings,
            },
            "latency_ms": {
                "roundtrip": roundtrip_ms,
                "service_queue": float(metrics["queue_ms"]),
                "service_inference": float(metrics["inference_ms"]),
                "service_total": float(metrics["total_ms"]),
            },
            "warning": (
                "aperture passed means only that the predicted opening is positive "
                "and within the compiler's admission limit; it does not establish "
                "object-width fit or measured jaw clearance. Model candidates "
                "require embodiment compilation, IK and collision checks"
            ),
        }
