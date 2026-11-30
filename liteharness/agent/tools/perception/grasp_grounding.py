"""Observation-bound grounded-target materialization and mask overlays."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from liteharness.agent.tools.perception import grounding_preview
from liteharness.agent.tools.perception.grounding_palette import (
    GROUNDING_PREVIEW_RENDER_LIMIT,
    grounding_candidate_colour,
)
from liteharness.agent.tools.perception.grounding_preview import (
    GROUNDING_VISUALIZATION_ID,
    render_candidate_preview as _render_grounding_candidate_preview,
)
from liteharness.agent.tools.perception.grasp_artifacts import (
    _artifact,
    _atomic_json,
    _atomic_npy,
    _atomic_png,
    _canonical_hash,
    _materialize_target_index,
    _segmentation_source_identity,
    _segmented_target_root,
    _verify_artifact,
    load_segmented_target,
)
from liteharness.agent.tools.perception.grasp_contracts import (
    GROUNDING_QUERY_SCHEMA,
    LOCALIZATION_METHOD,
    TARGET_SCHEMA,
)
from liteharness.agent.tools.perception.grasp_localization import (
    _mask_depth_localization,
    _mask_summary,
)
from liteharness.agent.tools.perception.grasp_services import TextGroundingBackend


def _render_mask_overlay(
    *, rgb_u8: Any, mask: Any, point_uv: tuple[int, int], summary: Mapping[str, Any],
) -> Any:
    import cv2
    import numpy as np
    from PIL import Image

    rgb = np.asarray(rgb_u8, dtype=np.uint8)
    selected = np.asarray(mask, dtype=bool)
    overlay = rgb.copy()
    tint = np.asarray([48, 220, 96], dtype=np.float64)
    overlay[selected] = np.clip(
        0.55 * overlay[selected].astype(np.float64) + 0.45 * tint, 0, 255,
    ).astype(np.uint8)
    contours, _hierarchy = cv2.findContours(
        selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)
    x0, y0, x1, y1 = summary["bbox_xyxy"]
    cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (255, 220, 64), 1)
    cv2.drawMarker(
        overlay, point_uv, (255, 64, 64), cv2.MARKER_CROSS,
        markerSize=max(7, min(rgb.shape[:2]) // 20), thickness=1,
    )
    return Image.fromarray(overlay, mode="RGB")


def _render_grounding_overlay(
    *, rgb_u8: Any, candidates: list[Mapping[str, Any]],
) -> Any:
    import cv2
    import numpy as np
    from PIL import Image

    rgb = np.asarray(rgb_u8, dtype=np.uint8)
    overlay = rgb.astype(np.float64)
    colours = tuple(
        np.asarray(grounding_candidate_colour(index), dtype=np.float64)
        for index in range(len(candidates))
    )
    for candidate, colour in zip(candidates, colours, strict=True):
        selected = np.asarray(candidate["mask"], dtype=bool)
        overlay[selected] = np.clip(
            0.60 * overlay[selected] + 0.40 * colour, 0, 255,
        )
    rendered = overlay.astype(np.uint8)
    for candidate, colour in zip(candidates, colours, strict=True):
        selected = np.asarray(candidate["mask"], dtype=bool)
        display_colour = tuple(int(item) for item in colour)
        contours, _hierarchy = cv2.findContours(
            selected.astype(np.uint8), cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(rendered, contours, -1, display_colour, 1)
        x0, y0, x1, y1 = candidate["bbox_xyxy"]
        cv2.rectangle(
            rendered, (x0, y0), (x1 - 1, y1 - 1), display_colour, 2,
        )
        cv2.putText(
            rendered, f"T{candidate['rank']}", (x0 + 2, max(12, y0 + 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, display_colour, 1, cv2.LINE_AA,
        )
    return Image.fromarray(rendered, mode="RGB")


def materialize_grounded_targets(
    *, artifact_root: Path, observation_id: str, camera: str,
    rgb_path: Path, depth_path: Path, calibration_path: Path,
    text: str, max_candidates: int, backend: TextGroundingBackend,
    depth_profile: Mapping[str, Any] | None = None,  # grounding_preview.options(surface)
) -> tuple[dict[str, Any], list[Path]]:
    import numpy as np
    from PIL import Image

    source = _segmentation_source_identity(
        observation_id=observation_id, camera=camera,
        rgb_path=rgb_path, depth_path=depth_path,
        calibration_path=calibration_path,
    )
    backend_record = {
        "id": backend.backend_id,
        "version": backend.backend_version,
        "config_sha256": _canonical_hash(dict(backend.configuration())),
    }
    query_identity = {
        "observation_id": observation_id,
        "camera": camera,
        "text": text,
        "max_candidates": max_candidates,
        "source": source,
        "backend": backend_record,
        "visualization": {"renderer": GROUNDING_VISUALIZATION_ID,
                          **grounding_preview.identity(depth_profile)},
    }
    query_ref = "grounding-query-" + _canonical_hash(query_identity)[:24]
    query_root = artifact_root / "grounding-queries" / query_ref
    manifest_path = query_root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("schema") != GROUNDING_QUERY_SCHEMA
            or manifest.get("identity") != query_identity
        ):
            raise ValueError("grounding query identity drift")
        overlay_path = _verify_artifact(query_root, manifest["overlay"])
        visualization = manifest.get("visualization")
        if (
            not isinstance(visualization, Mapping)
            or visualization.get("renderer") != GROUNDING_VISUALIZATION_ID
        ):
            raise ValueError("grounding visualization identity drift")
        preview_paths = [
            _verify_artifact(query_root, item["artifact"])
            for item in visualization.get("candidate_previews", [])
        ]
        for candidate in manifest.get("candidates", []):
            load_segmented_target(
                artifact_root=artifact_root, target_ref=candidate["target_ref"],
            )
        return manifest, [overlay_path, *preview_paths]

    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
    depth = np.load(depth_path, allow_pickle=False).astype(np.float64)
    raw_candidates, raw_diagnostics = backend.ground(
        rgb_u8=rgb, text=text, max_candidates=max_candidates,
    )
    diagnostics = dict(raw_diagnostics)
    response_service_identity = diagnostics.pop("_service_identity", None)
    candidates: list[dict[str, Any]] = []
    rendered_candidates: list[dict[str, Any]] = []
    for raw in raw_candidates[:max_candidates]:
        mask = np.asarray(raw["mask"], dtype=bool)
        if mask.shape != depth.shape:
            raise ValueError("grounded mask shape differs from aligned depth")
        summary = _mask_summary(mask, depth)
        localization = _mask_depth_localization(
            mask=mask, depth_m=depth, calibration_path=calibration_path,
            extended_frame=True,
        )
        rank = int(raw["rank"])
        source_index = int(raw["source_index"])
        box = [int(item) for item in raw["bbox_xyxy"]]
        mask_sha256 = hashlib.sha256(
            np.asarray(mask, dtype=np.uint8).tobytes(order="C")
        ).hexdigest()
        identity = {
            "observation_id": observation_id,
            "camera": camera,
            "prompt_kind": "text",
            "text": text,
            "source_index": source_index,
            "mask_sha256": mask_sha256,
            "source": source,
            "backend": backend_record,
            "localization_method": LOCALIZATION_METHOD,
        }
        target_ref = "target-" + _canonical_hash(identity)[:24]
        target_root = _segmented_target_root(
            artifact_root=artifact_root, observation_id=observation_id,
            camera=camera, target_ref=target_ref,
        )
        target_root.mkdir(parents=True, exist_ok=True)
        mask_path = target_root / "mask.npy"
        target_overlay_path = target_root / "overlay.png"
        target_manifest_path = target_root / "manifest.json"
        rendered = {
            "mask": mask,
            "bbox_xyxy": box,
            "rank": rank,
        }
        if not target_manifest_path.is_file():
            _atomic_npy(mask_path, mask.astype(np.uint8))
            target_overlay = _render_grounding_overlay(
                rgb_u8=rgb, candidates=[rendered],
            )
            _atomic_png(target_overlay_path, target_overlay)
            mask_path.chmod(0o444)
            target_overlay_path.chmod(0o444)
            target_manifest = {
                "schema": TARGET_SCHEMA,
                "target_ref": target_ref,
                "identity": identity,
                "prompt": {
                    "kind": "text", "text": text,
                    "source_index": source_index,
                },
                "backend": backend_record,
                "summary": summary,
                "localization": localization,
                "diagnostics": {
                    "candidate_metadata_scope": "grounding_query_manifest",
                },
                "private_mask": _artifact(mask_path, target_root),
                "overlay": _artifact(target_overlay_path, target_root),
            }
            _atomic_json(target_manifest_path, target_manifest)
            target_manifest_path.chmod(0o444)
        else:
            target_manifest = json.loads(
                target_manifest_path.read_text(encoding="utf-8")
            )
            if (
                target_manifest.get("schema") != TARGET_SCHEMA
                or target_manifest.get("identity") != identity
            ):
                raise ValueError("grounded target identity drift")
            _verify_artifact(target_root, target_manifest["private_mask"])
            _verify_artifact(target_root, target_manifest["overlay"])
        _materialize_target_index(
            artifact_root=artifact_root, target_root=target_root,
            manifest_path=target_manifest_path, observation_id=observation_id,
            camera=camera, target_ref=target_ref,
        )
        candidates.append({
            "rank": rank,
            "target_ref": target_ref,
            "backend_score": float(raw["backend_score"]),
            "bbox_xyxy": box,
            "mask_summary": summary,
            "localization": localization,
            "overlay_sha256": target_manifest["overlay"]["sha256"],
        })
        rendered_candidates.append(rendered)

    query_root.mkdir(parents=True, exist_ok=True)
    overlay_path = query_root / "overlay.png"
    overlay = _render_grounding_overlay(
        rgb_u8=rgb, candidates=rendered_candidates,
    )
    _atomic_png(overlay_path, overlay)
    overlay_path.chmod(0o444)
    candidate_previews: list[dict[str, Any]] = []
    preview_paths: list[Path] = []
    # One preview per candidate is unbounded against the result-size ceiling:
    # every one of these reaches images_base64 and adds a 340-byte record, and
    # at 32 the result passes 50,000 bytes and is replaced by a pointer.
    for rendered in rendered_candidates[:GROUNDING_PREVIEW_RENDER_LIMIT]:
        target_ref = next(
            item["target_ref"] for item in candidates
            if item["rank"] == rendered["rank"]
        )
        preview_input = dict(rendered)
        preview_input["target_ref"] = target_ref
        preview_input["backend_score"] = next(
            item["backend_score"] for item in candidates
            if item["rank"] == rendered["rank"]
        )
        preview, preview_record = _render_grounding_candidate_preview(
            rgb_u8=rgb, candidate=preview_input, text=text,
            depth_profile=grounding_preview.profile_input(
                depth_profile, depth_m=depth, calibration_path=calibration_path,
                localization=next(item["localization"] for item in candidates
                                  if item["rank"] == rendered["rank"])),
        )
        preview_path = query_root / f"candidate-T{rendered['rank']}.png"
        _atomic_png(preview_path, preview)
        preview_path.chmod(0o444)
        preview_record["artifact"] = _artifact(preview_path, query_root)
        candidate_previews.append(preview_record)
        preview_paths.append(preview_path)
    overview_artifact = _artifact(overlay_path, query_root)
    manifest = {
        "schema": GROUNDING_QUERY_SCHEMA,
        "grounding_ref": query_ref,
        "identity": query_identity,
        "backend": backend_record,
        "status": "candidates" if candidates else "no_candidate",
        "candidates": candidates,
        "diagnostics": dict(diagnostics),
        "response_service_identity": response_service_identity,
        "overlay": overview_artifact,
        "visualization": {
            "renderer": GROUNDING_VISUALIZATION_ID,
            "policy_visible": True,
            "image_order": [
                "overview",
                *[f"T{item['rank']}" for item in candidate_previews],
            ],
            "overview": overview_artifact,
            "candidate_previews": candidate_previews,
            "claim_boundary": (
                "overview plus candidate-local enlargements from exact public "
                "RGB pixels; no new sensor detail or semantic ground truth"
            ),
        },
    }
    _atomic_json(manifest_path, manifest)
    manifest_path.chmod(0o444)
    return manifest, [overlay_path, *preview_paths]
