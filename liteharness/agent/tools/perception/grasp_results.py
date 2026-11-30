"""Policy-visible grasp and grounding result projections and selection evidence."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from liteharness.agent.tools.perception import overhead_view, target_support
from liteharness.agent.tools.perception.grasp_compilation import _public_grasp_compiler_identity
from liteharness.agent.tools.perception.grasp_compiler import PANDA_GRIP_SITE_COMPILER_IDENTITY
from liteharness.agent.tools.perception.grasp_artifacts import load_segmented_target
from liteharness.agent.tools.perception.grasp_contracts import (
    GRASP_COMPILER_IDENTITIES,
    _EXTENDED_FRAME_KEYS,
)


def perception_selection_evidence(
    *, result: Mapping[str, Any], artifact_root: Path,
    source_size: tuple[int, int], point_uv: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Expose selection/depth limitations without declaring task identity."""
    import numpy as np

    width, height = source_size
    references = [result["target_ref"]] if point_uv is not None else [
        candidate["target_ref"] for candidate in result["candidates"]
    ]
    records = []
    point_inside = None
    for reference in references:
        target, mask_path, _ = load_segmented_target(artifact_root=artifact_root, target_ref=reference)
        mask = np.load(mask_path, allow_pickle=False).astype(bool)
        if mask.shape != (height, width):
            raise ValueError("selection evidence dimensions differ from source image")
        if point_uv is not None:
            point_inside = bool(mask[point_uv[1], point_uv[0]])
        summary, localization = target["summary"], target.get("localization", {})
        def number(value: Any) -> float | None:
            return float(value) if type(value) in (int, float) and math.isfinite(value) else None
        extent = localization.get("extent_xyz_m")
        if not (isinstance(extent, list) and len(extent) == 3
                and all(number(value) is not None for value in extent)):
            extent = None
        records.append({
            "target_ref": reference,
            "mask_touches_image_boundary": bool(mask[0].any() or mask[-1].any()
                                                or mask[:, 0].any() or mask[:, -1].any()),
            "mask_pixel_count": int(np.count_nonzero(mask)),
            "depth_valid_fraction": number(summary.get("depth_valid_fraction")),
            "depth_inlier_fraction": number(localization.get("depth_inlier_fraction")),
            "primary_component_fraction": number(localization.get("primary_component_fraction")),
            "visible_extent_xyz_m": extent,
        })
    return {
        "schema": "liteharness.perception-selection-evidence.v1",
        "prompt_kind": "point" if point_uv is not None else "text",
        "source_image_size": [width, height],
        "point_uv": None if point_uv is None else list(point_uv),
        "point_inside_returned_mask": point_inside,
        "semantic_identity_verified": False,
        "targets": records,
    }


def grasp_public_result(
    manifest: Mapping[str, Any], overlay_path: Path,
) -> dict[str, Any]:
    from PIL import Image

    with Image.open(overlay_path) as image:
        width, height = image.size
    identity = manifest["identity"]
    return {
        "success": True,
        "status": manifest["status"],
        "observation_id": identity["observation_id"],
        "target_ref": identity["target_ref"],
        "camera": identity["camera"],
        "query_ref": manifest["query_ref"],
        "backend": manifest["backend"],
        "candidates": manifest["candidates"],
        "diagnostics": manifest["diagnostics"],
        "overlay": {
            "sha256": manifest["overlay"]["sha256"],
            "width": width,
            "height": height,
        },
    }


def project_target_frame(result: Any, *, declared: bool, support_declared: bool = False,
                         footprint_declared: bool = False) -> Any:
    """Keep or drop the extended principal frame, the support height and the footprint on a policy result.

    The live producers measure all three into the artifact; each surface receives only what it
    declares (``target_principal_frame_v1``, ``target_support_height_v1``,
    ``overhead_footprint_localization_v1``), so one producer serves surfaces written before any
    existed. The frozen v1 batch producer measures none.
    """

    if not isinstance(result, Mapping):
        return result
    keys = ((() if declared else _EXTENDED_FRAME_KEYS) + (() if support_declared else target_support.KEYS)
            + (() if footprint_declared else (*overhead_view.KEYS, overhead_view.POSE_KEY)))
    candidates = result.get("candidates") or ()
    holders = [result, *(item for item in candidates if isinstance(item, Mapping))]
    for holder in holders:
        localization = holder.get("localization")
        if isinstance(localization, dict):
            for key in keys:
                localization.pop(key, None)
    return result


def grounding_public_result(
    manifest: Mapping[str, Any], overlay_path: Path,
) -> dict[str, Any]:
    from PIL import Image

    with Image.open(overlay_path) as image:
        width, height = image.size
    identity = manifest["identity"]
    candidate_previews = []
    for image_index, preview in enumerate(
        manifest["visualization"]["candidate_previews"], start=1,
    ):
        candidate_previews.append({
            "image_index": image_index,
            "rank": preview["rank"],
            "target_ref": preview["target_ref"],
            "sha256": preview["artifact"]["sha256"],
            "source_dimensions": preview["source_dimensions"],
            "source_bbox_xyxy": preview["source_bbox_xyxy"],
            "crop_xyxy": preview["crop_xyxy"],
            "render_dimensions": preview["render_dimensions"],
            "resampling": preview["resampling"],
        })
    return {
        "success": True,
        "status": manifest["status"],
        "observation_id": identity["observation_id"],
        "camera": identity["camera"],
        "text": identity["text"],
        "grounding_ref": manifest["grounding_ref"],
        "backend": manifest["backend"],
        "candidates": manifest["candidates"],
        "diagnostics": manifest["diagnostics"],
        "candidate_previews": candidate_previews,
        "overlay": {
            "sha256": manifest["overlay"]["sha256"],
            "width": width,
            "height": height,
            "image_index": 0,
        },
    }


def grasp_plan_public_result(
    manifest: Mapping[str, Any], overlay_path: Path,
) -> dict[str, Any]:
    base = grasp_public_result(manifest, overlay_path)
    compiler_identity = manifest.get("identity", {}).get("compiler")
    if (
        not isinstance(compiler_identity, Mapping)
        or compiler_identity.get("id") not in GRASP_COMPILER_IDENTITIES
    ):
        raise ValueError("grasp plan compiler identity is unavailable")
    compiled = [dict(item) for item in manifest["compiled_candidates"]]
    diagnostics = dict(base["diagnostics"])
    diagnostics["compiler_returned_candidate_count"] = len(compiled)
    return {
        "success": True,
        "status": "candidates" if compiled else "no_candidate",
        "observation_id": base["observation_id"],
        "target_ref": base["target_ref"],
        "camera": base["camera"],
        "grasp_query_ref": base["query_ref"],
        "backend": base["backend"],
        # The Panda grasp_plan_v1 result schema publishes the complete
        # registered identity; the dual-arm surfaces' frozen result schemas
        # pin the restricted projection without reconstruction constants.
        "compiler": (
            dict(compiler_identity)
            if compiler_identity["id"] == PANDA_GRIP_SITE_COMPILER_IDENTITY["id"]
            else _public_grasp_compiler_identity(compiler_identity)
        ),
        "candidates": compiled,
        "diagnostics": diagnostics,
        "overlay": base["overlay"],
    }
