"""RGB-D camera admission for the grasp backend input cloud."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from liteharness.agent.tools.geometry.geometry import fuse_rgbd_pointcloud_sources
from liteharness.agent.tools.perception.grasp_artifacts import _file_hash
from liteharness.agent.tools.perception.grasp_contracts import GRASP_BACKEND_MINIMUM_CAMERA_POINTS


def _camera_rgbd_admission(
    *, observation_root: Path, observation: Mapping[str, Any], camera_name: str,
) -> tuple[str | None, dict[str, Any] | None]:
    """Classify one camera's RGB-D source for the fused proposer input.

    Returns ``(reason, record)``.  A non-``None`` reason is drawn from
    ``GRASP_BACKEND_EXCLUSION_REASONS`` so an excluded camera is always named
    in evidence instead of disappearing from the fusion.
    """

    import numpy as np

    record = observation.get("cameras", {}).get(camera_name)
    if not isinstance(record, Mapping):
        return "camera_absent_from_observation", None
    files = record.get("files")
    if not isinstance(files, Mapping):
        return "rgbd_source_reference_missing", None
    resolved_root = observation_root.resolve()
    references: dict[str, dict[str, Any]] = {}
    for role in ("rgb_lossless_png", "depth_numpy_m_f32", "calibration"):
        reference = files.get(role)
        relative = reference.get("path") if isinstance(reference, Mapping) else None
        if not isinstance(relative, str):
            return "rgbd_source_reference_missing", None
        path = (observation_root / relative).resolve()
        if not path.is_file() or not path.is_relative_to(resolved_root):
            return "rgbd_source_file_unavailable", None
        digest = _file_hash(path)
        if digest != reference.get("sha256"):
            return "rgbd_source_hash_drift", None
        references[role] = {"path": relative, "sha256": digest, "resolved": path}
    try:
        calibration = json.loads(
            references["calibration"]["resolved"].read_text(encoding="utf-8")
        )
        intrinsic = np.asarray(calibration["intrinsic_cv"], dtype=np.float64)
        extrinsic = np.asarray(calibration["extrinsic_cv"], dtype=np.float64)
        if extrinsic.shape == (3, 4):
            extrinsic = np.vstack([extrinsic, [0.0, 0.0, 0.0, 1.0]])
        if (
            intrinsic.shape != (3, 3) or extrinsic.shape != (4, 4)
            or not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all()
            or abs(float(np.linalg.det(extrinsic))) < 1e-9
        ):
            return "rgbd_calibration_invalid", None
        camera_to_world = np.linalg.inv(extrinsic)
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return "rgbd_calibration_invalid", None
    return None, {
        "camera": camera_name,
        # Per-camera calibration travels with the fused cloud: a reader can
        # reproject any fused point without reopening the observation.
        "calibration": {
            "path": references["calibration"]["path"],
            "sha256": references["calibration"]["sha256"],
            "convention": "opencv_camera_optical",
            "intrinsic_cv": [[float(value) for value in row] for row in intrinsic],
            "extrinsic_cv_world_to_camera": [
                [float(value) for value in row] for row in extrinsic
            ],
            "camera_to_world": [
                [float(value) for value in row] for row in camera_to_world
            ],
        },
        "files": {
            role: {"path": value["path"], "sha256": value["sha256"]}
            for role, value in references.items()
        },
    }


def _admit_backend_scene_cameras(
    *, observation_root: Path, observation: Mapping[str, Any],
    workspace_bounds_m: Mapping[str, list[float]],
    target_source_camera: str, requested_cameras: Sequence[str],
    voxel_size_m: float, max_depth_m: float,
) -> dict[str, Any]:
    """Fuse every usable requested camera into one proposer input cloud.

    The target source camera is always first, so it wins voxel ties and the
    fused cloud stays consistent with the single-camera target mask.  Every
    other camera either contributes or is excluded with a named reason; the
    target source camera failing is a hard error, exactly as before.
    """

    seen: set[str] = set()
    candidates: list[str] = []
    excluded: list[dict[str, Any]] = []
    for name in [target_source_camera, *requested_cameras]:
        text = str(name)
        if text in seen:
            if text != target_source_camera:
                excluded.append({
                    "camera": text, "reason": "duplicate_camera_request",
                })
            continue
        seen.add(text)
        candidates.append(text)

    calibrations: dict[str, Any] = {}
    source_files: dict[str, Any] = {}
    admitted: list[str] = []
    for name in candidates:
        reason, record = _camera_rgbd_admission(
            observation_root=observation_root, observation=observation,
            camera_name=name,
        )
        if reason is None and len(candidates) > 1:
            # A camera only earns a place in the fused geometry once its own
            # depth actually lands inside the workspace.
            try:
                probe = fuse_rgbd_pointcloud_sources(
                    observation_root=observation_root, observation=observation,
                    workspace_bounds_m=workspace_bounds_m, camera_names=(name,),
                    voxel_size_m=voxel_size_m, max_depth_m=max_depth_m,
                )
            except (ValueError, TypeError, KeyError, OSError, EOFError):
                reason = "rgbd_depth_unusable"
            else:
                if int(probe["sources"][0].get("workspace_points", 0)) < (
                    GRASP_BACKEND_MINIMUM_CAMERA_POINTS
                ):
                    reason = "insufficient_workspace_depth_points"
        if reason is not None:
            if name == target_source_camera:
                raise ValueError(
                    "grasp backend input requires the target source camera "
                    f"{name}: {reason}"
                )
            excluded.append({"camera": name, "reason": reason})
            continue
        admitted.append(name)
        calibrations[name] = record["calibration"]
        source_files[name] = record["files"]

    fused = fuse_rgbd_pointcloud_sources(
        observation_root=observation_root, observation=observation,
        workspace_bounds_m=workspace_bounds_m, camera_names=tuple(admitted),
        voxel_size_m=voxel_size_m, max_depth_m=max_depth_m,
    )
    return {
        "fused": fused,
        "requested_cameras": [str(name) for name in requested_cameras],
        "contributing_cameras": admitted,
        "excluded_cameras": excluded,
        "calibrations": calibrations,
        "source_files": source_files,
    }
