"""Content-addressed grasp query orchestration and source binding."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from liteharness.agent.tools.perception.grasp_artifacts import (
    _artifact,
    _atomic_json,
    _canonical_hash,
    _segmentation_source_identity,
    load_segmented_target,
)
from liteharness.agent.tools.perception.grasp_contracts import GRASP_SCENE_CAMERAS
from liteharness.agent.tools.perception.grasp_localization import _camera_points_to_world
from liteharness.agent.tools.perception.grasp_services import GraspProposalBackend


def materialize_grasp_query(
    *, artifact_root: Path, observation_id: str, target_ref: str,
    observation_root: Path, observation: Mapping[str, Any],
    rgb_path: Path, depth_path: Path, calibration_path: Path,
    workspace_bounds_m: Mapping[str, list[float]], max_candidates: int,
    backend: GraspProposalBackend, compile_for_execution: bool = False,
    scene_cameras: Sequence[str] = GRASP_SCENE_CAMERAS,
    backend_scene_cameras: Sequence[str] | None = None,
    compiler_id: str | None = None,
    execution_tool: str = "move_free_space",
    public_contact_pose: bool = False,
    review_source_binding: Mapping[str, Any] | None = None,
    candidate_selection: Mapping[str, Any] | None = None,  # see grasp_selection.py
    observed_extent: bool = False,  # scene_extent_review.CAPABILITY
    review_policy_visible: bool = False,  # the surface delivers the review image
    lift_m: float | None = None,  # skill_geometry.split_liftable
) -> tuple[dict[str, Any], Path]:
    """Bind, reuse or materialize one content-addressed grasp query.

    The steps live in grasp_query.py and use the shared perception helpers.
    """

    from liteharness.agent.tools.perception.grasp_query import (
        _grasp_backend_input,
        _grasp_backend_record,
        _grasp_input_pointcloud_record,
        _grasp_query_identity,
        _grasp_query_manifest,
        _grasp_query_points,
        _propose_grasp_candidates,
        _registered_grasp_compiler,
        _verified_grasp_query,
        _write_grasp_backend_output,
        _write_grasp_global_review,
        _write_grasp_input_pointcloud,
        _write_grasp_overlay,
    )

    target, mask_path, identity, actual_source = _current_grasp_target(
        artifact_root=artifact_root, observation_id=observation_id,
        target_ref=target_ref, rgb_path=rgb_path, depth_path=depth_path,
        calibration_path=calibration_path,
    )
    backend_record = _grasp_backend_record(backend)
    compiler = _registered_grasp_compiler(compiler_id)
    target_source_camera = str(identity["camera"])
    proposer_input = _grasp_backend_input(
        observation_root=observation_root, observation=observation,
        workspace_bounds_m=workspace_bounds_m,
        target_source_camera=target_source_camera,
        backend_scene_cameras=backend_scene_cameras,
    )
    query_identity = _grasp_query_identity(
        observation_id=observation_id, target_ref=target_ref, identity=identity,
        actual_source=actual_source, backend_input_profile=proposer_input.profile,
        workspace_bounds_m=workspace_bounds_m, max_candidates=max_candidates,
        backend_record=backend_record, compiler=compiler,
        compile_for_execution=compile_for_execution,
        execution_tool=execution_tool, target=target,
        public_contact_pose=public_contact_pose,
        review_source_binding=review_source_binding,
        candidate_selection=candidate_selection, observed_extent=observed_extent,
    )
    query_ref = "grasp-query-" + _canonical_hash(query_identity)[:24]
    query_root = artifact_root / "grasp-queries" / query_ref
    manifest_path = query_root / "manifest.json"
    if manifest_path.is_file():
        return _verified_grasp_query(query_root, manifest_path, query_identity)

    points = _grasp_query_points(
        mask_path=mask_path, depth_path=depth_path,
        calibration_path=calibration_path, backend_input=proposer_input.fused,
    )
    proposals = _propose_grasp_candidates(
        backend=backend, points=points, target_ref=target_ref,
        workspace_bounds_m=workspace_bounds_m, max_candidates=max_candidates,
        candidate_selection=candidate_selection, compiler=compiler,
        compile_for_execution=compile_for_execution,
        public_contact_pose=public_contact_pose, lift_m=lift_m,
    )
    target_world = _camera_points_to_world(points.target_camera, points.camera_to_world)
    query_root.mkdir(parents=True, exist_ok=True)
    input_pointcloud_path = _write_grasp_input_pointcloud(query_root, points, target_world)
    overlay_path, overlay, visualization = _write_grasp_overlay(
        query_root=query_root, rgb_path=rgb_path, depth_path=depth_path,
        mask_path=mask_path, calibration_path=calibration_path,
        observation_id=observation_id, target_ref=target_ref,
        candidates=proposals.candidates, compiler=compiler,
        execution_tool=execution_tool,
    )
    review_visualization, review_pointcloud = _write_grasp_global_review(
        query_root=query_root, observation_root=observation_root,
        observation=observation, workspace_bounds_m=workspace_bounds_m,
        scene_cameras=scene_cameras, camera_to_world=points.camera_to_world,
        target_world=target_world, overlay=overlay,
        observation_id=observation_id, target_ref=target_ref,
        target_source_camera=target_source_camera,
        candidates=proposals.candidates, compiler=compiler,
        proposer_input=proposer_input, observed_extent=observed_extent,
        review_policy_visible=review_policy_visible,
    )
    backend_output_record = _write_grasp_backend_output(
        query_root, proposals.backend_output, proposals.input_regime,
    )
    manifest = _grasp_query_manifest(
        query_ref=query_ref, query_identity=query_identity,
        backend_record=backend_record, proposals=proposals,
        backend_output_record=backend_output_record,
        visualization=visualization,
        review_visualization=review_visualization,
        review_pointcloud=review_pointcloud,
        input_pointcloud=_grasp_input_pointcloud_record(
            query_root=query_root, input_pointcloud_path=input_pointcloud_path,
            identity=identity, target_source_camera=target_source_camera,
            proposer_input=proposer_input, points=points,
            target_world=target_world,
        ),
        overlay=_artifact(overlay_path, query_root),
    )
    _atomic_json(manifest_path, manifest)
    manifest_path.chmod(0o444)
    return manifest, overlay_path


def _current_grasp_target(
    *, artifact_root: Path, observation_id: str, target_ref: str,
    rgb_path: Path, depth_path: Path, calibration_path: Path,
) -> tuple[Mapping[str, Any], Path, Mapping[str, Any], dict[str, Any]]:
    """Load the target and refuse it unless it was segmented from this RGB-D."""

    target, mask_path, _target_overlay = load_segmented_target(
        artifact_root=artifact_root, target_ref=target_ref,
    )
    identity = target.get("identity", {})
    if identity.get("observation_id") != observation_id:
        raise ValueError("target_ref is stale for the current observation")
    source = identity.get("source", {})
    actual_source = _segmentation_source_identity(
        observation_id=observation_id, camera=identity.get("camera", ""),
        rgb_path=rgb_path, depth_path=depth_path,
        calibration_path=calibration_path,
    )
    legacy_source = {
        "rgb_sha256": actual_source["files"]["rgb"]["sha256"],
        "depth_sha256": actual_source["files"]["depth"]["sha256"],
        "calibration_sha256": actual_source["files"]["calibration"]["sha256"],
    }
    if source != actual_source and source != legacy_source:
        raise ValueError("target_ref source artifacts do not match the current observation")
    return target, mask_path, identity, actual_source
