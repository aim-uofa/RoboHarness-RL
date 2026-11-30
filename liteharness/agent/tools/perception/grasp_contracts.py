"""Frozen grasp, grounding and segmented-target identities and contracts."""

from __future__ import annotations

import re

from liteharness.agent.tools.geometry.aloha_gripper_geometry import (
    ALOHA_NOMINAL_MAXIMUM_OPENING_M,
    ALOHA_SOURCE_BINDING,
)
from liteharness.agent.tools.geometry.arx_x5_gripper import ARX_X5_LINK6_COMPILER_IDENTITIES
from liteharness.agent.tools.perception.grasp_compiler import PANDA_GRIP_SITE_COMPILER_IDENTITY
from liteharness.agent.tools.geometry.x5_topdown import X5_TOPDOWN_COMPILER_IDENTITIES


TARGET_SCHEMA = "liteharness.segmented-target.v2"


TARGET_INDEX_SCHEMA = "liteharness.segmented-target-index.v1"


GRASP_QUERY_SCHEMA = "liteharness.grasp-query.v7"


GROUNDING_QUERY_SCHEMA = "liteharness.grounding-query.v2"


TARGET_REF_PATTERN = re.compile(r"target-[0-9a-f]{24}")


LOCALIZATION_METHOD = "mask_depth_primary_component_robust_pca_v1"


DEPTH_INLIER_GEOMETRY_CAPABILITY = "public_target_geometry_depth_inliers_v2"


DEPTH_INLIER_SELECTION_METHOD = "valid_depth_primary_component_mad_v1"


TARGET_GEOMETRY_QUALITY_MINIMUMS = {
    "depth_valid_fraction": 0.7,
    "depth_inlier_fraction": 0.7,
    "primary_component_fraction": 0.6,
}


SAM3_MODEL_IDENTITY = {
    "family": "sam3",
    "source_commit": "6fe87d64a5beb9084923d7a9e002741178635b09",
    "checkpoint_sha256": (
        "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
    ),
}


CONTACT_GRASPNET_MODEL_IDENTITY = {
    "family": "contact_graspnet_pytorch",
    "source_commit": "da3dcfb2f53e43b186083ee4a9d1e232f73efc98",
    "checkpoint_sha256": (
        "39fc3439d5814043ba64e0715c127c2e8aca6ea376c22614e11af1bc89317762"
    ),
    "config_sha256": (
        "7ae6cc15c726e8ec2c46b0c799d58ca95caeb9ce9f261aaaf3e467712df76ac5"
    ),
}


ALOHA_END_EFFECTOR_COMPILER_IDENTITIES = {
    arm: {
        "id": f"contact_graspnet_to_robotwin_aloha_{arm}_end_effector_v1",
        "embodiment_descriptor_id": "aloha_agilex",
        "source_pose_convention": "contact_graspnet_panda_gripper_origin_opencv_v2",
        "controlled_point": "end_effector",
        "controlled_point_semantics": "RoboTwin_planner_pose",
        "contact_graspnet_gripper_depth_m": 0.1034,
        "source_origin_to_controlled_point_m": 0.0,
        "controlled_point_to_contact_baseline_m": 0.1034,
        "maximum_opening_m": ALOHA_NOMINAL_MAXIMUM_OPENING_M,
        "axis_mapping": {
            "model_approach_z": "end_effector_local_positive_x",
            "model_jaw_x": "end_effector_local_positive_y",
        },
        "arm": arm,
        "source_binding": ALOHA_SOURCE_BINDING,
    }
    for arm in ("left", "right")
}


ALOHA_GRIP_CENTER_COMPILER_IDENTITIES = {
    arm: {
        "id": f"contact_graspnet_to_robotwin_aloha_{arm}_grip_center_v2",
        "embodiment_descriptor_id": "aloha_agilex",
        "source_pose_convention": "contact_graspnet_panda_gripper_origin_opencv_v2",
        "controlled_point": "end_effector",
        "controlled_point_semantics": "parallel_jaw_grip_center_tcp",
        "contact_graspnet_gripper_depth_m": 0.1034,
        "source_origin_to_controlled_point_m": 0.12,
        "controlled_point_to_contact_baseline_m": -0.0166,
        "maximum_opening_m": ALOHA_NOMINAL_MAXIMUM_OPENING_M,
        "axis_mapping": {
            "model_approach_z": "grip_center_local_positive_x",
            "model_jaw_x": "grip_center_local_positive_y",
        },
        "arm": arm,
        "source_binding": ALOHA_SOURCE_BINDING,
    }
    for arm in ("left", "right")
}


ALOHA_GRIP_CENTER_STANDOFF_COMPILER_IDENTITIES = {
    arm: {
        **identity,
        "id": f"contact_graspnet_to_robotwin_aloha_{arm}_grip_center_v3",
        # Contact-GraspNet reports the origin of its Panda gripper model.
        # Its own source-bound finger/contact depth is 103.4 mm.  The 120 mm
        # ALOHA link6 -> public-TCP transform is applied later by the RoboTwin
        # motion adapter and must not be reused here.
        "source_origin_to_controlled_point_m": 0.1034,
        "controlled_point_to_contact_baseline_m": 0.0,
        "maximum_approach_m": 0.10,
        # A deterministic public-RGB-D candidate family complements learned
        # oblique proposals.  The TCP target is a small qualified clearance
        # above the robust visible top surface; pre-grasp remains 100 mm back
        # along world-down approach.  These values are ALOHA compiler facts,
        # not task/object GT.
        "public_rgbd_topdown_profile": {
            "surface_percentile": 95.0,
            "contact_clearance_m": 0.008,
            "pregrasp_standoff_m": 0.10,
            "maximum_candidates": 2,
        },
    }
    for arm, identity in ALOHA_GRIP_CENTER_COMPILER_IDENTITIES.items()
}


GRASP_COMPILER_IDENTITIES = {
    PANDA_GRIP_SITE_COMPILER_IDENTITY["id"]: PANDA_GRIP_SITE_COMPILER_IDENTITY,
    **{
        identity["id"]: identity
        for identity in ALOHA_END_EFFECTOR_COMPILER_IDENTITIES.values()
    },
    **{
        identity["id"]: identity
        for identity in ALOHA_GRIP_CENTER_COMPILER_IDENTITIES.values()
    },
    **{
        identity["id"]: identity
        for identity in ALOHA_GRIP_CENTER_STANDOFF_COMPILER_IDENTITIES.values()
    },
    **{
        identity["id"]: identity
        for identity in ARX_X5_LINK6_COMPILER_IDENTITIES.values()
    },
    **{identity["id"]: identity for identity in X5_TOPDOWN_COMPILER_IDENTITIES.values()},
}


GRASP_PLAN_VISUALIZATION_ID = "grasp-plan-target-local-contact-sheet.v2"


GRASP_PLAN_REVIEW_ID = "grasp-plan-global-pointcloud-review.v3"


GRASP_INPUT_POINTCLOUD_SCHEMA = "liteharness.grasp-input-pointcloud.v4"


GRASP_SCENE_CAMERAS = ("agentview", "wrist")


#: One colour per drawable grasp candidate, shared by the camera overlay and
#: the global review so the two renderings of one candidate list cannot
#: disagree. The number of colours is the number of candidates that can be
#: attributed, so extending this table is what raises that bound.
GRASP_CANDIDATE_COLOURS = ((255, 82, 82), (80, 210, 255), (255, 205, 64), (96, 255, 96))


GRASP_MAX_DRAWABLE_CANDIDATES = len(GRASP_CANDIDATE_COLOURS)


GRASP_FUSION_VOXEL_SIZE_M = 0.005


GRASP_FUSION_MAX_DEPTH_M = 2.5


GRASP_BACKEND_INPUT_FUSION_SCHEMA = "liteharness.grasp-backend-input-fusion.v1"


GRASP_BACKEND_SINGLE_VIEW_SCOPE = "target_source_camera_rgbd_only"


GRASP_BACKEND_FUSED_SCOPE = "multiview_fused_rgbd"


GRASP_BACKEND_SINGLE_VIEW_INPUT_SCOPE = "target_source_camera_for_backend_only"


GRASP_BACKEND_FUSED_INPUT_SCOPE = "multiview_fused_rgbd_for_backend"


# One camera must place at least this many deduplicated points inside the
# workspace before it is allowed to alter the proposer's input geometry.
GRASP_BACKEND_MINIMUM_CAMERA_POINTS = 16


# Closed vocabulary: a camera that cannot enter the fused proposer input is
# always recorded with exactly one of these reasons, never silently dropped.
GRASP_BACKEND_EXCLUSION_REASONS = (
    "camera_absent_from_observation",
    "rgbd_source_reference_missing",
    "rgbd_source_file_unavailable",
    "rgbd_source_hash_drift",
    "rgbd_calibration_invalid",
    "rgbd_depth_unusable",
    "insufficient_workspace_depth_points",
    "duplicate_camera_request",
)


#: What the resident SAM3 text-grounding service accepts, which is not what the
#: overlay palette can draw. ``infer_ground`` refuses anything outside [1,3] with
#: a 422, and the palette's 32 was being used as the request bound: eleven calls
#: in one cohort asked for 4, 6 or 8 and every one came back as an HTTP status
#: the policy could not act on, while all 291 calls at three or fewer succeeded.
#: The two limits are different questions and this is the one the wire answers.
GROUNDING_REQUEST_MAX_CANDIDATES = 3


#: Surfaces declaring this receive the target's full measured principal frame.
#: Older and frozen surfaces keep the single axis they were written against;
#: their result schemas forbid unknown properties, and the producer is shared,
#: so the extra measurements are removed on the way out rather than never taken.
TARGET_PRINCIPAL_FRAME_CAPABILITY = "target_principal_frame_v1"


#: Measured by :func:`_principal_frame`, delivered only under the capability.
_EXTENDED_FRAME_KEYS = (
    "principal_axes_world", "principal_extents_m", "largest_extent_m", "middle_extent_m",
    "smallest_extent_m", "largest_extent_axis_world", "middle_extent_axis_world", "smallest_extent_axis_world",
)
