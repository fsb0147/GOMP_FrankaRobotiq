from dataclasses import MISSING
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, DeformableObjectCfg, RigidObjectCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg
from . import mdp
import math
import os
import torch
import numpy as np
from copy import deepcopy
from scipy.spatial.transform import Rotation as R
from lib.tasks.gomp_env_cfg import (
    GOMPActionCurriEnvCfg,
    ObservationsAutoCfg,
    CurriculumAutoActionCfg,
)

# Two USD-calibrated D435 RGB viewpoints (1=Back, 2=Side).
# Native resolution by default; optional proportional downsampling preserves K/FOV.
from lib.tasks.d435_nvdr import CAMERAS, camera_parameters

_camera_image_scale = float(os.environ.get("GOMP_NVDR_IMAGE_SCALE", "1.0"))
cameracfg1, cameracfg2 = [
    mdp.NvdrCameraCfg(**camera_parameters(name, position, rotation, _camera_image_scale))
    for name, position, rotation in CAMERAS
]

# Optionally move each camera backward along its optical axis (away from the
# scene) while preserving orientation. Keep zero as the normal-task default.
_camera_outward_m = float(os.environ.get("GOMP_NVDR_CAMERA_OUTWARD_M", "0.0"))
if _camera_outward_m < 0.0:
    raise ValueError("GOMP_NVDR_CAMERA_OUTWARD_M must be non-negative")
if _camera_outward_m > 0.0:
    for _camera_id, _camera_cfg in enumerate((cameracfg1, cameracfg2), start=1):
        _camera_matrix = np.asarray(_camera_cfg.matrix_c2w, dtype=np.float64)
        _camera_matrix[:3, 3] -= _camera_matrix[:3, 2] * _camera_outward_m
        _camera_cfg.matrix_c2w = _camera_matrix.tolist()
        print(
            f"[NVDR_CAMERA_OFFSET] camera={_camera_id} outward={_camera_outward_m:.3f}m "
            f"pos=({_camera_matrix[0, 3]:.3f}, {_camera_matrix[1, 3]:.3f}, "
            f"{_camera_matrix[2, 3]:.3f})"
        )


def _nvdr_camera_entries() -> list[tuple[int, mdp.NvdrCameraCfg]]:
    """Return the D435 rig: camera 1=Back, camera 2=Side."""
    camera_map = {1: cameracfg1, 2: cameracfg2}
    raw_ids = os.environ.get("GOMP_NVDR_CAMERA_IDS", "1,2")
    try:
        camera_ids = [int(value.strip()) for value in raw_ids.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError("GOMP_NVDR_CAMERA_IDS must be a comma-separated subset of 1,2") from exc
    if not camera_ids or len(set(camera_ids)) != len(camera_ids) or any(i not in camera_map for i in camera_ids):
        raise ValueError("GOMP_NVDR_CAMERA_IDS must be a non-empty, duplicate-free subset of 1,2")
    return [(camera_id, camera_map[camera_id]) for camera_id in camera_ids]

# NVDR_DEVICE = None
NVDR_DEVICE = os.environ.get("NVDR_DEVICE", "cuda:1")


@configclass
class ObservationsAutoStuCfg(ObservationsAutoCfg):

    @configclass
    class SensorObserveCfg(ObsGroup):
        """Student observations for policy group."""
        # object_partial_cloud_1 = ObsTerm(func=mdp.get_nvdr_point_cloud_at_viewpoint,
        #                                  params={
        #                                      "camera_cfg": cameracfg1,
        #                                      "num_obj_point": 512,
        #                                      "nvdr_device": NVDR_DEVICE
        #                                  })
        # object_partial_cloud_2 = ObsTerm(func=mdp.get_nvdr_point_cloud_at_viewpoint,
        #                                  params={
        #                                      "camera_cfg": cameracfg2,
        #                                      "num_obj_point": 512,
        #                                      "nvdr_device": NVDR_DEVICE
        #                                  })

        # object_partial_cloud_3 = ObsTerm(func=mdp.get_nvdr_point_cloud_at_viewpoint,
        #                                  params={
        #                                      "camera_cfg": cameracfg3,
        #                                      "num_obj_point": 512,
        #                                      "nvdr_device": NVDR_DEVICE
        #                                  })
        object_partial_cloud = ObsTerm(
            func=mdp.get_nvdr_point_cloud_at_viewpoint_multi_camera,
            params={
                "camera_cfgs": [camera_cfg for _, camera_cfg in _nvdr_camera_entries()],
                "num_obj_point": 512,
                "num_obj_point_each": 512,
                "nvdr_device": NVDR_DEVICE,
                "cat_init_posi": True,  # this should be same as input_position in StudentCfg
                "use_relative_init_posi": True,
                "use_relative_target_posi": True,
            })
        object_grasp_pose = ObsTerm(func=mdp.active_grasp_pose,
                                    params={
                                        "object_cfg": SceneEntityCfg("object", body_names="Object"),
                                        "use_sticky": False,
                                        "return_quat": True,
                                    })

        object_grasp_implicit_dist = ObsTerm(func=mdp.get_grasp_implicit_dist,
                                             params={
                                                 "object_cfg": SceneEntityCfg("object", body_names="Object"),
                                                 "planar": True,
                                                 "ignore_translation": False,
                                             })

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    sensor: ObsGroup = SensorObserveCfg()


@configclass
class ObservationsAutoNVDRTeacherCfg(ObservationsAutoCfg):
    """Teacher-compatible observations with the object cloud rendered by NVDR.

    Keep the original ``object_pcd`` observation key and 512x3 shape so a
    Teacher checkpoint can be evaluated without changing its policy network.
    The three camera views are pooled into those 512 points; unlike the
    Student observation, no extra initial-position point is appended.
    """

    @configclass
    class ObjectStateNVDRCfg(ObsGroup):
        object_state = ObsTerm(
            func=mdp.object_state,
            params={"include_vel": True, "record_previous": True},
        )
        object_pcd = ObsTerm(
            func=mdp.get_nvdr_point_cloud_at_viewpoint_multi_camera,
            params={
                "camera_cfgs": [camera_cfg for _, camera_cfg in _nvdr_camera_entries()],
                "num_obj_point": 512,
                "num_obj_point_each": 512,
                "nvdr_device": NVDR_DEVICE,
                "cat_init_posi": False,
            },
        )
        object_init_position = ObsTerm(
            func=mdp.object_goal_init_position,
            params={"use_relative": True},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    object_state: ObsGroup = ObjectStateNVDRCfg()


@configclass
class CurriculumAutoStuCfg:
    """Curriculum terms for the MDP."""
    # Keep the initial-position curriculum available to the shared robot
    # configuration, but disabled by default for student distillation.
    initial_position = CurrTerm(
        func=mdp.curricul_object_initial_position_range,
        params={
            "term_name": "reset_object_init_pose",
            "enabled": False,
            "start_steps": 40000,
            "end_steps": 80000,
            "start_x_offsets": (-0.1, 0.1),
            "start_y_offsets": (-0.25, 0.25),
        },
    )


class GOMPStuEnvCfg(GOMPActionCurriEnvCfg):
    observations: ObservationsAutoStuCfg = ObservationsAutoStuCfg()
    curriculum: CurriculumAutoStuCfg = CurriculumAutoStuCfg()

    max_pos = 0.02
    max_ori = 0.03

    def __post_init__(self):
        super().__post_init__()
        # NVDR cameras are virtual fixed transforms, not USD camera prims.
        # Optionally add small, non-colliding color markers so their positions
        # can be inspected in the Isaac Sim GUI during a low-env smoke test.
        if os.environ.get("GOMP_VISUALIZE_STUDENT_CAMERAS", "0") == "1":
            camera_colors = ((0.12, 0.42, 0.95), (0.62, 0.22, 0.82), (0.95, 0.48, 0.08))
            frustum_depth = float(os.environ.get("GOMP_STUDENT_CAMERA_FRUSTUM_DEPTH_M", "1.5"))
            if frustum_depth <= 0.0:
                raise ValueError("GOMP_STUDENT_CAMERA_FRUSTUM_DEPTH_M must be positive")
            camera_color_map = {1: camera_colors[0], 2: camera_colors[1], 3: camera_colors[2]}
            for index, camera_cfg in _nvdr_camera_entries():
                color = camera_color_map[index]
                camera_matrix = np.asarray(camera_cfg.matrix_c2w, dtype=np.float64)
                camera_pos = tuple(float(value) for value in camera_matrix[:3, 3])
                # NVDR's projection uses camera-space +Z as forward (clip w = z).
                forward = camera_matrix[:3, 2]
                forward /= np.linalg.norm(forward)
                arrow_rot_xyzw = R.align_vectors(
                    forward.reshape(1, 3), np.array([[0.0, 0.0, 1.0]])
                )[0].as_quat()
                arrow_rot_wxyz = tuple(float(value) for value in (
                    arrow_rot_xyzw[3], arrow_rot_xyzw[0], arrow_rot_xyzw[1], arrow_rot_xyzw[2]
                ))
                arrow_length = 0.36
                shaft_length = 0.28
                shaft_pos = tuple(
                    float(camera_pos[axis] + forward[axis] * shaft_length * 0.5)
                    for axis in range(3)
                )
                tip_pos = tuple(
                    float(camera_pos[axis] + forward[axis] * (shaft_length + 0.04))
                    for axis in range(3)
                )
                setattr(
                    self.scene,
                    f"student_camera_marker_{index}",
                    AssetBaseCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/StudentVirtualCamera_{index}",
                        spawn=sim_utils.SphereCfg(
                            radius=0.035,
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=camera_pos),
                    ),
                )
                setattr(
                    self.scene,
                    f"student_camera_direction_shaft_{index}",
                    AssetBaseCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/StudentCameraDirectionShaft_{index}",
                        spawn=sim_utils.CylinderCfg(
                            radius=0.009,
                            height=shaft_length,
                            axis="Z",
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=shaft_pos, rot=arrow_rot_wxyz),
                    ),
                )
                setattr(
                    self.scene,
                    f"student_camera_direction_tip_{index}",
                    AssetBaseCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/StudentCameraDirectionTip_{index}",
                        spawn=sim_utils.ConeCfg(
                            radius=0.035,
                            height=0.08,
                            axis="Z",
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=tip_pos, rot=arrow_rot_wxyz),
                    ),
                )

                # Draw a truncated wireframe frustum using the camera's actual
                # vertical FOV/aspect and c2w basis. NVDR camera +Z is forward.
                right = camera_matrix[:3, 0]
                up = camera_matrix[:3, 1]
                image_aspect = float(camera_cfg.aspect)
                half_height_near = math.tan(float(camera_cfg.fov) * 0.5) * float(camera_cfg.z_near)
                half_width_near = half_height_near * image_aspect
                half_height_far = math.tan(float(camera_cfg.fov) * 0.5) * frustum_depth
                half_width_far = half_height_far * image_aspect
                corner_signs = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))

                def _frustum_corners(depth, half_width, half_height):
                    if camera_cfg.intrinsics is not None:
                        fx, fy, cx, cy = camera_cfg.intrinsics
                        height, width = camera_cfg.img_size
                        # OpenCV camera +Y points down, +Z points forward.
                        return [tuple(float(v) for v in (
                            camera_matrix[:3, 3] + forward * depth
                            + right * ((u - cx) / fx) * depth
                            + up * ((v - cy) / fy) * depth
                        )) for u, v in ((0, 0), (width, 0), (width, height), (0, height))]
                    corners = []
                    for sign_x, sign_y in corner_signs:
                        point = (
                            camera_matrix[:3, 3]
                            + forward * depth
                            + right * sign_x * half_width
                            + up * sign_y * half_height
                        )
                        corners.append(tuple(float(value) for value in point))
                    return corners

                near_corners = _frustum_corners(
                    float(camera_cfg.z_near), half_width_near, half_height_near
                )
                far_corners = _frustum_corners(
                    frustum_depth, half_width_far, half_height_far
                )
                frustum_edges = []
                for corner_index in range(4):
                    next_index = (corner_index + 1) % 4
                    frustum_edges.append((near_corners[corner_index], near_corners[next_index]))
                    frustum_edges.append((far_corners[corner_index], far_corners[next_index]))
                    frustum_edges.append((near_corners[corner_index], far_corners[corner_index]))

                for edge_index, (start, end) in enumerate(frustum_edges, start=1):
                    delta = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
                    edge_length = float(np.linalg.norm(delta))
                    edge_forward = delta / edge_length
                    edge_quat_xyzw = R.align_vectors(
                        edge_forward.reshape(1, 3), np.array([[0.0, 0.0, 1.0]])
                    )[0].as_quat()
                    edge_quat_wxyz = tuple(float(value) for value in (
                        edge_quat_xyzw[3], edge_quat_xyzw[0], edge_quat_xyzw[1], edge_quat_xyzw[2]
                    ))
                    edge_center = tuple(float((start[axis] + end[axis]) * 0.5) for axis in range(3))
                    setattr(
                        self.scene,
                        f"student_camera_frustum_{index}_edge_{edge_index}",
                        AssetBaseCfg(
                            prim_path=(
                                f"{{ENV_REGEX_NS}}/StudentCameraFrustum_{index}_Edge_{edge_index}"
                            ),
                            spawn=sim_utils.CylinderCfg(
                                radius=0.004,
                                height=edge_length,
                                axis="Z",
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                            ),
                            init_state=AssetBaseCfg.InitialStateCfg(
                                pos=edge_center, rot=edge_quat_wxyz
                            ),
                        ),
                    )
                print(
                    f"[STUDENT_CAMERA_MARKER] camera={index} pos={camera_pos} "
                    f"forward=({forward[0]:.3f}, {forward[1]:.3f}, {forward[2]:.3f}) "
                    f"arrow_length={arrow_length:.2f}m frustum_depth={frustum_depth:.2f}m "
                    f"color={color} (local env coordinates)"
                )


@configclass
class GOMPActionCurriNVDRTeacherEnvCfg(GOMPStuEnvCfg):
    """Teacher observations with NVDR input and optional Student camera visuals."""

    observations: ObservationsAutoNVDRTeacherCfg = ObservationsAutoNVDRTeacherCfg()
    # Restore Teacher action-curriculum settings overridden by the Student cfg.
    curriculum: CurriculumAutoActionCfg = CurriculumAutoActionCfg()
    max_pos = 0.06
    max_ori = 0.1


class GOMPStuUnseenEnvCfg(GOMPStuEnvCfg):
    object_file: str = "data/GOMP_USD/unseen.json"
