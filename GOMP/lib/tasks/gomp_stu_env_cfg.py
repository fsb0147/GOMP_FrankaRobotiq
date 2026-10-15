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
)

# D435IF
cameracfg1: mdp.NvdrCameraCfg = mdp.NvdrCameraCfg(
    name="nvdr_camera_1",
    img_size=(48, 64),  # original: (480, 640)
    fov=2 * math.atan(480 / (2 * 607.27587890625)),
    # fov=0.5,
    z_near=0.1,
    z_far=3.0,
    aspect=float(640 / 480),
    # aspect=1.0,
    track_object=False,
)
# Adapt the camera rig from the Franka-left base at y=0 to B601 at y=0.70m;
# preserve each calibrated camera rotation and shift only its local-world Y.
cameracfg1.matrix_c2w = [[-0.01901652101237916, 0.18020625359669484, -0.9834450051188574, 1.1784954677955182],
                         [0.9994485489541787, 0.03020605271217347, -0.01379102508648633, 0.6998427776734977],
                         [0.02722076270005014, -0.9831649406606162, -0.18068129270578748, 0.23892507964162907],
                         [0.0, 0.0, 0.0, 1.0]]

cameracfg2: mdp.NvdrCameraCfg = deepcopy(cameracfg1)
cameracfg2.name = "nvdr_camera_2"
cameracfg2.matrix_c2w = [[-0.948058159812319, -0.06973792418095016, 0.3103584178723231, 0.3022091535117645],
                         [-0.31781578044679604, 0.24868347328092155, -0.9149588295742771, 1.3332987367419542],
                         [-0.013373679832919178, -0.9660709870645475, -0.2579302088547548, 0.23911061884261717],
                         [0.0, 0.0, 0.0, 1.0]]

cameracfg3: mdp.NvdrCameraCfg = deepcopy(cameracfg1)
cameracfg3.name = "nvdr_camera_3"
cameracfg3.matrix_c2w = [[0.7739373914571257, -0.06325938485416915, 0.6300945677693248, 0.022164176057019994],
                         [-0.6321069934785477, -0.13724169147685172, 0.7626306228549203, 0.1557744871081465],
                         [0.03823170019828376, -0.9885155377374929, -0.14620317627022938, 0.20127566661656882],
                         [0.0, 0.0, 0.0, 1.0]]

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
                "camera_cfgs": [cameracfg1, cameracfg2, cameracfg3],
                "num_obj_point": 512,
                "num_obj_point_each": 512,
                "nvdr_device": NVDR_DEVICE,
                "cat_init_posi": True,  # this should be same as input_position in StudentCfg
                "use_relative_init_posi": True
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
                                                 "ignore_translation": True,
                                             })

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    sensor: ObsGroup = SensorObserveCfg()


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
            for index, (camera_cfg, color) in enumerate(zip(
                (cameracfg1, cameracfg2, cameracfg3), camera_colors, strict=True
            ), start=1):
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


class GOMPStuUnseenEnvCfg(GOMPStuEnvCfg):
    object_file: str = "data/GOMP_USD/unseen.json"
