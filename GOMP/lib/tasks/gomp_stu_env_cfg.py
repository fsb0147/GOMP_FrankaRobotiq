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
cameracfg1.matrix_c2w = [[-0.01901652101237916, 0.18020625359669484, -0.9834450051188574, 1.1784954677955182],
                         [0.9994485489541787, 0.03020605271217347, -0.01379102508648633, -0.00015722232650233758],
                         [0.02722076270005014, -0.9831649406606162, -0.18068129270578748, 0.23892507964162907],
                         [0.0, 0.0, 0.0, 1.0]]

cameracfg2: mdp.NvdrCameraCfg = deepcopy(cameracfg1)
cameracfg2.name = "nvdr_camera_2"
cameracfg2.matrix_c2w = [[-0.948058159812319, -0.06973792418095016, 0.3103584178723231, 0.3022091535117645],
                         [-0.31781578044679604, 0.24868347328092155, -0.9149588295742771, 0.6332987367419541],
                         [-0.013373679832919178, -0.9660709870645475, -0.2579302088547548, 0.23911061884261717],
                         [0.0, 0.0, 0.0, 1.0]]

cameracfg3: mdp.NvdrCameraCfg = deepcopy(cameracfg1)
cameracfg3.name = "nvdr_camera_3"
cameracfg3.matrix_c2w = [[0.7739373914571257, -0.06325938485416915, 0.6300945677693248, 0.022164176057019994],
                         [-0.6321069934785477, -0.13724169147685172, 0.7626306228549203, -0.5442255128918535],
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


class GOMPStuEnvCfg(GOMPActionCurriEnvCfg):
    observations: ObservationsAutoStuCfg = ObservationsAutoStuCfg()
    curriculum: CurriculumAutoStuCfg = CurriculumAutoStuCfg()

    max_pos = 0.02
    max_ori = 0.03

    def __post_init__(self):
        super().__post_init__()


class GOMPStuUnseenEnvCfg(GOMPStuEnvCfg):
    object_file: str = "data/GOMP_USD/unseen.json"
