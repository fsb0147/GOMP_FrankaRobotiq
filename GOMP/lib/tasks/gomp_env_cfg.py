import os
from typing import List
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
import torch
import numpy as np
from scipy.spatial.transform import Rotation as R

TABLE_HEIGHT = 0.0


@configclass
class GeneralManipSceneCfg(InteractiveSceneCfg):
    """Configuration for the scene with a robotic arm."""
    # robots: will be populated by agent env cfg
    robot: ArticulationCfg = MISSING
    # This branch is a fixed bimanual task, so both robots and both
    # end-effector sensors are populated by the Franka environment config.
    robot_2: ArticulationCfg = MISSING
    ee_frame: FrameTransformerCfg = MISSING
    ee_frame_2: FrameTransformerCfg = MISSING
    # target object: will be populated by agent env cfg
    object: RigidObjectCfg | DeformableObjectCfg = MISSING

    # Table
    # table = AssetBaseCfg(
    #     prim_path="{ENV_REGEX_NS}/Table",
    #     # init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, 0], rot=[0, 0, 0, 0]),
    #     init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, TABLE_HEIGHT], rot=[0, 0, 0, 0]),
    #     # spawn=UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"),
    #     spawn=UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/thor_table.usd"),
    # )
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0, 0, TABLE_HEIGHT], rot=[0, 0, 0, 0]),
        spawn=UsdFileCfg(
            # usd_path="data/GOMP_USD/Isaac/thor_table.usd",
            usd_path="data/GOMP_USD/Isaac/thor_table_rigid.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            # articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
        ))

    # plane
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -0.795]),
        spawn=GroundPlaneCfg(),
    )

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


##
# MDP settings
##


@configclass
class ObservationsAutoCfg():
    """Observation terms for the MDP."""

    @configclass
    class RobotStateCfg(ObsGroup):
        """Observations for policy group."""

        joint_state = ObsTerm(func=mdp.joint_state, params={"include_vel": True})
        ee_state = ObsTerm(func=mdp.ee_state, params={
            "rotation_mode": "rot6d",
            "record_previous": True,
        })
        last_action = ObsTerm(func=mdp.last_action, params={"action_name": "arm_action"})
        joint_state_2 = ObsTerm(
            func=mdp.joint_state,
            params={
                "asset_cfg": SceneEntityCfg("robot_2"),
                "include_vel": True,
            },
        )
        ee_state_2 = ObsTerm(
            func=mdp.ee_state,
            params={
                "ee_frame_cfg": SceneEntityCfg("ee_frame_2"),
                "rotation_mode": "rot6d",
                "record_previous": True,
                "previous_state_attr": "previous_ee_state_2",
            },
        )
        last_action_2 = ObsTerm(func=mdp.last_action, params={"action_name": "arm_action_2"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = False

    @configclass
    class ObjectStateAutoCfg(ObsGroup):
        """Observations for policy group."""

        object_state = ObsTerm(func=mdp.object_state, params={
            "include_vel": True,
            "record_previous": True,
        })
        object_pcd = ObsTerm(func=mdp.object_pcd, params={"num_obj_point": 512})
        object_init_position = ObsTerm(func=mdp.object_goal_init_position, params={"use_relative": True})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    # observation groups
    robot_state: ObsGroup = RobotStateCfg()
    object_state: ObsGroup = ObjectStateAutoCfg()


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    # Both terms are populated by the bimanual Franka environment config.
    arm_action: mdp.JointPositionActionCfg | mdp.DifferentialInverseKinematicsActionCfg = MISSING
    arm_action_2: mdp.JointPositionActionCfg | mdp.DifferentialInverseKinematicsActionCfg = MISSING
    # gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


@configclass
class ActionsGripperCfg(ActionsCfg):
    """Gripper Action specifications for the MDP."""

    # will be set by agent env cfg
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


@configclass
class CommandsCfg:
    """Command terms for the MDP."""
    # mdp.UniformPoseCommandCfg


@configclass
class RewardsAutoCfg():
    """Reward terms for the MDP."""
    reaching_object = RewTerm(func=mdp.bimanual_reach_object_potential,
                              params={
                                  "object_cfg": SceneEntityCfg("object"),
                                  "ee_frame_cfg": SceneEntityCfg("ee_frame"),
                                  "ee_frame_cfg_2": SceneEntityCfg("ee_frame_2"),
                                  "k_1": 0.3,
                                  "k_2": 200.0,
                              },
                              weight=0.2)

    manip_object = RewTerm(func=mdp.manip_object_auto_softsticky,
                           params={
                               "object_cfg": SceneEntityCfg("object"),
                               "ee_frame_cfg": SceneEntityCfg("ee_frame"),
                               "ee_frame_cfg_2": SceneEntityCfg("ee_frame_2"),
                               "ignore_position": False,
                               "k_1": 0.3,
                               "k_2": 200.0,
                               "use_soft_set_goal": True,
                               "require_bimanual_contact": True,
                               "contact_enter_threshold": float(
                                   os.environ.get("GOMP_CONTACT_ENTER_THRESHOLD", "0.018")
                               ),
                               "contact_exit_threshold": float(
                                   os.environ.get("GOMP_CONTACT_EXIT_THRESHOLD", "0.023")
                               ),
                               "contact_confirm_steps": int(
                                   os.environ.get("GOMP_CONTACT_CONFIRM_STEPS", "2")
                               ),
                               "lambda_single": float(os.environ.get("GOMP_LAMBDA_SINGLE", "0.02")),
                               "lambda_progress": float(os.environ.get("GOMP_LAMBDA_PROGRESS", "1.0")),
                           },
                           weight=1.0)

    energy_penalty = RewTerm(
        func=mdp.energy_penalty,
        params={
            "robot_cfg": SceneEntityCfg(
                "robot",
                joint_names=["panda_joint[1-7]"],
            ),
        },
        weight=-1e-4,
    )

    energy_penalty_2 = RewTerm(
        func=mdp.energy_penalty,
        params={
            "robot_cfg": SceneEntityCfg(
                "robot_2",
                joint_names=["panda_joint[1-7]"],
            ),
        },
        weight=-1e-4,
    )


@configclass
class TerminationsAutoCfg():
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    object_dropping = DoneTerm(func=mdp.root_height_below_minimum,
                               params={
                                   "minimum_height": -0.05,
                                   "asset_cfg": SceneEntityCfg("object"),
                               })

    object_manip_success = DoneTerm(func=mdp.object_manip_success_auto,
                                    params={
                                        "object_cfg": SceneEntityCfg("object", body_names="Object"),
                                        "ignore_position": False,
                                        "pos_threshold": 0.05,
                                        "ori_threshold": 15,
                                        "stable_velocity": False,
                                        "lin_vel_threshold": 0.05,
                                        "ang_vel_threshold": 0.1,
                                        "stable_time": False,
                                        "success_steps": 5,
                                        "require_bimanual_contact": True,
                                    })


@configclass
class TerminationsAutoActionCfg(TerminationsAutoCfg):
    """Termination terms for the MDP."""

    object_manip_success = DoneTerm(func=mdp.object_manip_success_auto,
                                    params={
                                        "object_cfg": SceneEntityCfg("object", body_names="Object"),
                                        "ignore_position": False,
                                        "pos_threshold": 0.05,
                                        "ori_threshold": 15,
                                        "stable_velocity": True,
                                        "lin_vel_threshold": 0.01,
                                        "ang_vel_threshold": 0.1,
                                        "stable_time": False,
                                        "success_steps": 5,
                                        "require_bimanual_contact": True,
                                    })


@configclass
class TerminationsAutoPLAYCfg(TerminationsAutoCfg):
    """Termination terms for the MDP."""

    object_manip_success = DoneTerm(func=mdp.object_manip_success_auto,
                                    params={
                                        "object_cfg": SceneEntityCfg("object", body_names="Object"),
                                        "ignore_position": False,
                                        "pos_threshold": 0.05,
                                        "ori_threshold": 15,
                                        "stable_velocity": True,
                                        "lin_vel_threshold": 0.01,
                                        "ang_vel_threshold": 0.1,
                                        "stable_time": False,
                                        "success_steps": 5,
                                        "require_bimanual_contact": True,
                                    })


@configclass
class EventAutoCfg():
    """Configuration for events."""

    reset_robot = EventTerm(
        func=mdp.reset_robot_to_default,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "reset_joint_targets": True,
            "reset_type": "random",
        },
    )

    # Randomize the second arm's initial joints as well.  Keeping a separate
    # event makes the two arms independent draws while preserving their
    # distinct default root transforms (robot_2 is placed at the configured
    # second-robot offset).
    reset_robot_2 = EventTerm(
        func=mdp.reset_robot_to_default,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot_2"),
            "reset_joint_targets": True,
            "reset_type": "random",
        },
    )

    reset_object_init_pose = EventTerm(
        func=mdp.reset_object_init_pose,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.3, 0.3),
                "y": (0.3525, 0.6),
                "z": (0.0, 0.0),
                # "roll": (-math.pi, math.pi),
                # "pitch": (-math.pi, math.pi),
                "yaw": (-math.pi, math.pi),
            },
            # Keep the object upright at reset.  Retain a non-empty choice
            # tuple so reset_object_init_pose still recomputes the root Z from
            # the rotated bounding box and places the object on the table.
            "roll_choices": (0.0,),
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names="Object"),
        },
    )

    reset_object_target_state = EventTerm(
        func=mdp.reset_object_target_state,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "random_init_xy": True,
            "stable_align": True,
        },
    )

    reset_friction = EventTerm(
        func=mdp.reset_friction,
        mode="reset",
        params={},
    )


@configclass
class CurriculumAutoCfg:
    """Curriculum terms for the MDP."""
    stable_vel = CurrTerm(func=mdp.curricul_object_manip_success_stable_vel,
                          params={
                              "term_name": "object_manip_success",
                              "start_steps": 50000,
                              "end_steps": 150000,
                              "start_lin_vel_threshold": 0.3,
                              "end_lin_vel_threshold": 0.01,
                              "start_ang_vel_threshold": 1.2,
                              "end_ang_vel_threshold": 0.1,
                          })


@configclass
class CurriculumAutoActionCfg:
    action_scale = CurrTerm(func=mdp.curricul_action_scale,
                            params={
                                "term_name": "arm_action",
                                "start_steps": 10000,
                                "end_steps": 100000,
                                "start_max_pos": 0.06,
                                "start_max_ori": 0.05,
                                "end_max_pos": 0.02,
                                "end_max_ori": 0.03,
                                "edit_clip": True,
                            })
    action_scale_2 = CurrTerm(func=mdp.curricul_action_scale,
                              params={
                                  "term_name": "arm_action_2",
                                  "start_steps": 10000,
                                  "end_steps": 100000,
                                  "start_max_pos": 0.06,
                                  "start_max_ori": 0.05,
                                  "end_max_pos": 0.02,
                                  "end_max_ori": 0.03,
                                  "edit_clip": True,
                              })


@configclass
class CurriculumAutoStableCfg(CurriculumAutoCfg):
    """Curriculum terms for the MDP."""


class GOMPEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the Manipulation environment with Franka robot."""
    # Scene settings
    scene: GeneralManipSceneCfg = GeneralManipSceneCfg(num_envs=2048, env_spacing=2.5, replicate_physics=False)
    # Basic settings
    observations: ObservationsAutoCfg = ObservationsAutoCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsAutoCfg = RewardsAutoCfg()
    terminations: TerminationsAutoCfg = TerminationsAutoCfg()
    events: EventAutoCfg = EventAutoCfg()
    curriculum: CurriculumAutoCfg = CurriculumAutoCfg()

    object_file: str = "data/GOMP_USD/seen.json"
    target_pose_file: str | None = None
    use_robot: str = "isaac_franka"  # "isaac_franka" | "custom_franka"
    max_pos: float = 0.06
    max_ori: float = 0.1
    num_grasps_per_object: int = 10
    robot_init_joints_box: List[List[float]] = [
        [-0.3, -torch.pi / 6, -0.2, -2.7432, -0.3335, 1.5269, -torch.pi / 2, 0.0, 0.0],
        [0.3, -torch.pi / 12, 0.2, -1.5237, 0.3335, 2.5744, torch.pi / 2, 0.0, 0.0],
    ]
    obj_operate_range: List[List[float]] = [[0.2, 0.3525], [0.8, 0.6]]
    obj_default_height: float = 0.2  # default height to init object above table before computing z axis
    obj_begin_x: float = 0.5
    num_points: int = 512
    num_points_grasp: int = 1000
    table_height: float = TABLE_HEIGHT

    random_object_friction: bool = True
    random_table_friction: bool = True
    object_friction_range: tuple[float, float] = (0.3, 0.7)  # min, max
    object_restitution_range: tuple[float, float] = (0.0, 0.2)  # min, max
    table_friction_range: tuple[float, float] = (0.3, 0.8)  # min, max
    friction_num_buckets: int = 128
    random_mass: bool = True
    density_range: tuple[float, float] = (500.0, 1500.0)  # min, max
    random_scale: bool = True
    scale_range: tuple[float, float] = (0.8, 1.2)  # min, max
    max_num_meta_cache_buffer: int = 512

    debug: bool = False
    ee_debug_vis: bool = False
    use_dumped_grasp: bool = True  # only single gpu

    mirror_grasps: bool = True
    auto_target = True

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 8
        self.sim.render_interval = self.decimation
        self.episode_length_s = 30.0
        self.viewer.eye = (3.5, 3.5, 3.5)
        # simulation settings
        self.sim.dt = 1.0 / 80.0
        self.sim.physx.enable_ccd = True
        self.sim.physics_material.static_friction = 0.5
        self.sim.physics_material.dynamic_friction = 0.5


@configclass
class GOMPUnseenEnvCfg(GOMPEnvCfg):
    object_file: str = "data/GOMP_USD/unseen.json"


class GOMPActionCurriEnvCfg(GOMPEnvCfg):
    curriculum: CurriculumAutoActionCfg = CurriculumAutoActionCfg()
    terminations: TerminationsAutoActionCfg = TerminationsAutoActionCfg()

    def __post_init__(self):
        super().__post_init__()
