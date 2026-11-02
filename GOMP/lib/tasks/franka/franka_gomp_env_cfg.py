# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, ArticulationCfg, AssetBaseCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg, UrdfFileCfg
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.types import ArticulationActions
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mdp.actions import RelativeJointPositionAction
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.actuators import ImplicitActuatorCfg, ImplicitActuator
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG, FRANKA_PANDA_HIGH_PD_CFG  # isort: skip
from dataclasses import MISSING
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers import EventTermCfg, SceneEntityCfg

from lib.tasks import mdp
from lib.tasks.gomp_env_cfg import GOMPEnvCfg, GOMPUnseenEnvCfg, GOMPActionCurriEnvCfg
from lib.tasks.gomp_stu_env_cfg import (
    GOMPActionCurriNVDRTeacherEnvCfg,
    GOMPStuEnvCfg,
    GOMPStuUnseenEnvCfg,
)

import os
import json
import torch
import math
import numpy as np
from scipy.spatial.transform import Rotation as R


def _env_vec3(name: str, default: list[float]) -> list[float]:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    values = [float(value.strip()) for value in raw_value.split(",")]
    if len(values) != 3:
        raise ValueError(f"{name} must be three comma-separated values, got: {raw_value}")
    return values


def _env_vec4(name: str, default: list[float]) -> list[float]:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    values = [float(value.strip()) for value in raw_value.split(",")]
    if len(values) != 4:
        raise ValueError(f"{name} must be four comma-separated values, got: {raw_value}")
    return values


def _robotiq_closed_position_rad() -> float:
    raw_rad = os.environ.get("GOMP_ROBOTIQ_CLOSED_POS_RAD")
    if raw_rad is not None:
        return float(raw_rad)
    closed_deg = float(os.environ.get("GOMP_ROBOTIQ_CLOSED_POS_DEG", "47.0"))
    return math.radians(closed_deg)


FRANKA_PANDA_CFG_CUSTOM = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(os.getcwd(), "assets/franka_panda/franka_panda.usd"),
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True,
                                                                   solver_position_iteration_count=8,
                                                                   solver_velocity_iteration_count=0),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={
        "panda_joint1": 0.0,
        "panda_joint2": -0.569,
        "panda_joint3": 0.0,
        "panda_joint4": -2.810,
        "panda_joint5": 0.0,
        "panda_joint6": 3.037,
        "panda_joint7": 0.741,
        "panda_finger_joint.*": 0.00,
    },),
    actuators={
        "panda_shoulder":
            ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                effort_limit_sim=87.0,
                stiffness=400.0,
                damping=80.0,
            ),
        "panda_forearm":
            ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"],
                effort_limit_sim=12.0,
                stiffness=400.0,
                damping=80.0,
            ),
        "panda_hand":
            ImplicitActuatorCfg(
                joint_names_expr=["panda_finger_joint.*"],
                effort_limit_sim=200.0,
                stiffness=2e3,
                damping=1e2,
            ),
    },
    soft_joint_pos_limit_factor=1.0,
)


class ClippedDifferentialIKAction(DifferentialInverseKinematicsAction):

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        assert self.cfg.clip is None and self.cfg.scale == 1.0, "ClippedDifferentialIKAction will overwrite clip and scale"
        assert getattr(cfg, "action_clip", None) is not None, "You must provide cfg.action_clip"
        assert getattr(cfg, "action_scale", None) is not None, "You must provide cfg.action_scale"

        self._clip = torch.tensor([[-float("inf"), float("inf")]],
                                  device=self.device).repeat(self.num_envs, self.action_dim, 1)
        self._clip[:, :, 0] = torch.tensor(cfg.action_clip[0], device=self.device).repeat(self.num_envs, 1)
        self._clip[:, :, 1] = torch.tensor(cfg.action_clip[1], device=self.device).repeat(self.num_envs, 1)
        self._scale = torch.tensor(cfg.action_scale, device=self.device).repeat(self.num_envs, 1)


@configclass
class ClippedDifferentialInverseKinematicsActionCfg(DifferentialInverseKinematicsActionCfg):
    class_type: type[ActionTerm] = ClippedDifferentialIKAction
    action_scale: tuple[float, float, float, float, float, float] = MISSING
    action_clip: tuple[
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
    ] = MISSING


@configclass
class FrankaGOMPEnv(GOMPEnvCfg):

    def _load_second_robot(self, robot_cfg: ArticulationCfg):
        """Clone the configured Franka as the second independently controlled arm."""
        second_pos = _env_vec3("GOMP_SECOND_ROBOT_POS", [0.0, 0.9525, 0.0])
        second_rot = _env_vec4("GOMP_SECOND_ROBOT_ROT_WXYZ", [1.0, 0.0, 0.0, 0.0])
        second_robot_cfg = robot_cfg.replace(prim_path="{ENV_REGEX_NS}/Robot_2")
        second_robot_cfg.init_state.pos = second_pos
        second_robot_cfg.init_state.rot = second_rot
        self.scene.robot_2 = second_robot_cfg
        self.events.reset_robot_2 = EventTermCfg(
            func=mdp.reset_robot_to_default,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot_2"),
                "reset_joint_targets": True,
                "reset_type": "default",
            },
        )
        print(
            "[INFO] Loaded second robot: "
            f"prim={{ENV_REGEX_NS}}/Robot_2 pos={second_pos} rot_wxyz={second_rot}"
        )

    def _load_second_ee_frame(
        self,
        base_prim_path: str,
        target_prim_path: str,
        ee_frame_offset: OffsetCfg,
    ):
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer_2"
        self.scene.ee_frame_2 = FrameTransformerCfg(
            prim_path=base_prim_path,
            debug_vis=self.ee_debug_vis,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path=target_prim_path,
                    name="end_effector_2",
                    offset=ee_frame_offset,
                ),
            ],
        )

    def _load_second_arm_action(self):
        """Use action layout [robot 0:6, robot_2 6:12]."""
        self.actions.arm_action_2 = self.actions.arm_action.replace(asset_name="robot_2")

    def _load_robot_custom(self):
        # Set Franka as robot
        self.scene.robot = FRANKA_PANDA_CFG_CUSTOM.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self._load_second_robot(self.scene.robot)
        # Set actions for the specific robot type (franka)

        # this is specific to specific ursd/usd
        ee_offset = OffsetCfg(
            pos=[0.0, 0.0, 0.2104],
            rot=R.from_euler('zyx',
                             np.array([-45, 0, 0]) * math.pi / 180).as_quat(scalar_first=True).tolist(),
        )

        max_pos = self.max_pos
        max_ori = self.max_ori

        self.actions.arm_action = ClippedDifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            # body_name="panda_hand",
            body_name="panda_link7",  # specific to usd
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
            body_offset=ee_offset,
            action_scale=(max_pos, max_pos, max_pos, max_ori, max_ori, max_ori),
            action_clip=(
                (-max_pos, -max_pos, -max_pos, -max_ori, -max_ori, -max_ori),  # min values
                (max_pos, max_pos, max_pos, max_ori, max_ori, max_ori)  # max values
            ),
        )
        self._load_second_arm_action()

        # Listens to the required transforms
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
            debug_vis=self.ee_debug_vis,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    # prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                    prim_path="{ENV_REGEX_NS}/Robot/panda_link7",  # specific to usd
                    name="end_effector",
                    offset=ee_offset,
                ),
            ],
        )
        self._load_second_ee_frame(
            base_prim_path="{ENV_REGEX_NS}/Robot_2/panda_link0",
            target_prim_path="{ENV_REGEX_NS}/Robot_2/panda_link7",
            ee_frame_offset=ee_offset,
        )

    def _load_b601_robot(self, robot_usd: str):
        """Configure the six-axis B601 without inheriting Franka joint assumptions."""
        # UsdFileCfg references the USD's defaultPrim directly at /Robot, so
        # the source /reBot_B601_RS/Geometry/... becomes /Robot/Geometry/....
        root_link = os.environ.get("GOMP_ROBOT_ARTICULATION_ROOT", "/Geometry/base_link")
        tool_link = "/Geometry/gripper_end"
        tool_offset_pos = _env_vec3("GOMP_EE_OFFSET_POS", [-0.03, 0.0, 0.0])
        arm_init = [float(value) for value in os.environ.get("GOMP_B601_ARM_INIT_RAD", "0,0,0,0,0,0").split(",")]
        if len(arm_init) != 6:
            raise ValueError("GOMP_B601_ARM_INIT_RAD must contain six comma-separated joint angles")
        self.robot_init_joints_box = [arm_init + [0.0, 0.0], arm_init + [0.0, 0.0]]

        robot_cfg = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            articulation_root_prim_path=root_link,
            spawn=sim_utils.UsdFileCfg(
                usd_path=robot_usd,
                activate_contact_sensors=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True,
                    max_depenetration_velocity=5.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=2,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(_env_vec3("GOMP_ROBOT_POS", [0.0, 0.70, 0.0])),
                rot=tuple(_env_vec4("GOMP_ROBOT_ROT_WXYZ", [1.0, 0.0, 0.0, 0.0])),
                joint_pos={
                    **{f"joint{index + 1}": angle for index, angle in enumerate(arm_init)},
                    "joint_left": 0.0,
                    "joint_right": 0.0,
                },
            ),
            actuators={
                "b601_joint1": ImplicitActuatorCfg(
                    joint_names_expr=["joint1"],
                    effort_limit_sim=36.0,
                    stiffness=500.0,
                    damping=60.0,
                ),
                "b601_joint2": ImplicitActuatorCfg(
                    joint_names_expr=["joint2"],
                    effort_limit_sim=36.0,
                    stiffness=1500.0,
                    damping=96.0,
                ),
                "b601_joint3": ImplicitActuatorCfg(
                    joint_names_expr=["joint3"],
                    effort_limit_sim=36.0,
                    stiffness=1000.0,
                    damping=76.0,
                ),
                "b601_joint4": ImplicitActuatorCfg(
                    joint_names_expr=["joint4"],
                    effort_limit_sim=14.0,
                    stiffness=150.0,
                    damping=18.0,
                ),
                "b601_joint5": ImplicitActuatorCfg(
                    joint_names_expr=["joint5"],
                    effort_limit_sim=14.0,
                    stiffness=80.0,
                    damping=10.0,
                ),
                "b601_joint6": ImplicitActuatorCfg(
                    joint_names_expr=["joint6"],
                    effort_limit_sim=14.0,
                    stiffness=50.0,
                    damping=7.0,
                ),
                "b601_gripper": ImplicitActuatorCfg(
                    joint_names_expr=["joint_left"],
                    effort_limit_sim=1904.0,
                    stiffness=5000.0,
                    damping=41.28,
                ),
            },
            soft_joint_pos_limit_factor=1.0,
        )
        self.scene.robot = robot_cfg
        # The training launcher disables robot_2 below; preserve the existing
        # dual-arm scene construction for other entry points.
        self._load_second_robot(robot_cfg)
        self.events.reset_robot.params["reset_type"] = "default"
        self.observations.robot_state.joint_state.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=["joint[1-6]"]
        )
        self.observations.robot_state.joint_state_2.params["asset_cfg"] = SceneEntityCfg(
            "robot_2", joint_names=["joint[1-6]"]
        )
        self.rewards.energy_penalty.params["robot_cfg"] = SceneEntityCfg(
            "robot", joint_names=["joint[1-6]"]
        )

        ee_offset = OffsetCfg(pos=tool_offset_pos)
        max_pos, max_ori = self.max_pos, self.max_ori
        self.actions.arm_action = ClippedDifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["joint[1-6]"],
            body_name="gripper_end",
            controller=DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=True, ik_method="dls"
            ),
            body_offset=ee_offset,
            action_scale=(max_pos, max_pos, max_pos, max_ori, max_ori, max_ori),
            action_clip=(
                (-max_pos, -max_pos, -max_pos, -max_ori, -max_ori, -max_ori),
                (max_pos, max_pos, max_pos, max_ori, max_ori, max_ori),
            ),
        )
        self._load_second_arm_action()

        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot{root_link}",
            debug_vis=self.ee_debug_vis,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Robot{tool_link}",
                    name="end_effector",
                    offset=OffsetCfg(pos=_env_vec3("GOMP_EE_FRAME_OFFSET_POS", tool_offset_pos)),
                ),
            ],
        )
        self._load_second_ee_frame(
            base_prim_path=f"{{ENV_REGEX_NS}}/Robot_2{root_link}",
            target_prim_path=f"{{ENV_REGEX_NS}}/Robot_2{tool_link}",
            ee_frame_offset=OffsetCfg(pos=_env_vec3("GOMP_EE_FRAME_OFFSET_POS", tool_offset_pos)),
        )
        print(
            f"[INFO] B601 robot: usd={robot_usd}, base={robot_cfg.init_state.pos}, "
            f"tool=gripper_end+{tool_offset_pos}, arm_init={arm_init}"
        )

    def _load_robot(self):
        robot_usd = os.environ.get("GOMP_ROBOT_USD") or os.environ.get("GOMP_COMBINED_SCENE_USD")
        if robot_usd:
            if os.path.basename(robot_usd) == "reBot_B601_RS.usda":
                self._load_b601_robot(robot_usd)
                return
            # Spawn a custom USD that contains the Franka articulation.
            robotiq_closed_pos = _robotiq_closed_position_rad()
            robotiq_has_mimic = os.environ.get("GOMP_ROBOTIQ_HAS_MIMIC", "1").strip().lower() not in {
                "0", "false", "no", "off",
            }
            # A no-mimic USD exposes only finger_joint. A mimic USD additionally
            # exposes the five follower joints, which must start in a consistent pose.
            robotiq_default_joints = [robotiq_closed_pos]
            if robotiq_has_mimic:
                robotiq_default_joints.extend([
                    robotiq_closed_pos,   # right_outer_knuckle_joint, gearing=-1
                    -robotiq_closed_pos,  # left_inner_finger_joint, gearing=+1
                    robotiq_closed_pos,   # right_inner_finger_joint, gearing=-1
                    -robotiq_closed_pos,  # right_inner_finger_knuckle_joint, gearing=+1
                    -robotiq_closed_pos,  # left_inner_finger_knuckle_joint, gearing=+1
                ])
            self.robot_init_joints_box = [
                list(self.robot_init_joints_box[0][:7]) + robotiq_default_joints,
                list(self.robot_init_joints_box[1][:7]) + robotiq_default_joints,
            ]
            ROBOT_CFG = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
            ROBOT_CFG.spawn = sim_utils.UsdFileCfg(
                usd_path=robot_usd,
                activate_contact_sensors=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True,
                    max_depenetration_velocity=5.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=2,
                ),
            )
            robot_root = os.environ.get("GOMP_ROBOT_ARTICULATION_ROOT", "/franka")
            if not robot_root.startswith("/"):
                robot_root = f"/{robot_root}"
            ROBOT_CFG.articulation_root_prim_path = robot_root
            robot_pos = _env_vec3("GOMP_ROBOT_POS", [0.0, 0.0, 0.0])
            robot_rot = _env_vec4("GOMP_ROBOT_ROT_WXYZ", [1.0, 0.0, 0.0, 0.0])
            robot_rot_norm = math.sqrt(sum(value * value for value in robot_rot))
            if robot_rot_norm <= 1e-8:
                raise ValueError("GOMP_ROBOT_ROT_WXYZ must be a non-zero quaternion")
            robot_rot = [value / robot_rot_norm for value in robot_rot]
            ROBOT_CFG.init_state.pos = tuple(robot_pos)
            ROBOT_CFG.init_state.rot = tuple(robot_rot)
            print(f"[INFO] Robot base pose: pos={tuple(robot_pos)}, rot_wxyz={tuple(robot_rot)}")
            ROBOT_CFG.init_state.joint_pos.pop("panda_finger_joint.*", None)
            ROBOT_CFG.actuators.pop("panda_hand", None)
            ROBOT_CFG.init_state.joint_pos["finger_joint"] = robotiq_closed_pos
            if robotiq_has_mimic:
                ROBOT_CFG.init_state.joint_pos["right_outer_knuckle_joint"] = robotiq_closed_pos
                ROBOT_CFG.init_state.joint_pos["right_inner_finger_joint"] = robotiq_closed_pos
                ROBOT_CFG.init_state.joint_pos["right_inner_finger_knuckle_joint"] = -robotiq_closed_pos
                ROBOT_CFG.init_state.joint_pos["left_inner_finger_joint"] = -robotiq_closed_pos
                ROBOT_CFG.init_state.joint_pos["left_inner_finger_knuckle_joint"] = -robotiq_closed_pos
            ROBOT_CFG.actuators["robotiq_gripper"] = ImplicitActuatorCfg(
                joint_names_expr=["finger_joint"],
                effort_limit_sim=float(os.environ.get("GOMP_ROBOTIQ_MAX_FORCE", "1000.0")),
                stiffness=float(os.environ.get("GOMP_ROBOTIQ_STIFFNESS", "10000.0")),
                damping=float(os.environ.get("GOMP_ROBOTIQ_DAMPING", "1000.0")),
            )
            self.scene.robot = ROBOT_CFG
            self._load_second_robot(ROBOT_CFG)

            ee_offset_pos = _env_vec3("GOMP_EE_OFFSET_POS", [0.0, 0.0, 0.14])
            ee_offset = OffsetCfg(pos=ee_offset_pos)
            ee_target_prim = os.environ.get("GOMP_EE_TARGET_PRIM", f"{robot_root}/panda_hand")
            if not ee_target_prim.startswith("/"):
                ee_target_prim = f"{robot_root}/{ee_target_prim}"
            ee_target_prim_path = f"{{ENV_REGEX_NS}}/Robot{ee_target_prim}"
            ee_frame_offset = OffsetCfg(pos=_env_vec3("GOMP_EE_FRAME_OFFSET_POS", ee_offset_pos))
            max_pos = self.max_pos
            max_ori = self.max_ori

            self.actions.arm_action = ClippedDifferentialInverseKinematicsActionCfg(
                asset_name="robot",
                joint_names=["panda_joint.*"],
                body_name="panda_hand",
                controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
                body_offset=ee_offset,
                action_scale=(max_pos, max_pos, max_pos, max_ori, max_ori, max_ori),
                action_clip=(
                    (-max_pos, -max_pos, -max_pos, -max_ori, -max_ori, -max_ori),
                    (max_pos, max_pos, max_pos, max_ori, max_ori, max_ori),
                ),
            )
            self._load_second_arm_action()

            marker_cfg = FRAME_MARKER_CFG.copy()
            marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
            marker_cfg.prim_path = "/Visuals/FrameTransformer"
            self.scene.ee_frame = FrameTransformerCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot{robot_root}/panda_link0",
                debug_vis=self.ee_debug_vis,
                visualizer_cfg=marker_cfg,
                target_frames=[
                    FrameTransformerCfg.FrameCfg(
                        prim_path=ee_target_prim_path,
                        name="end_effector",
                        offset=ee_frame_offset,
                    ),
                ],
            )
            self._load_second_ee_frame(
                base_prim_path=f"{{ENV_REGEX_NS}}/Robot_2{robot_root}/panda_link0",
                target_prim_path=f"{{ENV_REGEX_NS}}/Robot_2{ee_target_prim}",
                ee_frame_offset=ee_frame_offset,
            )
            return

        # Set Franka as robot
        ROBOT_CFG = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        ROBOT_CFG.init_state.joint_pos["panda_finger_joint.*"] = 0.00
        self.scene.robot = ROBOT_CFG
        self._load_second_robot(ROBOT_CFG)
        # Set actions for the specific robot type (franka)

        # this is specific to specific ursd/usd
        ee_offset = OffsetCfg(pos=[0.0, 0.0, 0.1034])

        max_pos = self.max_pos
        max_ori = self.max_ori

        self.actions.arm_action = ClippedDifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
            body_offset=ee_offset,
            action_scale=(max_pos, max_pos, max_pos, max_ori, max_ori, max_ori),
            action_clip=(
                (-max_pos, -max_pos, -max_pos, -max_ori, -max_ori, -max_ori),  # min values
                (max_pos, max_pos, max_pos, max_ori, max_ori, max_ori)  # max values
            ),
        )
        self._load_second_arm_action()

        # Listens to the required transforms
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
            debug_vis=self.ee_debug_vis,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                    name="end_effector",
                    offset=ee_offset,
                ),
            ],
        )
        self._load_second_ee_frame(
            base_prim_path="{ENV_REGEX_NS}/Robot_2/panda_link0",
            target_prim_path="{ENV_REGEX_NS}/Robot_2/panda_hand",
            ee_frame_offset=ee_offset,
        )

    def _mass_scale_dr(self, meta_data):
        origin_len = len(meta_data)
        new_meta_ids = torch.arange(self.max_num_meta_cache_buffer) % origin_len
        new_meta_data = [meta_data[i] for i in new_meta_ids]
        return_meta_data = []

        if self.random_scale and self.use_dumped_grasp:
            import hashlib
            random_scale_cache_identifier_dict = {
                "meta_data": meta_data.copy(),
                "origin_len": origin_len,
                "random_scale": self.random_scale,
                "scale_range": self.scale_range,
                "max_num_meta_cache_buffer": self.max_num_meta_cache_buffer,
            }
            random_scale_cache_identifier_raw = json.dumps(random_scale_cache_identifier_dict, sort_keys=True)
            self.random_scale_cache_identifier = hashlib.md5(
                random_scale_cache_identifier_raw.encode("ascii")).hexdigest()
            random_scale_cache_file_name = f"fix_random_scale_{origin_len}objs_{self.max_num_meta_cache_buffer}buffer_range{str(self.scale_range[0]).replace('.','d')}-{str(self.scale_range[1]).replace('.','d')}_{self.random_scale_cache_identifier}.json"
            pwd = os.getcwd()
            cache_path = os.path.join(pwd, "assets/grasp_cache", random_scale_cache_file_name)

            def _load_random_scale_cache():
                with open(cache_path, 'r') as f:
                    loaded_cache = json.load(f)
                assert len(loaded_cache) == len(new_meta_data), "Cache random scale length does not match."
                return loaded_cache

            def _generate_random_scale_cache():
                print(f"No dumped random scale found at {cache_path}, generating new random scale and dumping to file.")
                generated_cache = []
                for i in range(len(new_meta_data)):
                    if i < origin_len:
                        random_scale_x = 1.0
                        random_scale_y = 1.0
                        random_scale_z = 1.0
                    else:
                        random_scale_x = np.random.uniform(self.scale_range[0], self.scale_range[1])
                        random_scale_y = np.random.uniform(self.scale_range[0], self.scale_range[1])
                        random_scale_z = np.random.uniform(self.scale_range[0], self.scale_range[1])
                    generated_cache.append({
                        "usd_path": new_meta_data[i]["usd_path"],
                        "scale": new_meta_data[i]["scale"],
                        "random_scale_x": random_scale_x,
                        "random_scale_y": random_scale_y,
                        "random_scale_z": random_scale_z,
                    })
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                tmp_path = f"{cache_path}.tmp.{os.getpid()}"
                with open(tmp_path, 'w') as f:
                    json.dump(generated_cache, f)
                os.replace(tmp_path, cache_path)
                return generated_cache

            cache_random_scale = None
            if os.path.exists(cache_path):
                print(f"Loading dumped random scale from {cache_path}")
                try:
                    cache_random_scale = _load_random_scale_cache()
                except (json.JSONDecodeError, AssertionError) as exc:
                    print(f"Invalid dumped random scale at {cache_path}; regenerating. Reason: {exc}")

            if cache_random_scale is None:
                import time
                lock_path = f"{cache_path}.lock"
                lock_fd = None
                while lock_fd is None:
                    try:
                        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    except FileExistsError:
                        try:
                            if time.time() - os.path.getmtime(lock_path) > 120.0:
                                os.unlink(lock_path)
                                continue
                        except FileNotFoundError:
                            continue
                        time.sleep(0.2)
                        if os.path.exists(cache_path):
                            try:
                                cache_random_scale = _load_random_scale_cache()
                                break
                            except (json.JSONDecodeError, AssertionError):
                                pass
                if lock_fd is not None:
                    os.close(lock_fd)
                    try:
                        try:
                            if os.path.exists(cache_path):
                                cache_random_scale = _load_random_scale_cache()
                        except (json.JSONDecodeError, AssertionError):
                            pass
                        if cache_random_scale is None:
                            cache_random_scale = _generate_random_scale_cache()
                    finally:
                        if os.path.exists(lock_path):
                            os.unlink(lock_path)
            self.cache_random_scale = cache_random_scale.copy()
        else:
            self.random_scale_cache_identifier = None
            self.cache_random_scale = None

        for i, meta in enumerate(new_meta_data):
            meta_i = meta.copy()
            if self.random_mass:
                if i < origin_len:
                    density = 1000
                else:
                    density = np.random.uniform(self.density_range[0], self.density_range[1])
                meta_i["random_density"] = density
            if self.random_scale:
                if self.use_dumped_grasp:
                    assert cache_random_scale[i]["usd_path"] == meta_i["usd_path"], "Cache usd path does not match."
                    assert cache_random_scale[i]["scale"] == meta_i["scale"], "Cache scale does not match."
                    meta_i["random_scale_x"] = cache_random_scale[i]["random_scale_x"]
                    meta_i["random_scale_y"] = cache_random_scale[i]["random_scale_y"]
                    meta_i["random_scale_z"] = cache_random_scale[i]["random_scale_z"]
                else:
                    if i < origin_len:
                        random_scale_x = 1.0
                        random_scale_y = 1.0
                        random_scale_z = 1.0
                    else:
                        random_scale_x = np.random.uniform(self.scale_range[0], self.scale_range[1])
                        random_scale_y = np.random.uniform(self.scale_range[0], self.scale_range[1])
                        random_scale_z = np.random.uniform(self.scale_range[0], self.scale_range[1])
                    meta_i["random_scale_x"] = random_scale_x
                    meta_i["random_scale_y"] = random_scale_y
                    meta_i["random_scale_z"] = random_scale_z
            return_meta_data.append(meta_i)
        return return_meta_data

    def _load_object(self):

        # Set objects
        pwd = os.getcwd()
        object_file = os.environ.get("GOMP_OBJECT_FILE", self.object_file)
        self.object_file = object_file
        meta_path = object_file if os.path.isabs(object_file) else os.path.join(pwd, object_file)
        with open(meta_path, 'r') as f:
            meta_data = json.load(f)
        assets_cfg = []

        if self.random_mass or self.random_scale:
            self.meta_data = self._mass_scale_dr(meta_data)
        else:
            self.random_scale_cache_identifier = None
            self.cache_random_scale = None
            self.meta_data = meta_data

        for meta in self.meta_data:
            usd_path = meta["usd_path"]
            print("Load usd: ", usd_path)
            if self.random_scale:
                scale_origin = tuple(meta["scale"]) if meta["scale"] is not None else (1.0, 1.0, 1.0)
                scale = tuple((scale_origin[0] * meta["random_scale_x"], scale_origin[1] * meta["random_scale_y"],
                               scale_origin[2] * meta["random_scale_z"]))

            else:
                scale = tuple(meta["scale"]) if meta["scale"] is not None else (1.0, 1.0, 1.0)
            rigid_props = RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                kinematic_enabled=False,
                disable_gravity=False,
                linear_damping=0.0,
                angular_damping=0.05,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=3.0,
                max_contact_impulse=float("inf"),
                enable_gyroscopic_forces=True,
                retain_accelerations=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            )
            if self.random_mass:
                mass_props = sim_utils.MassPropertiesCfg(density=meta["random_density"])
            else:
                mass_props = sim_utils.MassPropertiesCfg(density=1000)
            assets_cfg.append(
                UsdFileCfg(
                    usd_path=usd_path,
                    rigid_props=rigid_props,
                    mass_props=mass_props,
                    scale=scale,
                ))

        if self.debug or self.use_dumped_grasp:
            random_choice = False
        else:
            random_choice = True

        self.scene.object = RigidObjectCfg(
            prim_path="/World/envs/env_.*/Object",
            spawn=sim_utils.MultiAssetSpawnerCfg(
                assets_cfg=assets_cfg,
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                random_choice=random_choice,
                semantic_tags=[("class", "object")]),
            init_state=RigidObjectCfg.InitialStateCfg(
                # set default height to 0.2 to avoid initial bug, will compute new height in env init.
                pos=(self.obj_begin_x, 0.0, self.obj_default_height),
                rot=[1, 0, 0, 0]),
        )

    def _load_kinematic_obstacle(self):
        """Optionally add one fixed collision obstacle to every environment.

        This is intentionally opt-in so training scenes remain unchanged.  It is
        primarily useful for scripted inference cases where the policy object
        must follow a path around a known tabletop obstacle.
        """
        obstacle_usd = os.environ.get("GOMP_OBSTACLE_USD")
        if not obstacle_usd:
            self._obstacle_is_dynamic = False
            return

        obstacle_kinematic = os.environ.get("GOMP_OBSTACLE_KINEMATIC", "1").strip().lower() not in {
            "0", "false", "no", "off"
        }
        obstacle_pos = tuple(_env_vec3("GOMP_OBSTACLE_POS", [0.5, 0.48, self.table_height]))
        obstacle_scale = tuple(_env_vec3("GOMP_OBSTACLE_SCALE", [1.0, 1.0, 1.0]))
        obstacle_rot = _env_vec4("GOMP_OBSTACLE_ROT_WXYZ", [1.0, 0.0, 0.0, 0.0])
        obstacle_density = float(os.environ.get("GOMP_OBSTACLE_DENSITY", "1000.0"))
        self.scene.obstacle = RigidObjectCfg(
            prim_path="/World/envs/env_.*/Obstacle",
            spawn=sim_utils.UsdFileCfg(
                usd_path=obstacle_usd,
                rigid_props=RigidBodyPropertiesCfg(
                    rigid_body_enabled=True,
                    # Kinematic obstacles stay fixed. Dynamic obstacles can
                    # be pushed and are restored by the reset event below.
                    kinematic_enabled=obstacle_kinematic,
                    disable_gravity=obstacle_kinematic,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                mass_props=sim_utils.MassPropertiesCfg(density=obstacle_density),
                scale=obstacle_scale,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=obstacle_pos, rot=obstacle_rot),
        )
        self._obstacle_is_dynamic = not obstacle_kinematic
        mode = "dynamic/pushable" if self._obstacle_is_dynamic else "kinematic/fixed"
        print(f"[INFO] Added {mode} obstacle: usd={obstacle_usd}, pos={obstacle_pos}")

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # The initial-position curriculum is for training. Keep inference
        # resets unchanged unless explicitly requested by the caller.
        self.curriculum.initial_position.params["enabled"] = (
            os.environ.get("GOMP_INIT_POS_CURRICULUM", "0") == "1"
        )

        operate_range_raw = os.environ.get("GOMP_OPERATE_RANGE")
        if operate_range_raw is not None:
            operate_range = [float(value.strip()) for value in operate_range_raw.split(",")]
            if len(operate_range) != 4:
                raise ValueError(
                    "GOMP_OPERATE_RANGE must be xmin,ymin,xmax,ymax; "
                    f"got: {operate_range_raw}"
                )
            xmin, ymin, xmax, ymax = operate_range
            if xmin >= xmax or ymin >= ymax:
                raise ValueError(f"GOMP_OPERATE_RANGE has invalid bounds: {operate_range_raw}")
            self.obj_operate_range = [[xmin, ymin], [xmax, ymax]]

        # Reset samples offsets from the object's configured start centre.
        # Keep initial object-centre sampling aligned with the goal/green box,
        # including when the operating range is overridden at launch.
        initial_x = self.obj_begin_x
        initial_y = float(os.environ.get("GOMP_OBJECT_BEGIN_Y", self.obj_begin_y))
        object_init_pos_raw = os.environ.get("GOMP_OBJECT_INIT_POS")
        if object_init_pos_raw:
            initial_x, initial_y, _ = (float(value.strip()) for value in object_init_pos_raw.split(","))
        xy_min, xy_max = self.obj_operate_range
        self.events.reset_object_init_pose.params["pose_range"]["x"] = (
            xy_min[0] - initial_x, xy_max[0] - initial_x
        )
        self.events.reset_object_init_pose.params["pose_range"]["y"] = (
            xy_min[1] - initial_y, xy_max[1] - initial_y
        )

        fixed_roll_deg = os.environ.get("GOMP_FIXED_ROLL_DEG")
        if fixed_roll_deg is not None:
            fixed_roll = float(fixed_roll_deg) * math.pi / 180.0
            self.events.reset_object_init_pose.params["roll_choices"] = (fixed_roll,)

        # Optional inference-time override for the task object's material.
        # Keeping these as one-point ranges preserves the existing material
        # bucket/reset path while making every sampled value deterministic.
        object_static_friction = os.environ.get("GOMP_OBJECT_STATIC_FRICTION")
        object_dynamic_friction = os.environ.get("GOMP_OBJECT_DYNAMIC_FRICTION")
        if object_static_friction is not None:
            static_value = float(object_static_friction)
            if static_value < 0.0:
                raise ValueError("GOMP_OBJECT_STATIC_FRICTION must be non-negative")
            self.object_friction_range = (static_value, static_value)
        if object_dynamic_friction is not None:
            dynamic_value = float(object_dynamic_friction)
            if dynamic_value < 0.0:
                raise ValueError("GOMP_OBJECT_DYNAMIC_FRICTION must be non-negative")
            self.object_dynamic_friction_range = (dynamic_value, dynamic_value)

        table_usd = os.environ.get("GOMP_TABLE_USD")
        if table_usd:
            self.scene.table = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Table",
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=_env_vec3("GOMP_TABLE_POS", [0.0, 0.0, 0.0]), rot=[1, 0, 0, 0]
                ),
                spawn=sim_utils.UsdFileCfg(
                    usd_path=table_usd,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            )
            self.random_table_friction = False

        if os.environ.get("GOMP_COMBINED_SCENE_USD"):
            self.scene.table = None
            self.random_table_friction = False

        # load robot
        assert self.use_robot in ["isaac_franka", "custom_franka"]
        if self.use_robot == "isaac_franka":
            self._load_robot()
        elif self.use_robot == "custom_franka":
            self._load_robot_custom()
        else:
            raise ValueError(f"Unknown robot type: {self.use_robot}")

        # Keep dual-arm inference as the default, but allow the original
        # six-action right-arm policy to be trained/evaluated in this branch.
        if os.environ.get("GOMP_SINGLE_ARM", "0") == "1":
            self.scene.robot_2 = None
            self.scene.ee_frame_2 = None
            self.actions.arm_action_2 = None
            self.events.reset_robot_2 = None
            self.observations.robot_state.joint_state_2 = None
            self.observations.robot_state.ee_state_2 = None
            self.observations.robot_state.last_action_2 = None

        # load object
        self._load_object()
        self._load_kinematic_obstacle()
        if self._obstacle_is_dynamic:
            self.events.reset_obstacle = EventTermCfg(
                func=mdp.reset_rigid_object_to_default,
                mode="reset",
                params={"asset_cfg": SceneEntityCfg("obstacle")},
            )


@configclass
class FrankaGOMPUnseenEnv(GOMPUnseenEnvCfg, FrankaGOMPEnv):

    def __post_init__(self):
        FrankaGOMPEnv.__post_init__(self)


@configclass
class FrankaGOMPActionCurriEnv(GOMPActionCurriEnvCfg, FrankaGOMPEnv):

    def __post_init__(self):
        FrankaGOMPEnv.__post_init__(self)


@configclass
class FrankaGOMPActionCurriNVDRTeacherEnv(GOMPActionCurriNVDRTeacherEnvCfg, FrankaGOMPEnv):
    """B601/Franka-compatible Teacher task with three-view NVDR point input."""

    def __post_init__(self):
        # Also run the inherited optional camera-marker/frustum visualization.
        GOMPActionCurriNVDRTeacherEnvCfg.__post_init__(self)


@configclass
class FrankaGOMPStuEnv(GOMPStuEnvCfg, FrankaGOMPEnv):

    def __post_init__(self):
        # Run the Student config post-init as well as the shared Franka setup.
        # Its super() chain reaches FrankaGOMPEnv through the MRO, then adds
        # optional virtual-camera marker spheres after the base setup.
        GOMPStuEnvCfg.__post_init__(self)


@configclass
class FrankaGOMPStuUnseenEnv(GOMPStuUnseenEnvCfg, FrankaGOMPEnv):

    def __post_init__(self):
        GOMPStuUnseenEnvCfg.__post_init__(self)
