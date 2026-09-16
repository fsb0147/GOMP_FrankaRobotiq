# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Common functions that can be used to activate certain terminations for the lift task.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from lib.tasks.gomp_rl_env import GOMPRLEnv


def object_manip_success_auto(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ignore_position: bool = False,
    pos_threshold: float = 0.01,
    ori_threshold: float = 20,
    lin_vel_threshold: float = 0.1,
    ang_vel_threshold: float = 0.1,
    stable_time: bool = True,
    stable_velocity: bool = False,
    success_steps: int = 15,
    dense_success_bonus: bool = False,
    require_bimanual_contact: bool = False,
) -> torch.Tensor:
    object: RigidObject = env.scene[object_cfg.name]
    object_pos = object.data.root_pos_w - env.scene.env_origins  # (num_envs, 3)
    object_quat = object.data.root_quat_w  # (num_envs, 4)

    object_goal_states = env.auto_grasp_targets.clone()  # (num_envs, G, 7)
    object_goal_states[:, :, :2] += env.obj_goal_state[:, :2].unsqueeze(1)
    object_pos_expanded = object_pos.unsqueeze(1).repeat(1, object_goal_states.shape[1], 1)  # (num_envs, G, 3)
    object_quat_expanded = object_quat.unsqueeze(1).repeat(1, object_goal_states.shape[1], 1)  # (num_envs, G, 4)
    pos_error = object_pos_expanded[:, :, :2] - object_goal_states[:, :, :2]
    pos_distance = torch.norm(pos_error, dim=2)  # (num_envs, G)
    pos_distance = torch.min(pos_distance, dim=1).values  # (num_envs,)
    quat_obj = F.normalize(object_quat_expanded, dim=-1)
    quat_goal = F.normalize(object_goal_states[:, :, 3:7], dim=-1)
    quat_dot = torch.abs(torch.sum(quat_obj * quat_goal, dim=-1))  # (num_envs, G)
    quat_dot = torch.max(quat_dot, dim=1).values  # (num_envs,)

    ori_distance = 2 * torch.acos(torch.clamp(quat_dot, -1.0, 1.0))
    ori_distance = ori_distance / torch.pi  # normalize to [0,1]
    ori_threshold = ori_threshold / 180  # normalize to [0,1]

    # Check if the distance is less than the threshold: (num_envs,)
    if ignore_position:
        pos_distance = torch.zeros_like(pos_distance)
    is_success = (pos_distance < pos_threshold) & (ori_distance < ori_threshold)

    # Receding targets in inference-only trajectory mode are navigation hints.
    # Reaching an intermediate target must not reset the episode.
    if getattr(env, "trajectory_mode", False):
        final_active = getattr(env, "trajectory_final_active", None)
        if final_active is None:
            raise AttributeError("trajectory_mode requires env.trajectory_final_active")
        is_success = torch.logical_and(is_success, final_active)

    if stable_velocity:
        object_lin_vel = object.data.root_lin_vel_w  # (num_envs, 3)
        object_ang_vel = object.data.root_ang_vel_w  # (num_envs, 3)
        object_lin_vel = torch.norm(object_lin_vel, dim=-1)
        object_ang_vel = torch.norm(object_ang_vel, dim=-1)
        is_stable = torch.logical_and(
            object_lin_vel < lin_vel_threshold,
            object_ang_vel < ang_vel_threshold,
        )
        is_success = torch.logical_and(is_success, is_stable)

    if require_bimanual_contact:
        if not hasattr(env, "both_contact"):
            raise AttributeError(
                "require_bimanual_contact=True requires env.both_contact to be initialized"
            )
        # The reward term updates this temporally filtered state once per
        # control step. Termination therefore consumes the latest stable state.
        is_success = torch.logical_and(is_success, env.both_contact)

    if dense_success_bonus:
        env.success_env = is_success

    if stable_time:
        # Update the success buffer
        env.obj_manip_success_buffer = torch.where(is_success, env.obj_manip_success_buffer + 1,
                                                   torch.zeros_like(env.obj_manip_success_buffer))
        # if unsuccessful, reset the buffer to 0
        env.obj_manip_success_buffer = torch.where(~is_success, torch.zeros_like(env.obj_manip_success_buffer),
                                                   env.obj_manip_success_buffer)
        # Return True if the object has been in the success region for {success_steps} steps
        is_time = env.obj_manip_success_buffer >= success_steps
        is_success = torch.logical_and(is_success, is_time)

    if not dense_success_bonus:
        env.success_env = is_success
    return is_success


def no_termination(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.zeros((env.num_envs,), device=env.device, dtype=torch.bool)


def object_manip_success(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    pos_threshold: float = 0.01,
    ori_threshold: float = 20,
    lin_vel_threshold: float = 0.1,
    ang_vel_threshold: float = 0.1,
    stable_time: bool = True,
    stable_velocity: bool = False,
    success_steps: int = 15,
    dense_success_bonus: bool = False,
) -> torch.Tensor:
    """Terminate the episode if the object is pushed to the target position.
    The object is considered to be successfully pushed if the distance between the object's current position
    and the target position is less than the threshold.
    The object should hold on the position for N steps to be considered as success.
    """
    # extract the used quantities (to enable type-hinting)
    object: RigidObject = env.scene[object_cfg.name]
    object_pos = object.data.root_pos_w - env.scene.env_origins  # (num_envs, 3)
    object_quat = object.data.root_quat_w  # (num_envs, 4)
    object_goal_state = env.obj_goal_state  # (num_envs, 7)
    pos_error = object_pos[:, :2] - object_goal_state[:, :2]
    pos_distance = torch.norm(pos_error, dim=1)
    quat_obj = F.normalize(object_quat, dim=-1)
    quat_goal = F.normalize(object_goal_state[:, 3:7], dim=-1)
    quat_dot = torch.abs(torch.sum(quat_obj * quat_goal, dim=-1))

    ori_distance = 2 * torch.acos(torch.clamp(quat_dot, -1.0, 1.0))
    ori_distance = ori_distance / torch.pi  # normalize to [0,1]
    ori_threshold = ori_threshold / 180  # normalize to [0,1]

    # Check if the distance is less than the threshold: (num_envs,)
    is_success = (pos_distance < pos_threshold) & (ori_distance < ori_threshold)

    if stable_velocity:
        object_lin_vel = object.data.root_lin_vel_w  # (num_envs, 3)
        object_ang_vel = object.data.root_ang_vel_w  # (num_envs, 3)
        object_lin_vel = torch.norm(object_lin_vel, dim=-1)
        object_ang_vel = torch.norm(object_ang_vel, dim=-1)
        is_stable = torch.logical_and(
            object_lin_vel < lin_vel_threshold,
            object_ang_vel < ang_vel_threshold,
        )
        is_success = torch.logical_and(is_success, is_stable)

    if dense_success_bonus:
        env.success_env = is_success

    if stable_time:
        # Update the success buffer
        env.obj_manip_success_buffer = torch.where(is_success, env.obj_manip_success_buffer + 1,
                                                   torch.zeros_like(env.obj_manip_success_buffer))
        # if unsuccessful, reset the buffer to 0
        env.obj_manip_success_buffer = torch.where(~is_success, torch.zeros_like(env.obj_manip_success_buffer),
                                                   env.obj_manip_success_buffer)
        # Return True if the object has been in the success region for {success_steps} steps
        is_time = env.obj_manip_success_buffer >= success_steps
        is_success = torch.logical_and(is_success, is_time)

    if not dense_success_bonus:
        env.success_env = is_success
    return is_success
