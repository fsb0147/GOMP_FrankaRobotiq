# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, List, Optional

from collections.abc import Sequence
from isaaclab.managers import CurriculumTermCfg, ManagerTermBase
from isaaclab.assets import RigidObject, Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab.sensors import FrameTransformer
from isaaclab.envs.mdp import image
import isaaclab.utils.math as math_utils
from isaaclab.sensors import Camera, Imu, RayCaster, RayCasterCamera, TiledCamera
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
import pickle
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from lib.tasks.manipulation_rl_env import ManipulationRLEnv, ManipulationOpenVLARLEnv, ManipulationVLAAdapterEnv
    from lib.tasks.gomp_rl_env import GOMPRLEnv
    from lib.tasks.franka.franka_gomp_env_cfg import ClippedDifferentialIKAction


class curricul_object_manip_success_stable_vel(ManagerTermBase):

    def __init__(self, cfg: CurriculumTermCfg, env: GOMPRLEnv):
        super().__init__(cfg, env)

        # obtain term configuration
        term_name = cfg.params["term_name"]
        self._term_cfg = env.termination_manager.get_term_cfg(term_name)

    def __call__(
        self,
        env: GOMPRLEnv,
        env_ids: Sequence[int],
        term_name: str,
        start_steps: int,
        end_steps: int,
        start_lin_vel_threshold: float = 0.3,
        end_lin_vel_threshold: float = 0.01,
        start_ang_vel_threshold: float = 1.0,
        end_ang_vel_threshold: float = 0.1,
        energy_term_names: tuple[str, ...] = (),
        energy_active_weight: float = -1e-4,
    ) -> float:
        # update term settings
        if env.common_step_counter > start_steps:
            # tune termination thresholds over time through the params dict
            self._term_cfg.params["stable_velocity"] = True
            scale = (min(env.common_step_counter, end_steps) - start_steps) / (end_steps - start_steps)
            self._term_cfg.params["lin_vel_threshold"] = start_lin_vel_threshold - scale * (start_lin_vel_threshold -
                                                                                            end_lin_vel_threshold)
            self._term_cfg.params["ang_vel_threshold"] = start_ang_vel_threshold - scale * (start_ang_vel_threshold -
                                                                                            end_ang_vel_threshold)
            env.termination_manager.set_term_cfg(term_name, self._term_cfg)
            # Enable energy cost at the same transition as the velocity course.
            # Checking the current weight also handles resumed runs without
            # repeatedly replacing the reward terms on every curriculum call.
            for energy_term_name in energy_term_names:
                energy_term_cfg = env.reward_manager.get_term_cfg(energy_term_name)
                if energy_term_cfg.weight != energy_active_weight:
                    energy_term_cfg.weight = energy_active_weight
                    env.reward_manager.set_term_cfg(energy_term_name, energy_term_cfg)
        else:
            scale = 0.0
        return scale


def curricul_cross_workspace_ratio(
    env: GOMPRLEnv,
    env_ids: Sequence[int],
    switch_steps: int = 150000,
    release_steps: int = 300000,
    early_ratio: float = 0.20,
    late_ratio: float = 0.80,
) -> float:
    """Expose the controlled ratio; -1 means full-box independent sampling."""
    if env.common_step_counter >= release_steps:
        return -1.0
    return early_ratio if env.common_step_counter < switch_steps else late_ratio


class curricul_action_scale(ManagerTermBase):

    def __init__(self, cfg: CurriculumTermCfg, env: GOMPRLEnv):
        super().__init__(cfg, env)
        term_name = cfg.params["term_name"]
        self._term: ClippedDifferentialIKAction = env.action_manager.get_term(term_name)

        # assert isinstance(self._term, (ClippedDifferentialIKAction, DifferentialInverseKinematicsAction)), \
        #     "Curriculum term 'action_scale' can only be used with Diff-IK based action managers."

    def __call__(
        self,
        env: GOMPRLEnv,
        env_ids: Sequence[int],
        term_name: str,
        start_steps: int,
        end_steps: int,
        start_max_pos: float = 0.06,
        start_max_ori: float = 0.1,
        end_max_pos: float = 0.02,
        end_max_ori: float = 0.03,
        edit_clip: bool = False,
    ) -> float:
        if env.common_step_counter > start_steps:
            scale = (min(env.common_step_counter, end_steps) - start_steps) / (end_steps - start_steps)
            max_pos = start_max_pos - scale * (start_max_pos - end_max_pos)
            max_ori = start_max_ori - scale * (start_max_ori - end_max_ori)
            action_scale = [max_pos, max_pos, max_pos, max_ori, max_ori, max_ori]
            self._term._scale = torch.tensor(action_scale, device=env.device).repeat(env.num_envs, 1)
            if edit_clip:
                self._term._clip[:, :, 0] = torch.tensor([-max_pos, -max_pos, -max_pos, -max_ori, -max_ori, -max_ori],
                                                         device=env.device).repeat(env.num_envs, 1)
                self._term._clip[:, :, 1] = torch.tensor([max_pos, max_pos, max_pos, max_ori, max_ori, max_ori],
                                                         device=env.device).repeat(env.num_envs, 1)
        else:
            scale = 0.0
        return scale
