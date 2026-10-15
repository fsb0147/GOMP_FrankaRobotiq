# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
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


class curricul_object_initial_position_range(ManagerTermBase):
    """Expand reset XY offsets from the old easy range to the operating box."""

    def __init__(self, cfg: CurriculumTermCfg, env: GOMPRLEnv):
        super().__init__(cfg, env)
        # Keep the saved environment configuration at the full-range setting;
        # only the active event term is changed during training.
        self._event_cfg = copy.deepcopy(env.event_manager.get_term_cfg(cfg.params["term_name"]))
        pose_range = self._event_cfg.params["pose_range"]
        # Preserve the configured full green-box range before changing the
        # shared event configuration on the first environment reset.
        self._full_x_offsets = tuple(float(value) for value in pose_range["x"])
        self._full_y_offsets = tuple(float(value) for value in pose_range["y"])

    def __call__(
        self,
        env: GOMPRLEnv,
        env_ids: Sequence[int],
        term_name: str,
        enabled: bool,
        start_steps: int,
        end_steps: int,
        start_x_offsets: tuple[float, float],
        start_y_offsets: tuple[float, float],
    ) -> float:
        if not enabled:
            return 1.0
        if end_steps <= start_steps:
            raise ValueError("Initial-position curriculum requires end_steps > start_steps")

        progress = max(0.0, min(1.0, (env.common_step_counter - start_steps) / (end_steps - start_steps)))
        pose_range = self._event_cfg.params["pose_range"]
        for axis, start_offsets, full_offsets in (
            ("x", start_x_offsets, self._full_x_offsets),
            ("y", start_y_offsets, self._full_y_offsets),
        ):
            # The operating box is converted to offsets by subtraction, so a
            # nominal endpoint such as 0.25 can become 0.2499999999999999.
            tolerance = 1e-9
            if not (
                full_offsets[0] - tolerance <= start_offsets[0]
                <= start_offsets[1] <= full_offsets[1] + tolerance
            ):
                raise ValueError(
                    f"Initial-position curriculum {axis} offsets {start_offsets} "
                    f"must lie within the full operating-box offsets {full_offsets}"
                )
            bounded_start = (
                max(start_offsets[0], full_offsets[0]),
                min(start_offsets[1], full_offsets[1]),
            )
            pose_range[axis] = tuple(
                float(start + progress * (full - start))
                for start, full in zip(bounded_start, full_offsets)
            )
        env.event_manager.set_term_cfg(term_name, self._event_cfg)
        return progress


class curricul_object_manip_success_stable_vel(ManagerTermBase):

    def __init__(self, cfg: CurriculumTermCfg, env: GOMPRLEnv):
        super().__init__(cfg, env)

        # obtain term configuration
        term_name = cfg.params["term_name"]
        self._term_cfg = env.termination_manager.get_term_cfg(term_name)
        self._energy_term_cfg = env.reward_manager.get_term_cfg(cfg.params["energy_term_name"])

    def __call__(
        self,
        env: GOMPRLEnv,
        env_ids: Sequence[int],
        term_name: str,
        start_steps: int,
        end_steps: int,
        energy_term_name: str = "energy_penalty",
        energy_penalty_weight: float = -1e-4,
        start_lin_vel_threshold: float = 0.3,
        end_lin_vel_threshold: float = 0.01,
        start_ang_vel_threshold: float = 1.0,
        end_ang_vel_threshold: float = 0.1,
    ) -> float:
        # update term settings
        curriculum_started = env.common_step_counter > start_steps
        if self._energy_term_cfg.weight != energy_penalty_weight:
            self._energy_term_cfg.weight = energy_penalty_weight
            env.reward_manager.set_term_cfg(energy_term_name, self._energy_term_cfg)

        if curriculum_started:
            # tune termination thresholds over time through the params dict
            self._term_cfg.params["stable_velocity"] = True
            scale = (min(env.common_step_counter, end_steps) - start_steps) / (end_steps - start_steps)
            self._term_cfg.params["lin_vel_threshold"] = start_lin_vel_threshold - scale * (start_lin_vel_threshold -
                                                                                            end_lin_vel_threshold)
            self._term_cfg.params["ang_vel_threshold"] = start_ang_vel_threshold - scale * (start_ang_vel_threshold -
                                                                                            end_ang_vel_threshold)
            env.termination_manager.set_term_cfg(term_name, self._term_cfg)
        else:
            scale = 0.0
        return scale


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
