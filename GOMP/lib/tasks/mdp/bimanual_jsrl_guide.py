"""Deterministic bimanual Cartesian guide used by the JSRL stage-A check.

The guide is deliberately independent from PPO.  It transforms the object's
local bounding-box corners into environment coordinates, moves the two
configured Differential-IK end effectors towards the opposite environment-Y
sides, slows down near the object, and finishes at a stable precontact state.
Point-cloud contact is not required for guide completion.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import isaaclab.utils.math as math_utils


@dataclass(frozen=True)
class BimanualJSRLGuideCfg:
    """Stage-A precontact guide parameters, expressed in environment-local metres."""

    # Both offsets are measured outward from the local OBB side face.  The
    # slow-phase target remains safely outside the object; precontact is a
    # tight tolerance around that target, not a contact detector.
    approach_offset: float = 0.050
    contact_offset: float = 0.035
    surface_band: float = 0.006
    approach_max_step: float = 0.010
    contact_max_step: float = 0.0025
    approach_switch_distance: float = 0.080
    contact_exit_distance: float = 0.100
    precontact_distance: float = 0.020
    precontact_confirm_steps: int = 3
    object_motion_limit: float = 0.015
    contact_enter_threshold: float = 0.018
    position_gain: float = 1.0
    orientation_gain: float = 0.5
    orientation_max_step: float = 0.035
    target_quat_1_wxyz: tuple[float, float, float, float] | None = None
    target_quat_2_wxyz: tuple[float, float, float, float] | None = None
    workspace_min: tuple[float, float, float] = (-0.70, -0.10, 0.02)
    workspace_max: tuple[float, float, float] = (0.80, 1.10, 1.20)

    def validate(self) -> None:
        if self.contact_offset <= 0.0 or self.approach_offset <= 0.0:
            raise ValueError("OBB outward offsets must be positive")
        if self.approach_switch_distance < self.approach_offset:
            raise ValueError("approach_switch_distance must be at least approach_offset")
        if self.contact_exit_distance <= self.approach_switch_distance:
            raise ValueError("contact_exit_distance must be greater than approach_switch_distance")
        if not 0.0 < self.precontact_distance <= self.approach_switch_distance:
            raise ValueError(
                "precontact_distance must be positive and no greater than approach_switch_distance"
            )
        if self.precontact_confirm_steps < 1:
            raise ValueError("precontact_confirm_steps must be at least one")
        if self.object_motion_limit <= 0.0:
            raise ValueError("object_motion_limit must be positive")
        if self.surface_band <= 0.0:
            raise ValueError("surface_band must be positive")
        if self.approach_max_step <= 0.0 or self.contact_max_step <= 0.0:
            raise ValueError("guide translation step limits must be positive")
        if self.contact_max_step > self.approach_max_step:
            raise ValueError("contact_max_step must not exceed approach_max_step")


@dataclass
class BimanualJSRLGuideOutput:
    """One batched guide action and the diagnostics used by the GUI check."""

    action: torch.Tensor
    phase_1: torch.Tensor
    phase_2: torch.Tensor
    target_1: torch.Tensor
    target_2: torch.Tensor
    distance_1: torch.Tensor
    distance_2: torch.Tensor
    contact_1: torch.Tensor
    contact_2: torch.Tensor
    precontact_1: torch.Tensor
    precontact_2: torch.Tensor
    precontact_count: torch.Tensor
    arrived: torch.Tensor
    arrival_steps: torch.Tensor
    guide_failed: torch.Tensor
    safe_stop_1: torch.Tensor
    safe_stop_2: torch.Tensor
    target_valid_1: torch.Tensor
    target_valid_2: torch.Tensor
    invalid_action_1: torch.Tensor
    invalid_action_2: torch.Tensor
    ee_1: torch.Tensor
    ee_2: torch.Tensor
    object_displacement: torch.Tensor


def _limit_vector_norm(vector: torch.Tensor, max_norm: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    scale = torch.clamp(float(max_norm) / norm.clamp_min(1.0e-9), max=1.0)
    return vector * scale


class BimanualJSRLGuide:
    """Stateful deterministic dual-arm precontact guide for validation."""

    APPROACH_PHASE = 0
    CONTACT_PHASE = 1
    HOLD_PHASE = 2

    def __init__(self, env, cfg: BimanualJSRLGuideCfg | None = None):
        self.env = env
        self.cfg = cfg or BimanualJSRLGuideCfg()
        self.cfg.validate()
        self.device = torch.device(env.device)
        self.num_envs = int(env.num_envs)

        if tuple(env.action_manager.active_terms) != ("arm_action", "arm_action_2"):
            raise RuntimeError(
                "JSRL guide requires action layout ('arm_action', 'arm_action_2'), got "
                f"{tuple(env.action_manager.active_terms)}"
            )
        self._arm_terms = (
            env.action_manager.get_term("arm_action"),
            env.action_manager.get_term("arm_action_2"),
        )
        if any(term.action_dim != 6 for term in self._arm_terms):
            raise RuntimeError("JSRL guide requires two 6-D Differential-IK action terms")
        if env.action_manager.total_action_dim != 12:
            raise RuntimeError(f"JSRL guide requires a 12-D action, got {env.action_manager.total_action_dim}")

        # Each arm changes from approach to contact independently.  A shared
        # phase made the closer arm remain fast while waiting for the farther
        # arm, which could push the object before bimanual contact existed.
        self.phase_1 = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        self.phase_2 = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        self.arrived = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.precontact_count = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        self.episode_steps = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        self.arrival_steps = torch.full((self.num_envs,), -1, dtype=torch.int64, device=self.device)
        self.guide_failed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.safe_stop_1 = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.safe_stop_2 = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.object_start_pos = self._object_position().clone()
        self.max_object_displacement = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self._target_quats = (
            self._make_target_quat(self.cfg.target_quat_1_wxyz),
            self._make_target_quat(self.cfg.target_quat_2_wxyz),
        )

    def _make_target_quat(self, values: tuple[float, float, float, float] | None) -> torch.Tensor | None:
        if values is None:
            return None
        quat = torch.tensor(values, dtype=torch.float32, device=self.device)
        if quat.shape != (4,) or not torch.isfinite(quat).all():
            raise ValueError(f"Invalid guide target quaternion: {values}")
        norm = torch.linalg.vector_norm(quat)
        if norm <= 1.0e-8:
            raise ValueError("Guide target quaternion must have a non-zero norm")
        return (quat / norm).repeat(self.num_envs, 1)

    def _object_position(self) -> torch.Tensor:
        return self.env.scene["object"].data.root_pos_w - self.env.scene.env_origins

    def _object_point_cloud(self) -> torch.Tensor:
        object_asset = self.env.scene["object"]
        object_pos = object_asset.data.root_pos_w - self.env.scene.env_origins
        object_quat = object_asset.data.root_quat_w
        local = self.env.obj_pcd_from_mesh
        return math_utils.quat_apply(
            object_quat.unsqueeze(1).expand(-1, local.shape[1], -1),
            local,
        ) + object_pos.unsqueeze(1)

    def _surface_centres(self, point_cloud: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = point_cloud[..., 1]
        y_min = y.amin(dim=1, keepdim=True)
        y_max = y.amax(dim=1, keepdim=True)
        low_mask = y <= y_min + self.cfg.surface_band
        high_mask = y >= y_max - self.cfg.surface_band

        def masked_mean(mask: torch.Tensor) -> torch.Tensor:
            weights = mask.to(point_cloud.dtype).unsqueeze(-1)
            return (point_cloud * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

        return masked_mean(low_mask), masked_mean(high_mask)

    def _box_points_env(self) -> torch.Tensor:
        """Transform all local box points into environment-local coordinates."""
        object_asset = self.env.scene["object"]
        object_pos = object_asset.data.root_pos_w - self.env.scene.env_origins
        object_quat = object_asset.data.root_quat_w
        local_box = self.env.obj_bbox
        return math_utils.quat_apply(
            object_quat.unsqueeze(1).expand(-1, local_box.shape[1], -1),
            local_box,
        ) + object_pos.unsqueeze(1)

    def _box_surface_centres(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return centres of the low/high environment-Y sides of the box."""
        box_env = self._box_points_env()
        bounds_min = box_env.amin(dim=1)
        bounds_max = box_env.amax(dim=1)
        centre_x = (bounds_min[:, 0] + bounds_max[:, 0]) * 0.5
        centre_z = (bounds_min[:, 2] + bounds_max[:, 2]) * 0.5
        return (
            torch.stack((centre_x, bounds_min[:, 1], centre_z), dim=-1),
            torch.stack((centre_x, bounds_max[:, 1], centre_z), dim=-1),
        )

    def _box_targets(self, offset_1: torch.Tensor, offset_2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build outward targets on the fixed environment -Y/+Y sides."""
        low_surface, high_surface = self._box_surface_centres()
        target_1 = low_surface.clone()
        target_2 = high_surface.clone()
        target_1[:, 1] -= offset_1
        target_2[:, 1] += offset_2
        return (
            target_1,
            target_2,
        )

    def _ee_positions(self) -> tuple[torch.Tensor, torch.Tensor]:
        ee_1 = self.env.scene["ee_frame"].data.target_pos_w[..., 0, :] - self.env.scene.env_origins
        ee_2 = self.env.scene["ee_frame_2"].data.target_pos_w[..., 0, :] - self.env.scene.env_origins
        return ee_1, ee_2

    @staticmethod
    def _minimum_distance(point_cloud: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.square(point_cloud - position.unsqueeze(1)).sum(dim=-1).amin(dim=1))

    def _orientation_action(self, arm_index: int) -> torch.Tensor:
        target_quat_w = self._target_quats[arm_index]
        if target_quat_w is None:
            return torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

        term = self._arm_terms[arm_index]
        _, current_quat_b = term._compute_frame_pose()
        root_quat_w = self.env.scene[f"robot{'_2' if arm_index else ''}"].data.root_quat_w
        target_quat_b = math_utils.quat_mul(math_utils.quat_inv(root_quat_w), target_quat_w)
        error = math_utils.quat_box_minus(target_quat_b, current_quat_b) * self.cfg.orientation_gain
        delta = _limit_vector_norm(error, self.cfg.orientation_max_step)
        scale = term._scale[:, 3:6].abs().clamp_min(1.0e-8)
        return torch.clamp(delta / scale, -1.0, 1.0)

    def _arm_action(
        self,
        arm_index: int,
        error_env: torch.Tensor,
        max_step: torch.Tensor,
        hold: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        robot_name = "robot_2" if arm_index else "robot"
        root_quat_w = self.env.scene[robot_name].data.root_quat_w
        error_b = math_utils.quat_apply_inverse(root_quat_w, error_env) * self.cfg.position_gain
        delta_b = _limit_vector_norm(error_b, 1.0)
        error_norm = torch.linalg.vector_norm(delta_b, dim=-1, keepdim=True).clamp_min(1.0e-9)
        delta_b = delta_b * torch.clamp(max_step.unsqueeze(-1) / error_norm, max=1.0)

        term = self._arm_terms[arm_index]
        scale = term._scale[:, 0:3].abs().clamp_min(1.0e-8)
        action = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        action[:, :3] = torch.clamp(delta_b / scale, -1.0, 1.0)
        action[:, 3:] = self._orientation_action(arm_index)

        finite = torch.isfinite(action).all(dim=-1) & torch.isfinite(error_env).all(dim=-1)
        action[hold | ~finite] = 0.0
        return action, ~finite

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
        if env_ids.numel() == 0:
            return
        self.phase_1[env_ids] = self.APPROACH_PHASE
        self.phase_2[env_ids] = self.APPROACH_PHASE
        self.arrived[env_ids] = False
        self.precontact_count[env_ids] = 0
        self.episode_steps[env_ids] = 0
        self.arrival_steps[env_ids] = -1
        self.guide_failed[env_ids] = False
        self.safe_stop_1[env_ids] = False
        self.safe_stop_2[env_ids] = False
        self.object_start_pos[env_ids] = self._object_position()[env_ids]
        self.max_object_displacement[env_ids] = 0.0

    def compute(self) -> BimanualJSRLGuideOutput:
        """Compute a 12-D action without stepping or mutating the environment."""
        # Gym resets terminated environments inside env.step().  On the first
        # control frame after that reset, some scene sensors can still contain
        # values from the previous episode.  Synchronize with Isaac Lab's
        # authoritative episode counter and prevent those stale values from
        # immediately latching an arm back into the contact phase.
        new_episode = self.env.episode_length_buf == 0
        self.reset(new_episode.nonzero(as_tuple=False).flatten())

        ee_1, ee_2 = self._ee_positions()

        displacement = torch.linalg.vector_norm(self._object_position() - self.object_start_pos, dim=-1)
        self.max_object_displacement = torch.maximum(self.max_object_displacement, displacement)
        moved_too_far = self.max_object_displacement > self.cfg.object_motion_limit
        self.guide_failed |= (~self.arrived) & moved_too_far

        # Guide completion is based on box-target distance only. Keep zero
        # contact tensors for compatibility with the existing log interface.
        filtered_contact_1 = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        filtered_contact_2 = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        offset_1 = torch.where(
            self.phase_1 != self.APPROACH_PHASE,
            torch.full((self.num_envs,), self.cfg.contact_offset, device=self.device),
            torch.full((self.num_envs,), self.cfg.approach_offset, device=self.device),
        )
        offset_2 = torch.where(
            self.phase_2 != self.APPROACH_PHASE,
            torch.full((self.num_envs,), self.cfg.contact_offset, device=self.device),
            torch.full((self.num_envs,), self.cfg.approach_offset, device=self.device),
        )
        target_1, target_2 = self._box_targets(offset_1, offset_2)
        distance_1 = torch.linalg.vector_norm(target_1 - ee_1, dim=-1)
        distance_2 = torch.linalg.vector_norm(target_2 - ee_2, dim=-1)

        # Per-arm distance hysteresis: enter the slower phase before the 5 cm
        # precontact boundary, but return to approach speed only after a wider
        # separation.  This avoids boundary chatter and lets the guide recover if the object
        # moves away or a phase was entered from a stale sensor frame.
        self.phase_1 = torch.where(
            (self.phase_1 == self.CONTACT_PHASE)
            & ~filtered_contact_1
            & (distance_1 > self.cfg.contact_exit_distance),
            torch.full_like(self.phase_1, self.APPROACH_PHASE),
            self.phase_1,
        )
        self.phase_2 = torch.where(
            (self.phase_2 == self.CONTACT_PHASE)
            & ~filtered_contact_2
            & (distance_2 > self.cfg.contact_exit_distance),
            torch.full_like(self.phase_2, self.APPROACH_PHASE),
            self.phase_2,
        )
        self.phase_1 = torch.where(
            (self.phase_1 == self.APPROACH_PHASE)
            & ~new_episode
            & (distance_1 <= self.cfg.approach_switch_distance),
            torch.full_like(self.phase_1, self.CONTACT_PHASE),
            self.phase_1,
        )
        self.phase_2 = torch.where(
            (self.phase_2 == self.APPROACH_PHASE)
            & ~new_episode
            & (distance_2 <= self.cfg.approach_switch_distance),
            torch.full_like(self.phase_2, self.CONTACT_PHASE),
            self.phase_2,
        )

        # Rebuild targets after the phase transition so the slow-phase offset
        # is applied immediately on the same control step.
        offset_1 = torch.where(
            self.phase_1 != self.APPROACH_PHASE,
            torch.full((self.num_envs,), self.cfg.contact_offset, device=self.device),
            torch.full((self.num_envs,), self.cfg.approach_offset, device=self.device),
        )
        offset_2 = torch.where(
            self.phase_2 != self.APPROACH_PHASE,
            torch.full((self.num_envs,), self.cfg.contact_offset, device=self.device),
            torch.full((self.num_envs,), self.cfg.approach_offset, device=self.device),
        )
        target_1, target_2 = self._box_targets(offset_1, offset_2)
        distance_1 = torch.linalg.vector_norm(target_1 - ee_1, dim=-1)
        distance_2 = torch.linalg.vector_norm(target_2 - ee_2, dim=-1)

        workspace_min = torch.tensor(self.cfg.workspace_min, device=self.device)
        workspace_max = torch.tensor(self.cfg.workspace_max, device=self.device)
        target_valid_1 = torch.isfinite(target_1).all(dim=-1) & ((target_1 >= workspace_min) & (target_1 <= workspace_max)).all(dim=-1)
        target_valid_2 = torch.isfinite(target_2).all(dim=-1) & ((target_2 >= workspace_min) & (target_2 <= workspace_max)).all(dim=-1)

        # The guide ends at a safe precontact state.  Physical contact is only
        # diagnostic/safety information; the learner is responsible for the
        # final contact, grasp and manipulation behavior.
        precontact_1 = (distance_1 <= self.cfg.precontact_distance) & target_valid_1
        precontact_2 = (distance_2 <= self.cfg.precontact_distance) & target_valid_2
        precontact_both = precontact_1 & precontact_2 & ~new_episode & ~self.guide_failed
        active_precontact = precontact_both & ~self.arrived
        self.precontact_count = torch.where(
            active_precontact,
            self.precontact_count + 1,
            torch.where(
                self.arrived,
                self.precontact_count,
                torch.zeros_like(self.precontact_count),
            ),
        )
        stable_precontact = self.precontact_count >= self.cfg.precontact_confirm_steps
        newly_arrived = (~self.arrived) & stable_precontact
        self.arrival_steps[newly_arrived] = self.episode_steps[newly_arrived]
        self.arrived |= newly_arrived
        self.phase_1[self.arrived] = self.HOLD_PHASE
        self.phase_2[self.arrived] = self.HOLD_PHASE

        contact_phase_1 = self.phase_1 != self.APPROACH_PHASE
        contact_phase_2 = self.phase_2 != self.APPROACH_PHASE
        max_step_1 = torch.where(
            contact_phase_1,
            torch.full_like(distance_1, self.cfg.contact_max_step),
            torch.full_like(distance_1, self.cfg.approach_max_step),
        )
        max_step_2 = torch.where(
            contact_phase_2,
            torch.full_like(distance_2, self.cfg.contact_max_step),
            torch.full_like(distance_2, self.cfg.approach_max_step),
        )

        # Once one arm has a filtered contact, hold it while the other finishes
        # approaching.  This avoids turning the guide itself into a pushing policy.
        hold_1 = self.arrived | self.guide_failed | filtered_contact_1 | ~target_valid_1
        hold_2 = self.arrived | self.guide_failed | filtered_contact_2 | ~target_valid_2
        action_1, invalid_action_1 = self._arm_action(0, target_1 - ee_1, max_step_1, hold_1)
        action_2, invalid_action_2 = self._arm_action(1, target_2 - ee_2, max_step_2, hold_2)
        self.safe_stop_1 = self.guide_failed | ~target_valid_1 | invalid_action_1
        self.safe_stop_2 = self.guide_failed | ~target_valid_2 | invalid_action_2
        action = torch.cat((action_1, action_2), dim=-1)

        self.episode_steps += 1

        return BimanualJSRLGuideOutput(
            action=action,
            phase_1=self.phase_1.clone(),
            phase_2=self.phase_2.clone(),
            target_1=target_1,
            target_2=target_2,
            distance_1=distance_1,
            distance_2=distance_2,
            contact_1=filtered_contact_1.clone(),
            contact_2=filtered_contact_2.clone(),
            precontact_1=precontact_1.clone(),
            precontact_2=precontact_2.clone(),
            precontact_count=self.precontact_count.clone(),
            arrived=self.arrived.clone(),
            arrival_steps=self.arrival_steps.clone(),
            guide_failed=self.guide_failed.clone(),
            safe_stop_1=self.safe_stop_1.clone(),
            safe_stop_2=self.safe_stop_2.clone(),
            target_valid_1=target_valid_1.clone(),
            target_valid_2=target_valid_2.clone(),
            invalid_action_1=invalid_action_1.clone(),
            invalid_action_2=invalid_action_2.clone(),
            ee_1=ee_1.clone(),
            ee_2=ee_2.clone(),
            object_displacement=self.max_object_displacement.clone(),
        )
