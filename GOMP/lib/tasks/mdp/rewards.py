# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING, Optional

import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObject, Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from lib.tasks.mdp.terminations import object_manip_success, object_manip_success_auto

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from lib.tasks.gomp_rl_env import GOMPRLEnv


def exp_potential(err: torch.Tensor, k_1: float, k_2: float, gamma: float):
    return k_1 * torch.pow(gamma, k_2 * err)


def _update_hysteretic_contact_state(
    distance: torch.Tensor,
    stable_contact: torch.Tensor,
    transition_count: torch.Tensor,
    enter_threshold: float,
    exit_threshold: float,
    confirm_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Update one arm's contact state using hysteresis and temporal confirmation."""
    if enter_threshold <= 0.0:
        raise ValueError(f"enter_threshold must be positive, got {enter_threshold}")
    if exit_threshold <= enter_threshold:
        raise ValueError(
            f"exit_threshold ({exit_threshold}) must be greater than enter_threshold ({enter_threshold})"
        )
    if confirm_steps < 1:
        raise ValueError(f"confirm_steps must be at least one, got {confirm_steps}")

    # A stable contact persists through the hysteresis band.  A non-contact
    # enters only at the tighter threshold; a contact exits only at the looser
    # threshold.
    candidate_contact = torch.where(
        stable_contact,
        distance < exit_threshold,
        distance <= enter_threshold,
    )
    is_transitioning = candidate_contact != stable_contact
    next_count = torch.where(
        is_transitioning,
        transition_count + 1,
        torch.zeros_like(transition_count),
    )
    is_confirmed = is_transitioning & (next_count >= confirm_steps)
    next_contact = torch.where(is_confirmed, candidate_contact, stable_contact)
    next_count = torch.where(is_confirmed, torch.zeros_like(next_count), next_count)
    return next_contact, next_count, candidate_contact


def _gate_bimanual_object_reward(
    raw_object_reward: torch.Tensor,
    both_contact: torch.Tensor,
) -> torch.Tensor:
    """Gate positive object progress by the filtered bimanual contact state."""
    # Negative raw rewards remain informative irrespective of contact state.
    # Positive progress is kept only under dual contact. Single-arm and
    # no-contact positive progress receive no object-manipulation reward.
    return torch.where(
        raw_object_reward <= 0.0,
        raw_object_reward,
        torch.where(both_contact, raw_object_reward, torch.zeros_like(raw_object_reward)),
    )


def _bimanual_point_cloud_contacts(
    env: GOMPRLEnv,
    object_asset: RigidObject,
    ee_frame_cfg: SceneEntityCfg,
    ee_frame_cfg_2: SceneEntityCfg,
    contact_enter_threshold: float,
    contact_exit_threshold: float,
    contact_confirm_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute point-cloud distances and update the two filtered contact states."""
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_frame_2: FrameTransformer = env.scene[ee_frame_cfg_2.name]
    ee_pos_1 = ee_frame.data.target_pos_w[..., 0, :] - env.scene.env_origins
    ee_pos_2 = ee_frame_2.data.target_pos_w[..., 0, :] - env.scene.env_origins

    object_pos = object_asset.data.root_pos_w - env.scene.env_origins
    object_quat = object_asset.data.root_quat_w
    object_pcd_local = env.obj_pcd_from_mesh
    object_pcd = math_utils.quat_apply(
        object_quat.unsqueeze(1).repeat(1, object_pcd_local.shape[1], 1),
        object_pcd_local,
    ) + object_pos.unsqueeze(1)

    # Minimize squared distances first and take only two square roots per env.
    distance_1 = torch.sqrt(
        torch.sum(torch.square(object_pcd - ee_pos_1.unsqueeze(1)), dim=-1).amin(dim=1)
    )
    distance_2 = torch.sqrt(
        torch.sum(torch.square(object_pcd - ee_pos_2.unsqueeze(1)), dim=-1).amin(dim=1)
    )

    contact_1, count_1, candidate_1 = _update_hysteretic_contact_state(
        distance_1,
        env.contact_1,
        env.contact_transition_count_1,
        contact_enter_threshold,
        contact_exit_threshold,
        contact_confirm_steps,
    )
    contact_2, count_2, candidate_2 = _update_hysteretic_contact_state(
        distance_2,
        env.contact_2,
        env.contact_transition_count_2,
        contact_enter_threshold,
        contact_exit_threshold,
        contact_confirm_steps,
    )

    env.contact_1.copy_(contact_1)
    env.contact_2.copy_(contact_2)
    env.contact_candidate_1.copy_(candidate_1)
    env.contact_candidate_2.copy_(candidate_2)
    env.contact_transition_count_1.copy_(count_1)
    env.contact_transition_count_2.copy_(count_2)
    env.ee_object_pcd_distance_1.copy_(distance_1)
    env.ee_object_pcd_distance_2.copy_(distance_2)
    env.both_contact.copy_(contact_1 & contact_2)
    env.single_contact.copy_(contact_1 ^ contact_2)
    return env.both_contact, env.single_contact


def reach_object_potential(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    previous_ee_state_attr: str = "previous_ee_state",
    use_potential: bool = True,
    k_1: float = 0.302,
    k_2: float = 243.12,
    gamma: float = 0.995,
    max_reward: float = 2.5,
    reward_func: str = "exp",
    std: float = 0.02,
):
    obj_assets: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    curr_obj_pos = obj_assets.data.root_pos_w - env.scene.env_origins  # (num_envs, 3)
    curr_ee_pos = ee_frame.data.target_pos_w[..., 0, :] - env.scene.env_origins  # (num_envs, 3)

    if use_potential:
        prev_obj_pos: torch.Tensor = env.previous_obj_state[:, :3]  # (num_envs, 3)
        previous_ee_state = getattr(env, previous_ee_state_attr, None)
        if previous_ee_state is None:
            raise RuntimeError(
                f"{previous_ee_state_attr} is unavailable; configure the matching ee_state observation "
                "with record_previous=True"
            )
        prev_ee_pos: torch.Tensor = previous_ee_state[:, :3]  # (num_envs, 3)

        curr_dist = torch.norm(curr_obj_pos - curr_ee_pos, dim=-1)
        prev_dist = torch.norm(prev_obj_pos - prev_ee_pos, dim=-1)
        if reward_func == "exp":
            potential_curr = exp_potential(curr_dist, k_1, k_2, gamma)
            potential_prev = exp_potential(prev_dist, k_1, k_2, gamma)
        elif reward_func == "tanh":
            potential_curr = k_1 * (1.0 - torch.tanh(curr_dist / std))
            potential_prev = k_1 * (1.0 - torch.tanh(prev_dist / std))
        else:
            raise ValueError(f"Unknown reward_func: {reward_func}")
        rwd_reach = gamma * potential_curr - potential_prev
    else:
        dist = torch.norm(curr_obj_pos - curr_ee_pos, dim=-1)
        if reward_func == "div":
            rwd_reach = std / (dist + std)
        elif reward_func == "tanh":
            rwd_reach = 1.0 - torch.tanh(dist / std)
        elif reward_func == "exp":
            rwd_reach = torch.exp(-(dist**2) / (2 * std**2))
        else:
            raise ValueError(f"Unknown reward_func: {reward_func}")

    if max_reward is not None and max_reward > 0.0:
        rwd_reach = torch.clamp(rwd_reach, min=-max_reward, max=max_reward)
    return rwd_reach


def max_bimanual_reach_object_potential(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    ee_frame_cfg_2: SceneEntityCfg = SceneEntityCfg("ee_frame_2"),
    previous_ee_state_attr: str = "previous_ee_state",
    previous_ee_state_attr_2: str = "previous_ee_state_2",
    use_potential: bool = True,
    k_1: float = 0.302,
    k_2: float = 243.12,
    gamma: float = 0.995,
    max_reward: float = 2.5,
    reward_func: str = "exp",
    std: float = 0.02,
) -> torch.Tensor:
    """Return the larger of the left- and right-arm reach rewards per environment."""
    left_reward = reach_object_potential(
        env,
        object_cfg=object_cfg,
        ee_frame_cfg=ee_frame_cfg,
        previous_ee_state_attr=previous_ee_state_attr,
        use_potential=use_potential,
        k_1=k_1,
        k_2=k_2,
        gamma=gamma,
        max_reward=max_reward,
        reward_func=reward_func,
        std=std,
    )
    right_reward = reach_object_potential(
        env,
        object_cfg=object_cfg,
        ee_frame_cfg=ee_frame_cfg_2,
        previous_ee_state_attr=previous_ee_state_attr_2,
        use_potential=use_potential,
        k_1=k_1,
        k_2=k_2,
        gamma=gamma,
        max_reward=max_reward,
        reward_func=reward_func,
        std=std,
    )
    return torch.maximum(left_reward, right_reward)


def bimanual_reach_object_potential(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    ee_frame_cfg_2: SceneEntityCfg = SceneEntityCfg("ee_frame_2"),
    previous_ee_state_attr: str = "previous_ee_state",
    previous_ee_state_attr_2: str = "previous_ee_state_2",
    k_1: float = 0.302,
    k_2: float = 243.12,
    gamma: float = 0.995,
    eps: float = 1.0e-12,
    max_reward: float = 2.5,
):
    """Reward simultaneous approach using a geometric-mean joint potential.

    The individual potentials are non-negative.  Taking their geometric mean
    before temporal differencing couples the arms without taking a square root
    of the signed, per-step potential rewards.
    """
    object_asset: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_frame_2: FrameTransformer = env.scene[ee_frame_cfg_2.name]

    curr_obj_pos = object_asset.data.root_pos_w - env.scene.env_origins
    curr_ee_pos = ee_frame.data.target_pos_w[..., 0, :] - env.scene.env_origins
    curr_ee_pos_2 = ee_frame_2.data.target_pos_w[..., 0, :] - env.scene.env_origins

    previous_ee_state = getattr(env, previous_ee_state_attr, None)
    previous_ee_state_2 = getattr(env, previous_ee_state_attr_2, None)
    if previous_ee_state is None or previous_ee_state_2 is None:
        missing = [
            attr
            for attr, state in (
                (previous_ee_state_attr, previous_ee_state),
                (previous_ee_state_attr_2, previous_ee_state_2),
            )
            if state is None
        ]
        raise RuntimeError(
            f"Missing previous end-effector state(s): {', '.join(missing)}; "
            "configure both ee_state observations with record_previous=True"
        )

    prev_obj_pos: torch.Tensor = env.previous_obj_state[:, :3]
    prev_ee_pos: torch.Tensor = previous_ee_state[:, :3]
    prev_ee_pos_2: torch.Tensor = previous_ee_state_2[:, :3]

    curr_dist = torch.norm(curr_obj_pos - curr_ee_pos, dim=-1)
    curr_dist_2 = torch.norm(curr_obj_pos - curr_ee_pos_2, dim=-1)
    prev_dist = torch.norm(prev_obj_pos - prev_ee_pos, dim=-1)
    prev_dist_2 = torch.norm(prev_obj_pos - prev_ee_pos_2, dim=-1)

    potential_curr = exp_potential(curr_dist, k_1, k_2, gamma)
    potential_curr_2 = exp_potential(curr_dist_2, k_1, k_2, gamma)
    potential_prev = exp_potential(prev_dist, k_1, k_2, gamma)
    potential_prev_2 = exp_potential(prev_dist_2, k_1, k_2, gamma)

    # The factor 2 preserves the independent-reward scale when both arms have
    # the same potential: 2 * sqrt(phi * phi) == 2 * phi.
    joint_potential_curr = 2.0 * torch.sqrt(
        torch.clamp(potential_curr * potential_curr_2, min=0.0) + eps
    )
    joint_potential_prev = 2.0 * torch.sqrt(
        torch.clamp(potential_prev * potential_prev_2, min=0.0) + eps
    )
    reward = gamma * joint_potential_curr - joint_potential_prev

    if max_reward is not None and max_reward > 0.0:
        reward = torch.clamp(reward, min=-max_reward, max=max_reward)
    return reward


def manip_object_auto_softsticky(
        env: GOMPRLEnv,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
        ee_frame_cfg_2: SceneEntityCfg = SceneEntityCfg("ee_frame_2"),
        planar=True,
        ignore_position: bool = False,
        use_potential: bool = True,
        reward_func: str = "exp",
        std_kpts: float = 0.02,
        pot_coef: float = 0.16,
        time_coef: float = 0.0,
        k_1: float = 0.302,
        k_2: float = 243.12,
        gamma: float = 0.995,
        fail_coef: float = 0.0,
        succ_coef: float = 1.0,
        timeout_coef: float = None,
        stable: bool = False,
        lin_vel_threshold: float = 0.05,
        ang_vel_threshold: float = 0.1,
        lin_vel_scale: float = 2.0,
        ang_vel_scale: float = 2.0,
        dist_gate: float = 0.06,
        vel_bonus_coef: float = 0.01,
        use_soft_set_goal: bool = False,
        setgoal_tau: float = 0.02,  # temperature for log-sum-exp
        anchor_coef: float = 0.5,  # weight for sticky anchor distance; set 0 to disable
        require_bimanual_contact: bool = False,
        contact_enter_threshold: float = 0.018,
        contact_exit_threshold: float = 0.023,
        contact_confirm_steps: int = 1,
        bimanual_contact_bonus: float = 0.1,
):
    """Compute object progress and optionally apply bimanual point-cloud gating.

    The reaching reward is separate and is not affected here.  When gating is
    enabled, non-positive raw reward remains unchanged. Positive raw reward is
    kept under dual contact and zeroed otherwise. The first stable dual-contact
    state in each episode receives a one-time additive bonus. Contact states
    are filtered before this branch.
    """
    object_asset: RigidObject = env.scene[object_cfg.name]
    object_pos = object_asset.data.root_pos_w - env.scene.env_origins  # (num_envs, 3)
    object_quat = object_asset.data.root_quat_w  # (num_envs, 4)
    auto_grasp_targets = env.auto_grasp_targets.clone()  # (num_envs, G, 7)
    auto_grasp_targets[:, :, :2] += env.obj_goal_state[:, :2].unsqueeze(1)
    obj_kpts = env.obj_bbox  # (num_envs, 8, 3)

    if planar:
        object_pos[:, 2] = 0.0
        auto_grasp_targets[:, :, 2] = 0.0
    if ignore_position:
        object_pos[:, :2] = 0.0
        auto_grasp_targets[:, :, :2] = 0.0

    # current keypoints in world
    curr_kpts_tf = math_utils.quat_apply(object_quat.unsqueeze(1).repeat(1, 8, 1), obj_kpts) + object_pos.unsqueeze(1)

    # candidate goal keypoints in world
    goal_kpts_tf_candidates = math_utils.quat_apply(
        auto_grasp_targets[:, :, 3:7].unsqueeze(2).repeat(1, 1, 8, 1),
        obj_kpts.unsqueeze(1).repeat(1, auto_grasp_targets.shape[1], 1, 1),
    ) + auto_grasp_targets[:, :, :3].unsqueeze(2)  # (num_envs, G, 8, 3)

    # per-goal per-kpt error
    kpts_err_candidate = torch.norm(
        curr_kpts_tf.unsqueeze(1).repeat(1, auto_grasp_targets.shape[1], 1, 1) - goal_kpts_tf_candidates,
        dim=-1,
    )  # (num_envs, G, 8)

    # per-goal mean distance d_i
    mean_distances = kpts_err_candidate.mean(dim=-1)  # (num_envs, G)

    # sticky index (still useful for anchor / stability gate / logging)
    active_idx = env.sticky_mgr.update(mean_distances)  # (num_envs,)

    # ---------- choose distance signal ----------
    if use_soft_set_goal:
        # d_set = -tau * logsumexp(-d_i/tau)
        tau = max(float(setgoal_tau), 1e-6)
        d_set = -tau * torch.logsumexp(-mean_distances / tau, dim=1)  # (N,)

        if anchor_coef > 0.0:
            d_active = mean_distances[torch.arange(mean_distances.size(0), device=mean_distances.device),
                                      active_idx]  # (N,)
            d_final = d_set + float(anchor_coef) * d_active
        else:
            d_final = d_set

        # for prev state: recompute mean_distances_prev for ALL goals, then d_set_prev similarly
        if use_potential:
            prev_obj_pos: torch.Tensor = env.previous_obj_state[:, :3]
            prev_obj_quat: torch.Tensor = env.previous_obj_state[:, 3:7]
            if planar:
                prev_obj_pos[:, 2] = 0.0
            if ignore_position:
                prev_obj_pos[:, :2] = 0.0

            prev_kpts_tf = math_utils.quat_apply(prev_obj_quat.unsqueeze(1).repeat(1, 8, 1),
                                                 obj_kpts) + prev_obj_pos.unsqueeze(1)  # (N, 8, 3)

            kpts_err_candidate_prev = torch.norm(
                prev_kpts_tf.unsqueeze(1).repeat(1, auto_grasp_targets.shape[1], 1, 1) - goal_kpts_tf_candidates,
                dim=-1,
            )  # (N, G, 8)
            mean_distances_prev = kpts_err_candidate_prev.mean(dim=-1)  # (N, G)

            d_set_prev = -tau * torch.logsumexp(-mean_distances_prev / tau, dim=1)  # (N,)
            if anchor_coef > 0.0:
                d_active_prev = mean_distances_prev[torch.arange(mean_distances_prev.size(0),
                                                                 device=mean_distances_prev.device), active_idx]  # (N,)
                d_final_prev = d_set_prev + float(anchor_coef) * d_active_prev
            else:
                d_final_prev = d_set_prev

        # ---------- compute reward from scalar distance ----------
        if use_potential:
            if reward_func == "exp":
                # treat d_final as "error"; reuse your exp_potential style on scalar
                # exp_potential expects Tensor; if it expects per-kpt, it should still work on (N,)
                potential_curr = exp_potential(d_final, k_1, k_2, gamma)
                potential_prev = exp_potential(d_final_prev, k_1, k_2, gamma)
            elif reward_func == "tanh":
                potential_curr = k_1 * (1.0 - torch.tanh(d_final / std_kpts))
                potential_prev = k_1 * (1.0 - torch.tanh(d_final_prev / std_kpts))
            else:
                raise ValueError(f"Unknown reward_func: {reward_func}")
            rwd_kpts = gamma * potential_curr - potential_prev
        else:
            if reward_func == "div":
                rwd_kpts = pot_coef * 1.0 / (d_final + std_kpts)
            elif reward_func == "tanh":
                rwd_kpts = pot_coef * (1.0 - torch.tanh(d_final / std_kpts))
            elif reward_func == "exp":
                rwd_kpts = pot_coef * torch.exp(-(d_final**2) / (2 * std_kpts**2))
            else:
                raise ValueError(f"Unknown reward_func: {reward_func}")

    else:
        # ---------- ORIGINAL behavior ----------
        kpts_err = kpts_err_candidate[torch.arange(kpts_err_candidate.size(0), device=mean_distances.device),
                                      active_idx]  # (num_envs, 8)

        if use_potential:
            prev_obj_pos: torch.Tensor = env.previous_obj_state[:, :3]
            prev_obj_quat: torch.Tensor = env.previous_obj_state[:, 3:7]
            if planar:
                prev_obj_pos[:, 2] = 0.0
            prev_kpts_tf = math_utils.quat_apply(prev_obj_quat.unsqueeze(1).repeat(1, 8, 1),
                                                 obj_kpts) + prev_obj_pos.unsqueeze(1)
            kpts_err_prev = torch.norm(prev_kpts_tf - goal_kpts_tf_candidates[
                torch.arange(goal_kpts_tf_candidates.size(0), device=goal_kpts_tf_candidates.device), active_idx],
                                       dim=-1)  # (num_envs, 8)

            if reward_func == "exp":
                potential_curr = exp_potential(kpts_err, k_1, k_2, gamma).mean(dim=-1)
                potential_prev = exp_potential(kpts_err_prev, k_1, k_2, gamma).mean(dim=-1)
            elif reward_func == "tanh":
                potential_curr = k_1 * (1.0 - torch.tanh(kpts_err / std_kpts).mean(dim=-1))
                potential_prev = k_1 * (1.0 - torch.tanh(kpts_err_prev / std_kpts).mean(dim=-1))
            else:
                raise ValueError(f"Unknown reward_func: {reward_func}")
            rwd_kpts = gamma * potential_curr - potential_prev

        else:
            if reward_func == "div":
                rwd_kpts = pot_coef * 1 / (kpts_err.mean(dim=-1) + std_kpts)
            elif reward_func == "tanh":
                rwd_kpts = pot_coef * (1.0 - torch.tanh(kpts_err.mean(dim=-1) / std_kpts))
            elif reward_func == "exp":
                rwd_kpts = pot_coef * torch.exp(-(kpts_err.mean(dim=-1)**2) / (2 * std_kpts**2))
            else:
                raise ValueError(f"Unknown reward_func: {reward_func}")

    # ---------- common post-processing ----------
    rwd_kpts -= time_coef
    rwd_kpts[env.termination_manager.dones] = -fail_coef  # NOTE: this will include success cases as well
    if timeout_coef is not None:
        rwd_kpts[env.termination_manager.time_outs] = -timeout_coef
    rwd_kpts[env.success_env] = succ_coef

    if stable:
        # velocity gate near goal
        object_lin_vel = torch.norm(object_asset.data.root_lin_vel_w, dim=-1)
        object_ang_vel = torch.norm(object_asset.data.root_ang_vel_w, dim=-1)
        vel_gate = torch.exp(-torch.clamp(object_lin_vel - lin_vel_threshold, min=0.0) * lin_vel_scale) * torch.exp(
            -torch.clamp(object_ang_vel - ang_vel_threshold, min=0.0) * ang_vel_scale)

        dist_active = mean_distances[torch.arange(mean_distances.size(0), device=mean_distances.device), active_idx]
        dist_gate_exp = torch.exp(-torch.clamp(dist_active - dist_gate, min=0.0) / (dist_gate + 1e-6))

        rwd_kpts = rwd_kpts + vel_bonus_coef * dist_gate_exp * vel_gate

    if require_bimanual_contact:
        both_contact, single_contact = _bimanual_point_cloud_contacts(
            env,
            object_asset,
            ee_frame_cfg,
            ee_frame_cfg_2,
            contact_enter_threshold,
            contact_exit_threshold,
            contact_confirm_steps,
        )
        raw_object_reward = rwd_kpts
        gated_object_reward = _gate_bimanual_object_reward(
            raw_object_reward,
            both_contact,
        )
        if bimanual_contact_bonus < 0.0:
            raise ValueError(
                f"bimanual_contact_bonus must be non-negative, got {bimanual_contact_bonus}"
            )
        first_bimanual_contact = both_contact & ~env.bimanual_contact_bonus_given
        contact_bonus = first_bimanual_contact.to(raw_object_reward.dtype) * float(
            bimanual_contact_bonus
        )
        env.bimanual_contact_bonus_given.logical_or_(both_contact)
        gated_object_reward = gated_object_reward + contact_bonus

        # Current-step diagnostics and per-episode accumulators. RewardManager
        # integrates reward terms by step_dt, so use the same convention here.
        env.object_reward_raw.copy_(raw_object_reward.detach())
        env.object_reward_gated.copy_(gated_object_reward.detach())
        env.bimanual_contact_bonus.copy_(contact_bonus)
        env.contact_1_step_sum += env.contact_1.to(env.contact_1_step_sum.dtype)
        env.contact_2_step_sum += env.contact_2.to(env.contact_2_step_sum.dtype)
        env.both_contact_step_sum += both_contact.to(env.both_contact_step_sum.dtype)
        env.single_contact_step_sum += single_contact.to(env.single_contact_step_sum.dtype)
        env.ee_pcd_distance_1_step_sum += env.ee_object_pcd_distance_1
        env.ee_pcd_distance_2_step_sum += env.ee_object_pcd_distance_2
        env.object_reward_raw_episode_sum += raw_object_reward.detach() * env.step_dt
        env.object_reward_gated_episode_sum += gated_object_reward.detach() * env.step_dt
        env.bimanual_contact_bonus_episode_sum += contact_bonus * env.step_dt
        rwd_kpts = gated_object_reward

    return rwd_kpts


def manip_object_auto(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    std_kpts: float = 0.02,
    reward_func: str = "div",
    tau=0.0,
) -> torch.Tensor:
    object_asset: RigidObject = env.scene[object_cfg.name]
    object_pos = object_asset.data.root_pos_w - env.scene.env_origins  # (num_envs, 3)
    object_quat = object_asset.data.root_quat_w  # (num_envs, 4)
    auto_grasp_targets = env.auto_grasp_targets.clone()  # (num_envs, G, 7)
    auto_grasp_targets[:, :, :2] += env.obj_goal_state[:, :2].unsqueeze(1)

    obj_kpts = env.obj_bbox  # (num_envs, 8, 3)
    curr_kpts_tf = math_utils.quat_apply(object_quat.unsqueeze(1).repeat(1, 8, 1), obj_kpts) + object_pos.unsqueeze(1)
    goal_kpts_tf_candidates = math_utils.quat_apply(
        auto_grasp_targets[:, :, 3:7].unsqueeze(2).repeat(1, 1, 8, 1),
        obj_kpts.unsqueeze(1).repeat(1, auto_grasp_targets.shape[1], 1, 1),
    ) + auto_grasp_targets[:, :, :3].unsqueeze(2)  # (num_envs, G, 8, 3)
    kpt_distances = torch.norm(
        curr_kpts_tf.unsqueeze(1).repeat(1, auto_grasp_targets.shape[1], 1, 1) - goal_kpts_tf_candidates,
        dim=-1,
    )  # (num_envs, G, 8)
    mean_distances = kpt_distances.mean(dim=-1)  # (num_envs, G)
    if tau > 0.0:
        softmin_weights = torch.softmax(-mean_distances / tau, dim=1)
        min_mean_distances = torch.sum(softmin_weights * mean_distances, dim=1)
    else:
        min_mean_distances = torch.min(mean_distances, dim=1).values  # (num_envs,)
    if reward_func == "tanh":
        kpts_reward = 1.0 - torch.tanh(min_mean_distances / std_kpts)
    elif reward_func == "exp":
        kpts_reward = torch.exp(-(min_mean_distances**2) / (2 * std_kpts**2))
    elif reward_func == "div":
        kpts_reward = 1.0 / (min_mean_distances + std_kpts)
    else:
        raise ValueError(f"Unknown reward_func: {reward_func}")
    return kpts_reward


def manip_object(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    std_pos: float = 0.05,
    std_ori: float = 0.1,
    std_kpts: float = 0.05,
    reward_func: str = "tanh",
    manip_weight: float = 1.0,
    lambda_ori: float = 0.3,
    bonus_weight: float = 100.0,
    pos_threshold: float = 0.01,
    ori_threshold: float = 15,
    reward_z: bool = False,
    keypoints_weight: float = 0.0,
) -> torch.Tensor:
    object_asset: RigidObject = env.scene[object_cfg.name]
    object_pos = object_asset.data.root_pos_w - env.scene.env_origins  # (num_envs, 3)
    object_quat = object_asset.data.root_quat_w  # (num_envs, 4)
    object_goal_state = env.obj_goal_state  # (num_envs, 7)

    if manip_weight > 0.0:
        if reward_z:
            pos_error = object_pos - object_goal_state[:, :3]
        else:
            pos_error = object_pos[:, :2] - object_goal_state[:, :2]
        pos_distance = torch.norm(pos_error, dim=1)

        quat_obj = F.normalize(object_quat, dim=-1)
        quat_goal = F.normalize(object_goal_state[:, 3:7], dim=-1)
        quat_dot = torch.abs(torch.sum(quat_obj * quat_goal, dim=-1))
        ori_distance = 2 * torch.acos(torch.clamp(quat_dot, -1.0, 1.0))
        ori_distance = ori_distance / torch.pi  # normalize to [0,1]
        ori_threshold = ori_threshold / 180  # normalize to [0,1]

        if reward_func == "tanh":
            rew_pos = 1.0 - torch.tanh(pos_distance / std_pos)
            rew_ori = 1.0 - torch.tanh(ori_distance / std_ori)
        elif reward_func == "exp":
            rew_pos = torch.exp(-(pos_distance**2) / (2 * std_pos**2))
            rew_ori = torch.exp(-(ori_distance**2) / (2 * std_ori**2))
        elif reward_func == "div":
            rew_pos = 1.0 / (pos_distance + std_pos)
            rew_ori = 1.0 / (ori_distance + std_ori)
        else:
            raise ValueError(f"Unknown reward_func: {reward_func}")

        manip_reward = manip_weight * ((1 - lambda_ori) * rew_pos + lambda_ori * rew_ori)
    else:
        manip_reward = 0.0

    if bonus_weight > 0.0:
        success = (pos_distance < pos_threshold) & (ori_distance < ori_threshold)
        bonus = success.float() * bonus_weight
    else:
        bonus = 0.0

    if keypoints_weight > 0.0:
        obj_kpts = env.obj_bbox  # (num_envs, 8, 3)
        curr_kpts_tf = math_utils.quat_apply(object_quat.unsqueeze(1).repeat(1, 8, 1),
                                             obj_kpts) + object_pos.unsqueeze(1)
        goal_kpts_tf = math_utils.quat_apply(object_goal_state[:, 3:7].unsqueeze(1).repeat(1, 8, 1),
                                             obj_kpts) + object_goal_state[:, :3].unsqueeze(1)
        kpt_distances = torch.norm(curr_kpts_tf - goal_kpts_tf, dim=-1)  # (num_envs, 8)
        mean_dist = kpt_distances.mean(dim=-1)  # (N,)
        if reward_func == "tanh":
            kpts_reward = (1.0 - torch.tanh(mean_dist / std_kpts))
        elif reward_func == "exp":
            kpts_reward = torch.exp(-(mean_dist**2) / (2 * std_kpts**2))
        elif reward_func == "div":
            kpts_reward = 1.0 / (mean_dist + std_kpts)
        else:
            raise ValueError(f"Unknown reward_func: {reward_func}")
        kpts_reward = keypoints_weight * kpts_reward
    else:
        kpts_reward = 0.0

    return manip_reward + bonus + kpts_reward


def manipulation_success_bonus_auto(
        env: GOMPRLEnv,
        pos_threshold: float = 0.05,
        ori_threshold: float = 15,
        success_steps: int = 5,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward the agent for successfully manipulating the object to the target position."""
    success_tensor = object_manip_success_auto(env, object_cfg, pos_threshold, ori_threshold, success_steps)
    return success_tensor.float()


def manipulation_success_bonus(
        env: GOMPRLEnv,
        pos_threshold: float = 0.05,
        ori_threshold: float = 15,
        success_steps: int = 5,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward the agent for successfully manipulating the object to the target position."""
    success_tensor = object_manip_success(env, object_cfg, pos_threshold, ori_threshold, success_steps)
    return success_tensor.float()


def object_ee_distance(
    env: ManagerBasedRLEnv | GOMPRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    threshold: Optional[float] = None,
    use_pcd: bool = False,
    reward_func: str = "tanh",
) -> torch.Tensor:
    """Reward the agent for reaching the object using tanh-kernel."""
    object_asset: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    # Target object position: (num_envs, 3)
    obj_pos_w = object_asset.data.root_pos_w - env.scene.env_origins
    # End-effector position: (num_envs, 3)
    ee_w = ee_frame.data.target_pos_w[..., 0, :] - env.scene.env_origins

    if use_pcd:
        obj_pcd_local = env.obj_pcd_from_mesh
        obj_quat_w = object_asset.data.root_quat_w
        obj_pcd_world = math_utils.quat_apply(
            obj_quat_w.unsqueeze(1).repeat(1, obj_pcd_local.shape[1], 1), obj_pcd_local) + obj_pos_w.unsqueeze(1)
        object_ee_distance_per_point = torch.norm(obj_pcd_world - ee_w.unsqueeze(1), dim=2)  # (num_envs, num_points)
        object_ee_distance, _ = torch.min(object_ee_distance_per_point, dim=1)  # (num_envs,)
    else:
        # Distance of the end-effector to the object: (num_envs,)
        object_ee_distance = torch.norm(obj_pos_w - ee_w, dim=1)

    if threshold is not None and threshold > 0.0:
        object_ee_distance = torch.clamp(object_ee_distance, min=threshold)

    if reward_func == "tanh":
        return 1 - torch.tanh(object_ee_distance / std)
    elif reward_func == "exp":
        return torch.exp(-object_ee_distance / std)
    elif reward_func == "div":
        return 1.0 / (object_ee_distance + std)
    else:
        raise ValueError(f"Unknown reward function: {reward_func}")


def energy_penalty(
        env: ManagerBasedRLEnv,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize the agent based on the energy."""
    robot: Articulation = env.scene[robot_cfg.name]
    # Only penalize joints selected by SceneEntityCfg. The Franka task selects
    # panda_joint1 through panda_joint7, excluding the non-policy Robotiq joints.
    joint_ids = robot_cfg.joint_ids
    torque = robot.data.applied_torque[:, joint_ids]
    joint_vel = robot.data.joint_vel[:, joint_ids]
    power = torch.abs(torque * joint_vel)
    energy = torch.sum(power, dim=1)  # (num_envs,)
    return energy
