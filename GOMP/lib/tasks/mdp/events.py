from __future__ import annotations
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, DeformableObject, RigidObject
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
import pickle
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from lib.tasks.gomp_rl_env import GOMPRLEnv


def reset_object_target_pose_random(
        env: GOMPRLEnv,
        env_ids: torch.Tensor,
        pose_range: tuple[float, float],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("object", body_names="Object"),
):
    # +X front, -X back, +Y right, -Y left
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    current_obj_pos_w = asset.data.root_pos_w[env_ids, :2]

    random_direction = (torch.rand(len(env_ids), device=asset.device) // 0.25).long()
    env.push_direction[env_ids] = random_direction
    random_offset = (pose_range[0] + (pose_range[1] - pose_range[0]) * torch.rand(len(env_ids), device=asset.device))
    random_offset = torch.stack([random_offset, random_offset], dim=1)
    env.obj_target_position[env_ids] = current_obj_pos_w + random_offset * env.directions_target[random_direction]
    env.obj_push_success_buffer[env_ids] = 0


def stabilize_rotation(R: torch.Tensor) -> torch.Tensor:
    """
    Assume the object is axis-aligned, roughly box-like shape.
    """

    N = R.shape[0]
    device, dtype = R.device, R.dtype

    z_world = torch.tensor([0, 0, 1], device=device, dtype=dtype).expand(N, 3)

    # axis i of the object expressed in world frame sits in column i of R
    axes_world = torch.stack([R[:, :, 0], -R[:, :, 0], R[:, :, 1], -R[:, :, 1], R[:, :, 2], -R[:, :, 2]], dim=1)

    dots = torch.einsum("nij,nj->ni", axes_world, z_world)  # (N, 6)
    best_idx = torch.argmax(dots, dim=1)
    best_face = axes_world[torch.arange(N, device=device), best_idx]

    v = torch.cross(best_face, z_world, dim=1)
    c = torch.sum(best_face * z_world, dim=1, keepdim=True)
    v_norm = torch.norm(v, dim=1, keepdim=True)

    R_align = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(N, 1, 1)

    # handle general case (angle in (0, pi))
    general_mask = (v_norm.squeeze(1) > 1e-6) & (c.squeeze(1) > -1 + 1e-6)
    if general_mask.any():
        v_sel = v[general_mask]
        c_sel = c[general_mask]
        vnorm2 = (v_norm[general_mask]**2)

        vx = torch.zeros((v_sel.shape[0], 3, 3), device=device, dtype=dtype)
        vx[:, 0, 1] = -v_sel[:, 2]
        vx[:, 0, 2] = v_sel[:, 1]
        vx[:, 1, 0] = v_sel[:, 2]
        vx[:, 1, 2] = -v_sel[:, 0]
        vx[:, 2, 0] = -v_sel[:, 1]
        vx[:, 2, 1] = v_sel[:, 0]

        factor = ((1 - c_sel) / vnorm2).unsqueeze(-1)
        R_sel = torch.eye(3, device=device, dtype=dtype).unsqueeze(0) + vx + vx @ vx * factor
        R_align[general_mask] = R_sel

    # handle 180 degree flip
    flip_mask = c.squeeze(1) <= -1 + 1e-6
    if flip_mask.any():
        face_sel = best_face[flip_mask]
        # choose a stable orthogonal axis using world basis and normalize it
        world_basis = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(face_sel.shape[0], -1, -1)
        candidates = torch.cross(face_sel.unsqueeze(1).expand_as(world_basis), world_basis, dim=2)
        norms = torch.norm(candidates, dim=2)
        best_basis = torch.argmax(norms, dim=1)
        ortho_axis = candidates[torch.arange(face_sel.shape[0], device=device), best_basis]
        ortho_axis = torch.nn.functional.normalize(ortho_axis, dim=1)
        uuT = ortho_axis.unsqueeze(2) @ ortho_axis.unsqueeze(1)
        R_flip = -torch.eye(3, device=device, dtype=dtype).unsqueeze(0) + 2.0 * uuT
        R_align[flip_mask] = R_flip

    return R_align


def reset_friction(
    env: GOMPRLEnv,
    env_ids: torch.Tensor,
):
    env._randomize_material_properties(env_ids)  # type: ignore


def _sample_workspace_y(env: GOMPRLEnv, use_left: torch.Tensor) -> torch.Tensor:
    """Sample Y from one exclusive arm workspace, excluding the overlap band."""
    y_min = float(env.obj_operate_range["min"][1])
    y_max = float(env.obj_operate_range["max"][1])
    random = torch.rand(use_left.shape[0], device=env.device)
    left_y = y_min + random * (env.workspace_left_max_y - y_min)
    right_y = env.workspace_right_min_y + random * (y_max - env.workspace_right_min_y)
    return torch.where(use_left, left_y, right_y)


def _sample_workspace_task_type(env: GOMPRLEnv, env_ids: torch.Tensor) -> None:
    """Sample balanced LL/RR/LR/RL classes at the scheduled cross-zone ratio."""
    ratio = (
        env.cross_task_ratio_early
        if env.common_step_counter < env.cross_task_switch_steps
        else env.cross_task_ratio_late
    )
    direction = torch.randint(0, 2, (len(env_ids),), device=env.device)
    is_cross = torch.rand(len(env_ids), device=env.device) < ratio
    env.workspace_task_type[env_ids] = direction + 2 * is_cross.to(torch.long)


def reset_rigid_object_to_default(
        env: GOMPRLEnv,
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("obstacle"),
):
    """Restore a non-task rigid object to its configured pose and zero velocity."""
    asset: RigidObject = env.scene[asset_cfg.name]
    default_root_state = asset.data.default_root_state[env_ids].clone()
    default_root_state[:, :3] += env.scene.env_origins[env_ids]
    asset.write_root_pose_to_sim(default_root_state[:, :7], env_ids=env_ids)
    asset.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids=env_ids)


def reset_object_target_state(
        env: GOMPRLEnv,
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        random_init_xy: bool = True,
        stable_align: bool = True,
):
    asset: RigidObject = env.scene[asset_cfg.name]
    obj_pos = asset.data.root_pos_w - env.scene.env_origins
    obj_quat = asset.data.root_quat_w
    obj_pos = obj_pos[env_ids]  # [N, 3]
    obj_quat = obj_quat[env_ids]  # [N, 4]
    obj_rotmat = math_utils.matrix_from_quat(obj_quat)
    obj_to_w = torch.eye(4, device=asset.device).unsqueeze(0).repeat(len(env_ids), 1, 1)
    obj_to_w[:, :3, :3] = obj_rotmat
    obj_to_w[:, :3, 3] = obj_pos

    if env.configured_target_quat is not None:
        # JSON orientations are absolute object orientations in the environment/world frame.
        target_obj_quat = env.configured_target_quat[env_ids]
        target_obj_rotmat = math_utils.matrix_from_quat(target_obj_quat)
        target_grasp = None
        target_obj_T = None
    else:
        grasps = env.pre_computed_grasps[env_ids]
        idx = torch.randint(grasps.shape[1], (grasps.shape[0],), device=grasps.device)
        grasp_to_obj = grasps[torch.arange(grasps.shape[0]), idx]  # [N, 4, 4]

        # apply obj pose to grasp
        grasp_to_w = obj_to_w @ grasp_to_obj
        rot_180_x = torch.tensor([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                 dtype=torch.float32,
                                 device=asset.device).unsqueeze(0).repeat(len(env_ids), 1, 1)
        rot_rand_z = torch.zeros((len(env_ids), 4, 4), dtype=torch.float32, device=asset.device)
        angles = torch.rand(len(env_ids), device=asset.device) * 2 * torch.pi
        cos_angles = torch.cos(angles)
        sin_angles = torch.sin(angles)
        rot_rand_z[:, 0, 0] = cos_angles
        rot_rand_z[:, 0, 1] = -sin_angles
        rot_rand_z[:, 1, 0] = sin_angles
        rot_rand_z[:, 1, 1] = cos_angles
        rot_rand_z[:, 2, 2] = 1.0
        rot_rand_z[:, 3, 3] = 1.0
        T = rot_rand_z @ rot_180_x @ torch.linalg.inv(grasp_to_w)

        if stable_align:
            unstable_target_obj_T = T @ obj_to_w
            unstable_target_obj_rotmat = unstable_target_obj_T[:, :3, :3]
            rotmat_stable_align = stabilize_rotation(unstable_target_obj_rotmat)
            matrix_stable_align = torch.eye(4, device=asset.device).unsqueeze(0).repeat(len(env_ids), 1, 1)
            matrix_stable_align[:, :3, :3] = rotmat_stable_align
            T = matrix_stable_align @ T

        target_grasp = T @ grasp_to_w
        target_obj_T = T @ obj_to_w
        target_obj_rotmat = target_obj_T[:, :3, :3]
        target_obj_quat = math_utils.quat_from_matrix(target_obj_rotmat)

    if random_init_xy:
        xy_min = env.obj_operate_range["min"]
        xy_max = env.obj_operate_range["max"]
        xy_range_diff = xy_max - xy_min
        target_obj_xy = xy_min + torch.rand((len(env_ids), 2), device=asset.device) * xy_range_diff
        if env.common_step_counter < env.cross_task_release_steps:
            task_type = env.workspace_task_type[env_ids]
            target_on_left = (task_type == 0) | (task_type == 3)
            target_obj_xy[:, 1] = _sample_workspace_y(env, target_on_left)
    else:
        target_obj_xy = env.obj_init_position[env_ids]  # (N, 2)

    obj_pcd = env.obj_pcd_from_mesh[env_ids]  # (N, M, 3)
    obj_pcd_tgt = (target_obj_rotmat @ obj_pcd.permute(0, 2, 1)).permute(0, 2, 1)
    target_obj_z = env.table_height - torch.min(obj_pcd_tgt[:, :, 2], dim=1).values

    target_obj_state = torch.cat([target_obj_xy, target_obj_z.unsqueeze(1), target_obj_quat], dim=-1)
    env.obj_goal_state[env_ids] = target_obj_state
    if getattr(env, "visualize_target_position", False) and hasattr(env, "_target_frame_ops"):
        env._update_target_position_visualization(env_ids)

    if target_grasp is not None and target_obj_T is not None:
        target_grasp[:, :3, 3] += target_obj_state[:, :3] - target_obj_T[:, :3, 3]
        env.target_grasp[env_ids] = target_grasp


def reset_object_init_pose(
        env: GOMPRLEnv,
        env_ids: torch.Tensor,
        pose_range: dict[str, tuple[float, float]],
        velocity_range: dict[str, tuple[float, float]],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        roll_choices: tuple[float, ...] | None = None,
):
    """Reset the asset root state to a random position and velocity uniformly within the given ranges.

    This function randomizes the root position and velocity of the asset.

    * It samples the root position from the given ranges and adds them to the default root position, before setting
      them into the physics simulation.
    * It samples the root orientation from the given ranges and sets them into the physics simulation.
    * It samples the root velocity from the given ranges and sets them into the physics simulation.

    The function takes a dictionary of pose and velocity ranges for each axis and rotation. The keys of the
    dictionary are ``x``, ``y``, ``z``, ``roll``, ``pitch``, and ``yaw``. The values are tuples of the form
    ``(min, max)``. If the dictionary does not contain a key, the position or velocity is set to zero for that axis.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    # get default root state
    # root_states = asset.data.default_root_state[env_ids].clone()
    root_states = env.obj_init_states[env_ids].clone()

    # poses
    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)
    if env.common_step_counter < env.cross_task_release_steps:
        _sample_workspace_task_type(env, env_ids)
    if hasattr(env, "object_roll_choices") and hasattr(env, "object_roll_choice_counts"):
        per_env_choices = env.object_roll_choices[env_ids]
        per_env_counts = env.object_roll_choice_counts[env_ids]
        # Multiplying a [0, 1) sample by each row's valid count supports a
        # different number of equally likely roll choices for every object.
        roll_indices = torch.floor(
            torch.rand(len(env_ids), device=asset.device) * per_env_counts.to(dtype=torch.float32)
        ).to(dtype=torch.long)
        rand_samples[:, 3] = per_env_choices.gather(1, roll_indices.unsqueeze(1)).squeeze(1)
    elif roll_choices:
        roll_values = torch.tensor(roll_choices, dtype=rand_samples.dtype, device=asset.device)
        roll_indices = torch.randint(roll_values.numel(), (len(env_ids),), device=asset.device)
        rand_samples[:, 3] = roll_values[roll_indices]

    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + rand_samples[:, 0:3]
    if env.common_step_counter < env.cross_task_release_steps:
        task_type = env.workspace_task_type[env_ids]
        starts_on_left = (task_type == 0) | (task_type == 2)
        positions[:, 1] = env.scene.env_origins[env_ids, 1] + _sample_workspace_y(env, starts_on_left)
    orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)
    if roll_choices or hasattr(env, "object_roll_choices"):
        # A 90-degree roll changes the object's vertical extent. Recompute the
        # root Z from the rotated local bounding-box corners so the object's
        # lowest point remains on the configured table surface.
        object_bbox = env.obj_bbox[env_ids]
        bbox_quat = orientations.unsqueeze(1).expand(-1, object_bbox.shape[1], -1)
        rotated_bbox = math_utils.quat_apply(bbox_quat, object_bbox)
        rotated_min_z = rotated_bbox[:, :, 2].min(dim=1).values
        positions[:, 2] = env.scene.env_origins[env_ids, 2] + env.table_height - rotated_min_z
    # velocities
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    velocities = root_states[:, 7:13] + rand_samples

    # set into the physics simulation
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)

    # set target object init position for task use
    env.obj_init_position[env_ids] = positions[:, :2] - env.scene.env_origins[env_ids, :2]
    env.obj_manip_success_buffer[env_ids] = 0
    if hasattr(env, "obj_lift_success_buffer"):
        env.obj_lift_success_buffer[env_ids] = 0


def reset_robot_to_default(
        env: GOMPRLEnv,
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        reset_joint_targets: bool = False,
        reset_type: str = "default",  # ["default", "random"]
):
    """Reset the scene to the default state specified in the scene configuration.

    If :attr:`reset_joint_targets` is True, the joint position and velocity targets of the articulations are
    also reset to their default values. This might be useful for some cases to clear out any previously set targets.
    However, this is not the default behavior as based on our experience, it is not always desired to reset
    targets to default values, especially when the targets should be handled by action terms and not event terms.
    """
    articulation_asset: Articulation = env.scene[asset_cfg.name]
    # obtain default and deal with the offset for env origins
    default_root_state = articulation_asset.data.default_root_state[env_ids].clone()
    default_root_state[:, 0:3] += env.scene.env_origins[env_ids]
    # set into the physics simulation
    articulation_asset.write_root_pose_to_sim(default_root_state[:, :7], env_ids=env_ids)
    articulation_asset.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids=env_ids)

    # obtain default joint positions
    assert reset_type in ["default", "random"], f"Unsupported reset_type: {reset_type}"
    if reset_type == "random":
        samples = torch.rand((len(env_ids), articulation_asset.num_joints), device=articulation_asset.device)
        diff = env.robot_init_joints_box["max"] - env.robot_init_joints_box["min"]
        noise = torch.randn((len(env_ids), articulation_asset.num_joints), device=articulation_asset.device) * 0.03
        mask = torch.where(diff < 1e-5)[0]
        noise[:, mask] = 0.0  # no noise for fixed joints
        default_joint_pos = env.robot_init_joints_box["min"].unsqueeze(0) + samples * diff.unsqueeze(0) + noise
        default_joint_vel = torch.zeros_like(default_joint_pos)
    elif reset_type == "default":
        default_joint_pos = articulation_asset.data.default_joint_pos[env_ids].clone()
        default_joint_vel = articulation_asset.data.default_joint_vel[env_ids].clone()

    # set into the physics simulation
    articulation_asset.write_joint_state_to_sim(default_joint_pos, default_joint_vel, env_ids=env_ids)
    # reset joint targets if required
    if reset_joint_targets:
        articulation_asset.set_joint_position_target(default_joint_pos, env_ids=env_ids)
        articulation_asset.set_joint_velocity_target(default_joint_vel, env_ids=env_ids)
