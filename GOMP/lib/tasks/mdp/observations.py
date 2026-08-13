# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass
import os
import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING, List, Optional, Sequence

from isaaclab.assets import RigidObject, Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab.sensors import FrameTransformer
from isaaclab.envs.mdp import image
import isaaclab.utils.math as math_utils
from lib.utils.transforms import quat_to_rot6d
from copy import deepcopy
import pickle
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from lib.tasks.gomp_rl_env import GOMPRLEnv


def robot_cartesian_state(
        env: ManagerBasedRLEnv,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Return Franka EE state in base frame: [x, y, z, roll, pitch, yaw, gripper_open (0~1)]."""

    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    # Get end-effector position and orientation in world frame
    ee_pos_w = ee_frame.data.target_pos_w[..., 0, :]  # (num_envs, 3)
    ee_quat_w = ee_frame.data.target_quat_w[..., 0, :]  # (num_envs, 4)
    root_pos_w = robot.data.root_pos_w
    root_quat_w = robot.data.root_quat_w

    # Convert to the robot base frame (root frame)
    ee_pos_b, ee_quat_b = subtract_frame_transforms(root_pos_w, root_quat_w, ee_pos_w, ee_quat_w)
    ee_rpy_b = math_utils.euler_xyz_from_quat(ee_quat_b)
    ee_rpy_b = torch.stack(ee_rpy_b, dim=-1)

    # Gripper opening
    max_open = 0.04
    finger_l = robot.data.joint_pos[:, robot.joint_names.index("panda_finger_joint1")]
    finger_r = robot.data.joint_pos[:, robot.joint_names.index("panda_finger_joint2")]
    gripper_open = torch.clamp(0.5 * (finger_l + finger_r) / max_open, 0.0, 1.0)

    # Concatenate all the proprioceptive information
    proprio = torch.cat([ee_pos_b, ee_rpy_b, gripper_open.unsqueeze(-1)], dim=-1)
    return proprio


def joint_state(
    env: GOMPRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    include_vel: bool = False,
    include_gripper: bool = False,
) -> torch.Tensor:
    """The joint positions of the asset.

    Note: Only the joints configured in :attr:`asset_cfg.joint_ids` will have their positions returned.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    joint_dim = 9 if include_gripper else 7
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids][:, :joint_dim]
    if include_vel:
        joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids][:, :joint_dim]
        return torch.stack([joint_pos, joint_vel], dim=-1)
    else:
        return joint_pos


def gripper_state(
        env: GOMPRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The gripper opening state of the asset.

    Note: Only the joints configured in :attr:`asset_cfg.joint_ids` will have their positions returned.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    finger_l = asset.data.joint_pos[:, asset.joint_names.index("panda_finger_joint1")]
    finger_r = asset.data.joint_pos[:, asset.joint_names.index("panda_finger_joint2")]
    gripper_open = torch.clamp(0.5 * (finger_l + finger_r), 0.0, 0.04) / 0.04
    return gripper_open.unsqueeze(-1)


def ee_state(
    env: GOMPRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    rotation_mode: str = "quat",
    record_previous: bool = False,
) -> torch.Tensor:
    """The end-effector position and orientation of the asset."""
    # extract the used quantities (to enable type-hinting)
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_pose = ee_frame.data.target_pos_w[..., 0, :] - env.scene.env_origins
    ee_quat = ee_frame.data.target_quat_w[..., 0, :]

    if rotation_mode == "quat":
        ee_rot = ee_quat
    elif rotation_mode == "rot6d":
        ee_rot = quat_to_rot6d(ee_quat)

    curr_ee_state = torch.cat([ee_pose, ee_rot], dim=-1)

    if record_previous:
        env.previous_ee_state = curr_ee_state.clone()

    return curr_ee_state


def object_state(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    include_vel: bool = False,
    record_previous: bool = False,
) -> torch.Tensor:
    """The object position and orientation."""
    # extract the used quantities (to enable type-hinting)
    object: RigidObject = env.scene[object_cfg.name]
    obj_pos = object.data.root_pos_w - env.scene.env_origins
    obj_quat = object.data.root_quat_w
    if include_vel:
        obj_vel = object.data.root_link_vel_w
        curr_obj_state = torch.cat([obj_pos, obj_quat, obj_vel], dim=-1)
    else:
        curr_obj_state = torch.cat([obj_pos, obj_quat], dim=-1)

    if record_previous:
        env.previous_obj_state = curr_obj_state.clone()

    return curr_obj_state


def object_pcd(
        env: GOMPRLEnv,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        num_obj_point=512,
) -> torch.Tensor:
    """The object point cloud."""
    # extract the used quantities (to enable type-hinting)
    object: RigidObject = env.scene[object_cfg.name]
    obj_pos = object.data.root_pos_w - env.scene.env_origins
    obj_quat = object.data.root_quat_w
    obj_pcd_local = env.obj_pcd_from_mesh  # (num_envs, N, 3)
    obj_pcd_world = math_utils.quat_apply(obj_quat.unsqueeze(1).repeat(1, obj_pcd_local.shape[1], 1),
                                          obj_pcd_local) + obj_pos.unsqueeze(1)


    assert num_obj_point <= obj_pcd_world.shape[1], \
        f"num_obj_point {num_obj_point} exceeds available point cloud size {obj_pcd_world.shape[1]}"
    if num_obj_point < obj_pcd_world.shape[1]:
        batch_size = obj_pcd_world.shape[0]
        n_all_points = obj_pcd_world.shape[1]
        device = obj_pcd_world.device
        rand = torch.rand(batch_size, n_all_points, device=device)
        idx = torch.topk(rand, num_obj_point, dim=1, largest=True).indices
        batch_idx = torch.arange(batch_size, device=device)[:, None]
        obj_pcd_world = obj_pcd_world[batch_idx, idx, :]  # [B, n_points, 3]

    return obj_pcd_world  # (num_envs, N, 3)


def environment_pcd(
    env: GOMPRLEnv,
    num_env_points: int = 512,
) -> torch.Tensor:
    """Return nearby distractor surface points in the environment frame.

    Point clouds from all configured distractors are transformed from their
    rigid-object local frames, merged, and cropped to the points nearest to the
    target-object center. The returned shape is always
    ``(num_envs, num_env_points, 3)``.
    """
    distractor_clouds = []
    for object_name in env.distractor_object_names:
        object_asset: RigidObject = env.scene[object_name]
        object_pcd_local = env.object_pcd_from_mesh[object_name]
        object_pos = object_asset.data.root_pos_w - env.scene.env_origins
        object_quat = object_asset.data.root_quat_w
        object_quat = object_quat.unsqueeze(1).repeat(1, object_pcd_local.shape[1], 1)
        object_pcd_env = math_utils.quat_apply(object_quat, object_pcd_local)
        object_pcd_env = object_pcd_env + object_pos.unsqueeze(1)
        distractor_clouds.append(object_pcd_env)

    if not distractor_clouds:
        return torch.zeros(
            (env.num_envs, num_env_points, 3),
            dtype=torch.float32,
            device=env.device,
        )

    candidates = torch.cat(distractor_clouds, dim=1)
    if candidates.shape[1] < num_env_points:
        repeat_count = (num_env_points + candidates.shape[1] - 1) // candidates.shape[1]
        candidates = candidates.repeat(1, repeat_count, 1)

    target_object: RigidObject = env.scene["object"]
    target_center = target_object.data.root_pos_w - env.scene.env_origins
    squared_distance = torch.sum((candidates - target_center.unsqueeze(1))**2, dim=-1)
    nearest_indices = torch.topk(
        squared_distance,
        k=num_env_points,
        dim=1,
        largest=False,
    ).indices
    batch_indices = torch.arange(env.num_envs, device=env.device).unsqueeze(1)
    selected_points = candidates[batch_indices, nearest_indices]
    _debug_environment_pcd(env, selected_points)
    return selected_points


def _debug_environment_pcd(env: GOMPRLEnv, environment_points: torch.Tensor) -> None:
    """Optionally print and draw one environment's sampled point cloud.

    Enable with ``GOMP_DEBUG_ENV_PCD=1``. Debug drawing uses world-frame
    coordinates because Isaac Sim's debug-draw interface operates globally.
    """
    if os.getenv("GOMP_DEBUG_ENV_PCD", "0").lower() not in ("1", "true", "yes", "on"):
        return

    sample_index = getattr(env, "_environment_pcd_debug_sample", 0) + 1
    env._environment_pcd_debug_sample = sample_index
    every = max(int(os.getenv("GOMP_DEBUG_ENV_PCD_EVERY", "1")), 1)
    if (sample_index - 1) % every != 0:
        return

    env_id = int(os.getenv("GOMP_DEBUG_ENV_PCD_ENV_ID", "0"))
    env_id = min(max(env_id, 0), environment_points.shape[0] - 1)
    points_env = environment_points[env_id].detach()
    xyz_min = points_env.amin(dim=0).cpu().tolist()
    xyz_max = points_env.amax(dim=0).cpu().tolist()
    print(
        f"[ENV_PCD_DEBUG] sample={sample_index} env={env_id} "
        f"shape={tuple(points_env.shape)} xyz_min={xyz_min} xyz_max={xyz_max}"
    )
    if os.getenv("GOMP_DEBUG_ENV_PCD_PRINT_POINTS", "0").lower() in ("1", "true", "yes", "on"):
        print(f"[ENV_PCD_DEBUG] points=\n{points_env.cpu().tolist()}")

    try:
        import isaacsim.util.debug_draw._debug_draw as omni_debug_draw

        if not hasattr(env, "_environment_pcd_debug_draw"):
            env._environment_pcd_debug_draw = omni_debug_draw.acquire_debug_draw_interface()

        env_origin = env.scene.env_origins[env_id]
        environment_points_world = points_env + env_origin

        target_object: RigidObject = env.scene["object"]
        target_points_local = env.obj_pcd_from_mesh[env_id]
        target_quat = target_object.data.root_quat_w[env_id].unsqueeze(0).repeat(
            target_points_local.shape[0], 1
        )
        target_points_world = math_utils.quat_apply(target_quat, target_points_local)
        target_points_world = target_points_world + target_object.data.root_pos_w[env_id]

        all_points = torch.cat([target_points_world, environment_points_world], dim=0).cpu().tolist()
        target_count = target_points_world.shape[0]
        environment_count = environment_points_world.shape[0]
        colors = [[1.0, 0.1, 0.1, 1.0]] * target_count
        colors += [[0.0, 0.8, 1.0, 1.0]] * environment_count
        sizes = [5.0] * len(all_points)

        env._environment_pcd_debug_draw.clear_points()
        env._environment_pcd_debug_draw.draw_points(all_points, colors, sizes)
    except Exception as error:
        if not getattr(env, "_environment_pcd_debug_draw_failed", False):
            print(f"[ENV_PCD_DEBUG] Isaac Sim debug draw unavailable: {error}")
            env._environment_pcd_debug_draw_failed = True


def object_goal_init_position(
        env: GOMPRLEnv,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        use_relative: bool = False,
) -> torch.Tensor:
    """Return the episode target XY, optionally relative to the current object XY.

    The function name is kept for observation/checkpoint configuration compatibility.
    """
    obj_target_posi = env.obj_goal_state[:, :2].clone()
    if use_relative:
        object: RigidObject = env.scene[object_cfg.name]
        obj_pos = object.data.root_pos_w - env.scene.env_origins
        obj_target_posi = obj_target_posi - obj_pos[:, :2]
    return obj_target_posi


def object_goal(
    env: GOMPRLEnv,
    use_relative: bool = False,
    rotation_mode: str = "quat",
) -> torch.Tensor:
    obj_goal_state = env.obj_goal_state  # (num_envs, 7)
    if use_relative:
        object_cfg = SceneEntityCfg("object")
        object: RigidObject = env.scene[object_cfg.name]
        obj_pos = object.data.root_pos_w - env.scene.env_origins
        obj_quat = object.data.root_quat_w

        # compute relative transform under world frame
        rel_pos = obj_goal_state[:, :3] - obj_pos
        rel_quat = math_utils.quat_mul(obj_goal_state[:, 3:7], math_utils.quat_conjugate(obj_quat))

        if rotation_mode == "quat":
            return torch.cat([rel_pos, rel_quat], dim=-1)
        elif rotation_mode == "rot6d":
            rel_rot6d = quat_to_rot6d(rel_quat)
            return torch.cat([rel_pos, rel_rot6d], dim=-1)
    else:
        if rotation_mode == "quat":
            return obj_goal_state
        elif rotation_mode == "rot6d":
            goal_rot6d = quat_to_rot6d(obj_goal_state[:, 3:7])
            return torch.cat([obj_goal_state[:, :3], goal_rot6d], dim=-1)


def get_nvdr_point_cloud_random_viewpoint(
    env: GOMPRLEnv,
    num_obj_point: int = 512,
    img_size: tuple[int, int] = (128, 128),
    min_fov: float = 10.0,
    max_fov: float = 80.0,
    z_near: float = 0.01,
    z_far: float = 100.0,
    return_world: bool = False,
) -> torch.Tensor:
    if len(env.obj_verts_list) == 0:
        import warnings
        warnings.warn("obj_verts_list is empty, returning zero point cloud. (This should only happen during env init.)")
        return torch.zeros((env.num_envs, num_obj_point, 3), device=env.device, dtype=torch.float32)

    import nvdiffrast.torch as dr
    from pxr import UsdGeom
    from pytorch3d.renderer import look_at_view_transform

    if str(env.device) == "cpu":
        raise RuntimeError("nvdiffrast requires a CUDA device for rasterization.")

    if not hasattr(env, "_nvdr_glctx"):
        env._nvdr_glctx = dr.RasterizeGLContext(device=env.device)

    height, width = img_size
    min_fov = float(min_fov) / 180.0 * torch.pi
    max_fov = float(max_fov) / 180.0 * torch.pi
    fov = torch.empty((env.num_envs,), device=env.device, dtype=torch.float32).uniform_(min_fov, max_fov)
    x = torch.tan(0.5 * fov) * z_near
    proj = torch.zeros((env.num_envs, 4, 4), device=env.device, dtype=torch.float32)
    proj[:, 0, 0] = z_near / x
    proj[:, 1, 1] = z_near / x
    proj[:, 2, 2] = (z_far + z_near) / (z_far - z_near)
    proj[:, 2, 3] = -(2.0 * z_far * z_near) / (z_far - z_near)
    proj[:, 3, 2] = 1.0

    verts_ndc_list = []
    verts_base_list = []
    vert_offsets = []
    offset = 0
    for i in range(env.num_envs):
        verts_local = env.obj_verts_list[i]
        v_min = verts_local.min(dim=0).values
        v_max = verts_local.max(dim=0).values
        center = 0.5 * (v_min + v_max)
        radius = 0.5 * torch.linalg.norm(v_max - v_min)

        distance = radius / torch.tan(0.5 * fov[i])
        delta = z_near + radius + distance
        offset_dir = torch.randn((3,), device=env.device)
        offset_dir = offset_dir / torch.linalg.norm(offset_dir)
        viewpoint = center + offset_dir * delta

        R, T = look_at_view_transform(
            eye=viewpoint[None],
            at=center[None],
            device=env.device,
            up=((1, 0, 0),),
        )
        verts_cam = verts_local @ R[0] + T[0]
        verts_cam = torch.cat(
            [verts_cam, torch.ones((verts_cam.shape[0], 1), device=env.device, dtype=verts_cam.dtype)],
            dim=-1,
        )
        verts_cam[:, 1].neg_()
        verts_ndc = verts_cam @ proj[i].transpose(0, 1)
        verts_base_list.append(verts_local)
        verts_ndc_list.append(verts_ndc)
        vert_offsets.append(offset)
        offset += verts_ndc.shape[0]

    faces_packed = torch.cat(
        [env.obj_faces_list[i] + vert_offsets[i] for i in range(env.num_envs)],
        dim=0,
    )
    verts_ndc_packed = torch.cat(verts_ndc_list, dim=0).contiguous()
    verts_base_packed = torch.cat(verts_base_list, dim=0).contiguous()

    num_faces = torch.tensor([f.shape[0] for f in env.obj_faces_list], device="cpu").unsqueeze(1)
    off_faces = torch.cumsum(num_faces, dim=0) - num_faces
    ranges = torch.cat([off_faces, num_faces], dim=1).to(dtype=torch.int32, device="cpu")

    rast_out, _ = dr.rasterize(
        env._nvdr_glctx,
        verts_ndc_packed,
        faces_packed,
        resolution=(height, width),
        ranges=ranges,
    )
    mask = rast_out[..., 3] > 0
    coord_image, _ = dr.interpolate(verts_base_packed, rast_out, faces_packed)

    clouds = []
    if return_world:
        object: RigidObject = env.scene["object"]
        obj_pos_w = object.data.root_pos_w - env.scene.env_origins
        obj_quat_w = object.data.root_quat_w

    for i in range(env.num_envs):
        points = coord_image[i][mask[i]]
        if points.numel() == 0:
            clouds.append(torch.zeros((num_obj_point, 3), device=env.device, dtype=coord_image.dtype))
            continue
        if points.shape[0] >= num_obj_point:
            idx = torch.randperm(points.shape[0], device=env.device)[:num_obj_point]
        else:
            extra = torch.randint(0, points.shape[0], (num_obj_point - points.shape[0],), device=env.device)
            idx = torch.cat([torch.arange(points.shape[0], device=env.device), extra], dim=0)
        sampled = points[idx]
        if return_world:
            sampled = math_utils.quat_apply(
                obj_quat_w[i].unsqueeze(0).repeat(sampled.shape[0], 1),
                sampled,
            ) + obj_pos_w[i].unsqueeze(0)
        clouds.append(sampled)

    render_clouds = torch.stack(clouds, dim=0)

    return render_clouds


@dataclass
class NvdrCameraCfg:
    name: str = "nvdr_camera"
    img_size: tuple[int, int] = (128, 128)
    fov: float = 0.3  # radians
    z_near: float = 0.01
    z_far: float = 100.0
    aspect: float = 1.0
    matrix_w2c: list[list[float]] = None
    matrix_c2w: list[list[float]] = None
    eye: tuple[float, float, float] = (1.0, 0.0, 0.5)
    at: tuple[float, float, float] = (0.5, 0.0, 0.0)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    track_object: bool = False


def get_nvdr_point_cloud_at_viewpoint(
    env: GOMPRLEnv,
    camera_cfg: NvdrCameraCfg,
    num_obj_point: int = 512,
    nvdr_device: Optional[torch.device] = None,
):
    """Render object point cloud from the provided NVDR camera config."""

    if len(env.obj_verts_list) == 0:
        import warnings
        warnings.warn("obj_verts_list is empty, returning zero point cloud. (This should only happen during env init.)")
        return torch.zeros((env.num_envs, num_obj_point, 3), device=env.device, dtype=torch.float32)

    import nvdiffrast.torch as dr
    from pytorch3d.renderer import look_at_view_transform

    render_device = nvdr_device if nvdr_device is not None else env.device

    if str(render_device) == "cpu":
        raise RuntimeError("nvdiffrast requires a CUDA device for rasterization.")

    if (not hasattr(env, "_nvdr_glctx")) or getattr(env, "_nvdr_glctx_device", None) != str(render_device):
        env._nvdr_glctx = dr.RasterizeGLContext(device=render_device)
        env._nvdr_glctx_device = str(render_device)

    height, width = camera_cfg.img_size
    fov = float(camera_cfg.fov)
    z_near = float(camera_cfg.z_near)
    z_far = float(camera_cfg.z_far)
    aspect = float(camera_cfg.aspect if camera_cfg.aspect is not None else float(width) / float(height))

    object: RigidObject = env.scene["object"]
    obj_pos_w = deepcopy(object.data.root_pos_w - env.scene.env_origins).to(render_device)  # (B, 3)
    obj_quat_w = deepcopy(object.data.root_quat_w).to(render_device)  # (B, 4)

    # Cache projection matrix when FOV / clip / aspect / device stay the same to avoid tiny recompute cost.
    proj_cache = getattr(env, "_nvdr_proj_cache", None)
    proj_key = (env.num_envs, float(fov), float(z_near), float(z_far), float(aspect), str(render_device))
    if proj_cache is not None and proj_cache.get("key") == proj_key:
        proj = proj_cache["proj"]
    else:
        fov_tensor = torch.full((env.num_envs,), fov, device=render_device, dtype=torch.float32)
        y = torch.tan(0.5 * fov_tensor) * z_near
        x = y * aspect

        proj = torch.zeros((env.num_envs, 4, 4), device=render_device, dtype=torch.float32)
        proj[:, 0, 0] = z_near / x
        proj[:, 1, 1] = z_near / y
        proj[:, 2, 2] = (z_far + z_near) / (z_far - z_near)
        proj[:, 2, 3] = -(2.0 * z_far * z_near) / (z_far - z_near)
        proj[:, 3, 2] = 1.0

        env._nvdr_proj_cache = {"key": proj_key, "proj": proj}

    def _pack_tensors(seq: Sequence[torch.Tensor], dtype, device):
        counts = torch.tensor([t.shape[0] if t is not None else 0 for t in seq], device="cpu")
        concat = torch.cat(seq, dim=0).to(device=device, dtype=dtype)
        ends = torch.cumsum(counts, dim=0)
        begs = ends - counts
        ranges = torch.stack([begs, ends], dim=-1).to(torch.int32)
        return concat, ranges, counts

    cache = getattr(env, "_nvdr_pack_cache", None)
    verts_counts_now = getattr(env, "obj_verts_counts", None)
    faces_counts_now = getattr(env, "obj_faces_counts", None)
    cache_valid = (cache is not None and cache.get("verts_version") == id(env.obj_verts_list) and
                   cache.get("faces_version") == id(env.obj_faces_list) and
                   cache.get("device") == str(render_device) and
                   cache.get("verts_counts_snapshot") == verts_counts_now and
                   cache.get("faces_counts_snapshot") == faces_counts_now)

    if cache_valid:
        verts_packed = cache["verts_packed"]
        vert_ranges = cache["vert_ranges"]
        vert_counts = cache["vert_counts"]
        faces_raw = cache["faces_raw"]
        face_ranges = cache["face_ranges"]
        face_counts = cache["face_counts"]
    else:
        verts_packed, vert_ranges, vert_counts = _pack_tensors(env.obj_verts_list, torch.float32, render_device)
        faces_raw, face_ranges, face_counts = _pack_tensors(env.obj_faces_list, torch.int32, render_device)

        env._nvdr_pack_cache = {
            "verts_version": id(env.obj_verts_list),
            "faces_version": id(env.obj_faces_list),
            "device": str(render_device),
            "verts_counts_snapshot": verts_counts_now,
            "faces_counts_snapshot": faces_counts_now,
            "verts_packed": verts_packed,
            "vert_ranges": vert_ranges,
            "vert_counts": vert_counts,
            "faces_raw": faces_raw,
            "face_ranges": face_ranges,
            "face_counts": face_counts,
        }

    env_ids_per_vert = torch.repeat_interleave(torch.arange(env.num_envs, device=render_device),
                                               vert_counts.to(render_device))
    env_ids_per_face = torch.repeat_interleave(torch.arange(env.num_envs, device=render_device),
                                               face_counts.to(render_device))

    vert_offsets = vert_ranges[:, 0].to(render_device)
    faces_packed = faces_raw + vert_offsets[env_ids_per_face].unsqueeze(-1)

    if camera_cfg.matrix_w2c is not None or camera_cfg.matrix_c2w is not None:
        assert not camera_cfg.track_object, "track_object not supported"
        if camera_cfg.matrix_w2c is not None:
            matrix_w2c = torch.tensor(camera_cfg.matrix_w2c, dtype=torch.float32).to(render_device)
        elif camera_cfg.matrix_c2w is not None:
            matrix_w2c = torch.linalg.inv(torch.tensor(camera_cfg.matrix_c2w, dtype=torch.float32).to(render_device))
        matrix_w2c = matrix_w2c.unsqueeze(0).repeat(env.num_envs, 1, 1)
        R = matrix_w2c[:, :3, :3]
        T = matrix_w2c[:, :3, 3]
    else:
        base_eye = torch.tensor(camera_cfg.eye, device=render_device, dtype=torch.float32)
        base_at = torch.tensor(camera_cfg.at, device=render_device, dtype=torch.float32)
        base_up = torch.tensor(camera_cfg.up, device=render_device, dtype=torch.float32)
        cam_up = base_up.unsqueeze(0).repeat(env.num_envs, 1)
        if camera_cfg.track_object:
            offset = base_eye - base_at  # keep relative displacement but follow the object
            cam_at = obj_pos_w
            cam_eye = obj_pos_w + offset.unsqueeze(0)
        else:
            cam_at = base_at.unsqueeze(0).repeat(env.num_envs, 1)
            cam_eye = base_eye.unsqueeze(0).repeat(env.num_envs, 1)
        # maybe have BUG here, need to debug the coordinate
        R, T = look_at_view_transform(
            eye=cam_eye,
            at=cam_at,
            up=cam_up,
            device=render_device,
        )  # R: [B, 3, 3], T: [B, 3]

    R_sel = R[env_ids_per_vert]
    T_sel = T[env_ids_per_vert]

    verts_world = math_utils.quat_apply(
        obj_quat_w[env_ids_per_vert],
        verts_packed,
    ) + obj_pos_w[env_ids_per_vert]

    verts_cam = torch.einsum("nij,nj->ni", R_sel, verts_world) + T_sel
    verts_cam_h = torch.cat(
        [verts_cam, torch.ones((verts_cam.shape[0], 1), device=render_device, dtype=verts_cam.dtype)],
        dim=-1,
    )
    verts_cam_h[:, 1].neg_()

    proj_sel = proj[env_ids_per_vert]
    verts_ndc_packed = torch.bmm(verts_cam_h.unsqueeze(1), proj_sel.transpose(1, 2)).squeeze(1)
    verts_base_packed = verts_world  # already world-space

    num_faces = face_counts.unsqueeze(1).to("cpu")
    off_faces = torch.cumsum(num_faces, dim=0) - num_faces
    ranges = torch.cat([off_faces, num_faces], dim=1).to(dtype=torch.int32, device="cpu")

    rast_out, _ = dr.rasterize(
        env._nvdr_glctx,
        verts_ndc_packed,
        faces_packed,
        resolution=(height, width),
        ranges=ranges,
    )
    mask = rast_out[..., 3] > 0
    coord_image, _ = dr.interpolate(verts_base_packed, rast_out, faces_packed)

    # Vectorized per-env sampling without Python loop.
    points_flat = coord_image.view(env.num_envs, -1, 3)
    mask_flat = mask.view(env.num_envs, -1)
    valid_counts = mask_flat.sum(dim=-1)  # [B]

    # Build sampling probabilities; add tiny epsilon to avoid zero-sum rows.
    probs = mask_flat.float()
    EPS = 1e-6
    probs = probs.add(EPS)
    probs = probs / probs.sum(dim=-1, keepdim=True)

    idx = torch.multinomial(probs, num_samples=num_obj_point, replacement=True)  # [B, K]
    render_clouds = torch.gather(points_flat, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

    # If an env has no valid points, zero its cloud.
    no_valid = valid_counts == 0
    if no_valid.any():
        render_clouds[no_valid] = 0

    # Move back to env.device if different from render_device.
    if render_device != env.device:
        render_clouds = render_clouds.to(env.device)

    return render_clouds


def get_nvdr_point_cloud_at_viewpoint_multi_camera(
    env: GOMPRLEnv,
    camera_cfgs: list[NvdrCameraCfg],
    num_obj_point: int = 512,
    num_obj_point_each: int = 512,
    nvdr_device: Optional[torch.device] = None,
    cat_init_posi: bool = False,
    use_relative_init_posi: bool = True,
):
    render_clouds_list = []
    for i, camera_cfg in enumerate(camera_cfgs):
        render_clouds_i = get_nvdr_point_cloud_at_viewpoint(env, camera_cfg, num_obj_point_each, nvdr_device)
        render_clouds_list.append(render_clouds_i)

    render_clouds = torch.cat(render_clouds_list, dim=1)  # [N, 512*n, 3]
    idx = torch.randperm(render_clouds.shape[1])[:num_obj_point]
    render_clouds = render_clouds[:, idx, :]  # [N, 512, 3]

    # Estimate and latch the object init xy at reset using the centroid of the rendered cloud.
    # This runs only for envs whose episode_length_buf was reset to 0 in the current step.
    if cat_init_posi:
        if not hasattr(env, "obj_init_position_render"):
            env.obj_init_position_render = torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.float32)

        reset_envs = (env.episode_length_buf == 0).nonzero(as_tuple=False).squeeze(-1)
        mean_pos = render_clouds.mean(dim=1)  # [N, 3]
        if reset_envs.numel() > 0:
            # Skip envs whose cloud is all zeros (no valid points)
            valid_cloud = (render_clouds.abs().sum(dim=2) > 0).any(dim=1)
            reset_envs = reset_envs[valid_cloud[reset_envs]]
            if reset_envs.numel() > 0:
                env.obj_init_position_render[reset_envs] = mean_pos[reset_envs, :2]
        if use_relative_init_posi:
            init_posi = env.obj_init_position_render - mean_pos[:, :2]
            init_posi = torch.cat([init_posi, mean_pos[:, 2:3]], dim=1)
            render_clouds = torch.cat([render_clouds, init_posi.unsqueeze(1)], dim=1)

        else:
            init_posi = torch.cat([env.obj_init_position_render, mean_pos[:, 2:3]], dim=1)
            render_clouds = torch.cat([render_clouds, init_posi.unsqueeze(1)], dim=1)

    return render_clouds


def active_grasp_pose(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    use_sticky: bool = False,
    return_quat: bool = False,
) -> torch.Tensor:
    if not hasattr(env, "auto_grasp_targets"):
        import warnings
        warnings.warn(
            "auto_grasp_targets is empty, returning zero position. (This should only happen during env init.)")
        return torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.float32)

    object_asset: RigidObject = env.scene[object_cfg.name]
    object_pos = object_asset.data.root_pos_w - env.scene.env_origins  # (num_envs, 3)
    object_quat = object_asset.data.root_quat_w  # (num_envs, 4)

    if use_sticky:
        active_idx = env.sticky_mgr.active_idx  # (num_envs,)
    else:
        auto_grasp_targets = env.auto_grasp_targets.clone()  # (num_envs, G, 7)
        auto_grasp_targets[:, :, :2] += env.obj_goal_state[:, :2].unsqueeze(1)
        obj_kpts = env.obj_bbox  # (num_envs, 8, 3)
        curr_kpts_tf = math_utils.quat_apply(object_quat.unsqueeze(1).repeat(1, 8, 1),
                                             obj_kpts) + object_pos.unsqueeze(1)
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
        mean_distances = kpts_err_candidate.mean(dim=-1)  # (num_envs, G)
        active_idx = torch.argmin(mean_distances, dim=-1)  # (num_envs,)

    pre_computed_grasps = env.pre_computed_grasps.clone()  # (num_envs, G, 4, 4)
    active_grasp_pose = pre_computed_grasps[torch.arange(env.num_envs, device=env.device), active_idx]
    active_grasp_pose_w = torch.eye(4, device=env.device).unsqueeze(0).repeat(env.num_envs, 1, 1)
    active_grasp_pose_w[:, :3, :3] = math_utils.matrix_from_quat(object_quat) @ active_grasp_pose[:, :3, :3]
    active_grasp_pose_w[:, :3, 3] = math_utils.quat_apply(object_quat, active_grasp_pose[:, :3, 3]) + object_pos

    active_grasp_posi_w = torch.tensor([
        [0, 0, 0.1034],
    ], device=env.device).repeat(env.num_envs, 1)
    active_grasp_posi_w = math_utils.quat_apply(math_utils.quat_from_matrix(active_grasp_pose_w[:, :3, :3]),
                                                active_grasp_posi_w) + active_grasp_pose_w[:, :3, 3]
    if return_quat:
        active_grasp_quat_w = math_utils.quat_from_matrix(active_grasp_pose_w[:, :3, :3])
        return torch.cat([active_grasp_posi_w, active_grasp_quat_w], dim=-1)
    else:
        return active_grasp_posi_w


def get_success_env(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    pos_threshold: float = 0.05,
    ori_threshold: float = 15,
    stable_velocity: bool = False,
    lin_vel_threshold: float = 0.01,
    ang_vel_threshold: float = 0.1,
) -> torch.Tensor:
    """
    This is different with the success compute in the env step function (termination).
    This is use for grasp probability prediction training, so need to compute based on current state.
    """
    if not hasattr(env, "auto_grasp_targets"):
        import warnings
        warnings.warn("auto_grasp_targets is empty, returning all false. (This should only happen during env init.)")
        return torch.zeros((env.num_envs,), device=env.device, dtype=torch.float32)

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
    return is_success.to(torch.float32)


def get_grasp_implicit_dist(
    env: GOMPRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    planar: bool = True,
    ignore_translation: bool = False,
) -> torch.Tensor:
    """Dense grasp "stop" probability based on distance to nearest grasp target."""
    if not hasattr(env, "auto_grasp_targets"):
        import warnings
        warnings.warn("auto_grasp_targets is empty, returning all zeros. (This should only happen during env init.)")
        return torch.zeros((env.num_envs,), device=env.device, dtype=torch.float32)

    object: RigidObject = env.scene[object_cfg.name]
    object_pos = object.data.root_pos_w - env.scene.env_origins  # (num_envs, 3)
    object_quat = object.data.root_quat_w  # (num_envs, 4)

    auto_grasp_targets = env.auto_grasp_targets.clone()  # (num_envs, G, 7)
    auto_grasp_targets[:, :, :2] += env.obj_goal_state[:, :2].unsqueeze(1)
    obj_kpts = env.obj_bbox  # (num_envs, 8, 3)

    if ignore_translation:
        object_pos[:, :] = 0.0
        auto_grasp_targets[:, :, :3] = 0.0
    else:
        if planar:
            object_pos[:, 2] = 0.0
            auto_grasp_targets[:, :, 2] = 0.0

    curr_kpts_tf = math_utils.quat_apply(object_quat.unsqueeze(1).repeat(1, 8, 1), obj_kpts) + object_pos.unsqueeze(1)
    goal_kpts_tf_candidates = math_utils.quat_apply(
        auto_grasp_targets[:, :, 3:7].unsqueeze(2).repeat(1, 1, 8, 1),
        obj_kpts.unsqueeze(1).repeat(1, auto_grasp_targets.shape[1], 1, 1),
    ) + auto_grasp_targets[:, :, :3].unsqueeze(2)  # (num_envs, G, 8, 3)

    kpts_err_candidate = torch.norm(
        curr_kpts_tf.unsqueeze(1).repeat(1, auto_grasp_targets.shape[1], 1, 1) - goal_kpts_tf_candidates,
        dim=-1,
    )  # (num_envs, G, 8)
    mean_distances = kpts_err_candidate.mean(dim=-1)  # (num_envs, G)
    d_min = torch.min(mean_distances, dim=1).values  # (num_envs,)

    # obj_bbox: (num_envs, 8, 3)
    bbox_min = obj_kpts.min(dim=1).values  # (num_envs, 3)
    bbox_max = obj_kpts.max(dim=1).values  # (num_envs, 3)
    bbox_diag = torch.norm(bbox_max - bbox_min, dim=-1)  # (num_envs,)
    bbox_diag = torch.clamp(bbox_diag, min=1e-6)

    d_min_norm = d_min / bbox_diag
    return d_min_norm
