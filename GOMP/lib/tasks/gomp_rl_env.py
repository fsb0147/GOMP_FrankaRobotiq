import os
import json
import re
import numpy as np
import torch
import trimesh
import torchvision.transforms as T
from tqdm import tqdm
import pickle
from typing import TYPE_CHECKING, List, Sequence

from pxr import Gf, Usd, UsdGeom
import isaaclab.utils.math as math_utils
import isaacsim.core.utils.bounds as bounds_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import Articulation, RigidObject
from lib.tasks.gomp_env_cfg import GOMPEnvCfg
from lib.tasks.franka.franka_gomp_env_cfg import FrankaGOMPEnv
from lib.utils.etqdm import etqdm


# Number of yaw-equivalent goals generated around the world/table Z axis for
# every configured base target orientation. The default uses 20 evenly spaced
# candidates; GOMP_NUM_CONFIGURED_TARGET_YAWS can still override it.
NUM_CONFIGURED_TARGET_YAWS = int(os.environ.get("GOMP_NUM_CONFIGURED_TARGET_YAWS", "20"))
if NUM_CONFIGURED_TARGET_YAWS < 1:
    raise ValueError("GOMP_NUM_CONFIGURED_TARGET_YAWS must be at least 1")


class GOMPRLEnv(ManagerBasedRLEnv):

    def __init__(self, cfg: GOMPEnvCfg, render_mode: str | None = None, **kwargs):
        self._load_task_buffer(cfg)

        super().__init__(cfg, render_mode, **kwargs)

        self._load_data(cfg)
        if self.target_pose_file is not None:
            self._load_target_pose_config(cfg)
        if self.visualize_operate_range:
            self._create_operate_range_visualization()
        if self.random_object_friction or self.random_table_friction:
            self._setup_material_buckets(cfg)

        if self.configured_target_quat is None:
            if self.use_dumped_grasp:
                self._load_grasp_reference_dumped(cfg)
            else:
                assert False, (
                    "Recommend using dumped grasps for faster initialization and better reproducibility. "
                    "(Set use_dumped_grasp to True)"
                )
                self._load_grasp_reference(cfg)

            if self.mirror_grasps:
                pre_computed_grasps_mirrored = self.pre_computed_grasps.clone()
                # mirror 180 degrees along self Z axis
                rot_z_180 = torch.tensor([
                    [-1, 0, 0, 0],
                    [0, -1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ],
                                         dtype=torch.float32,
                                         device=cfg.sim.device).unsqueeze(0)
                # pre_computed_grasps_mirrored = rot_z_180 @ pre_computed_grasps_mirrored
                pre_computed_grasps_mirrored = pre_computed_grasps_mirrored @ rot_z_180
                self.pre_computed_grasps = torch.cat([self.pre_computed_grasps, pre_computed_grasps_mirrored],
                                                     dim=1)  # (N, 2G, 4, 4)
        else:
            print(
                "[INFO] Configured target orientations are active; "
                "skipping grasp cache loading and generation."
            )
        if self.auto_target:
            self._preprocess_auto_target(cfg)

        # Target markers depend on auto_grasp_targets. Create and synchronize
        # them only after all target candidates have been initialized.
        if self.visualize_target_position:
            self._create_target_position_visualization()
            all_env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            self._update_target_position_visualization(all_env_ids)

    def _load_task_buffer(self, cfg: GOMPEnvCfg):
        self.debug = cfg.debug
        self.use_dumped_grasp = cfg.use_dumped_grasp
        self.auto_target = True if hasattr(cfg, "auto_target") and cfg.auto_target else False
        self.target_pose_file = os.environ.get(
            "GOMP_TARGET_POSE_FILE",
            getattr(cfg, "target_pose_file", None),
        ) or None
        self.configured_target_quat = None
        self.num_grasps_per_object = cfg.num_grasps_per_object
        self.num_points = cfg.num_points
        self.num_points_grasp = cfg.num_points_grasp
        self.mirror_grasps = cfg.mirror_grasps
        self.random_object_friction = cfg.random_object_friction
        self.random_table_friction = cfg.random_table_friction
        self.visualize_operate_range = os.environ.get("GOMP_VISUALIZE_OPERATE_RANGE", "0") == "1"
        self.visualize_target_position = os.environ.get("GOMP_VISUALIZE_TARGET_POSITION", "0") == "1"
        # Default to printing during visual inference, while keeping headless
        # training logs quiet. Keep GOMP_PRINT_TARGET_XY as a legacy alias.
        print_target_xyz = os.environ.get(
            "GOMP_PRINT_TARGET_XYZ",
            os.environ.get(
                "GOMP_PRINT_TARGET_XY",
                "1" if self.visualize_target_position else "0",
            ),
        )
        self.print_target_xyz = print_target_xyz == "1"
        self.robot_init_joints_box = {
            "min": torch.tensor(cfg.robot_init_joints_box[0], device=cfg.sim.device, dtype=torch.float32),
            "max": torch.tensor(cfg.robot_init_joints_box[1], device=cfg.sim.device, dtype=torch.float32),
        }
        self.obj_operate_range = {
            "min": torch.tensor(cfg.obj_operate_range[0], device=cfg.sim.device, dtype=torch.float32),
            "max": torch.tensor(cfg.obj_operate_range[1], device=cfg.sim.device, dtype=torch.float32),
        }
        self.obj_init_position = torch.zeros((cfg.scene.num_envs, 2), device=cfg.sim.device, dtype=torch.float32)
        self.obj_pcd_from_mesh = torch.zeros((cfg.scene.num_envs, self.num_points, 3),
                                             device=cfg.sim.device,
                                             dtype=torch.float32)
        self.obj_goal_state = torch.zeros((cfg.scene.num_envs, 7), device=cfg.sim.device, dtype=torch.float32)
        self.target_grasp = torch.zeros((cfg.scene.num_envs, 4, 4), device=cfg.sim.device, dtype=torch.float32)
        self.obj_manip_success_buffer = torch.zeros(cfg.scene.num_envs, dtype=torch.int64, device=cfg.sim.device)
        self.obj_lift_success_buffer = torch.zeros(cfg.scene.num_envs, dtype=torch.int64, device=cfg.sim.device)
        self.success_env = torch.zeros(cfg.scene.num_envs, dtype=torch.bool, device=cfg.sim.device)
        self.obj_bbox = torch.zeros((cfg.scene.num_envs, 8, 3), device=cfg.sim.device, dtype=torch.float32)
        self.obj_verts_list = []
        self.obj_faces_list = []
        self.obj_verts_counts = []
        self.obj_faces_counts = []

        self.object_semantic_id = None  # auto compute when first used

        self.previous_ee_state = None
        self.previous_ee_state_2 = None
        self.previous_obj_state = None

        # Reset-task class used only to control same-zone/cross-zone sampling:
        # 0=left->left, 1=right->right, 2=left->right, 3=right->left.
        self.workspace_task_type = torch.zeros(
            cfg.scene.num_envs, dtype=torch.long, device=cfg.sim.device
        )
        self.workspace_left_max_y = float(getattr(cfg, "workspace_left_max_y", 0.3525))
        self.workspace_right_min_y = float(getattr(cfg, "workspace_right_min_y", 0.60))
        self.cross_task_ratio_early = float(getattr(cfg, "cross_task_ratio_early", 0.20))
        self.cross_task_ratio_late = float(getattr(cfg, "cross_task_ratio_late", 0.80))
        self.cross_task_switch_steps = int(getattr(cfg, "cross_task_switch_steps", 150000))
        self.cross_task_release_steps = int(getattr(cfg, "cross_task_release_steps", 300000))

        # Filtered bimanual point-cloud contact state used by the manipulation
        # reward. These buffers are intentionally not policy observations.
        num_envs = cfg.scene.num_envs
        device = cfg.sim.device
        self.contact_1 = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.contact_2 = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.contact_candidate_1 = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.contact_candidate_2 = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.contact_transition_count_1 = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.contact_transition_count_2 = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.both_contact = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.single_contact = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.ee_object_pcd_distance_1 = torch.full((num_envs,), float("inf"), device=device)
        self.ee_object_pcd_distance_2 = torch.full((num_envs,), float("inf"), device=device)
        self.object_reward_raw = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.object_reward_gated = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.bimanual_contact_bonus_given = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.bimanual_contact_bonus = torch.zeros(num_envs, dtype=torch.float32, device=device)

        # Per-episode diagnostics. Contact and distance sums are divided by the
        # episode length at reset; reward sums use RewardManager's dt convention.
        self.contact_1_step_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.contact_2_step_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.both_contact_step_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.single_contact_step_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.ee_pcd_distance_1_step_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.ee_pcd_distance_2_step_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.object_reward_raw_episode_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.object_reward_gated_episode_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.bimanual_contact_bonus_episode_sum = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )

    def _reset_idx(self, env_ids: Sequence[int]):
        """Reset environments and clear bimanual-contact filter state."""
        env_ids_tensor = torch.as_tensor(
            env_ids,
            dtype=torch.long,
            device=self.contact_1.device,
        ).reshape(-1)

        if env_ids_tensor.numel() > 0:
            episode_steps = self.episode_length_buf[env_ids_tensor].clamp_min(1).to(torch.float32)
            contact_metrics = {
                "Metrics/contact_arm_1_rate": (
                    self.contact_1_step_sum[env_ids_tensor] / episode_steps
                ).mean(),
                "Metrics/contact_arm_2_rate": (
                    self.contact_2_step_sum[env_ids_tensor] / episode_steps
                ).mean(),
                "Metrics/bimanual_contact_rate": (
                    self.both_contact_step_sum[env_ids_tensor] / episode_steps
                ).mean(),
                "Metrics/single_contact_rate": (
                    self.single_contact_step_sum[env_ids_tensor] / episode_steps
                ).mean(),
                "Metrics/ee_pcd_distance_1_mean": (
                    self.ee_pcd_distance_1_step_sum[env_ids_tensor] / episode_steps
                ).mean(),
                "Metrics/ee_pcd_distance_2_mean": (
                    self.ee_pcd_distance_2_step_sum[env_ids_tensor] / episode_steps
                ).mean(),
                "Episode/object_reward_raw": self.object_reward_raw_episode_sum[env_ids_tensor].mean(),
                "Episode/object_reward_gated": self.object_reward_gated_episode_sum[env_ids_tensor].mean(),
                "Episode/bimanual_contact_bonus": self.bimanual_contact_bonus_episode_sum[
                    env_ids_tensor
                ].mean(),
            }
        else:
            contact_metrics = {}

        super()._reset_idx(env_ids_tensor)

        # Reset events sample a new obj_goal_state. Refresh the USD markers
        # afterwards so every episode displays the target actually being used.
        # _reset_idx may run during the base constructor, hence these guards.
        if (
            env_ids_tensor.numel() > 0
            and getattr(self, "visualize_target_position", False)
            and hasattr(self, "_target_frame_ops")
            and hasattr(self, "auto_grasp_targets")
        ):
            self._update_target_position_visualization(env_ids_tensor)

        if env_ids_tensor.numel() > 0 and getattr(self, "print_target_xyz", False):
            target_xyz_local = self.obj_goal_state[env_ids_tensor, :3]
            target_xyz_world = target_xyz_local + self.scene.env_origins[env_ids_tensor, :3]
            env_id_values = env_ids_tensor.detach().cpu().tolist()
            local_values = target_xyz_local.detach().cpu().tolist()
            world_values = target_xyz_world.detach().cpu().tolist()
            for env_id, local_xyz, world_xyz in zip(env_id_values, local_values, world_values):
                print(
                    f"[TARGET_XYZ] env={env_id} "
                    f"local=({local_xyz[0]:.4f},{local_xyz[1]:.4f},{local_xyz[2]:.4f}) "
                    f"world=({world_xyz[0]:.4f},{world_xyz[1]:.4f},{world_xyz[2]:.4f})"
                )
        self.extras["log"].update(contact_metrics)

        if env_ids_tensor.numel() == 0:
            return
        self.contact_1[env_ids_tensor] = False
        self.contact_2[env_ids_tensor] = False
        self.contact_candidate_1[env_ids_tensor] = False
        self.contact_candidate_2[env_ids_tensor] = False
        self.contact_transition_count_1[env_ids_tensor] = 0
        self.contact_transition_count_2[env_ids_tensor] = 0
        self.both_contact[env_ids_tensor] = False
        self.single_contact[env_ids_tensor] = False
        self.ee_object_pcd_distance_1[env_ids_tensor] = float("inf")
        self.ee_object_pcd_distance_2[env_ids_tensor] = float("inf")
        self.object_reward_raw[env_ids_tensor] = 0.0
        self.object_reward_gated[env_ids_tensor] = 0.0
        self.bimanual_contact_bonus_given[env_ids_tensor] = False
        self.bimanual_contact_bonus[env_ids_tensor] = 0.0
        self.contact_1_step_sum[env_ids_tensor] = 0.0
        self.contact_2_step_sum[env_ids_tensor] = 0.0
        self.both_contact_step_sum[env_ids_tensor] = 0.0
        self.single_contact_step_sum[env_ids_tensor] = 0.0
        self.ee_pcd_distance_1_step_sum[env_ids_tensor] = 0.0
        self.ee_pcd_distance_2_step_sum[env_ids_tensor] = 0.0
        self.object_reward_raw_episode_sum[env_ids_tensor] = 0.0
        self.object_reward_gated_episode_sum[env_ids_tensor] = 0.0
        self.bimanual_contact_bonus_episode_sum[env_ids_tensor] = 0.0

    def _load_target_pose_config(self, cfg: GOMPEnvCfg):
        """Load one world-frame target orientation for every spawned object."""
        config_path = self.target_pose_file
        if not os.path.isabs(config_path):
            config_path = os.path.join(os.getcwd(), config_path)
        with open(config_path, "r", encoding="utf-8") as stream:
            config = json.load(stream)

        if not isinstance(config, dict):
            raise ValueError(f"Target pose config must be a JSON object: {config_path}")
        entries = config.get("objects", [])
        if not isinstance(entries, list):
            raise ValueError(f"'objects' must be a list in target pose config: {config_path}")

        def _read_quaternion(entry, label):
            if not isinstance(entry, dict) or "quaternion_wxyz" not in entry:
                raise ValueError(f"{label} must contain 'quaternion_wxyz'")
            quat = torch.tensor(entry["quaternion_wxyz"], dtype=torch.float32, device=cfg.sim.device)
            if quat.shape != (4,):
                raise ValueError(f"{label}.quaternion_wxyz must contain exactly four values")
            if not torch.isfinite(quat).all():
                raise ValueError(f"{label}.quaternion_wxyz contains a non-finite value")
            norm = torch.linalg.vector_norm(quat)
            if norm <= 1.0e-8:
                raise ValueError(f"{label}.quaternion_wxyz must have non-zero norm")
            return quat / norm

        default_quat = None
        if "default" in config:
            default_quat = _read_quaternion(config["default"], "default")

        poses_by_id = {}
        poses_by_path = {}
        for index, entry in enumerate(entries):
            label = f"objects[{index}]"
            if not isinstance(entry, dict):
                raise ValueError(f"{label} must be a JSON object")
            if "id" not in entry and "usd_path" not in entry:
                raise ValueError(f"{label} must contain 'id' or 'usd_path'")
            quat = _read_quaternion(entry, label)
            if "id" in entry:
                object_id = str(entry["id"])
                if object_id in poses_by_id:
                    raise ValueError(f"Duplicate target pose id {entry['id']!r} in {config_path}")
                poses_by_id[object_id] = quat
            if "usd_path" in entry:
                usd_path = os.path.normpath(entry["usd_path"])
                if usd_path in poses_by_path:
                    raise ValueError(f"Duplicate target pose usd_path {entry['usd_path']!r} in {config_path}")
                poses_by_path[usd_path] = quat

        if not cfg.meta_data:
            raise ValueError("Object metadata is empty; target orientations cannot be assigned")

        target_quats = []
        missing_objects = []
        for env_id in range(self.num_envs):
            # MultiAssetSpawner uses the same modulo mapping when random_choice=False.
            meta = cfg.meta_data[env_id % len(cfg.meta_data)]
            usd_path = os.path.normpath(meta["usd_path"])
            quat = poses_by_path.get(usd_path)
            if quat is None and "id" in meta:
                quat = poses_by_id.get(str(meta["id"]))
            if quat is None:
                quat = default_quat
            if quat is None:
                missing_objects.append(
                    f"env {env_id}: id={meta.get('id')!r}, usd_path={meta['usd_path']!r}"
                )
            else:
                target_quats.append(quat)

        if missing_objects:
            preview = "\n  ".join(missing_objects[:10])
            suffix = "" if len(missing_objects) <= 10 else f"\n  ... and {len(missing_objects) - 10} more"
            raise ValueError(
                f"No target orientation configured for {len(missing_objects)} spawned objects in {config_path}:\n"
                f"  {preview}{suffix}\n"
                "Add matching entries or a top-level 'default' orientation."
            )

        self.configured_target_quat = torch.stack(target_quats, dim=0)
        print(f"[INFO] Loaded configured target orientations from {config_path}")

    def _create_operate_range_visualization(self):
        """Draw a non-physical rectangle showing the valid object XY region."""
        xy_min = self.obj_operate_range["min"].detach().cpu().tolist()
        xy_max = self.obj_operate_range["max"].detach().cpu().tolist()
        env_origins = self.scene.env_origins.detach().cpu().tolist()
        marker_z = self.table_height + 0.03

        for env_id, origin in enumerate(env_origins):
            points = [
                Gf.Vec3f(origin[0] + xy_min[0], origin[1] + xy_min[1], origin[2] + marker_z),
                Gf.Vec3f(origin[0] + xy_max[0], origin[1] + xy_min[1], origin[2] + marker_z),
                Gf.Vec3f(origin[0] + xy_max[0], origin[1] + xy_max[1], origin[2] + marker_z),
                Gf.Vec3f(origin[0] + xy_min[0], origin[1] + xy_max[1], origin[2] + marker_z),
            ]
            marker = UsdGeom.BasisCurves.Define(
                self.scene.stage,
                f"/Visuals/GOMPObjectOperateRange/env_{env_id}",
            )
            marker.CreateTypeAttr(UsdGeom.Tokens.linear)
            marker.CreateWrapAttr(UsdGeom.Tokens.periodic)
            marker.CreateCurveVertexCountsAttr([len(points)])
            marker.CreatePointsAttr(points)
            marker.CreateWidthsAttr([0.02])
            marker.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            marker.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(0.1, 1.0, 0.1)])

        print(
            "[INFO] Visualizing object operate range: "
            f"x=[{xy_min[0]:.3f}, {xy_max[0]:.3f}], y=[{xy_min[1]:.3f}, {xy_max[1]:.3f}]"
        )

    def _create_target_position_visualization(self):
        """Create non-physical RGB frames that track the full target poses."""
        self._target_frame_ops = []
        env_origins = self.scene.env_origins.detach().cpu().tolist()
        num_target_frames = NUM_CONFIGURED_TARGET_YAWS if self.configured_target_quat is not None else 1
        axis_length = 0.08
        axis_width = 0.006
        axes = (
            ("x", Gf.Vec3f(axis_length, 0.0, 0.0), Gf.Vec3f(1.0, 0.1, 0.1)),
            ("y", Gf.Vec3f(0.0, axis_length, 0.0), Gf.Vec3f(0.1, 1.0, 0.1)),
            ("z", Gf.Vec3f(0.0, 0.0, axis_length), Gf.Vec3f(0.1, 0.3, 1.0)),
        )

        for env_id, origin in enumerate(env_origins):
            env_frame_ops = []
            for target_id in range(num_target_frames):
                frame_path = f"/Visuals/GOMPObjectTarget/env_{env_id}/target_{target_id}"
                frame = UsdGeom.Xform.Define(self.scene.stage, frame_path)
                frame_xformable = UsdGeom.Xformable(frame.GetPrim())
                translate_op = frame_xformable.AddTranslateOp()
                orient_op = frame_xformable.AddOrientOp()
                translate_op.Set(Gf.Vec3d(origin[0], origin[1], origin[2] + self.table_height))
                orient_op.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
                env_frame_ops.append((translate_op, orient_op))

                for axis_name, endpoint, color in axes:
                    curve = UsdGeom.BasisCurves.Define(
                        self.scene.stage,
                        f"{frame_path}/{axis_name}_axis",
                    )
                    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
                    curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
                    curve.CreateCurveVertexCountsAttr([2])
                    curve.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, 0.0), endpoint])
                    curve.CreateWidthsAttr([axis_width])
                    curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
                    curve.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([color])
            self._target_frame_ops.append(env_frame_ops)

        print(
            f"[INFO] Visualizing {num_target_frames} target pose frame(s) per environment "
            "(X=red, Y=green, Z=blue)."
        )

    def _update_target_position_visualization(self, env_ids: torch.Tensor):
        """Move and rotate target frames after targets are resampled on reset."""
        if self.configured_target_quat is not None:
            target_states = self.auto_grasp_targets[env_ids].clone()
            target_states[:, :, :2] += self.obj_goal_state[env_ids, :2].unsqueeze(1)
        else:
            target_states = self.obj_goal_state[env_ids].unsqueeze(1)

        target_states = target_states.detach().cpu().tolist()
        env_origins = self.scene.env_origins[env_ids].detach().cpu().tolist()
        env_id_list = env_ids.detach().cpu().tolist()

        for env_id, targets, origin in zip(env_id_list, target_states, env_origins):
            for target_id, target in enumerate(targets):
                translate_op, orient_op = self._target_frame_ops[env_id][target_id]
                translate_op.Set(
                    Gf.Vec3d(
                        origin[0] + target[0],
                        origin[1] + target[1],
                        origin[2] + target[2],
                    )
                )
                orient_op.Set(
                    Gf.Quatf(
                        target[3],
                        Gf.Vec3f(target[4], target[5], target[6]),
                    )
                )

    def _load_data(self, cfg: GOMPEnvCfg):
        self.table_height = cfg.table_height
        self.obj_default_height = cfg.obj_default_height
        self.obj_begin_x = cfg.obj_begin_x
        self.obj_init_z_offset = float(os.environ.get("GOMP_OBJECT_INIT_Z_OFFSET", "0.0"))
        object_init_pos_override = None
        object_init_pos_raw = os.environ.get("GOMP_OBJECT_INIT_POS")
        if object_init_pos_raw:
            object_init_pos_override = [float(value.strip()) for value in object_init_pos_raw.split(",")]
            if len(object_init_pos_override) != 3:
                raise ValueError(
                    "GOMP_OBJECT_INIT_POS must be three comma-separated values, "
                    f"got: {object_init_pos_raw}"
                )
        table_height_override = os.environ.get("GOMP_TABLE_HEIGHT")
        if table_height_override is not None:
            self.table_height = float(table_height_override)
        elif object_init_pos_override is not None:
            self.table_height = object_init_pos_override[2]
        object_init_state = []
        del self.obj_pcd_from_mesh
        obj_pcd_from_mesh = []
        obj_bbox = []
        obj_pcd_for_grasp = []
        verts_list = []
        faces_list = []
        stage = self.scene.stage
        env_origins = self.scene.env_origins
        for env_id in range(self.num_envs):
            if self.debug:
                print(env_id)
            obj_prim_path = f"/World/envs/env_{env_id}/Object"
            cache = bounds_utils.create_bbox_cache()
            # [min x, min y, min z, max x, max y, max z]
            aabb = bounds_utils.compute_aabb(cache, prim_path=obj_prim_path)

            if object_init_pos_override is None:
                init_x = self.obj_begin_x
                init_y = 0.0
                init_z = self.table_height + self.obj_default_height - aabb[2] + self.obj_init_z_offset
            else:
                init_x, init_y, init_z = object_init_pos_override
                init_z += self.obj_init_z_offset
            object_init_state.append(
                torch.tensor([
                    init_x, init_y, init_z, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0
                ],
                             dtype=torch.float32,
                             device=self.device))

            obj_bbox.append(
                torch.tensor([
                    [aabb[0], aabb[1], aabb[2]],
                    [aabb[3], aabb[1], aabb[2]],
                    [aabb[3], aabb[4], aabb[2]],
                    [aabb[0], aabb[4], aabb[2]],
                    [aabb[0], aabb[1], aabb[5]],
                    [aabb[3], aabb[1], aabb[5]],
                    [aabb[3], aabb[4], aabb[5]],
                    [aabb[0], aabb[4], aabb[5]],
                ],
                             dtype=torch.float32,
                             device=self.device) - env_origins[env_id].unsqueeze(0) -
                torch.tensor([self.obj_begin_x, 0.0, self.obj_default_height],
                             dtype=torch.float32,
                             device=self.device).unsqueeze(0))

            obj_prim = stage.GetPrimAtPath(obj_prim_path)
            mesh_prim = next(
                (prim for prim in Usd.PrimRange(obj_prim) if prim.GetTypeName() == "Mesh"),
                None,
            )
            if mesh_prim is None:
                raise RuntimeError(f"No Mesh found under {obj_prim_path}")
            mesh = UsdGeom.Mesh(mesh_prim)
            vertices = np.array(mesh.GetPointsAttr().Get())  # (N, 3)
            face_vertex_indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
            face_vertex_counts_attr = mesh.GetFaceVertexCountsAttr().Get()
            if face_vertex_counts_attr is None:
                if face_vertex_indices.size % 3 != 0:
                    raise ValueError(
                        f"Mesh {mesh_prim.GetPath()} has non-triangular faces but no faceVertexCounts attribute."
                    )
                faces = face_vertex_indices.reshape(-1, 3)
            else:
                face_vertex_counts = np.array(face_vertex_counts_attr, dtype=np.int64)
                tri_faces = []
                cursor = 0
                for face_vertex_count in face_vertex_counts:
                    face_indices = face_vertex_indices[cursor:cursor + face_vertex_count]
                    cursor += face_vertex_count
                    if face_vertex_count < 3:
                        continue
                    for tri_i in range(1, face_vertex_count - 1):
                        tri_faces.append([face_indices[0], face_indices[tri_i], face_indices[tri_i + 1]])
                if cursor != face_vertex_indices.size:
                    raise ValueError(
                        f"Mesh {mesh_prim.GetPath()} faceVertexCounts do not match faceVertexIndices length."
                    )
                if not tri_faces:
                    raise ValueError(f"Mesh {mesh_prim.GetPath()} has no valid triangular faces.")
                faces = np.asarray(tri_faces, dtype=np.int64)
            """
            # NOTE: here is code handle two kinds of scene graph structure below
            e.g. YCB, scale=1.0
            /World
            └── envs
                └── env_0
                        └── Object_0        ← Xform prim created by MultiAssetSpawner
                            └── object_root (from USD file)
                                └── some_name (Mesh)
            e.g. GraspFactory, scale=0.001
            /World
            └── envs
                └── env_0
                        └── Object_0        ← Xform prim created by MultiAssetSpawner
                            └── object_root (from USD file)
                                └── geometry
                                    └── Mesh
            """
            if obj_prim.GetTypeName() == "Mesh":
                vertices_transformed = vertices
            else:
                # Accumulate every local transform between Object and Mesh.
                # USD assets in this dataset do not all use the same hierarchy:
                # some use Object/geometry/Mesh, while others add a named Xform.
                prim_chain = []
                current_prim = mesh_prim
                while current_prim and current_prim != obj_prim:
                    prim_chain.append(current_prim)
                    current_prim = current_prim.GetParent()
                if current_prim != obj_prim:
                    raise RuntimeError(
                        f"Mesh {mesh_prim.GetPath()} is not a descendant of {obj_prim_path}"
                    )

                # GfMatrix follows USD's row-vector convention. A mesh-local
                # point is transformed towards Object as
                #     p_mesh @ M_mesh @ M_parent @ ...
                # so accumulate the chain from the mesh up to Object and apply
                # the resulting matrix on the right of the homogeneous points.
                transform_matrix = np.eye(4, dtype=np.float64)
                for prim in prim_chain:
                    transform_matrix = transform_matrix @ np.array(
                        UsdGeom.Xformable(prim).GetLocalTransformation()
                    )
                vertices_h = np.concatenate(
                    [vertices, np.ones((vertices.shape[0], 1))], axis=1
                )
                vertices_transformed = (vertices_h @ transform_matrix)[:, :3]

            xform = UsdGeom.Xformable(obj_prim)
            scale_attr = xform.GetPrim().GetAttribute("xformOp:scale")
            sx, sy, sz = scale_attr.Get()
            scale = np.array([sx, sy, sz])
            vertices_transformed = vertices_transformed * scale[np.newaxis, :]

            # Keep the full-resolution mesh on CPU.  The default policy only
            # consumes the sampled point cloud below, so retaining every
            # environment's vertices and triangle indices on CUDA wastes a
            # large amount of VRAM for high-resolution object collections.
            # NVDR observations explicitly transfer/pack these tensors on the
            # render device when that optional observation path is used.
            verts_list.append(torch.tensor(vertices_transformed, dtype=torch.float32, device="cpu"))
            faces_list.append(torch.tensor(faces, dtype=torch.int32, device="cpu"))

            tri_mesh = trimesh.Trimesh(vertices=vertices_transformed, faces=faces, process=False)
            # sampled_points, face_indices = trimesh.sample.sample_surface_even(tri_mesh, self.num_points)
            sampled_points, face_indices = trimesh.sample.sample_surface(tri_mesh, self.num_points)
            obj_pcd_from_mesh.append(torch.tensor(sampled_points, dtype=torch.float32, device=self.device))  # (512, 3)

            # grasp_pcd, _ = trimesh.sample.sample_surface_even(tri_mesh, self.num_points_grasp)
            grasp_pcd, _ = trimesh.sample.sample_surface(tri_mesh, self.num_points_grasp)
            obj_pcd_for_grasp.append(torch.tensor(grasp_pcd, dtype=torch.float32, device=self.device))  # (1000, 3)

        self.obj_init_states = torch.stack(object_init_state, dim=0)  # (num_envs, 13)
        self.obj_pcd_from_mesh = torch.stack(obj_pcd_from_mesh, dim=0)  # (num_envs, 512, 3)
        self.obj_pcd_for_grasp = torch.stack(obj_pcd_for_grasp, dim=0)  # (num_envs, 1000, 3)
        self.obj_bbox = torch.stack(obj_bbox, dim=0)  # (num_envs, 8, 3)
        self.obj_verts_list = verts_list
        self.obj_faces_list = faces_list
        self.obj_verts_counts = [v.shape[0] if v is not None else 0 for v in verts_list]
        self.obj_faces_counts = [f.shape[0] if f is not None else 0 for f in faces_list]
        self._load_object_roll_choices(cfg)

    def _load_object_roll_choices(self, cfg: GOMPEnvCfg):
        """Build padded per-environment reset-roll choices from object metadata."""
        reset_term = cfg.events.reset_object_init_pose
        fallback_choices = tuple(reset_term.params.get("roll_choices") or ())
        if not fallback_choices:
            raise ValueError("reset_object_init_pose requires at least one fallback roll choice")

        choices_by_env = []
        customized_object_ids = set()
        for env_id in range(self.num_envs):
            meta = cfg.meta_data[env_id % len(cfg.meta_data)]
            choices_deg = meta.get("roll_choices_deg")
            if choices_deg is None:
                choices_rad = [float(value) for value in fallback_choices]
            else:
                if not isinstance(choices_deg, list) or not choices_deg:
                    raise ValueError(
                        f"Object id={meta.get('id', env_id)!r} roll_choices_deg must be a non-empty JSON list"
                    )
                try:
                    choices_deg_array = np.asarray(choices_deg, dtype=np.float32)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Object id={meta.get('id', env_id)!r} roll_choices_deg must contain only numbers"
                    ) from exc
                if choices_deg_array.ndim != 1 or not np.isfinite(choices_deg_array).all():
                    raise ValueError(
                        f"Object id={meta.get('id', env_id)!r} roll_choices_deg must be a finite one-dimensional list"
                    )
                choices_rad = np.deg2rad(choices_deg_array).tolist()
                customized_object_ids.add(str(meta.get("id", env_id)))
            choices_by_env.append(choices_rad)

        max_choices = max(len(values) for values in choices_by_env)
        padded_choices = torch.zeros(
            (self.num_envs, max_choices), dtype=torch.float32, device=self.device
        )
        choice_counts = torch.empty(self.num_envs, dtype=torch.long, device=self.device)
        for env_id, choices in enumerate(choices_by_env):
            count = len(choices)
            padded_choices[env_id, :count] = torch.tensor(
                choices, dtype=torch.float32, device=self.device
            )
            choice_counts[env_id] = count

        self.object_roll_choices = padded_choices
        self.object_roll_choice_counts = choice_counts
        if customized_object_ids:
            print(
                "[INFO] Loaded per-object roll_choices_deg for "
                f"{len(customized_object_ids)} object(s) from the object JSON."
            )
        else:
            print(
                "[INFO] No per-object roll_choices_deg found; using the global fallback "
                f"for all objects: {fallback_choices} radians."
            )

    def _setup_material_buckets(self, cfg):
        """Sample a small set of materials used to randomize friction on reset."""
        # per-reset physics material randomization
        self._object_friction_range = getattr(cfg, "object_friction_range", (0.3, 0.9))
        self._object_dynamic_friction_range = getattr(cfg, "object_dynamic_friction_range", self._object_friction_range)
        self._object_restitution_range = getattr(cfg, "object_restitution_range", (0.0, 0.0))
        self._table_friction_range = getattr(cfg, "table_friction_range", (0.5, 0.5))
        self._table_dynamic_friction_range = getattr(cfg, "table_dynamic_friction_range", self._table_friction_range)
        self._friction_num_buckets = getattr(cfg, "friction_num_buckets", 32)
        self._object_friction_make_consistent = getattr(cfg, "object_friction_make_consistent", True)
        self._table_friction_make_consistent = getattr(cfg, "table_friction_make_consistent", True)
        self._object_material_buckets = None
        self._table_material_buckets = None

        if self._friction_num_buckets <= 0:
            return

        if self._object_friction_range is None:
            pass
        else:
            object_ranges = torch.tensor([
                self._object_friction_range,
                self._object_dynamic_friction_range,
                self._object_restitution_range,
            ],
                                         device="cpu",
                                         dtype=torch.float32)
            self._object_material_buckets = math_utils.sample_uniform(object_ranges[:, 0],
                                                                      object_ranges[:, 1],
                                                                      (self._friction_num_buckets, 3),
                                                                      device="cpu")
            if self._object_friction_make_consistent:
                self._object_material_buckets[:, 1] = torch.min(self._object_material_buckets[:, 0],
                                                                self._object_material_buckets[:, 1])

        if self._table_friction_range is None:
            pass
        else:
            table_ranges = torch.tensor([
                self._table_friction_range,
                self._table_dynamic_friction_range,
                [0.0, 0.0],
            ],
                                        device="cpu",
                                        dtype=torch.float32)
            self._table_material_buckets = math_utils.sample_uniform(table_ranges[:, 0],
                                                                     table_ranges[:, 1],
                                                                     (self._friction_num_buckets, 3),
                                                                     device="cpu")
            if self._table_friction_make_consistent:
                self._table_material_buckets[:, 1] = torch.min(self._table_material_buckets[:, 0],
                                                               self._table_material_buckets[:, 1])

        self._randomize_material_properties(None)

    def _randomize_material_properties(self, env_ids: torch.Tensor | None):
        """Assign random friction/restitution to the object shapes for selected envs."""
        if env_ids is None:
            env_ids_cpu = torch.arange(self.num_envs, device="cpu")
        elif isinstance(env_ids, torch.Tensor):
            env_ids_cpu = env_ids.to("cpu")
        else:
            env_ids_cpu = torch.tensor(list(env_ids), dtype=torch.long, device="cpu")
        if env_ids_cpu.numel() == 0:
            return

        if self.random_object_friction:
            if self._object_material_buckets is None:
                pass
            else:
                object_asset: RigidObject = self.scene["object"]
                total_shapes = object_asset.root_physx_view.max_shapes
                bucket_ids = torch.randint(0,
                                           self._object_material_buckets.shape[0], (len(env_ids_cpu), total_shapes),
                                           device="cpu")
                materials = object_asset.root_physx_view.get_material_properties()
                materials[env_ids_cpu] = self._object_material_buckets[bucket_ids]
                object_asset.root_physx_view.set_material_properties(materials, env_ids_cpu)

        if self.random_table_friction:
            if self._table_material_buckets is None:
                pass
            else:
                table_asset: RigidObject = self.scene["table"]
                table_total_shapes = table_asset.root_physx_view.max_shapes
                table_bucket_ids = torch.randint(0,
                                                 self._object_material_buckets.shape[0],
                                                 (len(env_ids_cpu), table_total_shapes),
                                                 device="cpu")
                table_materials = table_asset.root_physx_view.get_material_properties()
                table_materials[env_ids_cpu] = self._object_material_buckets[table_bucket_ids]
                table_asset.root_physx_view.set_material_properties(table_materials, env_ids_cpu)

    def _load_grasp_reference(self, cfg: GOMPEnvCfg):
        from se3dif import load_model, Grasp_AnnealedLD
        device = cfg.sim.device
        batch = 100
        net_scale = 8
        center_P = True

        model_args = {'device': device, 'pretrained_model': 'grasp_dif_multi'}
        model = load_model(model_args)
        generator = Grasp_AnnealedLD(model, batch=batch, T=70, T_fit=50, k_steps=2, device=device)

        self.pre_computed_grasps = []
        rot_z_90 = torch.tensor([
            [0, -1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
                                dtype=torch.float32,
                                device=device).unsqueeze(0)
        for env_id in etqdm(range(self.num_envs), desc="Precomputing grasps"):
            P = self.obj_pcd_for_grasp[env_id].to(device)

            P *= net_scale
            if center_P:
                P_mean = torch.mean(P, 0)
                P += -P_mean

            generator.model.set_latent(P[None, ...], batch=generator.batch)

            ## Generate Grasps in batch
            H = torch.zeros(0, 4, 4).to(generator.device)
            batch = generator.batch
            for i in range(0, self.num_grasps_per_object, batch):
                H_episode = generator.sample(batch=batch)
                ## Shift to CoM of the object
                if center_P:
                    H_episode[:, :3, -1] = H_episode[:, :3, -1] + P_mean
                ## Rescale
                H_episode[:, :3, -1] = H_episode[:, :3, -1] / net_scale
                H = torch.cat((H, H_episode), 0)
            H = H @ rot_z_90.repeat(H.shape[0], 1, 1)
            self.pre_computed_grasps.append(H.to(cfg.sim.device))  # (G, 4, 4)

        self.pre_computed_grasps = torch.stack(self.pre_computed_grasps, dim=0)  # (N, G, 4, 4)

        del generator
        del model
        del self.obj_pcd_for_grasp

    def _load_grasp_reference_dumped(self, cfg: FrankaGOMPEnv):
        import hashlib
        meta_data_compute_md5 = []
        for meta in cfg.meta_data:
            meta_copy = meta.copy()
            if "random_density" in meta_copy:
                del meta_copy["random_density"]
            meta_data_compute_md5.append(meta_copy)
        self.pre_grasp_cache_identifier_dict = {
            "meta_data": meta_data_compute_md5,
            "num_envs": self.num_envs,
            "num_grasps_per_object": self.num_grasps_per_object,
            "random_mass": cfg.random_mass,
            "random_scale": cfg.random_scale,
            "scale_range": cfg.scale_range,
            "max_num_meta_cache_buffer": cfg.max_num_meta_cache_buffer,
            "random_scale_cache_identifier": cfg.random_scale_cache_identifier,
            "cache_random_scale": cfg.cache_random_scale,
        }
        self.pre_grasp_cache_identifier_raw = json.dumps(self.pre_grasp_cache_identifier_dict, sort_keys=True)
        self.pre_grasp_cache_identifier = hashlib.md5(self.pre_grasp_cache_identifier_raw.encode("ascii")).hexdigest()
        mass_info = "_rm" if cfg.random_mass else ""
        scale_info = "_rs" if cfg.random_scale else ""
        pre_grasp_cache_file_name = f"pre_computed_{self.num_grasps_per_object}grasps_{self.num_envs}envs{mass_info}{scale_info}_{self.pre_grasp_cache_identifier}.pkl"
        pwd = os.getcwd()
        cache_path = os.path.join(pwd, "assets/grasp_cache", pre_grasp_cache_file_name)
        force_recompute = os.environ.get("GOMP_FORCE_RECOMPUTE_GRASPS", "0") == "1"

        def _dump_computed_grasps_and_exit():
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            tmp_path = f"{cache_path}.tmp.{os.getpid()}"
            print(f"Dumping pre-computed grasps to {cache_path}")
            with open(tmp_path, "wb") as f:
                pickle.dump(self.pre_computed_grasps.detach().cpu(), f)
            os.replace(tmp_path, cache_path)
            print("Pre-computed grasp generation and dumping completed.")
            print("The training/evaluation process has been terminated intentionally after cache generation.")
            print("Please re-run the process with GOMP_FORCE_RECOMPUTE_GRASPS=0 to load the dumped cache.")
            exit(0)

        if force_recompute:
            rank = os.environ.get("LOCAL_RANK", "0")
            print(f"Forcing grasp recomputation on local rank {rank}; ignoring dumped cache at {cache_path}")
            self._load_grasp_reference(cfg)
            _dump_computed_grasps_and_exit()
        elif os.path.exists(cache_path):
            print(f"Loading dumped grasps from {cache_path}")
            del self.obj_pcd_for_grasp
            # with open("assets/pre_computed_10grasps_4096_20251110.pkl", "rb") as f:
            with open(cache_path, "rb") as f:
                pre_computed_grasps = pickle.load(f)
            self.pre_computed_grasps = torch.tensor(pre_computed_grasps[:self.num_envs],
                                                    dtype=torch.float32,
                                                    device=cfg.sim.device)  # (N, G, 4, 4)
        else:
            cache_dir = os.path.dirname(cache_path)
            fallback_candidates = []
            allow_fallback = os.environ.get("GOMP_ALLOW_GRASP_CACHE_FALLBACK", "0") == "1"
            if allow_fallback and os.path.isdir(cache_dir):
                for file_name in os.listdir(cache_dir):
                    match = re.match(
                        rf"pre_computed_{self.num_grasps_per_object}grasps_(\d+)envs.*\.pkl$",
                        file_name,
                    )
                    if match is None:
                        continue
                    cached_num_envs = int(match.group(1))
                    if cached_num_envs >= self.num_envs:
                        fallback_candidates.append((cached_num_envs, os.path.join(cache_dir, file_name)))
            if fallback_candidates:
                cached_num_envs, fallback_path = min(fallback_candidates, key=lambda item: item[0])
                print(
                    f"No exact dumped grasps found at {cache_path}; "
                    f"using {cached_num_envs}-env cache and slicing: {fallback_path}"
                )
                del self.obj_pcd_for_grasp
                with open(fallback_path, "rb") as f:
                    pre_computed_grasps = pickle.load(f)
                self.pre_computed_grasps = torch.tensor(pre_computed_grasps[:self.num_envs],
                                                        dtype=torch.float32,
                                                        device=cfg.sim.device)
                return

            print(f"No dumped grasps found at {cache_path}, computing grasps...")
            self._load_grasp_reference(cfg)
            _dump_computed_grasps_and_exit()

    def _preprocess_auto_target(self, cfg: GOMPEnvCfg):
        if self.configured_target_quat is not None:
            num_yaw_targets = NUM_CONFIGURED_TARGET_YAWS
            base_rotmat = math_utils.matrix_from_quat(self.configured_target_quat)
            yaw_angles = (
                torch.arange(num_yaw_targets, dtype=torch.float32, device=self.device)
                * (2.0 * torch.pi / num_yaw_targets)
            )
            cos_angles = torch.cos(yaw_angles)
            sin_angles = torch.sin(yaw_angles)
            yaw_rotmat = torch.zeros(
                (num_yaw_targets, 3, 3),
                dtype=torch.float32,
                device=self.device,
            )
            yaw_rotmat[:, 0, 0] = cos_angles
            yaw_rotmat[:, 0, 1] = -sin_angles
            yaw_rotmat[:, 1, 0] = sin_angles
            yaw_rotmat[:, 1, 1] = cos_angles
            yaw_rotmat[:, 2, 2] = 1.0

            # Left multiplication rotates the configured world-frame orientation
            # around the table/world Z axis at evenly spaced intervals.
            target_rotmat = yaw_rotmat.unsqueeze(0) @ base_rotmat.unsqueeze(1)  # (N, G, 3, 3)
            obj_pcd_target = (
                target_rotmat @ self.obj_pcd_from_mesh.unsqueeze(1).transpose(2, 3)
            ).transpose(2, 3)
            target_z = self.table_height - torch.min(obj_pcd_target[:, :, :, 2], dim=2).values
            target_xyz = torch.zeros(
                (self.num_envs, num_yaw_targets, 3),
                dtype=torch.float32,
                device=self.device,
            )
            target_xyz[:, :, 2] = target_z
            target_quat = math_utils.quat_from_matrix(
                target_rotmat.reshape(-1, 3, 3)
            ).reshape(self.num_envs, num_yaw_targets, 4)
            # Auto rewards and success checks consume this candidate set. A configured
            # The base pose expands into evenly-spaced exact goals around the table Z axis.
            self.auto_grasp_targets = torch.cat([target_xyz, target_quat], dim=2)  # (N, G, 7)
            self.sticky_mgr = StickyTargetManager(
                num_envs=self.num_envs,
                num_goals=num_yaw_targets,
                device=self.device,
            )
            return

        auto_grasp_targets = []
        rot_180_x = torch.tensor([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                 dtype=torch.float32,
                                 device=self.device).unsqueeze(0).repeat(self.num_envs, 1, 1)

        for i in range(self.pre_computed_grasps.shape[1]):
            # for pre_computed_grasps obj_to_w is eye(4)
            grasp_to_obj = self.pre_computed_grasps[:, i, :, :]  # (N, 4, 4)
            T = rot_180_x @ torch.linalg.inv(grasp_to_obj)  # (N, 4, 4)

            obj_pcd_T = (T[:, :3, :3] @ self.obj_pcd_from_mesh.permute(0, 2, 1)).permute(0, 2, 1)
            target_obj_z = self.table_height - torch.min(obj_pcd_T[:, :, 2], dim=1).values  # (N,)
            target_obj_xyz = torch.cat(
                [target_obj_z.unsqueeze(1) * 0.0,
                 target_obj_z.unsqueeze(1) * 0.0,
                 target_obj_z.unsqueeze(1)], dim=1)
            auto_grasp_targets.append(torch.cat([target_obj_xyz, math_utils.quat_from_matrix(T[:, :3, :3])], dim=1))
        self.auto_grasp_targets = torch.stack(auto_grasp_targets, dim=1)  # (N, G, 7)

        self.sticky_mgr = StickyTargetManager(num_envs=self.num_envs,
                                              num_goals=self.auto_grasp_targets.shape[1],
                                              device=self.device)


class StickyTargetManager:
    """Per-env sticky target selection with hysteresis."""

    def __init__(self, num_envs: int, num_goals: int, switch_threshold: float = 0.02, device="cuda"):
        self.active_idx = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.prev_best_dist = torch.ones(num_envs, device=device) * 999.0
        self.switch_th = switch_threshold
        self.num_goals = num_goals
        self.device = device

    @torch.no_grad()
    def update(self, mean_distances: torch.Tensor):
        """Select active goal indices with hysteresis logic.
        Args:
            mean_distances: (num_envs, num_goals)
        Returns:
            active_idx: (num_envs,)
        """
        min_dist, min_idx = torch.min(mean_distances, dim=1)
        curr_idx = self.active_idx

        # current target distance
        curr_dist = mean_distances[torch.arange(mean_distances.size(0), device=self.device), curr_idx]
        # if new target is significantly better than current target -> switch
        better = (curr_dist - min_dist) > self.switch_th
        curr_idx[better] = min_idx[better]

        self.active_idx = curr_idx
        self.prev_best_dist = min_dist
        return self.active_idx
