import os
import json
import re
import numpy as np
import torch
import trimesh
import torchvision.transforms as T
from tqdm import tqdm
import pickle
from typing import TYPE_CHECKING, List

from pxr import Gf, UsdGeom
import isaaclab.utils.math as math_utils
import isaacsim.core.utils.bounds as bounds_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import Articulation, RigidObject
from lib.tasks.gomp_env_cfg import GOMPEnvCfg
from lib.tasks.franka.franka_gomp_env_cfg import FrankaGOMPEnv
from lib.utils.etqdm import etqdm


CONFIGURED_TARGET_YAW_COUNT = 20


class GOMPRLEnv(ManagerBasedRLEnv):

    def __init__(self, cfg: GOMPEnvCfg, render_mode: str | None = None, **kwargs):
        self._load_task_buffer(cfg)

        super().__init__(cfg, render_mode, **kwargs)

        self._load_data(cfg)
        if self.target_pose_file is not None:
            self._load_target_pose_config(cfg)
        if self.visualize_operate_range:
            self._create_operate_range_visualization()
        if self.visualize_target_position:
            self._create_target_position_visualization()
        if self.random_object_friction or self.random_table_friction:
            self._setup_material_buckets(cfg)

        if self.use_dumped_grasp:
            self._load_grasp_reference_dumped(cfg)
        else:
            assert False, "Recommend using dumped grasps for faster initialization and better reproducibility. (Set use_dumped_grasp to True)"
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
        if self.auto_target:
            self._preprocess_auto_target(cfg)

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
        self.robot_init_joints_box = {
            "min": torch.tensor(cfg.robot_init_joints_box[0], device=cfg.sim.device, dtype=torch.float32),
            "max": torch.tensor(cfg.robot_init_joints_box[1], device=cfg.sim.device, dtype=torch.float32),
        }
        self.obj_operate_range = {
            "min": torch.tensor(cfg.obj_operate_range[0], device=cfg.sim.device, dtype=torch.float32),
            "max": torch.tensor(cfg.obj_operate_range[1], device=cfg.sim.device, dtype=torch.float32),
        }
        object_bbox_file = os.environ.get(
            "GOMP_OBJECT_BBOX_FILE",
            getattr(cfg, "object_bbox_file", "data/GOMP_USD/seen_custom_bboxes.json"),
        )
        if not os.path.isabs(object_bbox_file):
            object_bbox_file = os.path.join(os.getcwd(), object_bbox_file)
        object_bbox_file = os.path.realpath(object_bbox_file)
        with open(object_bbox_file, "r") as stream:
            bbox_payload = json.load(stream)
        if bbox_payload.get("units") != "meters":
            raise ValueError(f"Object bounding boxes must use meters: {object_bbox_file}")
        self.object_bbox_catalog = {}
        for bbox_entry in bbox_payload.get("objects", []):
            for path_key in ("usd_path", "source_usd_path"):
                usd_path = bbox_entry.get(path_key)
                if usd_path:
                    self.object_bbox_catalog[os.path.realpath(usd_path)] = bbox_entry
        if not self.object_bbox_catalog:
            raise ValueError(f"No object bounding boxes found in: {object_bbox_file}")
        self.object_bbox_file = object_bbox_file
        self.object_asset_specs = cfg.object_asset_specs
        self.scene_object_names = tuple(self.object_asset_specs)
        self.distractor_object_names = tuple(
            object_name for object_name in self.scene_object_names if object_name != "object"
        )
        num_distractors = len(self.distractor_object_names)
        self.distractor_init_pos = torch.zeros(
            (cfg.scene.num_envs, num_distractors, 3),
            device=cfg.sim.device,
            dtype=torch.float32,
        )
        self.distractor_init_quat = torch.zeros(
            (cfg.scene.num_envs, num_distractors, 4),
            device=cfg.sim.device,
            dtype=torch.float32,
        )
        self.distractor_init_quat[..., 0] = 1.0
        self.obj_init_position = torch.zeros((cfg.scene.num_envs, 2), device=cfg.sim.device, dtype=torch.float32)
        self.obj_pcd_from_mesh = torch.zeros((cfg.scene.num_envs, self.num_points, 3),
                                             device=cfg.sim.device,
                                             dtype=torch.float32)
        self.object_pcd_from_mesh: dict[str, torch.Tensor] = {
            "object": self.obj_pcd_from_mesh,
        }
        for object_name in self.distractor_object_names:
            self.object_pcd_from_mesh[object_name] = torch.zeros_like(self.obj_pcd_from_mesh)
        self.obj_goal_state = torch.zeros((cfg.scene.num_envs, 7), device=cfg.sim.device, dtype=torch.float32)
        self.target_grasp = torch.zeros((cfg.scene.num_envs, 4, 4), device=cfg.sim.device, dtype=torch.float32)
        self.obj_manip_success_buffer = torch.zeros(cfg.scene.num_envs, dtype=torch.int64, device=cfg.sim.device)
        self.obj_lift_success_buffer = torch.zeros(cfg.scene.num_envs, dtype=torch.int64, device=cfg.sim.device)
        self.success_env = torch.zeros(cfg.scene.num_envs, dtype=torch.bool, device=cfg.sim.device)
        self.obj_bbox = torch.zeros((cfg.scene.num_envs, 8, 3), device=cfg.sim.device, dtype=torch.float32)
        self.object_spawn_top_z = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.float32)
        self.obj_verts_list = []
        self.obj_faces_list = []
        self.obj_verts_counts = []
        self.obj_faces_counts = []

        self.object_semantic_id = None  # auto compute when first used

        self.previous_ee_state = None
        self.previous_obj_state = None

        settle_default = "1" if len(self.scene_object_names) > 1 else "0"
        settle_raw = os.environ.get("GOMP_ENABLE_CLUTTER_SETTLING", settle_default)
        self.clutter_settle_enabled = settle_raw.strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        self.clutter_settle_lin_vel_threshold = float(
            os.environ.get("GOMP_CLUTTER_SETTLE_LIN_VEL", "0.02")
        )
        self.clutter_settle_ang_vel_threshold = float(
            os.environ.get("GOMP_CLUTTER_SETTLE_ANG_VEL", "0.10")
        )
        self.clutter_settle_stable_frames = int(
            os.environ.get("GOMP_CLUTTER_SETTLE_STABLE_FRAMES", "15")
        )
        self.clutter_settle_max_time = float(
            os.environ.get("GOMP_CLUTTER_SETTLE_MAX_TIME", "10.0")
        )
        self.clutter_drop_tolerance = float(
            os.environ.get("GOMP_CLUTTER_DROP_TOLERANCE", "0.1")
        )
        self.target_avoid_object_overlap = (
            os.environ.get("GOMP_TARGET_AVOID_OBJECT_OVERLAP", "1")
            .strip()
            .lower()
            not in {"0", "false", "no", "off"}
        )
        self.target_sample_max_attempts = int(
            os.environ.get("GOMP_TARGET_SAMPLE_MAX_ATTEMPTS", "128")
        )
        self.print_clutter_settling = (
            os.environ.get("GOMP_PRINT_CLUTTER_SETTLING", "0") == "1"
        )
        if self.clutter_settle_lin_vel_threshold < 0.0:
            raise ValueError("GOMP_CLUTTER_SETTLE_LIN_VEL must be non-negative")
        if self.clutter_settle_ang_vel_threshold < 0.0:
            raise ValueError("GOMP_CLUTTER_SETTLE_ANG_VEL must be non-negative")
        if self.clutter_settle_stable_frames < 1:
            raise ValueError("GOMP_CLUTTER_SETTLE_STABLE_FRAMES must be at least 1")
        if self.clutter_settle_max_time <= 0.0:
            raise ValueError("GOMP_CLUTTER_SETTLE_MAX_TIME must be positive")
        if self.clutter_drop_tolerance < 0.0:
            raise ValueError("GOMP_CLUTTER_DROP_TOLERANCE must be non-negative")
        if self.target_sample_max_attempts < 1:
            raise ValueError("GOMP_TARGET_SAMPLE_MAX_ATTEMPTS must be at least 1")

        num_envs = cfg.scene.num_envs
        buffer_device = cfg.sim.device
        self.clutter_settling = torch.zeros(
            num_envs,
            dtype=torch.bool,
            device=buffer_device,
        )
        self.clutter_stable_physics_frames = torch.zeros(
            num_envs,
            dtype=torch.long,
            device=buffer_device,
        )
        self.clutter_settle_physics_steps = torch.zeros(
            num_envs,
            dtype=torch.long,
            device=buffer_device,
        )
        self.clutter_resample_count = torch.zeros(
            num_envs,
            dtype=torch.long,
            device=buffer_device,
        )
        self.clutter_settle_max_physics_steps = max(
            1,
            int(round(self.clutter_settle_max_time / cfg.sim.dt)),
        )
        if self.clutter_settle_enabled:
            print(
                "[INFO] Clutter settling enabled: "
                f"linear<{self.clutter_settle_lin_vel_threshold:.3f} m/s, "
                f"angular<{self.clutter_settle_ang_vel_threshold:.3f} rad/s, "
                f"stable_frames={self.clutter_settle_stable_frames}, "
                f"timeout={self.clutter_settle_max_time:.2f}s, "
                f"drop_tolerance={self.clutter_drop_tolerance:.3f}m"
            )

    def _env_ids_tensor(self, env_ids) -> torch.Tensor:
        """Normalize reset environment indices to a device tensor."""
        if isinstance(env_ids, slice):
            return torch.arange(
                self.num_envs,
                device=self.device,
                dtype=torch.long,
            )[env_ids]
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def _mark_clutter_settling(self, env_ids: torch.Tensor):
        """Start a non-episode physics-settling phase for selected environments."""
        self.clutter_settling[env_ids] = True
        self.clutter_stable_physics_frames[env_ids] = 0
        self.clutter_settle_physics_steps[env_ids] = 0
        self.clutter_resample_count[env_ids] = 0
        self.episode_length_buf[env_ids] = 0

    def _finalize_clutter_settling(
        self,
        env_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Start the official episode from A's settled pose and create its target."""
        if env_ids.numel() == 0:
            return env_ids, env_ids

        primary_object: RigidObject = self.scene["object"]
        self.obj_init_position[env_ids] = (
            primary_object.data.root_pos_w[env_ids, :2]
            - self.scene.env_origins[env_ids, :2]
        )

        from lib.tasks.mdp.events import reset_object_target_state

        target_valid = reset_object_target_state(
            self,
            env_ids,
            random_init_xy=True,
            stable_align=True,
        )
        target_resample_env_ids = env_ids[~target_valid]
        env_ids = env_ids[target_valid]
        if target_resample_env_ids.numel() > 0:
            self._resample_unstable_clutter(target_resample_env_ids)
            if self.print_clutter_settling:
                print(
                    "[INFO] Resampled clutter after target-overlap rejection "
                    f"failed for {target_resample_env_ids.numel()} environment(s)."
                )
        if env_ids.numel() == 0:
            return env_ids, target_resample_env_ids

        # Use the settled poses as the episode baseline. This excludes motion
        # caused by the reset-time drop and stacking process from the policy's
        # clutter-disturbance score.
        for distractor_id, object_name in enumerate(self.distractor_object_names):
            distractor: RigidObject = self.scene[object_name]
            self.distractor_init_pos[env_ids, distractor_id] = (
                distractor.data.root_pos_w[env_ids] - self.scene.env_origins[env_ids]
            )
            self.distractor_init_quat[env_ids, distractor_id] = distractor.data.root_quat_w[env_ids]

        self.obj_manip_success_buffer[env_ids] = 0
        if hasattr(self, "obj_lift_success_buffer"):
            self.obj_lift_success_buffer[env_ids] = 0
        if hasattr(self, "sticky_mgr"):
            self.sticky_mgr.active_idx[env_ids] = 0
            self.sticky_mgr.prev_best_dist[env_ids] = 999.0

        # Remove all manager state accumulated while physics was settling.
        self.observation_manager.reset(env_ids)
        self.action_manager.reset(env_ids)
        self.reward_manager.reset(env_ids)
        self.termination_manager.reset(env_ids)
        self.episode_length_buf[env_ids] = 0
        self.clutter_settling[env_ids] = False
        self.clutter_stable_physics_frames[env_ids] = 0
        self.clutter_settle_physics_steps[env_ids] = 0
        return env_ids, target_resample_env_ids

    def _resample_unstable_clutter(self, env_ids: torch.Tensor):
        """Resample invalid or timed-out clutter without ending an episode."""
        if env_ids.numel() == 0:
            return
        reset_cfg = self.event_manager.get_term_cfg("reset_clutter_scene")
        reset_cfg.func(self, env_ids, **reset_cfg.params)
        self.clutter_stable_physics_frames[env_ids] = 0
        self.clutter_settle_physics_steps[env_ids] = 0
        self.clutter_resample_count[env_ids] += 1
        self.episode_length_buf[env_ids] = 0
        if self.print_clutter_settling:
            print(
                "[INFO] Resampled invalid or unsettled clutter for "
                f"{env_ids.numel()} environment(s)."
            )

    def _clutter_scene_status(
        self,
        env_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-environment scene validity and dropped-object status."""
        valid = torch.ones(len(env_ids), dtype=torch.bool, device=self.device)
        dropped = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        xy_min = self.obj_operate_range["min"] - 1.0e-3
        xy_max = self.obj_operate_range["max"] + 1.0e-3
        minimum_bottom_z = self.table_height - self.clutter_drop_tolerance

        for object_name in self.scene_object_names:
            object_asset: RigidObject = self.scene[object_name]
            root_position = (
                object_asset.data.root_pos_w[env_ids]
                - self.scene.env_origins[env_ids]
            )
            root_quat = object_asset.data.root_quat_w[env_ids]
            local_bbox = self.object_bboxes[object_name][env_ids]
            bbox_quat = root_quat.unsqueeze(1).expand(-1, local_bbox.shape[1], -1)
            rotated_bbox = math_utils.quat_apply(bbox_quat, local_bbox)
            object_bottom_z = (
                root_position[:, 2] + rotated_bbox[:, :, 2].min(dim=1).values
            )
            root_inside_xy = (
                (root_position[:, :2] >= xy_min)
                & (root_position[:, :2] <= xy_max)
            ).all(dim=1)
            object_dropped = object_bottom_z < minimum_bottom_z
            dropped |= object_dropped
            valid &= ~object_dropped & root_inside_xy

        return valid, dropped

    def _advance_clutter_settling(self, env_ids: torch.Tensor) -> bool:
        """Update stability counters after one policy-rate physics step."""
        if env_ids.numel() == 0:
            return False

        max_linear_speed = torch.zeros(
            len(env_ids),
            dtype=torch.float32,
            device=self.device,
        )
        max_angular_speed = torch.zeros_like(max_linear_speed)
        for object_name in self.scene_object_names:
            object_asset: RigidObject = self.scene[object_name]
            linear_speed = torch.linalg.vector_norm(
                object_asset.data.root_lin_vel_w[env_ids],
                dim=1,
            )
            angular_speed = torch.linalg.vector_norm(
                object_asset.data.root_ang_vel_w[env_ids],
                dim=1,
            )
            max_linear_speed = torch.maximum(max_linear_speed, linear_speed)
            max_angular_speed = torch.maximum(max_angular_speed, angular_speed)

        stable_now = (
            (max_linear_speed < self.clutter_settle_lin_vel_threshold)
            & (max_angular_speed < self.clutter_settle_ang_vel_threshold)
        )
        physics_frames = int(self.cfg.decimation)
        self.clutter_stable_physics_frames[env_ids] = torch.where(
            stable_now,
            self.clutter_stable_physics_frames[env_ids] + physics_frames,
            torch.zeros_like(self.clutter_stable_physics_frames[env_ids]),
        )
        self.clutter_settle_physics_steps[env_ids] += physics_frames

        stable_long_enough = (
            self.clutter_stable_physics_frames[env_ids]
            >= self.clutter_settle_stable_frames
        )
        scene_valid, dropped_object = self._clutter_scene_status(env_ids)
        settled_mask = stable_long_enough & scene_valid
        invalid_stable_mask = stable_long_enough & ~scene_valid & ~dropped_object
        settled_env_ids = env_ids[settled_mask]
        finalized_env_ids = settled_env_ids[:0]
        target_resample_env_ids = settled_env_ids[:0]
        if settled_env_ids.numel() > 0:
            finalized_env_ids, target_resample_env_ids = (
                self._finalize_clutter_settling(settled_env_ids)
            )

        timeout_mask = (
            dropped_object
            | invalid_stable_mask
            | (
                ~dropped_object
                & ~stable_long_enough
                & (
                    self.clutter_settle_physics_steps[env_ids]
                    >= self.clutter_settle_max_physics_steps
                )
            )
        )
        timeout_env_ids = env_ids[timeout_mask]
        if timeout_env_ids.numel() > 0:
            dropped_env_count = int(dropped_object[timeout_mask].sum().item())
            if dropped_env_count > 0 and self.print_clutter_settling:
                print(
                    "[INFO] Detected object(s) below the tabletop in "
                    f"{dropped_env_count} environment(s); resampling immediately."
                )
            self._resample_unstable_clutter(timeout_env_ids)
        if finalized_env_ids.numel() > 0:
            if self.print_clutter_settling:
                print(
                    "[INFO] Clutter settled and target generated for "
                    f"{finalized_env_ids.numel()} environment(s)."
                )

        return bool(
            finalized_env_ids.numel() > 0
            or target_resample_env_ids.numel() > 0
            or timeout_env_ids.numel() > 0
        )

    def _reset_idx(self, env_ids):
        """Reset assets, then defer target creation until clutter has settled."""
        super()._reset_idx(env_ids)
        env_ids = self._env_ids_tensor(env_ids)
        if self.clutter_settle_enabled:
            self._mark_clutter_settling(env_ids)
        else:
            self._finalize_clutter_settling(env_ids)

    def step(self, action: torch.Tensor):
        """Mask policy actions and episode accounting while clutter settles."""
        settling_before_step = self.clutter_settling.clone()
        if torch.any(settling_before_step):
            action = action.clone()
            action[settling_before_step] = 0.0

        observations, rewards, terminated, time_outs, extras = super().step(action)

        advance_env_ids = torch.nonzero(
            settling_before_step & self.clutter_settling,
            as_tuple=False,
        ).squeeze(-1)
        settling_state_changed = self._advance_clutter_settling(advance_env_ids)

        if torch.any(settling_before_step):
            rewards[settling_before_step] = 0.0
            terminated[settling_before_step] = False
            time_outs[settling_before_step] = False
            self.reward_buf[settling_before_step] = 0.0
            self.reset_buf[settling_before_step] = False
            self.reset_terminated[settling_before_step] = False
            self.reset_time_outs[settling_before_step] = False
            self.episode_length_buf[settling_before_step] = 0

        # Target generation or timeout resampling happened after the base class
        # computed observations, so refresh them before returning to the policy.
        if settling_state_changed:
            observations = self.observation_manager.compute(update_history=True)
            self.obs_buf = observations

        return observations, rewards, terminated, time_outs, extras

    def _object_bboxes_from_json(self, object_name: str) -> torch.Tensor:
        """Return one scaled local-space bounding box per environment."""
        asset_specs = self.object_asset_specs[object_name]
        object_bboxes = []
        for env_id in range(self.num_envs):
            asset_spec = asset_specs[env_id % len(asset_specs)]
            usd_path = os.path.realpath(asset_spec["usd_path"])
            if usd_path not in self.object_bbox_catalog:
                raise KeyError(
                    f"No bounding box for {usd_path!r} in {self.object_bbox_file}"
                )
            bbox_entry = self.object_bbox_catalog[usd_path]
            bbox = bbox_entry["bbox"]
            catalog_scale = bbox_entry.get("scale") or [1.0, 1.0, 1.0]
            asset_scale = asset_spec.get("scale") or [1.0, 1.0, 1.0]
            scale_ratio = [
                float(asset_scale[axis]) / float(catalog_scale[axis])
                for axis in range(3)
            ]
            minimum = [
                float(bbox["min"][axis]) * scale_ratio[axis]
                for axis in range(3)
            ]
            maximum = [
                float(bbox["max"][axis]) * scale_ratio[axis]
                for axis in range(3)
            ]
            object_bboxes.append(
                torch.tensor(
                    [
                        [minimum[0], minimum[1], minimum[2]],
                        [maximum[0], minimum[1], minimum[2]],
                        [maximum[0], maximum[1], minimum[2]],
                        [minimum[0], maximum[1], minimum[2]],
                        [minimum[0], minimum[1], maximum[2]],
                        [maximum[0], minimum[1], maximum[2]],
                        [maximum[0], maximum[1], maximum[2]],
                        [minimum[0], maximum[1], maximum[2]],
                    ],
                    dtype=torch.float32,
                    device=self.device,
                )
            )
        return torch.stack(object_bboxes, dim=0)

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
        marker_z = self.table_height + 0.004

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
            marker.CreateWidthsAttr([0.006])
            marker.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            marker.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(0.1, 1.0, 0.1)])

        print(
            "[INFO] Visualizing object operate range: "
            f"x=[{xy_min[0]:.3f}, {xy_max[0]:.3f}], y=[{xy_min[1]:.3f}, {xy_max[1]:.3f}]"
        )

    def _create_target_position_visualization(self):
        """Create non-physical RGB frames that track the target poses."""
        self._target_frame_ops = []
        env_origins = self.scene.env_origins.detach().cpu().tolist()
        num_target_frames = CONFIGURED_TARGET_YAW_COUNT if self.configured_target_quat is not None else 1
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

    def _load_local_mesh_from_stage(self, obj_prim_path: str) -> tuple[np.ndarray, np.ndarray]:
        """Load one spawned object's triangular mesh in the rigid-object local frame."""
        stage = self.scene.stage
        obj_prim = stage.GetPrimAtPath(obj_prim_path)
        if not obj_prim.IsValid():
            raise RuntimeError(f"Object prim does not exist: {obj_prim_path}")

        if obj_prim.GetTypeName() == "Mesh":
            mesh_prim = obj_prim
        else:
            mesh_prim = None
            prims_to_visit = list(obj_prim.GetChildren())
            while prims_to_visit:
                child = prims_to_visit.pop(0)
                if child.GetTypeName() == "Mesh":
                    mesh_prim = child
                    break
                prims_to_visit.extend(child.GetChildren())
            if mesh_prim is None:
                raise RuntimeError(f"No Mesh found under {obj_prim_path}")

        mesh = UsdGeom.Mesh(mesh_prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        face_vertex_indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        face_vertex_counts_attr = mesh.GetFaceVertexCountsAttr().Get()
        if face_vertex_counts_attr is None:
            if face_vertex_indices.size % 3 != 0:
                raise ValueError(
                    f"Mesh {mesh_prim.GetPath()} has non-triangular faces but no faceVertexCounts attribute."
                )
            faces = face_vertex_indices.reshape(-1, 3)
        else:
            face_vertex_counts = np.asarray(face_vertex_counts_attr, dtype=np.int64)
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

        if obj_prim.GetTypeName() == "Mesh":
            vertices_transformed = vertices
        else:
            vertices_h = np.concatenate([vertices, np.ones((vertices.shape[0], 1))], axis=1)
            xform_cache = UsdGeom.XformCache()
            transform_matrix = np.asarray(xform_cache.ComputeRelativeTransform(mesh_prim, obj_prim)[0])
            vertices_transformed = (transform_matrix @ vertices_h.T).T[:, :3]

        scale_attr = UsdGeom.Xformable(obj_prim).GetPrim().GetAttribute("xformOp:scale")
        scale_value = scale_attr.Get()
        if scale_value is not None:
            vertices_transformed = vertices_transformed * np.asarray(scale_value)[np.newaxis, :]

        return vertices_transformed, faces

    def _sample_scene_object_point_cloud(self, object_name: str) -> torch.Tensor:
        """Sample a local-space surface point cloud for every environment instance."""
        prim_name = "Object" if object_name == "object" else object_name.replace("object_", "Object_")
        asset_specs = self.object_asset_specs[object_name]
        sampled_point_cache: dict[tuple[str, tuple[float, ...]], torch.Tensor] = {}
        point_clouds = []
        for env_id in range(self.num_envs):
            asset_spec = asset_specs[env_id % len(asset_specs)]
            cache_key = (
                os.path.realpath(asset_spec["usd_path"]),
                tuple(float(value) for value in asset_spec["scale"]),
            )
            if cache_key not in sampled_point_cache:
                obj_prim_path = f"/World/envs/env_{env_id}/{prim_name}"
                vertices, faces = self._load_local_mesh_from_stage(obj_prim_path)
                tri_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                sampled_points, _ = trimesh.sample.sample_surface(tri_mesh, self.num_points)
                sampled_point_cache[cache_key] = torch.as_tensor(
                    sampled_points,
                    dtype=torch.float32,
                    device=self.device,
                )
            point_clouds.append(sampled_point_cache[cache_key])
        return torch.stack(point_clouds, dim=0)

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
            if obj_prim.GetTypeName() != "Mesh":
                mesh_prim = None
                for child in obj_prim.GetChildren():
                    if child.GetTypeName() == "Mesh":
                        mesh_prim = child
                        break
                    elif child.GetName() == "geometry":
                        for grandchild in child.GetChildren():
                            if grandchild.GetTypeName() == "Mesh":
                                mesh_prim = grandchild
                                break
                if mesh_prim is None:
                    raise RuntimeError(f"No Mesh found under {obj_prim_path}")
            else:
                mesh_prim = obj_prim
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
            if obj_prim.GetTypeName() != "Mesh":
                check = False
                for child in obj_prim.GetChildren():
                    if child.GetTypeName() == "Mesh":
                        xform = UsdGeom.Xformable(mesh_prim)
                        transform_matrix = xform.GetLocalTransformation()  # 4x4 Gf.Matrix4d
                        transform_matrix = np.array(transform_matrix)
                        vertices_h = np.concatenate([vertices, np.ones((vertices.shape[0], 1))], axis=1)
                        vertices_transformed = (transform_matrix @ vertices_h.T).T[:, :3]
                        check = True
                        break
                    elif child.GetName() == "geometry":
                        geom_xform = UsdGeom.Xformable(child)
                        mesh_xform = UsdGeom.Xformable(mesh_prim)
                        T_obj_geom = np.array(geom_xform.GetLocalTransformation())
                        T_geom_mesh = np.array(mesh_xform.GetLocalTransformation())
                        T_obj_mesh = T_obj_geom @ T_geom_mesh
                        vertices_h = np.concatenate([vertices, np.ones((vertices.shape[0], 1))], axis=1)
                        vertices_transformed = (T_obj_mesh @ vertices_h.T).T[:, :3]
                        check = True
                        break
                assert check, f"No Mesh found under {obj_prim_path}"
            else:
                vertices_transformed = vertices

            xform = UsdGeom.Xformable(obj_prim)
            scale_attr = xform.GetPrim().GetAttribute("xformOp:scale")
            sx, sy, sz = scale_attr.Get()
            scale = np.array([sx, sy, sz])
            vertices_transformed = vertices_transformed * scale[np.newaxis, :]

            verts_list.append(torch.tensor(vertices_transformed, dtype=torch.float32, device=self.device))
            faces_list.append(torch.tensor(faces, dtype=torch.int32, device=self.device))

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
        self.obj_verts_list = verts_list
        self.obj_faces_list = faces_list
        self.obj_verts_counts = [v.shape[0] if v is not None else 0 for v in verts_list]
        self.obj_faces_counts = [f.shape[0] if f is not None else 0 for f in faces_list]

        # Cache one local-space surface point cloud for every scene object.
        # Keep the legacy target-object tensor as an alias because grasp and
        # target-generation code still consumes ``obj_pcd_from_mesh``.
        self.object_pcd_from_mesh = {"object": self.obj_pcd_from_mesh}
        for object_name in self.distractor_object_names:
            self.object_pcd_from_mesh[object_name] = self._sample_scene_object_point_cloud(object_name)
        print(
            f"[INFO] Loaded local point clouds for {len(self.object_pcd_from_mesh)} scene object(s): "
            f"{tuple(self.object_pcd_from_mesh)}"
        )

        # Read the persisted local bounding boxes rather than inferring spacing
        # from fixed height offsets. Runtime random scale is applied here.
        self.object_init_states = {}
        self.object_bboxes = {}
        for object_name in self.scene_object_names:
            object_asset: RigidObject = self.scene[object_name]
            self.object_init_states[object_name] = object_asset.data.default_root_state.clone()
            self.object_bboxes[object_name] = self._object_bboxes_from_json(object_name)
        self.obj_init_states = self.object_init_states["object"]
        self.obj_bbox = self.object_bboxes["object"]
        print(
            f"[INFO] Loaded local bounding boxes for {len(self.scene_object_names)} scene object(s) "
            f"from {self.object_bbox_file}"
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
            num_yaw_targets = CONFIGURED_TARGET_YAW_COUNT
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
            # uniformly around the table/world Z axis.
            target_rotmat = yaw_rotmat.unsqueeze(0) @ base_rotmat.unsqueeze(1)  # (N, 20, 3, 3)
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
            # base pose expands into fixed, evenly spaced goals around the table Z axis.
            self.auto_grasp_targets = torch.cat([target_xyz, target_quat], dim=2)  # (N, 20, 7)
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
