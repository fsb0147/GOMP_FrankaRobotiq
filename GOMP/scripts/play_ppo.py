# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Script to play a checkpoint if an RL agent from RSL-RL."""
"""Launch Isaac Sim Simulator first."""

import argparse
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from isaaclab.app import AppLauncher

# local imports
import cli_args_ppo as cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--record_pointcloud_video", action="store_true",
                    help="Render the actual pre-action Teacher/Student point-cloud input at every control step.")
parser.add_argument("--record_pointcloud_video_dir", type=str, default=None)
parser.add_argument("--export_pointcloud_frames", action="store_true",
                    help="Export each pre-action point cloud as PLY + NPZ alongside the point-cloud video.")
parser.add_argument("--record_episode_joint_commands", action="store_true",
                    help="Record B601 joint targets per episode: Student at 60 Hz, Teacher at physics frequency.")
parser.add_argument("--record_episode_joint_commands_dir", type=str, default=None)
parser.add_argument("--record_episode_joint_positions", action="store_true",
                    help="Record actual B601 joint positions after each IK/physics step (80 Hz), before reset; includes t=0.")
parser.add_argument("--record_episode_joint_positions_dir", type=str, default=None)
parser.add_argument("--eval_episodes", type=int, default=50)
parser.add_argument("--eval_episode_length_s", type=float, default=None)
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--record_env_images",
    action="store_true",
    default=False,
    help="Record per-environment RGB frames as images.",
)
parser.add_argument(
    "--record_env_images_dir",
    type=str,
    default=None,
    help="Output directory for per-environment image dumps. Defaults to logs/.../env_images/play.",
)
parser.add_argument(
    "--record_env_images_sensor",
    type=str,
    default="camera",
    help="Scene sensor name to read RGB frames from when recording env images.",
)
parser.add_argument(
    "--record_env_videos",
    action="store_true",
    default=False,
    help="Record one independent MP4 for each environment until its evaluation episodes finish.",
)
parser.add_argument(
    "--record_env_results",
    action="store_true",
    default=False,
    help="Write per-environment success CSV without creating cameras or MP4 files.",
)
parser.add_argument(
    "--record_env_results_dir",
    type=str,
    default=None,
    help="Output directory for the per-environment success CSV when videos are disabled.",
)
parser.add_argument(
    "--record_env_videos_dir",
    type=str,
    default=None,
    help="Output directory for per-environment MP4 files. Defaults to logs/.../env_videos/play.",
)
parser.add_argument(
    "--record_env_videos_sensor",
    type=str,
    default="record_camera",
    help="Scene TiledCamera sensor name used for per-environment videos.",
)
parser.add_argument("--record_env_video_width", type=int, default=640, help="Per-environment video width.")
parser.add_argument("--record_env_video_height", type=int, default=480, help="Per-environment video height.")
parser.add_argument(
    "--record_env_video_fps",
    type=float,
    default=0.0,
    help="Per-environment video FPS. Values <= 0 use the environment control frequency.",
)
parser.add_argument(
    "--record_env_camera_eye",
    type=float,
    nargs=3,
    default=(1.8, 1.8, 1.4),
    metavar=("X", "Y", "Z"),
    help="Camera eye position relative to each environment origin.",
)
parser.add_argument(
    "--record_env_camera_target",
    type=float,
    nargs=3,
    default=(0.0, 0.47625, 0.25),
    metavar=("X", "Y", "Z"),
    help="Camera look-at target relative to each environment origin.",
)
parser.add_argument("--disable_fabric",
                    action="store_true",
                    default=False,
                    help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--agent",
                    type=str,
                    default="rsl_rl_cfg_entry_point",
                    help="Name of the RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--trajectory_file",
    type=str,
    default=None,
    help="JSON polyline used to move the object goal during inference without retraining.",
)
parser.add_argument(
    "--trajectory_log",
    type=str,
    default=None,
    help="Optional CSV path for actual object positions and moving trajectory targets.",
)
parser.add_argument(
    "--trajectory_timeout_s",
    type=float,
    default=90.0,
    help="Episode timeout used while following a trajectory.",
)
parser.add_argument(
    "--trajectory_episodes",
    type=int,
    default=10,
    help="Number of trajectory episodes to evaluate; a new route is generated after every reset.",
)
parser.add_argument(
    "--trajectory_seed",
    type=int,
    default=None,
    help="Override the random trajectory seed stored in the trajectory JSON.",
)
parser.add_argument(
    "--secondary_checkpoint",
    type=str,
    default=None,
    help="Optional right-arm 6-D checkpoint. With it, two independent policies control the 12-D dual-arm environment.",
)
parser.add_argument("--left_policy_center_y", type=float, default=0.0)
parser.add_argument("--right_policy_center_y", type=float, default=0.9525)
parser.add_argument(
    "--dual_handoff_y",
    type=float,
    default=0.47625,
    help="Object-local Y at which control changes from the left policy to the right policy.",
)
parser.add_argument(
    "--dual_handoff_direction",
    choices=("left_to_right", "right_to_left"),
    default="left_to_right",
    help="Direction of the one-way dual-policy handoff.",
)
parser.add_argument(
    "--handoff_return_steps",
    type=int,
    default=30,
    help="Control steps used to return the left arm smoothly to its initial joint pose after handoff.",
)
parser.add_argument(
    "--handoff_receiver_delay_steps",
    type=int,
    default=15,
    help="Control steps to wait after handoff before the receiving arm starts executing its policy.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
if args_cli.export_pointcloud_frames:
    args_cli.record_pointcloud_video = True
# always enable cameras to record video
if args_cli.video or args_cli.record_env_images or args_cli.record_env_videos:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
"""Rest everything follows."""

import gymnasium as gym
import atexit
import csv
import json
import numpy as np
import os
import time
import torch
from tensordict import TensorDict
from PIL import Image
from pxr import Gf, UsdGeom

os.environ.setdefault("NVDR_DEVICE", args_cli.nvdr_device)

from rsl_rl.runners import DistillationRunner  #, OnPolicyRunner
from scripts.on_policy_runner import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
import isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

from lib import tasks
from lib.tasks import mdp
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)


def _single_arm_observations(obs: TensorDict, arm_index: int) -> TensorDict:
    """Present one arm's proprioception under the keys expected by a 6-D checkpoint."""
    suffix = "" if arm_index == 0 else "_2"
    robot = obs["robot_state"]
    robot_view = TensorDict(
        {
            "joint_state": robot[f"joint_state{suffix}"],
            "ee_state": robot[f"ee_state{suffix}"],
            "last_action": robot[f"last_action{suffix}"],
        },
        batch_size=obs.batch_size,
        device=obs.device,
    )
    return TensorDict(
        {"robot_state": robot_view, "object_state": obs["object_state"]},
        batch_size=obs.batch_size,
        device=obs.device,
    )


class _SingleArmPolicyEnv:
    """Read-only runner view of one arm in a shared dual-arm environment."""

    def __init__(self, env, arm_index: int):
        self._env = env
        self.arm_index = arm_index
        self.num_envs = env.num_envs
        self.num_actions = 6
        self.device = env.device
        self.max_episode_length = env.max_episode_length

    def get_observations(self):
        return _single_arm_observations(self._env.get_observations(), self.arm_index)


def _policy_cfg_for_center(agent_cfg, center_y: float) -> dict:
    """Create one runner config with the fixed spatial normalization used during training."""
    cfg = agent_cfg.to_dict()
    fixed = cfg["policy"]["obs_norm_info"]["fix"]
    pcd_scale = fixed["object_pcd"][1]
    ee_scale = fixed["ee_state"][1]
    fixed["object_pcd"] = ((0.5, center_y, 0.15), pcd_scale)
    fixed["ee_state"] = ((0.5, center_y, 0.15, 0, 0, 0, 0, 0, 0), ee_scale)
    return cfg


def _advance_arm_return(
    env,
    arm_name: str,
    action_name: str,
    active: torch.Tensor,
    start_joint_pos: torch.Tensor,
    step_count: torch.Tensor,
    total_steps: int,
) -> None:
    """Advance a smooth joint-space return without adding another environment step."""
    env_ids = torch.nonzero(active, as_tuple=False).flatten()
    if env_ids.numel() == 0:
        return
    robot = env.unwrapped.scene[arm_name]
    step_count[env_ids] += 1
    alpha = (step_count[env_ids].to(robot.data.joint_pos.dtype) / float(total_steps)).clamp(0.0, 1.0)
    # Smoothstep has zero slope at both ends and avoids an abrupt initial/final joint jump.
    blend = alpha.square() * (3.0 - 2.0 * alpha)
    target_joint_pos = robot.data.default_joint_pos[env_ids]
    joint_pos = torch.lerp(start_joint_pos[env_ids], target_joint_pos, blend.unsqueeze(1))
    joint_vel = torch.zeros_like(joint_pos)
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    robot.set_joint_position_target(joint_pos, env_ids=env_ids)
    robot.set_joint_velocity_target(joint_vel, env_ids=env_ids)
    completed = step_count[env_ids] >= total_steps
    if torch.any(completed):
        completed_ids = env_ids[completed]
        env.unwrapped.action_manager.get_term(action_name).reset(completed_ids)
        active[completed_ids] = False
        print(
            f"[DUAL_HANDOFF] {arm_name} completed smooth return in {total_steps} steps for envs="
            f"{completed_ids.detach().cpu().tolist()}",
            flush=True,
        )


class _PolylineTrajectoryController:
    """Turn a fixed-goal policy into a per-episode polyline follower."""

    def __init__(self, env, trajectory_file: str, log_file: str | None = None, seed: int | None = None):
        self.env = env
        self.device = env.device
        self.dtype = env.obj_goal_state.dtype
        self.num_envs = env.num_envs
        self.step_count = 0

        trajectory_path = Path(trajectory_file).expanduser().resolve()
        with trajectory_path.open("r", encoding="utf-8") as stream:
            cfg = json.load(stream)
        if cfg.get("coordinate_frame", "environment_local") != "environment_local":
            raise ValueError("Trajectory coordinate_frame must be 'environment_local'.")

        bounds = cfg.get("green_box_bounds", {})
        self.x_bounds = tuple(float(value) for value in bounds.get("x", [0.2, 0.8]))
        self.y_bounds = tuple(float(value) for value in bounds.get("y", [0.3525, 0.6]))
        if len(self.x_bounds) != 2 or len(self.y_bounds) != 2:
            raise ValueError("green_box_bounds.x and .y must each contain [minimum, maximum].")

        template = torch.as_tensor(cfg["waypoints_xy"], device=self.device, dtype=self.dtype)
        self._validate_points(template)
        self.points = template.unsqueeze(0).repeat(self.num_envs, 1, 1)

        random_cfg = cfg.get("random_trajectory", {})
        self.randomize_each_episode = bool(random_cfg.get("enabled", False))
        self.random_waypoint_count = int(random_cfg.get("waypoint_count", template.shape[0]))
        self.random_start_xy = tuple(float(value) for value in random_cfg.get("start_xy", template[0].tolist()))
        self.random_goal_x_range = tuple(float(value) for value in random_cfg.get("goal_x_range", [0.66, 0.72]))
        self.random_y_range = tuple(float(value) for value in random_cfg.get("waypoint_y_range", [0.43, 0.55]))
        self.random_max_delta_y = float(random_cfg.get("max_delta_y_m", 0.04))
        self.random_shape = str(random_cfg.get("shape", "random_walk"))
        self.random_goal_y_range = tuple(
            float(value) for value in random_cfg.get("goal_y_range", self.random_y_range)
        )
        self.random_arc_amplitude_range = tuple(
            float(value) for value in random_cfg.get("arc_amplitude_range_m", [0.06, 0.08])
        )
        self.random_spiral_center = tuple(
            float(value) for value in random_cfg.get("spiral_center_xy", [0.5, 0.48])
        )
        self.random_spiral_radius_x_range = tuple(
            float(value) for value in random_cfg.get("spiral_radius_x_range_m", [0.2, 0.2])
        )
        self.random_spiral_radius_y_range = tuple(
            float(value) for value in random_cfg.get("spiral_radius_y_range_m", [0.08, 0.10])
        )
        self.random_spiral_turns_range = tuple(
            float(value) for value in random_cfg.get("spiral_turns_range", [1.25, 1.5])
        )
        self.projection_search_segments = max(2, int(random_cfg.get("projection_search_segments", 12)))
        if self.random_waypoint_count < 2:
            raise ValueError("random_trajectory.waypoint_count must be at least 2.")
        if self.randomize_each_episode and self.random_waypoint_count != template.shape[0]:
            self.points = torch.empty(
                (self.num_envs, self.random_waypoint_count, 2),
                device=self.device,
                dtype=self.dtype,
            )
        if (
            len(self.random_start_xy) != 2
            or len(self.random_goal_x_range) != 2
            or len(self.random_y_range) != 2
            or len(self.random_goal_y_range) != 2
            or len(self.random_arc_amplitude_range) != 2
            or len(self.random_spiral_center) != 2
            or len(self.random_spiral_radius_x_range) != 2
            or len(self.random_spiral_radius_y_range) != 2
            or len(self.random_spiral_turns_range) != 2
        ):
            raise ValueError("Random trajectory start and range settings must each contain two values.")
        if self.random_shape not in {"random_walk", "arc", "spiral"}:
            raise ValueError("random_trajectory.shape must be 'random_walk', 'arc', or 'spiral'.")
        if self.random_shape == "arc" and self.random_arc_amplitude_range[0] <= 0.0:
            raise ValueError("arc_amplitude_range_m must contain positive values.")
        if self.random_shape == "spiral" and (
            self.random_spiral_radius_x_range[0] <= 0.0
            or self.random_spiral_radius_y_range[0] <= 0.0
            or self.random_spiral_turns_range[0] <= 0.0
        ):
            raise ValueError("Spiral radii and turn counts must be positive.")
        configured_seed = int(random_cfg.get("seed", 123))
        self.random_seed = configured_seed if seed is None else seed
        self.rng = np.random.default_rng(self.random_seed)

        self.lookahead = float(cfg.get("lookahead_m", 0.07))
        self.max_path_error = float(cfg.get("max_path_error_m", 0.12))
        if self.lookahead <= 0.0:
            raise ValueError("lookahead_m must be positive.")

        self.progress = torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self.episode_index = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.log_path = Path(log_file).expanduser().resolve() if log_file else None
        self.log_rows: list[list[float | int]] = []
        self.route_history: list[dict] = []
        self._route_point_attrs = []
        env.trajectory_mode = True
        env.trajectory_final_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        all_env_ids = torch.arange(self.num_envs, device=self.device)
        if self.randomize_each_episode:
            self._randomize_routes(all_env_ids)
        else:
            self._refresh_geometry()
            self._record_routes(all_env_ids)
        if cfg.get("visualize_preset_route", True):
            self._create_preset_route_visualization(cfg)

        mode = "random per episode" if self.randomize_each_episode else "fixed"
        print(
            f"[TRAJECTORY] loaded {self.points.shape[1]}-waypoint {mode} routes from {trajectory_path}; "
            f"seed={self.random_seed}, lookahead={self.lookahead:.3f} m",
            flush=True,
        )

    def _validate_points(self, points: torch.Tensor):
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2:
            raise ValueError("Trajectory waypoints_xy must have shape [N, 2] with N >= 2.")
        if not torch.isfinite(points).all():
            raise ValueError("Trajectory waypoints_xy contains a non-finite value.")
        in_bounds = (
            (points[:, 0] >= self.x_bounds[0])
            & (points[:, 0] <= self.x_bounds[1])
            & (points[:, 1] >= self.y_bounds[0])
            & (points[:, 1] <= self.y_bounds[1])
        )
        if not torch.all(in_bounds):
            bad_ids = torch.nonzero(~in_bounds, as_tuple=False).flatten().tolist()
            raise ValueError(f"Trajectory waypoint(s) {bad_ids} are outside the green box.")

    def _refresh_geometry(self):
        # CuRobo SE(2) plans may contain consecutive waypoints with identical
        # XY but different yaw.  The current trajectory controller updates
        # only the XY target, so those orientation-only points would create a
        # zero-length segment.  Drop duplicate XY points while retaining the
        # complete positional path from the JSON file.
        if self.points.shape[1] > 1:
            xy_step = torch.linalg.vector_norm(self.points[0, 1:] - self.points[0, :-1], dim=1)
            keep = torch.cat(
                [torch.ones(1, dtype=torch.bool, device=self.device), xy_step > 1.0e-6], dim=0
            )
            self.points = self.points[:, keep]
        self.segments = self.points[:, 1:] - self.points[:, :-1]
        self.segment_lengths = torch.linalg.vector_norm(self.segments, dim=2)
        if torch.any(self.segment_lengths <= 1.0e-6):
            raise ValueError("Adjacent trajectory waypoints must be different.")
        self.segment_length_sq = self.segment_lengths.square()
        self.cumulative = torch.cat(
            [
                torch.zeros((self.num_envs, 1), device=self.device, dtype=self.dtype),
                self.segment_lengths.cumsum(dim=1),
            ],
            dim=1,
        )
        self.total_length = self.cumulative[:, -1]

    def _randomize_routes(self, env_ids: torch.Tensor):
        for env_id in env_ids.detach().cpu().tolist():
            if self.random_shape == "spiral":
                interpolation = np.linspace(0.0, 1.0, self.random_waypoint_count)
                radius_scale = 1.0 - interpolation
                radius_x = self.rng.uniform(*self.random_spiral_radius_x_range)
                radius_y = self.rng.uniform(*self.random_spiral_radius_y_range)
                turns = self.rng.uniform(*self.random_spiral_turns_range)
                direction = self.rng.choice((-1.0, 1.0))
                angles = np.pi + direction * 2.0 * np.pi * turns * interpolation
                xs = self.random_spiral_center[0] + radius_x * radius_scale * np.cos(angles)
                ys = self.random_spiral_center[1] + radius_y * radius_scale * np.sin(angles)
            elif self.random_shape == "arc":
                goal_x = self.rng.uniform(*self.random_goal_x_range)
                xs = np.linspace(self.random_start_xy[0], goal_x, self.random_waypoint_count)
                goal_y = self.rng.uniform(*self.random_goal_y_range)
                amplitude = self.rng.uniform(*self.random_arc_amplitude_range)
                direction = self.rng.choice((-1.0, 1.0))
                interpolation = np.linspace(0.0, 1.0, self.random_waypoint_count)
                baseline_y = self.random_start_xy[1] + (goal_y - self.random_start_xy[1]) * interpolation
                ys = baseline_y + direction * amplitude * np.sin(np.pi * interpolation)
                if np.any(ys < self.random_y_range[0]) or np.any(ys > self.random_y_range[1]):
                    raise ValueError(
                        "Generated arc exceeds waypoint_y_range; reduce arc_amplitude_range_m "
                        "or widen waypoint_y_range."
                    )
            else:
                goal_x = self.rng.uniform(*self.random_goal_x_range)
                xs = np.linspace(self.random_start_xy[0], goal_x, self.random_waypoint_count)
                ys = np.empty(self.random_waypoint_count, dtype=np.float32)
                ys[0] = self.random_start_xy[1]
                for waypoint_id in range(1, self.random_waypoint_count):
                    candidate = ys[waypoint_id - 1] + self.rng.uniform(
                        -self.random_max_delta_y, self.random_max_delta_y
                    )
                    ys[waypoint_id] = np.clip(candidate, *self.random_y_range)
            route = torch.as_tensor(np.column_stack((xs, ys)), device=self.device, dtype=self.dtype)
            self._validate_points(route)
            self.points[env_id] = route
        self._refresh_geometry()
        self._record_routes(env_ids)
        self._update_preset_route_visualization(env_ids)

    def _record_routes(self, env_ids: torch.Tensor):
        for env_id in env_ids.detach().cpu().tolist():
            route = self.points[env_id].detach().cpu().tolist()
            self.route_history.append({
                "episode": int(self.episode_index[env_id].item()) + 1,
                "env_id": env_id,
                "waypoints_xy": route,
                "length_m": float(self.total_length[env_id].item()),
            })
            print(
                f"[TRAJECTORY_ROUTE] env={env_id} episode={int(self.episode_index[env_id].item()) + 1} "
                f"shape={self.random_shape} points={len(route)} "
                f"start={route[0]} end={route[-1]} length={self.total_length[env_id].item():.3f}m",
                flush=True,
            )

    def _create_preset_route_visualization(self, cfg: dict):
        """Create the red route curves; their points are replaced after each reset."""
        color = cfg.get("route_color_rgb", [1.0, 0.0, 0.0])
        if len(color) != 3:
            raise ValueError("route_color_rgb must contain three values.")
        width = float(cfg.get("route_width_m", 0.012))
        self.route_height = self.env.table_height + float(cfg.get("route_height_offset_m", 0.035))
        if width <= 0.0:
            raise ValueError("route_width_m must be positive.")

        for env_id in range(self.num_envs):
            curve = UsdGeom.BasisCurves.Define(
                self.env.scene.stage,
                f"/Visuals/GOMPPresetTrajectory/env_{env_id}",
            )
            curve.CreateTypeAttr(UsdGeom.Tokens.linear)
            curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
            curve.CreateCurveVertexCountsAttr([self.points.shape[1]])
            self._route_point_attrs.append(curve.CreatePointsAttr())
            curve.CreateWidthsAttr([width])
            curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            curve.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(
                [Gf.Vec3f(float(color[0]), float(color[1]), float(color[2]))]
            )
        self._update_preset_route_visualization(torch.arange(self.num_envs, device=self.device))

        control_points = cfg.get("spline_control_points_xy")
        if control_points is not None:
            if not isinstance(control_points, list) or len(control_points) < 2:
                raise ValueError("spline_control_points_xy must contain at least two XY points.")
            control_points = [[float(xy[0]), float(xy[1])] for xy in control_points]
            control_color = cfg.get("control_point_color_rgb", [0.1, 0.8, 1.0])
            control_width = float(cfg.get("control_polygon_width_m", 0.005))
            point_size = float(cfg.get("control_point_size_m", 0.035))
            origins = self.env.scene.env_origins.detach().cpu().tolist()
            for env_id, origin in enumerate(origins):
                points = [
                    Gf.Vec3f(origin[0] + xy[0], origin[1] + xy[1], origin[2] + self.route_height + 0.005)
                    for xy in control_points
                ]
                polygon = UsdGeom.BasisCurves.Define(
                    self.env.scene.stage,
                    f"/Visuals/GOMPSplineControls/env_{env_id}/polygon",
                )
                polygon.CreateTypeAttr(UsdGeom.Tokens.linear)
                polygon.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
                polygon.CreateCurveVertexCountsAttr([len(points)])
                polygon.CreatePointsAttr(points)
                polygon.CreateWidthsAttr([control_width])
                polygon.SetWidthsInterpolation(UsdGeom.Tokens.constant)
                polygon.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(
                    [Gf.Vec3f(*[float(value) for value in control_color])]
                )
                markers = UsdGeom.Points.Define(
                    self.env.scene.stage,
                    f"/Visuals/GOMPSplineControls/env_{env_id}/points",
                )
                markers.CreatePointsAttr(points)
                markers.CreateWidthsAttr([point_size] * len(points))
                markers.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(
                    [Gf.Vec3f(*[float(value) for value in control_color])]
                )
            print(
                f"[TRAJECTORY] visualizing {len(control_points)} spline control points "
                f"and their control polygon in RGB={tuple(control_color)}",
                flush=True,
            )
        print(
            f"[TRAJECTORY] visualizing per-episode preset route in RGB={tuple(color)} "
            f"with width={width:.3f} m",
            flush=True,
        )

    def _update_preset_route_visualization(self, env_ids: torch.Tensor):
        if not self._route_point_attrs:
            return
        origins = self.env.scene.env_origins[env_ids].detach().cpu().tolist()
        routes = self.points[env_ids].detach().cpu().tolist()
        for env_id, origin, route in zip(env_ids.detach().cpu().tolist(), origins, routes):
            points = [
                Gf.Vec3f(origin[0] + xy[0], origin[1] + xy[1], origin[2] + self.route_height)
                for xy in route
            ]
            self._route_point_attrs[env_id].Set(points)

    def reset(self, env_ids: torch.Tensor):
        self.progress[env_ids] = 0.0
        self.env.trajectory_final_active[env_ids] = False
        self.episode_index[env_ids] += 1
        if self.randomize_each_episode:
            self._randomize_routes(env_ids)
        else:
            self._record_routes(env_ids)

    def update_target_and_observation(self, obs):
        object_pos = self.env.scene["object"].data.root_pos_w - self.env.scene.env_origins
        object_xy = object_pos[:, :2]
        env_ids = torch.arange(self.num_envs, device=self.device)

        relative = object_xy[:, None, :] - self.points[:, :-1, :]
        ratios = (relative * self.segments).sum(dim=-1) / self.segment_length_sq
        ratios = ratios.clamp(0.0, 1.0)
        projections = self.points[:, :-1, :] + ratios[:, :, None] * self.segments
        distance_sq = (object_xy[:, None, :] - projections).square().sum(dim=-1)
        current_segment = torch.searchsorted(
            self.cumulative[:, 1:].contiguous(), self.progress.unsqueeze(1), right=False
        ).squeeze(1)
        segment_ids = torch.arange(self.segments.shape[1], device=self.device).unsqueeze(0)
        local_segments = (
            (segment_ids >= (current_segment - 2).unsqueeze(1))
            & (segment_ids <= (current_segment + self.projection_search_segments).unsqueeze(1))
        )
        distance_sq = torch.where(local_segments, distance_sq, torch.full_like(distance_sq, float("inf")))
        nearest_segment = distance_sq.argmin(dim=1)
        projected_progress = (
            self.cumulative[env_ids, nearest_segment]
            + ratios[env_ids, nearest_segment] * self.segment_lengths[env_ids, nearest_segment]
        )
        self.progress = torch.maximum(self.progress, projected_progress)

        target_progress = torch.minimum(self.progress + self.lookahead, self.total_length)
        target_segment = torch.searchsorted(
            self.cumulative[:, 1:].contiguous(), target_progress.unsqueeze(1), right=False
        ).squeeze(1)
        target_segment = target_segment.clamp_max(self.segments.shape[1] - 1)
        target_ratio = (
            (target_progress - self.cumulative[env_ids, target_segment])
            / self.segment_lengths[env_ids, target_segment]
        ).clamp(0.0, 1.0)
        target_xy = (
            self.points[env_ids, target_segment]
            + target_ratio[:, None] * self.segments[env_ids, target_segment]
        )

        final_active = target_progress >= self.total_length - 1.0e-6
        self.env.trajectory_final_active.copy_(final_active)
        self.env.obj_goal_state[:, :2].copy_(target_xy)
        try:
            obs["object_state"]["object_init_position"].copy_(target_xy - object_xy)
        except (KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError(
                "Cannot update policy observation 'object_state/object_init_position' for trajectory mode."
            ) from exc

        if getattr(self.env, "visualize_target_position", False) and self.step_count % 10 == 0:
            self.env._update_target_position_visualization(env_ids)

        cross_track_error = distance_sq[env_ids, nearest_segment].sqrt()
        if self.step_count % 50 == 0:
            print(
                f"[TRAJECTORY] step={self.step_count} episode={self.episode_index[0].item() + 1} "
                f"object=({object_xy[0, 0].item():.3f},{object_xy[0, 1].item():.3f}) "
                f"target=({target_xy[0, 0].item():.3f},{target_xy[0, 1].item():.3f}) "
                f"progress={(self.progress[0] / self.total_length[0]).item() * 100.0:.1f}% "
                f"path_error={cross_track_error[0].item():.3f} m",
                flush=True,
            )
        for env_id in range(self.num_envs):
            self.log_rows.append([
                self.step_count,
                int(self.episode_index[env_id].item()) + 1,
                env_id,
                float(object_xy[env_id, 0].item()),
                float(object_xy[env_id, 1].item()),
                float(target_xy[env_id, 0].item()),
                float(target_xy[env_id, 1].item()),
                float(self.progress[env_id].item()),
                float((self.progress[env_id] / self.total_length[env_id]).item()),
                float(cross_track_error[env_id].item()),
                int(final_active[env_id].item()),
                int(cross_track_error[env_id].item() > self.max_path_error),
            ])
        self.step_count += 1

    def write_log(self):
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "step", "episode", "env_id", "object_x", "object_y", "target_x", "target_y",
                "progress_m", "progress_ratio", "cross_track_error_m", "final_target_active",
                "outside_path_tolerance",
            ])
            writer.writerows(self.log_rows)
        routes_path = self.log_path.with_suffix(".routes.json")
        with routes_path.open("w", encoding="utf-8") as stream:
            json.dump(
                {"random_seed": self.random_seed, "routes": self.route_history},
                stream,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[TRAJECTORY] wrote trajectory log: {self.log_path}", flush=True)
        print(f"[TRAJECTORY] wrote generated routes: {routes_path}", flush=True)


def _as_hwc_uint8(frame) -> np.ndarray:
    """Convert a render output frame to HWC uint8 RGB image."""
    if isinstance(frame, torch.Tensor):
        frame = frame.detach().cpu().numpy()
    frame = np.asarray(frame)
    if frame.ndim == 3 and frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
        frame = np.transpose(frame, (1, 2, 0))
    if frame.ndim != 3:
        raise ValueError(f"Expected 3D frame, got shape {frame.shape}")
    if frame.shape[-1] == 1:
        frame = np.repeat(frame, 3, axis=-1)
    elif frame.shape[-1] >= 4:
        frame = frame[..., :3]

    if frame.dtype != np.uint8:
        frame = np.nan_to_num(frame)
        if np.issubdtype(frame.dtype, np.floating):
            frame_min = float(np.min(frame))
            frame_max = float(np.max(frame))
            if frame_min >= 0.0 and frame_max <= 1.0 + 1e-6:
                frame = frame * 255.0
        frame = np.clip(frame, 0.0, 255.0).astype(np.uint8)
    return frame


def _extract_env_frames(render_output, num_envs: int) -> list[np.ndarray]:
    """Extract per-env frames from various render output formats."""
    if render_output is None:
        return []

    if isinstance(render_output, (list, tuple)):
        frames = []
        for frame in render_output:
            try:
                frames.append(_as_hwc_uint8(frame))
            except ValueError:
                continue
        return frames

    if isinstance(render_output, torch.Tensor):
        render_output = render_output.detach().cpu().numpy()
    arr = np.asarray(render_output)

    if arr.ndim == 4 and arr.shape[0] == num_envs:
        return [_as_hwc_uint8(arr[i]) for i in range(num_envs)]
    if arr.ndim == 4 and arr.shape[1] == num_envs and arr.shape[0] in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 3, 0))
        return [_as_hwc_uint8(arr[i]) for i in range(num_envs)]
    if arr.ndim == 3:
        return [_as_hwc_uint8(arr)]
    return []


def _save_image(frame: np.ndarray, output_path: Path):
    Image.fromarray(frame, mode="RGB").save(output_path, format="JPEG")


def _extract_sensor_rgb_frames(env_unwrapped, sensor_name: str, num_envs: int) -> list[np.ndarray]:
    """Extract per-env RGB frames from a scene camera sensor."""
    scene = getattr(env_unwrapped, "scene", None)
    sensors = getattr(scene, "sensors", None) if scene is not None else None
    if sensors is None or sensor_name not in sensors:
        return []
    sensor = sensors[sensor_name]
    sensor_output = getattr(getattr(sensor, "data", None), "output", None)
    if sensor_output is None:
        return []
    rgb = sensor_output.get("rgb")
    if rgb is None:
        return []
    return _extract_env_frames(rgb, num_envs)


def _object_ids_for_envs(object_file: str | None, num_envs: int) -> list[str]:
    """Resolve the fixed, sequential MultiAssetSpawner object id for each environment."""
    if not object_file:
        return [str(env_id) for env_id in range(num_envs)]
    object_path = Path(object_file)
    if not object_path.is_absolute():
        object_path = Path.cwd() / object_path
    with object_path.open("r", encoding="utf-8") as stream:
        entries = json.load(stream)
    if not entries:
        raise ValueError(f"Object dataset is empty: {object_path}")
    return [str(entries[env_id % len(entries)].get("id", env_id % len(entries))) for env_id in range(num_envs)]


class _PerEnvVideoRecorder:
    """Stream RGB frames from a batched camera into one MP4 per environment."""

    def __init__(self, output_dir: Path, object_ids: list[str], fps: float):
        import cv2

        self._cv2 = cv2
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.object_ids = object_ids
        self.fps = fps
        self._writers = [None] * len(object_ids)
        self.frame_counts = [0] * len(object_ids)
        self.paths = [
            self.output_dir / f"object_{object_id}_env_{env_id:02d}.mp4"
            for env_id, object_id in enumerate(object_ids)
        ]

    def write(self, frames: list[np.ndarray], active_envs: np.ndarray):
        if len(frames) != len(self.object_ids):
            raise RuntimeError(
                f"Per-environment camera returned {len(frames)} frames; expected {len(self.object_ids)}."
            )
        for env_id, frame in enumerate(frames):
            if not bool(active_envs[env_id]):
                continue
            frame = _as_hwc_uint8(frame)
            height, width = frame.shape[:2]
            writer = self._writers[env_id]
            if writer is None:
                writer = self._cv2.VideoWriter(
                    str(self.paths[env_id]),
                    self._cv2.VideoWriter_fourcc(*"mp4v"),
                    self.fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open MP4 writer: {self.paths[env_id]}")
                self._writers[env_id] = writer
            writer.write(np.ascontiguousarray(frame[..., ::-1]))
            self.frame_counts[env_id] += 1

    def close(self):
        for writer in self._writers:
            if writer is not None:
                writer.release()


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # Dedicated object-8 inference can keep the reset XY fixed while leaving
    # reset_object_target_state.random_init_xy enabled, so each episode still
    # gets a fresh target sampled from the configured operating/green box.
    if os.environ.get("GOMP_FIXED_OBJECT_INIT_XY", "0") == "1":
        init_term = env_cfg.events.reset_object_init_pose
        pose_range = dict(init_term.params["pose_range"])
        pose_range["x"] = (0.0, 0.0)
        pose_range["y"] = (0.0, 0.0)
        init_term.params["pose_range"] = pose_range
        xy_min, xy_max = env_cfg.obj_operate_range
        init_x = float(env_cfg.obj_begin_x)
        init_y = float(os.environ.get("GOMP_OBJECT_BEGIN_Y", env_cfg.obj_begin_y))
        print(
            "[FIXED_OBJECT_INIT] XY offsets disabled; "
            f"initial_xy=({init_x:.4f},{init_y:.4f}), "
            f"target_xy_bounds=x[{float(xy_min[0]):.4f},{float(xy_max[0]):.4f}] "
            f"y[{float(xy_min[1]):.4f},{float(xy_max[1]):.4f}]",
            flush=True,
        )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.eval_episodes <= 0:
        raise ValueError("--eval_episodes must be positive")
    if args_cli.eval_episode_length_s is not None:
        if not math.isfinite(args_cli.eval_episode_length_s) or args_cli.eval_episode_length_s <= 0:
            raise ValueError("--eval_episode_length_s must be finite and positive")
        env_cfg.episode_length_s = args_cli.eval_episode_length_s
    if args_cli.trajectory_file:
        if args_cli.trajectory_timeout_s <= 0.0:
            raise ValueError("--trajectory_timeout_s must be positive.")
        if args_cli.trajectory_episodes <= 0:
            raise ValueError("--trajectory_episodes must be positive.")
        env_cfg.episode_length_s = args_cli.trajectory_timeout_s
        pose_range = dict(env_cfg.events.reset_object_init_pose.params["pose_range"])
        pose_range["x"] = (0.0, 0.0)
        pose_range["y"] = (0.0, 0.0)
        env_cfg.events.reset_object_init_pose.params["pose_range"] = pose_range
    if args_cli.handoff_return_steps <= 0:
        raise ValueError("--handoff_return_steps must be positive.")
    if args_cli.handoff_receiver_delay_steps < 0:
        raise ValueError("--handoff_receiver_delay_steps must be non-negative.")

    if args_cli.record_env_videos:
        if args_cli.record_env_video_width <= 0 or args_cli.record_env_video_height <= 0:
            raise ValueError("Per-environment video width and height must be positive.")
        if not (getattr(env_cfg, "debug", False) or getattr(env_cfg, "use_dumped_grasp", False)):
            raise ValueError(
                "Per-environment object/video mapping requires fixed MultiAssetSpawner ordering. "
                "Enable use_dumped_grasp or debug so random_choice=False."
            )
        sensor_name = args_cli.record_env_videos_sensor
        if getattr(env_cfg.scene, sensor_name, None) is not None:
            raise ValueError(f"Scene entity '{sensor_name}' already exists; choose another video sensor name.")
        setattr(
            env_cfg.scene,
            sensor_name,
            TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/RecordCamera",
                update_period=0.0,
                height=args_cli.record_env_video_height,
                width=args_cli.record_env_video_width,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=24.0,
                    focus_distance=400.0,
                    horizontal_aperture=20.955,
                    clipping_range=(0.1, 20.0),
                ),
                offset=TiledCameraCfg.OffsetCfg(
                    pos=(0.0, 0.0, 0.0),
                    rot=(1.0, 0.0, 0.0, 0.0),
                    convention="world",
                ),
            ),
        )

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # env_cfg.curriculum = None  # disable curriculum during evaluation

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[PLAY] action layout validated: total={env.num_actions}")
    if args_cli.secondary_checkpoint and env.num_actions != 12:
        raise RuntimeError(
            f"Dual-policy inference requires a 12-D environment, but the environment exposes {env.num_actions}."
        )

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # Load either one native policy or two independent 6-D policies sharing a
    # single 12-D physics environment.
    right_runner = None
    right_policy = None
    if args_cli.secondary_checkpoint:
        if agent_cfg.class_name != "OnPolicyRunner":
            raise ValueError("Dual-policy trajectory inference currently supports OnPolicyRunner checkpoints only.")
        left_env_view = _SingleArmPolicyEnv(env, arm_index=0)
        right_env_view = _SingleArmPolicyEnv(env, arm_index=1)
        runner = OnPolicyRunner(
            left_env_view,
            _policy_cfg_for_center(agent_cfg, args_cli.left_policy_center_y),
            log_dir=None,
            device=agent_cfg.device,
        )
        runner.load(resume_path)
        right_resume_path = retrieve_file_path(args_cli.secondary_checkpoint)
        right_runner = OnPolicyRunner(
            right_env_view,
            _policy_cfg_for_center(agent_cfg, args_cli.right_policy_center_y),
            log_dir=None,
            device=agent_cfg.device,
        )
        right_runner.load(right_resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        right_policy = right_runner.get_inference_policy(device=env.unwrapped.device)
        print(
            "[DUAL_POLICY] loaded independent policies: "
            f"left={resume_path}, right={right_resume_path}, handoff_y={args_cli.dual_handoff_y:.5f}",
            flush=True,
        )
    elif agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    if not args_cli.secondary_checkpoint:
        runner.load(resume_path)
        # obtain the trained policy for inference
        policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # Distillation student policies can be recurrent. During play/eval we must reset hidden states
    # on done envs, otherwise hidden states leak across episodes and degrade performance.
    should_reset_hidden_state = (agent_cfg.class_name == "DistillationRunner" and hasattr(policy_nn, "reset") and
                                 bool(getattr(policy_nn, "is_recurrent", False)))

    dt = env.unwrapped.step_dt
    record_env_videos = args_cli.record_env_videos
    record_env_results = (args_cli.record_env_results or record_env_videos or args_cli.record_pointcloud_video
                          or args_cli.record_episode_joint_commands or args_cli.record_episode_joint_positions)
    env_video_recorder = None
    record_object_ids = None
    result_output_dir = None
    if record_env_results:
        object_file = os.environ.get("GOMP_OBJECT_FILE", getattr(env_cfg, "object_file", None))
        record_object_ids = _object_ids_for_envs(object_file, env.num_envs)
        result_output_dir = Path(args_cli.record_env_results_dir) if args_cli.record_env_results_dir else (
            Path(args_cli.record_env_videos_dir) if args_cli.record_env_videos_dir else Path(log_dir) / "env_results" / "play"
        )
    if record_env_videos:
        video_root = Path(args_cli.record_env_videos_dir) if args_cli.record_env_videos_dir else (
            Path(log_dir) / "env_videos" / "play")
        video_fps = args_cli.record_env_video_fps if args_cli.record_env_video_fps > 0 else 1.0 / dt
        env_video_recorder = _PerEnvVideoRecorder(video_root, record_object_ids, video_fps)
        atexit.register(env_video_recorder.close)
        print(f"[INFO] Recording per-environment MP4 files to: {video_root}")
        print(f"[INFO] Per-environment video FPS: {video_fps:.3f}")
        for env_id, object_id in enumerate(record_object_ids):
            print(f"[ENV_OBJECT_MAP] env={env_id} object_id={object_id}")
    elif record_env_results:
        print(f"[INFO] Recording per-environment success CSV only to: {result_output_dir}")

    pointcloud_recorder = None
    pointcloud_is_student = agent_cfg.class_name == "DistillationRunner"
    if args_cli.record_pointcloud_video:
        if right_policy is not None:
            raise ValueError("Point-cloud input recording currently requires one policy")
        from scripts.pointcloud_video import PointCloudVideoRecorder
        pointcloud_recorder = PointCloudVideoRecorder(
            args_cli.record_pointcloud_video_dir or result_output_dir / "pointcloud_videos",
            record_object_ids,
            args_cli.record_env_video_fps if args_cli.record_env_video_fps > 0 else 1.0 / dt,
            args_cli.record_env_video_width, args_cli.record_env_video_height,
            policy_kind="Student" if pointcloud_is_student else "Teacher",
            export_frames=args_cli.export_pointcloud_frames, control_dt=dt,
        )
        atexit.register(pointcloud_recorder.close)

    joint_command_recorder = None
    if args_cli.record_episode_joint_commands:
        if right_policy is not None:
            raise ValueError("Episode joint-command recording currently supports a single B601 arm")
        from scripts.episode_joint_commands import EpisodeJointCommandRecorder
        joint_command_recorder = EpisodeJointCommandRecorder(
            args_cli.record_episode_joint_commands_dir or result_output_dir / "joint_commands",
            env.unwrapped.scene["robot"], env.unwrapped.action_manager, record_object_ids,
            env.unwrapped.physics_dt,
            sample_rate_hz=60.0 if pointcloud_is_student else None,
        )
        atexit.register(joint_command_recorder.close)
        print(f"[INFO] Recording per-episode joint command CSVs: {joint_command_recorder.root}")

    joint_position_recorder = None
    if args_cli.record_episode_joint_positions:
        if right_policy is not None:
            raise ValueError("Actual joint recording currently supports a single B601 arm")
        from scripts.episode_joint_positions import EpisodeJointPositionRecorder
        joint_position_recorder = EpisodeJointPositionRecorder(
            args_cli.record_episode_joint_positions_dir or result_output_dir / "joint_positions",
            env.unwrapped.scene["robot"], env.unwrapped.scene, record_object_ids,
            env.unwrapped.physics_dt, env.unwrapped.cfg.decimation,
        )
        atexit.register(joint_position_recorder.close)
        print(f"[INFO] Recording actual joint positions every {env.unwrapped.physics_dt:.4f}s "
              f"({1.0 / env.unwrapped.physics_dt:.1f} Hz), after each IK/physics step: {joint_position_recorder.root}")

    record_env_images = args_cli.record_env_images
    frame_idx_per_env = None
    env_image_dirs = None
    record_sensor_name = args_cli.record_env_images_sensor
    if record_env_images:
        image_root = Path(args_cli.record_env_images_dir) if args_cli.record_env_images_dir else (
            Path(log_dir) / "env_images" / "play")
        image_root.mkdir(parents=True, exist_ok=True)
        env_image_dirs = []
        for env_id in range(env.num_envs):
            env_dir = image_root / f"env{env_id}"
            env_dir.mkdir(parents=True, exist_ok=True)
            env_image_dirs.append(env_dir)
        frame_idx_per_env = [0 for _ in range(env.num_envs)]
        print(f"[INFO] Recording per-env images to: {image_root}")

    # reset environment once before play. Without this, assets stay at their spawn defaults
    # instead of the task-specific reset state computed after loading object geometry.
    obs, _ = env.reset()
    trajectory_controller = None
    if args_cli.trajectory_file:
        trajectory_controller = _PolylineTrajectoryController(
            env.unwrapped,
            args_cli.trajectory_file,
            args_cli.trajectory_log,
            args_cli.trajectory_seed,
        )
    if should_reset_hidden_state:
        policy_nn.reset()
    if record_env_videos:
        record_camera = env.unwrapped.scene[args_cli.record_env_videos_sensor]
        env_origins = env.unwrapped.scene.env_origins
        eye_offset = torch.tensor(args_cli.record_env_camera_eye, device=env_origins.device, dtype=env_origins.dtype)
        target_offset = torch.tensor(
            args_cli.record_env_camera_target, device=env_origins.device, dtype=env_origins.dtype
        )
        record_camera.set_world_poses_from_view(env_origins + eye_offset, env_origins + target_offset)
        record_camera.reset()

    timestep = 0
    debug_actions = os.environ.get("GOMP_DEBUG_ACTIONS", "0") == "1"
    debug_contacts = os.environ.get("GOMP_DEBUG_CONTACTS", "0") == "1"
    debug_every = max(1, int(os.environ.get("GOMP_DEBUG_EVERY", "100")))
    max_play_steps = max(0, int(os.environ.get("GOMP_PLAY_MAX_STEPS", "0")))
    exit_after_video = os.environ.get("GOMP_EXIT_AFTER_VIDEO", "1").strip().lower() not in {
        "0", "false", "no", "off"
    }
    print_episode_results = os.environ.get("GOMP_PRINT_EPISODE_RESULTS", "1") == "1"
    test_time = args_cli.trajectory_episodes if trajectory_controller is not None else args_cli.eval_episodes
    if args_cli.video and not exit_after_video:
        print(
            f"[BIMANUAL_PLAY] recording the first {args_cli.video_length} steps, "
            f"then continuing evaluation until all environments finish {test_time} episodes",
            flush=True,
        )
    debug_step = 0
    debug_initial_joint_pos = None
    sucess_buffer = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    total_buffer = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    success_time_buffer = torch.zeros((env.num_envs, test_time), dtype=torch.float32, device=env.device)
    episode_step_buffer = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    final_d_buffer = torch.zeros((env.num_envs, test_time), dtype=torch.float32, device=env.device)
    delta_d_buffer = torch.zeros((env.num_envs, test_time), dtype=torch.float32, device=env.device)
    episode_start_d_buffer = mdp.get_grasp_implicit_dist(env.unwrapped, planar=True, ignore_translation=True)
    reverse_handoff = args_cli.dual_handoff_direction == "right_to_left"
    right_arm_active = torch.full(
        (env.num_envs,), reverse_handoff, dtype=torch.bool, device=env.device
    )
    handoff_done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return_arm_name = "robot_2" if reverse_handoff else "robot"
    return_action_name = "arm_action_2" if reverse_handoff else "arm_action"
    return_robot = env.unwrapped.scene[return_arm_name]
    arm_return_active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    arm_return_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    arm_return_start = torch.zeros_like(return_robot.data.joint_pos)
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            if trajectory_controller is not None:
                trajectory_controller.update_target_and_observation(obs)
            # Agent stepping. In dual-policy mode each checkpoint remains a
            # normal 6-D single-arm policy; only the environment-facing tensor
            # is composed into [left 6-D, right 6-D].
            if pointcloud_recorder is not None:
                # Clone before inference: preserve the exact pre-action sensor
                # tensor even if an observation normalizer mutates its input.
                if pointcloud_is_student:
                    pointcloud_input = obs["sensor"]["object_partial_cloud"].clone()
                    pointcloud_target_xy = None
                else:
                    pointcloud_input = obs["object_state"]["object_pcd"].clone()
                    pointcloud_target_xy = env.unwrapped.obj_goal_state[:, :2].clone()
            if right_policy is not None:
                left_actions = policy(_single_arm_observations(obs, arm_index=0))
                right_actions = right_policy(_single_arm_observations(obs, arm_index=1))
                if isinstance(left_actions, tuple):
                    left_actions = left_actions[0]
                if isinstance(right_actions, tuple):
                    right_actions = right_actions[0]
                object_y = (
                    env.unwrapped.scene["object"].data.root_pos_w[:, 1]
                    - env.unwrapped.scene.env_origins[:, 1]
                )
                crossing = (
                    object_y <= args_cli.dual_handoff_y
                    if reverse_handoff
                    else object_y >= args_cli.dual_handoff_y
                )
                newly_handed_off = (~handoff_done) & crossing
                if torch.any(newly_handed_off):
                    handoff_env_ids = torch.nonzero(newly_handed_off, as_tuple=False).flatten()
                    arm_return_start[handoff_env_ids] = return_robot.data.joint_pos[handoff_env_ids]
                    arm_return_step[handoff_env_ids] = 0
                    arm_return_active[handoff_env_ids] = True
                    right_arm_active[handoff_env_ids] = not reverse_handoff
                    handoff_done[handoff_env_ids] = True
                    print(
                        f"[DUAL_HANDOFF] {'left' if reverse_handoff else 'right'} arm took control; "
                        f"{'right' if reverse_handoff else 'left'} arm starting smooth return "
                        f"over {args_cli.handoff_return_steps} steps; receiving arm starts at "
                        f"step {args_cli.handoff_receiver_delay_steps} for envs="
                        f"{handoff_env_ids.detach().cpu().tolist()}",
                        flush=True,
                    )
                # Handoff is latched for the rest of the episode. Object motion
                # near the boundary therefore cannot switch control back and forth.
                # Before handoff, the original arm acts immediately. After handoff,
                # hold the receiving policy still until the configured delay has
                # elapsed while the original arm performs its smooth return.
                receiver_ready = (~handoff_done) | (
                    (arm_return_step + 1) >= args_cli.handoff_receiver_delay_steps
                )
                right_active = right_arm_active & receiver_ready
                left_active = (~right_arm_active) & receiver_ready
                left_actions = left_actions * left_active.unsqueeze(1)
                right_actions = right_actions * right_active.unsqueeze(1)
                actions = torch.cat((left_actions, right_actions), dim=-1)
                _advance_arm_return(
                    env,
                    return_arm_name,
                    return_action_name,
                    arm_return_active,
                    arm_return_start,
                    arm_return_step,
                    args_cli.handoff_return_steps,
                )
                if debug_step % debug_every == 0:
                    print(
                        "[DUAL_HANDOFF] "
                        f"step={debug_step} object_y={object_y[0].item():.4f} "
                        f"active={'right' if right_active[0].item() else 'left'}",
                        flush=True,
                    )
            else:
                actions = policy(obs)
                if isinstance(actions, tuple):
                    actions = actions[0]
            if pointcloud_recorder is not None:
                pointcloud_recorder.write(
                    pointcloud_input, actions, total_buffer, episode_step_buffer,
                    (total_buffer < test_time).detach().cpu().numpy(),
                    target_xy=pointcloud_target_xy,
                )
            if actions.shape[-1] != env.num_actions:
                raise RuntimeError(
                    f"Inference policy produced {actions.shape[-1]} actions; expected {env.num_actions}"
                )
            if debug_actions and debug_step % debug_every == 0:
                robot = env.unwrapped.scene["robot"]
                joint_pos = robot.data.joint_pos.detach()
                if debug_initial_joint_pos is None:
                    debug_initial_joint_pos = joint_pos.clone()
                joint_delta = (joint_pos - debug_initial_joint_pos).abs().max().item()
                print(
                    "[DEBUG_ACTIONS] "
                    f"step={debug_step} "
                    f"action_mean_abs={actions.abs().mean().item():.6f} "
                    f"action_max_abs={actions.abs().max().item():.6f} "
                    f"joint_delta_max={joint_delta:.6f} "
                    f"episode_step_mean={episode_step_buffer.float().mean().item():.1f}",
                    flush=True,
                )
            # env stepping
            if hasattr(runner.alg.policy, "use_action_chunk") and runner.alg.policy.use_action_chunk:
                assert False, "Action chunking is currently not supported in the play script."
            else:
                # d at the current (pre-step) state. If this step terminates successfully, this is the
                # terminal-state d for that episode (avoids reading post-reset state after env.step()).
                d_pre_step = mdp.get_grasp_implicit_dist(env.unwrapped, planar=True, ignore_translation=True)

                # Capture d at the beginning of each episode (before the first action of that episode).
                start_mask = (total_buffer < test_time) & (episode_step_buffer == 0)
                if torch.any(start_mask):
                    episode_start_d_buffer[start_mask] = d_pre_step[start_mask]
                if joint_command_recorder is not None:
                    joint_command_recorder.begin_step(total_buffer, episode_step_buffer, total_buffer < test_time)
                if joint_position_recorder is not None:
                    joint_position_recorder.begin_step(total_buffer, episode_step_buffer, total_buffer < test_time)
                obs, _, dones, extras = env.step(actions)
                if debug_contacts and debug_step % debug_every == 0 and hasattr(env.unwrapped, "ee_object_pcd_distance_2"):
                    base_env = env.unwrapped
                    print(
                        "[DEBUG_CONTACTS] "
                        f"step={debug_step} env=0 "
                        f"d=({base_env.ee_object_pcd_distance_1[0].item():.4f},"
                        f"{base_env.ee_object_pcd_distance_2[0].item():.4f}) "
                        f"candidate=({int(base_env.contact_candidate_1[0].item())},"
                        f"{int(base_env.contact_candidate_2[0].item())}) "
                        f"stable=({int(base_env.contact_1[0].item())},"
                        f"{int(base_env.contact_2[0].item())}) "
                        f"count=({base_env.contact_transition_count_1[0].item()},"
                        f"{base_env.contact_transition_count_2[0].item()}) "
                        f"both={int(base_env.both_contact[0].item())} "
                        f"single={int(base_env.single_contact[0].item())} "
                        f"first_both_bonus={base_env.bimanual_contact_bonus[0].item():.4f} "
                        f"bonus_given={int(base_env.bimanual_contact_bonus_given[0].item())} "
                        f"object_reward=({base_env.object_reward_raw[0].item():.4f},"
                        f"{base_env.object_reward_gated[0].item():.4f})",
                        flush=True,
                    )
                if should_reset_hidden_state:
                    policy_nn.reset(dones.bool().view(-1))
                # print(extras["log"]["Episode_Termination/object_manip_success"])
                count_mask = total_buffer < test_time
                episode_step_buffer[count_mask] += 1
                done_mask = count_mask & dones.bool()
                termination_manager = env.unwrapped.termination_manager
                term_dones = {
                    name: termination_manager.get_term(name).bool()
                    for name in termination_manager.active_terms
                }
                success_env = term_dones.get("object_manip_success", env.unwrapped.success_env.bool())
                success_done_mask = done_mask & success_env
                if joint_command_recorder is not None:
                    joint_command_recorder.finish_episodes(done_mask, success_env, term_dones)
                if joint_position_recorder is not None:
                    joint_position_recorder.finish_episodes(done_mask, success_env, term_dones)
                if torch.any(done_mask):
                    done_slots = total_buffer[done_mask]
                    final_d_buffer[done_mask, done_slots] = d_pre_step[done_mask]
                    delta_d_buffer[done_mask, done_slots] = (episode_start_d_buffer[done_mask] - d_pre_step[done_mask])
                    if print_episode_results:
                        for env_id in torch.nonzero(done_mask, as_tuple=False).flatten().tolist():
                            fired_terms = [name for name, values in term_dones.items() if bool(values[env_id].item())]
                            result = "SUCCESS" if bool(success_env[env_id].item()) else "FAILURE"
                            reason = "+".join(fired_terms) if fired_terms else "done"
                            episode_number = int(total_buffer[env_id].item()) + 1
                            episode_steps = int(episode_step_buffer[env_id].item())
                            d_start = float(episode_start_d_buffer[env_id].item())
                            d_final = float(d_pre_step[env_id].item())
                            print(
                                f"[EPISODE] env={env_id} episode={episode_number}/{test_time} "
                                f"result={result} reason={reason} "
                                f"steps={episode_steps} time={episode_steps * dt:.3f}s "
                                f"d_start={d_start:.5f} d_final={d_final:.5f} "
                                f"delta_d={d_start - d_final:.5f}",
                                flush=True,
                            )
                if torch.any(success_done_mask):
                    success_slots = total_buffer[success_done_mask]
                    success_time_buffer[success_done_mask,
                                        success_slots] = (episode_step_buffer[success_done_mask].float() * dt)
                total_buffer[count_mask] += dones[count_mask]
                sucess_buffer[count_mask] += success_env[count_mask].to(dtype=sucess_buffer.dtype)
                episode_step_buffer[done_mask] = 0
                episode_start_d_buffer[done_mask] = 0.0
                right_arm_active[done_mask] = reverse_handoff
                handoff_done[done_mask] = False
                arm_return_active[done_mask] = False
                arm_return_step[done_mask] = 0
                if trajectory_controller is not None:
                    continuing_done = done_mask & (total_buffer < test_time)
                    if torch.any(continuing_done):
                        trajectory_controller.reset(
                            torch.nonzero(continuing_done, as_tuple=False).flatten()
                        )
                if record_env_videos:
                    frames = _extract_sensor_rgb_frames(
                        env.unwrapped, args_cli.record_env_videos_sensor, env.num_envs
                    )
                    env_video_recorder.write(frames, count_mask.detach().cpu().numpy())
                if record_env_images:
                    frames = _extract_sensor_rgb_frames(env.unwrapped, record_sensor_name, env.num_envs)
                    if len(frames) != env.num_envs:
                        raise RuntimeError(
                            f"Failed to read per-env RGB frames from sensor '{record_sensor_name}': "
                            f"got {len(frames)} frames, expected {env.num_envs}. "
                            "Check that the sensor exists and outputs 'rgb'.")
                    for env_id, frame in enumerate(frames):
                        image_name = f"{frame_idx_per_env[env_id]:05d}.jpg"
                        _save_image(frame, env_image_dirs[env_id] / image_name)
                        frame_idx_per_env[env_id] += 1
            if torch.all(total_buffer == test_time):
                print(total_buffer)
                print(sucess_buffer)
                print(f"Success Rate: {sucess_buffer.sum()}/{total_buffer.sum()}")
                success_mask = success_time_buffer > 0
                if torch.any(success_mask):
                    success_times = success_time_buffer[success_mask]
                    print("Success Time (s) "
                          f"mean={success_times.mean().item():.4f}, "
                          f"std={success_times.std(unbiased=False).item():.4f}, "
                          f"min={success_times.min().item():.4f}, "
                          f"max={success_times.max().item():.4f}")
                else:
                    print("Success Time (s): no successful episodes recorded.")
                delta_ds = delta_d_buffer.reshape(-1)
                print("Delta d (all episodes, d_begin - d_end) "
                      f"mean={delta_ds.mean().item():.4f}, "
                      f"std={delta_ds.std(unbiased=False).item():.4f}, "
                      f"min={delta_ds.min().item():.4f}, "
                      f"max={delta_ds.max().item():.4f}")
                final_d_last = final_d_buffer[:, -1]
                print(f"Final d of last episode (mean over envs): {final_d_last.mean().item():.4f}")
                if record_object_ids is not None:
                    for env_id, object_id in enumerate(record_object_ids):
                        success_count = int(sucess_buffer[env_id].item())
                        episode_count = int(total_buffer[env_id].item())
                        success_rate = success_count / episode_count if episode_count else 0.0
                        print(
                            f"[ENV_RESULT] env={env_id} object_id={object_id} "
                            f"success={success_count}/{episode_count} rate={success_rate:.6f}",
                            flush=True,
                        )
                break
        if args_cli.video:
            timestep += 1
            # By default, preserve the original behavior and exit after one video.
            # For dataset evaluation, recording can stop while inference continues
            # until the per-environment episode target is reached.
            if exit_after_video and timestep >= args_cli.video_length:
                break
        debug_step += 1
        if max_play_steps > 0 and debug_step >= max_play_steps:
            print(f"[BIMANUAL_PLAY] completed requested inference steps: {debug_step}")
            break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    if trajectory_controller is not None:
        trajectory_controller.write_log()

    if pointcloud_recorder is not None:
        pointcloud_recorder.close()
    if joint_command_recorder is not None:
        joint_command_recorder.close()
    if joint_position_recorder is not None:
        joint_position_recorder.close()

    if record_env_results:
        if env_video_recorder is not None:
            env_video_recorder.close()
        assert result_output_dir is not None
        result_output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = result_output_dir / "success_summary.csv"
        with summary_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["env_id", "object_id", "success", "total", "success_rate", "frames", "video"])
            for env_id, object_id in enumerate(record_object_ids):
                success_count = int(sucess_buffer[env_id].item())
                episode_count = int(total_buffer[env_id].item())
                success_rate = success_count / episode_count if episode_count else 0.0
                writer.writerow([
                    env_id,
                    object_id,
                    success_count,
                    episode_count,
                    f"{success_rate:.6f}",
                    env_video_recorder.frame_counts[env_id] if env_video_recorder is not None else 0,
                    env_video_recorder.paths[env_id].name if env_video_recorder is not None else "",
                ])
        print(f"[INFO] Per-environment success summary: {summary_path}", flush=True)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
