# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Script to play a checkpoint if an RL agent from RSL-RL."""
"""Launch Isaac Sim Simulator first."""

import argparse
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
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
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
from PIL import Image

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

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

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

    if env.num_actions != 12:
        raise ValueError(f"The fixed bimanual task requires 12 environment actions, got {env.num_actions}")
    print("[BIMANUAL_PLAY] action layout validated: arm1=0:6, arm2=6:12, total=12")

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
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
    record_env_results = args_cli.record_env_results or record_env_videos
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
    test_time = 50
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
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            if isinstance(actions, tuple):
                actions = actions[0]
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
                obs, _, dones, extras = env.step(actions)
                if debug_contacts and debug_step % debug_every == 0:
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
