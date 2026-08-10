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
if args_cli.video or args_cli.record_env_images:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import os
import time
import torch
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
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
import isaaclab.utils.math as math_utils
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


_PRIMARY_OBJECT_BOX_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


def _create_primary_object_box_visualization(env_unwrapped):
    """Create inference-only yellow wireframes for the primary task object."""
    point_attrs = []
    for env_id in range(env_unwrapped.num_envs):
        curve = UsdGeom.BasisCurves.Define(
            env_unwrapped.scene.stage,
            f"/Visuals/GOMPPrimaryObjectBox/env_{env_id}",
        )
        curve.CreateTypeAttr(UsdGeom.Tokens.linear)
        curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        curve.CreateCurveVertexCountsAttr([2] * len(_PRIMARY_OBJECT_BOX_EDGES))
        points_attr = curve.CreatePointsAttr(
            [Gf.Vec3f(0.0, 0.0, 0.0)] * (2 * len(_PRIMARY_OBJECT_BOX_EDGES))
        )
        curve.CreateWidthsAttr([0.008])
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        curve.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(
            [Gf.Vec3f(1.0, 0.85, 0.05)]
        )
        point_attrs.append(points_attr)
    print(
        f"[INFO] Visualizing a yellow bounding box around the primary object "
        f"in {env_unwrapped.num_envs} environment(s)."
    )
    return point_attrs


def _update_primary_object_box_visualization(env_unwrapped, point_attrs):
    """Move inference-only wireframes with the primary task object."""
    primary_object = env_unwrapped.scene["object"]
    root_positions = primary_object.data.root_pos_w
    root_quaternions = primary_object.data.root_quat_w
    local_bboxes = env_unwrapped.object_bboxes["object"]
    bbox_quaternions = root_quaternions.unsqueeze(1).expand(
        -1,
        local_bboxes.shape[1],
        -1,
    )
    world_corners = (
        math_utils.quat_apply(bbox_quaternions, local_bboxes)
        + root_positions.unsqueeze(1)
    ).detach().cpu().tolist()

    for points_attr, corners in zip(point_attrs, world_corners):
        edge_points = []
        for start_index, end_index in _PRIMARY_OBJECT_BOX_EDGES:
            edge_points.append(Gf.Vec3f(*corners[start_index]))
            edge_points.append(Gf.Vec3f(*corners[end_index]))
        points_attr.Set(edge_points)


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

    if env.num_actions == 7:
        use_gripper = True
        env.num_actions = env.num_actions - 1  # adjust for gripper action
        print(f"[INFO] Adjusted action dimension to {env.num_actions} to account for gripper action.")
    else:
        use_gripper = False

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

    visualize_primary_object_box = (
        os.environ.get("GOMP_VISUALIZE_PRIMARY_OBJECT_BOX", "1")
        .strip()
        .lower()
        not in {"0", "false", "no", "off"}
    )
    primary_object_box_point_attrs = None
    if visualize_primary_object_box:
        primary_object_box_point_attrs = _create_primary_object_box_visualization(
            env.unwrapped
        )
        _update_primary_object_box_visualization(
            env.unwrapped,
            primary_object_box_point_attrs,
        )

    timestep = 0
    debug_actions = os.environ.get("GOMP_DEBUG_ACTIONS", "0") == "1"
    debug_every = max(1, int(os.environ.get("GOMP_DEBUG_EVERY", "100")))
    print_episode_results = os.environ.get("GOMP_PRINT_EPISODE_RESULTS", "1") == "1"
    debug_step = 0
    debug_initial_joint_pos = None
    test_time = 50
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
            if use_gripper:
                actions = torch.cat([actions, torch.zeros((env.num_envs, 1), device=actions.device) - 1.0], dim=1)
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
                settling_before_step = getattr(
                    env.unwrapped,
                    "clutter_settling",
                    torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
                ).clone()
                active_before_step = ~settling_before_step
                # d at the current (pre-step) state. If this step terminates successfully, this is the
                # terminal-state d for that episode (avoids reading post-reset state after env.step()).
                d_pre_step = mdp.get_grasp_implicit_dist(env.unwrapped, planar=True, ignore_translation=True)

                # Capture d at the beginning of each episode (before the first action of that episode).
                start_mask = (
                    (total_buffer < test_time)
                    & (episode_step_buffer == 0)
                    & active_before_step
                )
                if torch.any(start_mask):
                    episode_start_d_buffer[start_mask] = d_pre_step[start_mask]
                obs, _, dones, extras = env.step(actions)
                if primary_object_box_point_attrs is not None:
                    _update_primary_object_box_visualization(
                        env.unwrapped,
                        primary_object_box_point_attrs,
                    )
                if should_reset_hidden_state:
                    policy_nn.reset(dones.bool().view(-1))
                # print(extras["log"]["Episode_Termination/object_manip_success"])
                # Settling steps are physics initialization, not episode steps.
                count_mask = (total_buffer < test_time) & active_before_step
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
                break
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break
        debug_step += 1

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
