# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Run the GOMP vectorized environment without a policy or PPO.

The script creates the requested number of environments and repeatedly applies
zero or uniformly random actions. It is intended for measuring Isaac Sim/PhysX
memory use and stepping throughput independently of neural-network training.
"""

"""Launch Isaac Sim before importing simulation modules."""

import argparse
import sys
import time
from pathlib import Path

_GOMP_ROOT = Path(__file__).resolve().parents[1]
if str(_GOMP_ROOT) not in sys.path:
    sys.path.insert(0, str(_GOMP_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Run GOMP environments without PPO or a policy model.")
parser.add_argument("--task", type=str, default="Isaac-Franka-GOMP-Tea", help="Registered Isaac Lab task.")
parser.add_argument("--num_envs", type=int, default=1024, help="Number of vectorized environments.")
parser.add_argument("--num_steps", type=int, default=0, help="Steps to run; zero means run until interrupted.")
parser.add_argument("--seed", type=int, default=123, help="Environment random seed.")
parser.add_argument(
    "--action_mode",
    choices=("zero", "random"),
    default="zero",
    help="zero keeps both arms still; random samples the full 12-D dual-arm action. No network is constructed.",
)
parser.add_argument("--print_interval", type=int, default=100, help="Print performance every N environment steps.")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable Fabric and use USD I/O operations.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.num_envs < 1:
    parser.error("--num_envs must be positive")
if args_cli.num_steps < 0:
    parser.error("--num_steps must be non-negative")
if args_cli.print_interval < 1:
    parser.error("--print_interval must be positive")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""The remaining imports require a running Isaac Sim application."""

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

from lib import tasks  # noqa: F401  # register local GOMP environments


def _cuda_memory_string(device: torch.device) -> str:
    if device.type != "cuda":
        return "CUDA memory: n/a"
    free, total = torch.cuda.mem_get_info(device)
    device_used = total - free
    allocated = torch.cuda.memory_allocated(device) / (1024**3)
    reserved = torch.cuda.memory_reserved(device) / (1024**3)
    peak = torch.cuda.max_memory_allocated(device) / (1024**3)
    return (
        f"GPU used={device_used / (1024**3):.2f}/{total / (1024**3):.2f} GiB "
        f"free={free / (1024**3):.2f} GiB; PyTorch allocated={allocated:.2f} GiB "
        f"reserved={reserved:.2f} GiB peak={peak:.2f} GiB"
    )


def _bimanual_contact_string(env) -> str:
    """Summarize the point-cloud contact filter for threshold calibration."""
    required = (
        "ee_object_pcd_distance_1",
        "ee_object_pcd_distance_2",
        "contact_candidate_1",
        "contact_candidate_2",
        "contact_1",
        "contact_2",
        "contact_transition_count_1",
        "contact_transition_count_2",
        "both_contact",
        "single_contact",
        "bimanual_contact_bonus",
        "bimanual_contact_bonus_given",
        "object_reward_raw",
        "object_reward_gated",
    )
    if any(not hasattr(env, name) for name in required):
        return "pcd_contact=unavailable"

    return (
        "pcd_contact="
        f"d=({env.ee_object_pcd_distance_1.mean().item():.4f},"
        f"{env.ee_object_pcd_distance_2.mean().item():.4f}) "
        f"candidate=({env.contact_candidate_1.float().mean().item():.2f},"
        f"{env.contact_candidate_2.float().mean().item():.2f}) "
        f"stable=({env.contact_1.float().mean().item():.2f},"
        f"{env.contact_2.float().mean().item():.2f}) "
        f"count_max=({env.contact_transition_count_1.max().item()},"
        f"{env.contact_transition_count_2.max().item()}) "
        f"both={env.both_contact.float().mean().item():.2f} "
        f"single={env.single_contact.float().mean().item():.2f} "
        f"first_both_bonus={env.bimanual_contact_bonus.mean().item():.4f} "
        f"bonus_given_rate={env.bimanual_contact_bonus_given.float().mean().item():.2f} "
        f"object_reward=({env.object_reward_raw.mean().item():.4f},"
        f"{env.object_reward_gated.mean().item():.4f})"
    )


_EXPECTED_ROBOT_OBS_SHAPES = {
    "joint_state": (7, 2),
    "ee_state": (9,),
    "last_action": (6,),
    "joint_state_2": (7, 2),
    "ee_state_2": (9,),
    "last_action_2": (6,),
}


def _validate_robot_observations(
    observations,
    actions: torch.Tensor | None = None,
    valid_action_mask: torch.Tensor | None = None,
) -> list[str]:
    """Validate and summarize the dual-arm teacher observation contract."""
    if "robot_state" not in observations:
        raise RuntimeError("Missing teacher observation group: robot_state")
    robot_state = observations["robot_state"]
    summaries = []
    for name, expected_tail_shape in _EXPECTED_ROBOT_OBS_SHAPES.items():
        if name not in robot_state:
            raise RuntimeError(f"Missing dual-arm teacher observation: robot_state/{name}")
        value = robot_state[name]
        if tuple(value.shape[1:]) != expected_tail_shape:
            raise RuntimeError(
                f"robot_state/{name} has shape {tuple(value.shape)}, "
                f"expected (num_envs, {', '.join(map(str, expected_tail_shape))})"
            )
        if not torch.isfinite(value).all():
            raise RuntimeError(f"robot_state/{name} contains NaN or Inf")
        summaries.append(f"{name}={tuple(value.shape)}")

    if actions is not None:
        if valid_action_mask is None:
            valid_action_mask = torch.ones(actions.shape[0], dtype=torch.bool, device=actions.device)
        else:
            valid_action_mask = valid_action_mask.reshape(-1).bool()
        valid_count = int(valid_action_mask.sum().item())
        if valid_count == 0:
            summaries.append("last_action_check=skipped(all_envs_reset)")
            return summaries

        arm_1_error = (
            robot_state["last_action"][valid_action_mask] - actions[valid_action_mask, 0:6]
        ).abs().max().item()
        arm_2_error = (
            robot_state["last_action_2"][valid_action_mask] - actions[valid_action_mask, 6:12]
        ).abs().max().item()
        if arm_1_error > 1.0e-6 or arm_2_error > 1.0e-6:
            raise RuntimeError(
                "Dual-arm last-action mapping failed: "
                f"arm1_max_error={arm_1_error:.3e}, arm2_max_error={arm_2_error:.3e}"
            )
        summaries.append(f"last_action_max_error=({arm_1_error:.1e},{arm_2_error:.1e})")
    return summaries


def main() -> None:
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    env_cfg.seed = args_cli.seed

    print(
        f"[ENV_ONLY] Creating task={args_cli.task} num_envs={args_cli.num_envs} "
        f"device={args_cli.device} action_mode={args_cli.action_mode}"
    )
    env = gym.make(args_cli.task, cfg=env_cfg)
    device = torch.device(env.unwrapped.device)

    try:
        observations, _ = env.reset(seed=args_cli.seed)
        action_shape = env.action_space.shape
        actions = torch.zeros(action_shape, dtype=torch.float32, device=device)
        articulation_names = tuple(env.unwrapped.scene.articulations.keys())
        sensor_names = tuple(env.unwrapped.scene.sensors.keys())
        initial_arm_joint_pos = {
            name: env.unwrapped.scene.articulations[name].data.joint_pos[:, :7].clone()
            for name in ("robot", "robot_2")
        }
        print(f"[ENV_ONLY] Articulations: {articulation_names}")
        print(f"[ENV_ONLY] Sensors: {sensor_names}")
        print("[ENV_ONLY] Action layout: arm_action=action[:, 0:6], arm_action_2=action[:, 6:12]")
        print(f"[ENV_ONLY] Robot observations: {' '.join(_validate_robot_observations(observations))}")
        print(f"[ENV_ONLY] Ready: action_shape={action_shape}; {_cuda_memory_string(device)}")
        print("[ENV_ONLY] No Actor, Critic, PPO, optimizer, or checkpoint is loaded.")

        step = 0
        interval_start = time.perf_counter()
        while simulation_app.is_running() and (args_cli.num_steps == 0 or step < args_cli.num_steps):
            with torch.inference_mode():
                if args_cli.action_mode == "random":
                    actions.uniform_(-1.0, 1.0)
                observations, _, terminated, truncated, _ = env.step(actions)

            step += 1
            if step % args_cli.print_interval == 0:
                now = time.perf_counter()
                interval_seconds = now - interval_start
                env_steps_per_second = args_cli.print_interval / interval_seconds
                transitions_per_second = env_steps_per_second * args_cli.num_envs
                joint_delta = []
                for name, initial_pos in initial_arm_joint_pos.items():
                    current_pos = env.unwrapped.scene.articulations[name].data.joint_pos[:, :7]
                    mean_delta = (current_pos - initial_pos).abs().mean().item()
                    joint_delta.append(f"{name}_joint_delta={mean_delta:.5f}")
                valid_action_mask = ~(terminated | truncated)
                observation_status = _validate_robot_observations(
                    observations,
                    actions,
                    valid_action_mask=valid_action_mask,
                )
                print(
                    f"[ENV_ONLY] step={step} env_steps/s={env_steps_per_second:.2f} "
                    f"transitions/s={transitions_per_second:.0f}; {' '.join(joint_delta)}; "
                    f"{observation_status[-1]}; "
                    f"{_bimanual_contact_string(env.unwrapped)}; "
                    f"{_cuda_memory_string(device)}"
                )
                interval_start = now
    finally:
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
