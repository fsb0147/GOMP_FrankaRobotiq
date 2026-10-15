# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Script to train RL agent with RSL-RL."""
"""Launch Isaac Sim Simulator first."""

import argparse
import csv
import math
import os
import sys
from pathlib import Path

# Training retains the original single-arm, six-action environment. The
# two-arm scene is reserved for trajectory inference in play_ppo.py.
os.environ["GOMP_SINGLE_ARM"] = "1"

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
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--agent",
                    type=str,
                    default="rsl_rl_cfg_entry_point",
                    help="Name of the RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--distributed",
                    action="store_true",
                    default=False,
                    help="Run training with multiple GPUs or nodes.")
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# In distributed GUI runs, only rank 0 should create a window. Other ranks still
# train on their assigned GPUs but run headless to avoid Vulkan present errors.
if args_cli.distributed and not args_cli.headless and int(os.getenv("LOCAL_RANK", "0")) != 0:
    args_cli.headless = True

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
          f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
          f"\n\n\t{' '.join(cmd)}\n")
    exit(1)
"""Rest everything follows."""

import gymnasium as gym
import pickle
import torch
from datetime import datetime

# NVDR point-cloud rendering can be pinned to one GPU via NVDR_DEVICE. In
# distributed training, "local" assigns each rank's renderer to the same
# device as its Isaac environment and Student model, avoiding concentration
# of all rasterization work on one GPU.
_nvdr_device = os.environ.get("NVDR_DEVICE", args_cli.nvdr_device)
if _nvdr_device.lower() in {"local", "auto"}:
    _nvdr_local_rank = int(os.environ.get("LOCAL_RANK", "0")) if args_cli.distributed else 0
    _nvdr_device = f"cuda:{_nvdr_local_rank}"
    print(f"[NVDR] Using rank-local rasterization device: {_nvdr_device}")
os.environ["NVDR_DEVICE"] = _nvdr_device

import omni
# from rsl_rl.runners import DistillationRunner, OnPolicyRunner
from scripts.on_policy_runner import OnPolicyRunner
from scripts.distillation_runner import DistillationRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

from lib import tasks
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def dump_pickle(filename: str, data):
    """Dump a Python object to pickle."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "wb") as file:
        pickle.dump(data, file)


class MimicJointDataLogger(gym.Wrapper):
    """Record the Robotiq master joint and its PhysX mimic joints during training."""

    _MASTER_JOINT = "finger_joint"
    _FOLLOWER_JOINTS = (
        "right_outer_knuckle_joint",
        "right_inner_finger_joint",
        "right_inner_finger_knuckle_joint",
        "left_inner_finger_joint",
        "left_inner_finger_knuckle_joint",
    )

    def __init__(self, env: gym.Env, output_path: str, every: int = 10, env_id: int = 0):
        super().__init__(env)
        self._output_path = output_path
        self._every = max(1, every)
        self._env_id = env_id
        self._step = 0
        self._file = None
        self._writer = None
        self._joint_ids = None
        self._mimic_cfg = None

    def _initialize(self):
        robot = self.env.unwrapped.scene["robot"]
        names = (self._MASTER_JOINT,) + self._FOLLOWER_JOINTS
        missing = [name for name in names if name not in robot.joint_names]
        if missing:
            raise RuntimeError(
                "Cannot record Robotiq mimic joints; missing from articulation: " + ", ".join(missing)
            )
        if self._env_id < 0 or self._env_id >= robot.data.joint_pos.shape[0]:
            raise ValueError(
                f"GOMP_MIMIC_LOG_ENV_ID={self._env_id} is outside [0, {robot.data.joint_pos.shape[0] - 1}]"
            )

        self._joint_ids = {name: robot.joint_names.index(name) for name in names}
        self._mimic_cfg = self._read_mimic_cfg()

        output_dir = os.path.dirname(os.path.abspath(self._output_path))
        os.makedirs(output_dir, exist_ok=True)
        self._file = open(self._output_path, "w", newline="", encoding="utf-8")
        fieldnames = [
            "step",
            "env_id",
            "master_target_rad",
            "master_position_error_rad",
            "max_mimic_position_residual_rad",
        ]
        for name in names:
            fieldnames.extend((f"{name}_pos_rad", f"{name}_vel_rad_s"))
        for name in self._FOLLOWER_JOINTS:
            fieldnames.extend((
                f"{name}_gearing",
                f"{name}_offset_usd_deg",
                f"{name}_mimic_pos_residual_rad",
                f"{name}_mimic_vel_residual_rad_s",
            ))
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()
        self._file.flush()
        print(f"[INFO] Recording Robotiq master/mimic joint data to: {self._output_path}", flush=True)
        for name, cfg in self._mimic_cfg.items():
            print(
                f"[INFO] Mimic {name}: axis={cfg['axis']} reference={cfg['reference']} "
                f"gearing={cfg['gearing']} offset={cfg['offset_deg']} deg",
                flush=True,
            )

    def _read_mimic_cfg(self):
        """Read composed PhysxMimicJointAPI properties from env_0's USD prims."""
        stage = omni.usd.get_context().get_stage()
        cfg = {}
        for follower in self._FOLLOWER_JOINTS:
            matching_prim = None
            for prim in stage.Traverse():
                path = str(prim.GetPath())
                if prim.GetName() == follower and "/env_0/Robot/" in path:
                    matching_prim = prim
                    break
            if matching_prim is None:
                raise RuntimeError(f"Cannot find USD prim for mimic joint '{follower}' under env_0/Robot")

            instances = [
                schema.split(":", 1)[1]
                for schema in matching_prim.GetAppliedSchemas()
                if schema.startswith("PhysxMimicJointAPI:")
            ]
            if len(instances) != 1:
                raise RuntimeError(
                    f"Expected one PhysxMimicJointAPI on {matching_prim.GetPath()}, found {instances}"
                )
            axis = instances[0]
            prefix = f"physxMimicJoint:{axis}"
            gearing = matching_prim.GetAttribute(f"{prefix}:gearing").Get()
            offset_deg = matching_prim.GetAttribute(f"{prefix}:offset").Get()
            references = matching_prim.GetRelationship(f"{prefix}:referenceJoint").GetTargets()
            cfg[follower] = {
                "axis": axis,
                "reference": str(references[0]) if references else "",
                "gearing": float(gearing),
                "offset_deg": float(offset_deg),
            }
        return cfg

    def _record(self):
        if self._writer is None:
            self._initialize()

        robot = self.env.unwrapped.scene["robot"]
        pos = robot.data.joint_pos[self._env_id]
        vel = robot.data.joint_vel[self._env_id]
        target = getattr(robot.data, "joint_pos_target", None)
        master_id = self._joint_ids[self._MASTER_JOINT]
        master_pos = float(pos[master_id].item())
        master_vel = float(vel[master_id].item())
        master_target = float(target[self._env_id, master_id].item()) if target is not None else math.nan
        row = {
            "step": self._step,
            "env_id": self._env_id,
            "master_target_rad": master_target,
            "master_position_error_rad": master_target - master_pos,
        }

        for name, joint_id in self._joint_ids.items():
            row[f"{name}_pos_rad"] = float(pos[joint_id].item())
            row[f"{name}_vel_rad_s"] = float(vel[joint_id].item())

        max_pos_residual = 0.0
        for name in self._FOLLOWER_JOINTS:
            cfg = self._mimic_cfg[name]
            joint_id = self._joint_ids[name]
            gearing = cfg["gearing"]
            offset_rad = math.radians(cfg["offset_deg"])
            pos_residual = float(pos[joint_id].item()) + gearing * master_pos + offset_rad
            vel_residual = float(vel[joint_id].item()) + gearing * master_vel
            row[f"{name}_gearing"] = gearing
            row[f"{name}_offset_usd_deg"] = cfg["offset_deg"]
            row[f"{name}_mimic_pos_residual_rad"] = pos_residual
            row[f"{name}_mimic_vel_residual_rad_s"] = vel_residual
            max_pos_residual = max(max_pos_residual, abs(pos_residual))
        row["max_mimic_position_residual_rad"] = max_pos_residual

        self._writer.writerow(row)
        self._file.flush()
        print(
            f"[MIMIC_JOINTS] step={self._step} env={self._env_id} "
            f"finger_pos={master_pos:+.6f} finger_target={row['master_target_rad']:+.6f} "
            f"max_pos_residual={max_pos_residual:.3e}",
            flush=True,
        )

    def step(self, action):
        result = self.env.step(action)
        if self._step % self._every == 0:
            self._record()
        self._step += 1
        return result

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
        return self.env.close()


class JointStateDataLogger(gym.Wrapper):
    """Record all articulation joint states for one environment to a CSV file."""

    def __init__(self, env: gym.Env, output_path: str, every: int = 10, env_id: int = 0):
        super().__init__(env)
        self._output_path = output_path
        self._every = max(1, every)
        self._env_id = env_id
        self._step = 0
        self._file = None
        self._writer = None
        self._joint_names = None

    def _initialize(self):
        robot = self.env.unwrapped.scene["robot"]
        if self._env_id < 0 or self._env_id >= robot.data.joint_pos.shape[0]:
            raise ValueError(
                f"GOMP_JOINT_LOG_ENV_ID={self._env_id} is outside [0, {robot.data.joint_pos.shape[0] - 1}]"
            )

        self._joint_names = tuple(robot.joint_names)
        output_dir = os.path.dirname(os.path.abspath(self._output_path))
        os.makedirs(output_dir, exist_ok=True)
        self._file = open(self._output_path, "w", newline="", encoding="utf-8")
        fieldnames = ["step", "env_id"]
        for name in self._joint_names:
            fieldnames.extend(
                (
                    f"{name}_pos_rad",
                    f"{name}_vel_rad_s",
                    f"{name}_applied_torque_nm",
                    f"{name}_mechanical_power_w",
                    f"{name}_target_pos_rad",
                    f"{name}_position_error_rad",
                )
            )
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()
        self._file.flush()
        print(
            f"[INFO] Recording {len(self._joint_names)} robot joints for env {self._env_id} to: {self._output_path}",
            flush=True,
        )
        print(f"[INFO] Joint order: {', '.join(self._joint_names)}", flush=True)

    def _record(self):
        if self._writer is None:
            self._initialize()

        robot = self.env.unwrapped.scene["robot"]
        pos = robot.data.joint_pos[self._env_id]
        vel = robot.data.joint_vel[self._env_id]
        torque = robot.data.applied_torque[self._env_id]
        target = getattr(robot.data, "joint_pos_target", None)
        row = {"step": self._step, "env_id": self._env_id}
        max_abs_velocity = 0.0
        max_abs_torque = 0.0
        for joint_id, name in enumerate(self._joint_names):
            joint_pos = float(pos[joint_id].item())
            joint_vel = float(vel[joint_id].item())
            joint_torque = float(torque[joint_id].item())
            joint_target = float(target[self._env_id, joint_id].item()) if target is not None else math.nan
            row[f"{name}_pos_rad"] = joint_pos
            row[f"{name}_vel_rad_s"] = joint_vel
            row[f"{name}_applied_torque_nm"] = joint_torque
            row[f"{name}_mechanical_power_w"] = joint_torque * joint_vel
            row[f"{name}_target_pos_rad"] = joint_target
            row[f"{name}_position_error_rad"] = joint_target - joint_pos
            max_abs_velocity = max(max_abs_velocity, abs(joint_vel))
            max_abs_torque = max(max_abs_torque, abs(joint_torque))
        self._writer.writerow(row)
        self._file.flush()
        print(
            f"[JOINT_STATES] step={self._step} env={self._env_id} "
            f"max_abs_vel={max_abs_velocity:.4f} rad/s max_abs_torque={max_abs_torque:.4f} Nm",
            flush=True,
        )

    def step(self, action):
        result = self.env.step(action)
        if self._step % self._every == 0:
            self._record()
        self._step += 1
        return result

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
        return self.env.close()


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (args_cli.max_iterations
                                if args_cli.max_iterations is not None else agent_cfg.max_iterations)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # set the IO descriptors output directory if requested
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
        env_cfg.io_descriptors_output_dir = log_dir
    else:
        omni.log.warn(
            "IO descriptors are only supported for manager based RL environments. No IO descriptors will be exported.")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or "Distillation" in agent_cfg.algorithm.class_name \
        or args_cli.resume_ckpt is not None:
        if args_cli.resume_ckpt is not None:
            resume_path = args_cli.resume_ckpt
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    if os.environ.get("GOMP_LOG_MIMIC_JOINTS", "0") == "1":
        rank = int(os.environ.get("RANK", "0"))
        # In distributed runs, record only rank 0 unless explicitly requested.
        log_all_ranks = os.environ.get("GOMP_MIMIC_LOG_ALL_RANKS", "0") == "1"
        if rank == 0 or log_all_ranks:
            output_path = os.environ.get(
                "GOMP_MIMIC_LOG_PATH",
                os.path.join(log_dir, f"robotiq_mimic_joints_rank{rank}.csv"),
            )
            env = MimicJointDataLogger(
                env,
                output_path=output_path,
                every=int(os.environ.get("GOMP_MIMIC_LOG_EVERY", "10")),
                env_id=int(os.environ.get("GOMP_MIMIC_LOG_ENV_ID", "0")),
            )

    if os.environ.get("GOMP_LOG_JOINT_STATES", "0") == "1":
        rank = int(os.environ.get("RANK", "0"))
        log_all_ranks = os.environ.get("GOMP_JOINT_LOG_ALL_RANKS", "0") == "1"
        if rank == 0 or log_all_ranks:
            output_path = os.environ.get(
                "GOMP_JOINT_LOG_PATH",
                os.path.join(log_dir, f"robot_joint_states_rank{rank}.csv"),
            )
            env = JointStateDataLogger(
                env,
                output_path=output_path,
                every=int(os.environ.get("GOMP_JOINT_LOG_EVERY", "10")),
                env_id=int(os.environ.get("GOMP_JOINT_LOG_ENV_ID", "0")),
            )

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation" \
        or args_cli.resume_ckpt is not None:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)
    if args_cli.load_model_weights is not None:
        assert not (agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation"), \
            "Cannot load model weights while resuming or distilling from a checkpoint."
        print(f"[INFO]: Loading model weights from: {args_cli.load_model_weights}")
        runner.load(
            args_cli.load_model_weights,
            reset_std=args_cli.reset_std,
            load_optimizer=False,
            load_model_only=True,
            strict=not args_cli.not_strict_load,
        )
    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
