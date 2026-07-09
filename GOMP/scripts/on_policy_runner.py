# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import statistics
import time
import torch
from collections import deque

import rsl_rl
from rsl_rl.algorithms import PPO, Distillation
from rsl_rl.env import VecEnv
from rsl_rl.modules import (
    ActorCritic,
    ActorCriticRecurrent,
    StudentTeacher,
    StudentTeacherRecurrent,
)
from rsl_rl.networks import EmpiricalNormalization
from rsl_rl.utils import store_code_state
from rsl_rl.runners import OnPolicyRunner as OnPolicyRunner_rsl


class OnPolicyRunner(OnPolicyRunner_rsl):

    def _configure_multi_gpu(self):
        """Configure multi-GPU training safely under torchrun."""
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # get local / global rank
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # check if user has device specified for local rank
        expected_device = f"cuda:{self.gpu_local_rank}"
        if self.device != expected_device:
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'.")

        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(f"Local rank '{self.gpu_local_rank}' >= world size '{self.gpu_world_size}'.")
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(f"Global rank '{self.gpu_global_rank}' >= world size '{self.gpu_world_size}'.")

        # initialize the process group if not already initialized
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                backend="nccl",
                rank=self.gpu_global_rank,
                world_size=self.gpu_world_size,
            )
        else:
            # get rank and world size from the process group
            self.gpu_global_rank = torch.distributed.get_rank()
            self.gpu_world_size = torch.distributed.get_world_size()

        # set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)

        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # rank of the main process
            "local_rank": self.gpu_local_rank,  # rank of the current process
            "world_size": self.gpu_world_size,  # total number of processes
        }

    def _set_env_common_step_counter(self, value: int):
        """Propagate the common step counter to the underlying Isaac environment."""
        if getattr(self, "env", None) is None:
            return
        # set on base env first so stepping uses the restored counter
        if hasattr(self.env, "unwrapped") and hasattr(self.env.unwrapped, "common_step_counter"):
            self.env.unwrapped.common_step_counter = value
        if hasattr(self.env, "common_step_counter"):
            self.env.common_step_counter = value

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        # -- Save RND model if used
        if hasattr(self.alg, "rnd") and self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        torch.save(saved_dict, path)

    def load(self,
             path: str,
             load_optimizer: bool = True,
             load_model_only: bool = False,
             reset_std: bool = False,
             map_location: str | None = None,
             strict: bool = True):

        def _adapt_state_dict_for_shape_mismatch(state_dict: dict) -> dict:
            if strict:
                return state_dict
            model_state = self.alg.policy.state_dict()
            adapted = dict(state_dict)
            for key, value in list(adapted.items()):
                if key not in model_state:
                    continue
                target = model_state[key]
                if target.shape == value.shape:
                    continue
                # Handle 1D noise params (e.g., std/log_std) when action dims change.
                if value.ndim == 1 and target.ndim == 1:
                    new_value = target.detach().clone()
                    src = value.to(new_value.device).view(-1)
                    dst = new_value.view(-1)
                    copy_len = min(src.numel(), dst.numel())
                    dst[:copy_len] = src[:copy_len]
                    adapted[key] = new_value
                else:
                    # Drop other mismatched tensors in non-strict mode.
                    adapted.pop(key)
            return adapted

        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        # -- Load model
        if strict:
            resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"], strict=True)
        else:
            state_dict = _adapt_state_dict_for_shape_mismatch(loaded_dict["model_state_dict"])
            resumed_training = self.alg.policy.load_state_dict(state_dict, strict=strict)
        # -- Load RND model if used
        if hasattr(self.alg, "rnd") and self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        if load_model_only:
            if reset_std:
                self.alg.policy.reset_std()
        else:
            # -- load optimizer if used
            if load_optimizer and resumed_training:
                # -- algorithm optimizer
                self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
                # -- RND optimizer if used
                if hasattr(self.alg, "rnd") and self.alg.rnd:
                    self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
            # -- load current learning iteration
            if resumed_training:
                self.current_learning_iteration = loaded_dict["iter"]
                common_steps = self.cfg["num_steps_per_env"] * loaded_dict["iter"]
                self._set_env_common_step_counter(common_steps)
        return loaded_dict["infos"]
