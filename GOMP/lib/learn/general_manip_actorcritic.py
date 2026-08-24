import os
import torch
import torch.nn as nn
import numpy as np
import json
import torch.nn.functional as F
import torchvision.transforms as T
import math
from numbers import Number
import copy
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple, Union
from torch.distributions import Normal, Laplace
from rsl_rl.utils import resolve_nn_activation
from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.networks import EmpiricalNormalization
from lib.utils.logger import logger
from lib.utils.misc import param_size
from lib.utils.transforms import rot6d_to_aa, quat_to_rot6d, rot6d_to_rotmat, rotmat_to_rot6d, aa_to_rot6d
from pytorch3d.ops import knn_points
import torch.utils.checkpoint as cp
from tensordict import TensorDict
from lib.learn.icp import get_icp_model
from lib.learn.point_mae import attention, MultiHeadLinear, MLP
from omegaconf import OmegaConf


class StableNormal(Normal):

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        # compute the variance
        log_scale = math.log(self.scale) if isinstance(self.scale, Number) else self.scale.log()
        return - 0.5 * ((value - self.loc) / self.scale)**2 - \
            log_scale - math.log(math.sqrt(2 * math.pi))


class RunningMeanStdNormalization(nn.Module):
    """Normalize mean and variance of values."""

    def __init__(self, shape, eps=1e-4):
        """Initialize RunningMeanStdNormalization module.

        Args:
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.

        Note: The normalization parameters are computed over the whole batch, not for each environment separately.
        """
        super().__init__()
        self.eps = eps

        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0))
        self.register_buffer("count", torch.tensor(eps))

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    def forward(self, x):
        """Normalize mean and variance of values."""

        return (x - self._mean) / (self._std + self.eps)

    @torch.jit.unused
    def update(self, x):
        """
        Update running mean/var using parallel Welford combine.
        x: (batch, *shape)
        """
        if not self.training:
            return

        batch_count = x.shape[0]
        batch_mean = x.mean(dim=0, keepdim=True)
        batch_var = x.var(dim=0, unbiased=False, keepdim=True)

        old_mean = self._mean
        old_var = self._var
        old_count = self.count

        delta = batch_mean - old_mean
        new_count = old_count + batch_count

        new_mean = old_mean + delta * (batch_count / new_count)

        # Update variance using parallel algorithm
        # M2_total = M2_old + M2_batch + delta^2 * (n*m)/(n+m)
        m_a = old_var * old_count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta.pow(2) * (old_count * batch_count / new_count)

        new_var = M2 / new_count

        self._mean.copy_(new_mean)
        self._var.copy_(new_var)
        self._std.copy_(torch.sqrt(new_var))
        self.count.copy_(new_count)

    @torch.jit.unused
    def inverse(self, y):
        """De-normalize values."""

        return y * (self._std + self.eps) + self._mean


class HierarchicalEmpiricalNormalizer(nn.Module):
    """Support nested TensorDict normalization."""

    def __init__(self, obs, obs_norm_info: Dict, eps=1e-6, eps_emp=1e-6, eps_rms=1e-6):
        """
        Args:
            structure_dict: dict describing the tensor shapes, like:
                {
                    "obs_group1": {"proprio": [B, 14], "ee_pose": [B, 7]},
                    "obs_group2": {"object_state": [B, 13], "goal_state": [B, 7]},
                }
        """
        super().__init__()
        self.eps = eps
        self.normalizers = nn.ModuleDict()
        self.obs_norm_info: Dict = obs_norm_info

        for group, sub in obs.items():
            for key, value in sub.items():
                if key in obs_norm_info["empirical"]:
                    self.normalizers[key] = EmpiricalNormalization(value.shape[1:], eps_emp)
                elif key in obs_norm_info["running"]:
                    self.normalizers[key] = RunningMeanStdNormalization(value.shape[1:], eps_rms)

        self.fix_normalizers = TensorDict({}, batch_size=[])
        for key, value in obs_norm_info["fix"].items():
            self.fix_normalizers[key] = torch.tensor(value).float()

        logger.info(f"{type(self).__name__} has {param_size(self)}M parameters")

    def apply_fix_normalization(self, value: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        mean, stddev = norm[0], norm[1]
        return (value - mean) / (stddev + self.eps)

    def apply_fix_denormalization(self, value: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        mean, stddev = norm[0], norm[1]
        return value * (stddev + self.eps) + mean

    def forward(self, obs_td: TensorDict):
        """Normalize nested tensordict."""
        out_td = TensorDict({}, batch_size=obs_td.batch_size, device=obs_td.device)
        for group, sub in obs_td.items():
            out_sub_td = TensorDict({}, batch_size=sub.batch_size, device=sub.device)
            for key, value in sub.items():
                if key in self.obs_norm_info["empirical"]:
                    out_sub_td[key] = self.normalizers[key](value)
                elif key in self.obs_norm_info["running"]:
                    out_sub_td[key] = self.normalizers[key](value)
                elif key in self.obs_norm_info["fix"].keys():
                    fix_norm = self.fix_normalizers[key].to(value.device)
                    out_sub_td[key] = self.apply_fix_normalization(value, fix_norm)
                else:
                    out_sub_td[key] = value
            out_td[group] = out_sub_td
        return out_td

    def norm_with_obs_name(self, obs_name: str, value: torch.Tensor) -> torch.Tensor:
        """Normalize values with observation name."""
        if obs_name in self.obs_norm_info["empirical"]:
            return self.normalizers[obs_name](value)
        elif obs_name in self.obs_norm_info["running"]:
            return self.normalizers[obs_name](value)
        elif obs_name in self.obs_norm_info["fix"].keys():
            fix_norm = self.fix_normalizers[obs_name].to(value.device)
            return self.apply_fix_normalization(value, fix_norm)
        else:
            return value

    def unnorm_with_obs_name(self, obs_name: str, value: torch.Tensor) -> torch.Tensor:
        """De-normalize values with observation name."""
        if obs_name in self.obs_norm_info["empirical"]:
            return self.normalizers[obs_name].inverse(value)
        elif obs_name in self.obs_norm_info["running"]:
            return self.normalizers[obs_name].inverse(value)
        elif obs_name in self.obs_norm_info["fix"].keys():
            fix_norm = self.fix_normalizers[obs_name].to(value.device)
            return self.apply_fix_denormalization(value, fix_norm)
        else:
            return value

    @torch.jit.unused
    def update(self, obs_td: TensorDict):
        """Update normalizers with nested tensordict."""
        for group, sub in obs_td.items():
            for key, value in sub.items():
                if key in self.obs_norm_info["empirical"]:
                    self.normalizers[key].update(value)
                elif key in self.obs_norm_info["running"]:
                    self.normalizers[key].update(value)

    @torch.jit.unused
    def inverse(self, obs_td: TensorDict) -> TensorDict:
        """De-normalize nested tensordict."""
        out_td = TensorDict({}, batch_size=obs_td.batch_size, device=obs_td.device)
        for group, sub in obs_td.items():
            out_sub_td = TensorDict({}, batch_size=obs_td.batch_size, device=obs_td.device)
            for key, value in sub.items():
                if key in self.obs_norm_info["empirical"]:
                    out_sub_td[key] = self.normalizers[key].inverse(value)
                elif key in self.obs_norm_info["running"]:
                    out_sub_td[key] = self.normalizers[key].inverse(value)
                elif key in self.obs_norm_info["fix"].keys():
                    fix_norm = self.fix_normalizers[key].to(value.device)
                    out_sub_td[key] = self.apply_fix_denormalization(value, fix_norm)
                else:
                    out_sub_td[key] = value
            out_td[group] = out_sub_td
        return out_td


class GeneralManipActor(nn.Module):

    def __init__(self, cfg, num_actions):
        super().__init__()
        in_dim = 128
        self.num_actions = num_actions
        self.num_arm_actions = int(getattr(cfg, "num_arm_actions", num_actions))
        self.num_gripper_actions = int(getattr(cfg, "num_gripper_actions", 0))
        configured_actions = self.num_arm_actions + self.num_gripper_actions
        if configured_actions != num_actions:
            raise ValueError(
                "Actor action layout does not match the environment: "
                f"num_arm_actions={self.num_arm_actions} + "
                f"num_gripper_actions={self.num_gripper_actions} != num_actions={num_actions}"
            )
        self.actor_net = MLP([in_dim, 64, self.num_arm_actions],
                             'elu',
                             False,
                             False,
                             use_ln=True,
                             bias=True,
                             pre_ln_bias=True)
        if self.num_gripper_actions > 0:
            self.gripper_net = MLP([in_dim, 64, self.num_gripper_actions],
                                   'tanh',
                                   False,
                                   False,
                                   use_ln=True,
                                   bias=True,
                                   pre_ln_bias=True)
        logger.info(
            "Bimanual actor action layout: "
            f"arm actions={self.num_arm_actions}, gripper actions={self.num_gripper_actions}, "
            f"total={self.num_actions}"
        )
        logger.info(f"{type(self).__name__} has {param_size(self)}M parameters")

    def forward(self, obs):
        arm_action = self.actor_net(obs["backbone"]["features"])
        if self.num_gripper_actions == 0:
            return arm_action
        gripper_action = self.gripper_net(obs["backbone"]["features"])
        return torch.cat([arm_action, gripper_action], dim=-1)


class GeneralManipCritic(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        in_dim = 128
        self.critic_net = MLP([in_dim, 64, 1], 'elu', False, False, True, use_ln=True, pre_ln_bias=True)
        logger.info(f"{type(self).__name__} has {param_size(self)}M parameters")

    def forward(self, obs):
        return self.critic_net(obs["backbone"]["features"])


class StateDependentCrossFeatNet(nn.Module):
    """
    State-dependet cross attention, where we derive the query
    from a linear projection of the current task specification.
    """

    def __init__(
        self,
        ctx_dim=9 + 6 + 14,
        query_keys=("object_goal", "last_action", "robot_state"),
        token_dim=128,
        num_query=16,
    ):
        super().__init__()
        self.query_keys = query_keys
        self.ctx_dim = ctx_dim
        self.token_dim = token_dim
        self.num_query = num_query
        self.to_q = MultiHeadLinear(ctx_dim, num_query, token_dim, unbind=False)
        self.to_kv = MultiHeadLinear(token_dim, 2, token_dim, unbind=True)
        self._attn = None
        self.cat_query = False
        self.cat_ctx = True
        if self.cat_ctx and self.cat_query:
            raise ValueError("both cat_ctx and cat_query cannot be true!")
        if self.cat_query:
            self.output_dim = 2 * num_query * token_dim
        elif self.cat_ctx:
            self.output_dim = num_query * token_dim + ctx_dim
        else:
            self.output_dim = num_query * token_dim
        logger.info(f"{type(self).__name__} has {param_size(self)}M parameters")

    def forward(self, x: torch.Tensor, ctx: Dict[str, torch.Tensor]) -> torch.Tensor:
        # x should look like (..., NUM_KEY, EMBED_DIM)
        if self.query_keys is None:
            return None

        # build ctx->query
        ctx = torch.cat([ctx[k] for k in self.query_keys], dim=-1)
        query = self.to_q(ctx)
        query = query.broadcast_to(*x.shape[:-2], *query.shape[-2:])

        # build x->key,value
        k, v = self.to_kv(x)
        # ic(query.shape, k.shape, v.shape)

        # apply attention
        aux = {}
        # ic(query.shape, k.shape, v.shape)
        out = attention(query, k, v, aux=aux)
        self._attn = aux['attn']
        out = out.reshape(*x.shape[:-2], -1)
        if self.cat_query:
            return torch.cat([out, query.reshape(*x.shape[:-2], -1)], -1)
        elif self.cat_ctx:
            return torch.cat([out, ctx], -1)
        else:
            return out


class GeneralManipBackbone(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.num_arms = int(getattr(cfg, "num_arms", 2))
        self.hand_state_dim = int(getattr(cfg, "hand_state_dim", 9))
        self.joint_state_dim = int(getattr(cfg, "joint_state_dim", 14))
        self.arm_action_dim = int(getattr(cfg, "arm_action_dim", 6))
        self.num_object_tokens = int(getattr(cfg, "num_object_tokens", 16))
        self.token_dim = int(getattr(cfg, "token_dim", 128))
        self.num_state_queries = int(getattr(cfg, "num_state_queries", 16))
        self._debug_shapes = os.getenv("GOMP_DEBUG_BIMANUAL_NETWORK", "0") == "1"
        self._debug_shapes_printed = False
        if self.num_arms != 2:
            raise ValueError(f"This branch requires exactly two arms, got num_arms={self.num_arms}")

        self.input_position = getattr(cfg, "input_position", False)
        self.auto_target = True if hasattr(cfg, 'auto_target') and cfg.auto_target else False
        joint_context_dim = self.num_arms * self.joint_state_dim
        action_context_dim = self.num_arms * self.arm_action_dim
        if self.auto_target:
            self.use_goal_embed = True if hasattr(cfg, 'use_goal_embed') and cfg.use_goal_embed else False
            if self.use_goal_embed:
                ctx_dim = self.token_dim + action_context_dim + joint_context_dim
                query_keys = [
                    'object_goal_embed',
                    'last_action',
                    'last_action_2',
                    'robot_state',
                    'robot_state_2',
                ]
                self.goal_pose_embed = nn.Embedding(1, self.token_dim)
            else:
                ctx_dim = action_context_dim + joint_context_dim
                query_keys = ['last_action', 'last_action_2', 'robot_state', 'robot_state_2']
            if self.input_position:
                ctx_dim += 2
                query_keys.append('object_init_position')
        else:
            ctx_dim = 9 + action_context_dim + joint_context_dim
            query_keys = [
                'object_goal',
                'last_action',
                'last_action_2',
                'robot_state',
                'robot_state_2',
            ]

        self.icp_net: nn.Module = get_icp_model(train_icp=cfg.train_icp)
        self.state_encoder = StateDependentCrossFeatNet(
            ctx_dim=ctx_dim,
            query_keys=query_keys,
            token_dim=self.token_dim,
            num_query=self.num_state_queries,
        )
        feat_dim = self.state_encoder.output_dim
        self.mlp0 = MLP((feat_dim, 512, 256), 'elu', True, False, use_ln=True, bias=True, pre_ln_bias=True)
        self.mlp1 = MLP((256 + action_context_dim, 128),
                        'elu',
                        True,
                        False,
                        use_ln=True,
                        bias=True,
                        pre_ln_bias=True)

        logger.info(f"{type(self).__name__} has {param_size(self)}M parameters")

    def goal_pose_embedding(self, obj_features):
        # Q former
        # obj_features: [N, 16, 128]
        query = self.goal_pose_embed.weight  # [1, 128]
        query = query.expand(obj_features.size(0), -1, -1)  # [N, 1, 128]
        key = obj_features  # [N, 16, 128]
        value = obj_features  # [N, 16, 128]
        aux = {}
        goal_pose_embed = attention(query, key, value, aux=aux)  # [N, 1, 128]
        goal_pose_embed = goal_pose_embed.squeeze(1)  # [N, 128]
        return goal_pose_embed

    def forward(self, obs):
        for key in ("ee_state", "ee_state_2"):
            actual_dim = obs["robot_state"][key].shape[-1]
            if actual_dim != self.hand_state_dim:
                raise ValueError(f"{key} must have {self.hand_state_dim} values, got {actual_dim}")
        for key in ("joint_state", "joint_state_2"):
            actual_dim = obs["robot_state"][key].flatten(1).shape[-1]
            if actual_dim != self.joint_state_dim:
                raise ValueError(f"{key} must flatten to {self.joint_state_dim} values, got {actual_dim}")
        for key in ("last_action", "last_action_2"):
            actual_dim = obs["robot_state"][key].shape[-1]
            if actual_dim != self.arm_action_dim:
                raise ValueError(f"{key} must have {self.arm_action_dim} values, got {actual_dim}")

        hand_states = torch.stack(
            [
                obs["robot_state"]["ee_state"],
                obs["robot_state"]["ee_state_2"],
            ],
            dim=1,
        )
        _, icp_embed = self.icp_net(
            obs["object_state"]["object_pcd"],
            {"hand_state": hand_states},
        )  # [N, 2 + 16, 128]
        expected_tokens = self.num_arms + self.num_object_tokens
        if icp_embed.shape[-2:] != (expected_tokens, self.token_dim):
            raise ValueError(
                "Unexpected ICP token shape: "
                f"expected (*, {expected_tokens}, {self.token_dim}), got {tuple(icp_embed.shape)}"
            )
        object_tokens = icp_embed[:, -self.num_object_tokens:, :]

        if self.auto_target:
            encoder_input_dict = {
                "last_action": obs["robot_state"]["last_action"],
                "last_action_2": obs["robot_state"]["last_action_2"],
                "robot_state": obs["robot_state"]["joint_state"].flatten(1, 2),
                "robot_state_2": obs["robot_state"]["joint_state_2"].flatten(1, 2),
            }  # [N, M]
            if self.use_goal_embed:
                goal_pose_embed = self.goal_pose_embedding(object_tokens)  # [N, 16, 128]
                encoder_input_dict["object_goal_embed"] = goal_pose_embed  # [N, M]
            if self.input_position:
                encoder_input_dict["object_init_position"] = obs["object_state"]["object_init_position"]
            icp_embed_query = self.state_encoder(icp_embed, encoder_input_dict)
        else:
            icp_embed_query = self.state_encoder(
                icp_embed, {
                    "object_goal": obs["object_state"]["object_goal"],
                    "last_action": obs["robot_state"]["last_action"],
                    "last_action_2": obs["robot_state"]["last_action_2"],
                    "robot_state": obs["robot_state"]["joint_state"].flatten(1, 2),
                    "robot_state_2": obs["robot_state"]["joint_state_2"].flatten(1, 2),
                })  # [N, M]
        features = self.mlp0(icp_embed_query)  # [N, 256]
        dual_last_action = torch.cat(
            [
                obs["robot_state"]["last_action"],
                obs["robot_state"]["last_action_2"],
            ],
            dim=-1,
        )
        features = self.mlp1(torch.cat([features, dual_last_action], dim=-1))  # [N, 128]
        if self._debug_shapes and not self._debug_shapes_printed:
            logger.info(
                "Bimanual backbone shapes: "
                f"hand_states={tuple(hand_states.shape)}, "
                f"icp_embed={tuple(icp_embed.shape)}, "
                f"object_tokens={tuple(object_tokens.shape)}, "
                f"dual_last_action={tuple(dual_last_action.shape)}, "
                f"features={tuple(features.shape)}"
            )
            self._debug_shapes_printed = True
        backbone_td = {
            "features": features,
            "icp_embed": icp_embed,
            "z_g": object_tokens.mean(dim=1),  # coarse object latent for contrastive use
        }

        obs["backbone"] = TensorDict(backbone_td, batch_size=features.shape[0])
        return obs


class GeneralManipActorCritic(ActorCritic):
    is_recurrent = False

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=None,
        critic_hidden_dims=None,
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        use_stable_norm=False,
        actor_cfg=None,
        critic_cfg=None,
        backbone_cfg=None,
        obs_norm_info=None,
        use_backbone=False,
        **kwargs,
    ):
        if kwargs:
            print("GeneralManipActorCritic.__init__ got unexpected arguments, which will be ignored: " +
                  str([key for key in kwargs.keys()]))
        super(ActorCritic, self).__init__()

        # get the observation dimensions
        self.obs_groups = obs_groups

        self.use_backbone = use_backbone
        if self.use_backbone:
            self.backbone = GeneralManipBackbone(OmegaConf.create(backbone_cfg))
            assert actor_obs_normalization == critic_obs_normalization, \
                "Actor and Critic observation normalization must be the same when using backbone."
            if actor_obs_normalization:
                self.obs_normalizer = HierarchicalEmpiricalNormalizer(obs, obs_norm_info)
            else:
                self.obs_normalizer = torch.nn.Identity()
        else:
            if actor_obs_normalization:
                self.actor_obs_normalizer = HierarchicalEmpiricalNormalizer(obs, obs_norm_info)
            else:
                self.actor_obs_normalizer = torch.nn.Identity()
            if critic_obs_normalization:
                self.critic_obs_normalizer = HierarchicalEmpiricalNormalizer(obs, obs_norm_info)
            else:
                self.critic_obs_normalizer = torch.nn.Identity()

        # actor
        # actor observation normalization
        self.actor_obs_normalization = actor_obs_normalization
        self.actor = GeneralManipActor(OmegaConf.create(actor_cfg), num_actions)

        # critic
        # # critic observation normalization
        self.critic_obs_normalization = critic_obs_normalization
        self.critic = GeneralManipCritic(OmegaConf.create(critic_cfg))

        # Action noise
        self.noise_std_type = noise_std_type
        self.init_noise_std = init_noise_std
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # Action distribution (populated in update_distribution)
        self.distribution = None
        # disable args validation for speedup
        self.use_stable_norm = use_stable_norm
        if self.use_stable_norm:
            StableNormal.set_default_validate_args(False)
        else:
            Normal.set_default_validate_args(False)
        logger.info(f"{type(self).__name__} has {param_size(self)}M parameters")

    def reset_std(self):
        if self.noise_std_type == "scalar":
            self.std.data.fill_(self.init_noise_std)
        elif self.noise_std_type == "log":
            self.log_std.data.fill_(math.log(self.init_noise_std))

    def update_distribution(self, obs):
        # compute mean
        mean = self.actor(obs)
        # compute standard deviation
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # create distribution
        if self.use_stable_norm:
            self.distribution = StableNormal(mean, std)
        else:
            self.distribution = Normal(mean, std)

    def get_actor_obs(self, obs: TensorDict):
        obs_dict = TensorDict({}, batch_size=obs.batch_size, device=obs.device)
        for obs_group in self.obs_groups["policy"]:
            obs_dict[obs_group] = obs[obs_group]
        return obs_dict

    def get_critic_obs(self, obs: TensorDict):
        obs_dict = TensorDict({}, batch_size=obs.batch_size, device=obs.device)
        for obs_group in self.obs_groups["critic"]:
            obs_dict[obs_group] = obs[obs_group]
        return obs_dict

    def get_act_eval_obs(self, obs: TensorDict):
        obs_dict = TensorDict({}, batch_size=obs.batch_size, device=obs.device)
        policy_groups = self.obs_groups["policy"]
        critic_groups = self.obs_groups["critic"]
        for obs_group in set(policy_groups).union(set(critic_groups)):
            obs_dict[obs_group] = obs[obs_group]
        obs_dict["object_state"]["object_state_raw"] = obs["object_state"]["object_state"].clone()
        return obs_dict

    def act_eval(self, obs, return_obs=False, **kwargs):
        obs = self.get_act_eval_obs(obs)
        obs = self.obs_normalizer(obs)
        obs = self.backbone(obs)
        self.update_distribution(obs)
        action = self.distribution.sample()
        value = self.critic(obs)
        if return_obs:
            return action, value, obs
        else:
            return action, value

    def update_normalization(self, obs):
        if self.use_backbone:
            if self.actor_obs_normalization:
                obs = self.get_act_eval_obs(obs)
                self.obs_normalizer.update(obs)
        else:
            if self.actor_obs_normalization:
                actor_obs = self.get_actor_obs(obs)
                self.actor_obs_normalizer.update(actor_obs)
            if self.critic_obs_normalization:
                critic_obs = self.get_critic_obs(obs)
                self.critic_obs_normalizer.update(critic_obs)

    def act_inference(self, obs):
        if self.use_backbone:
            obs = self.get_act_eval_obs(obs)
            obs = self.obs_normalizer(obs)
            obs = self.backbone(obs)
            return self.actor(obs)
        else:
            obs = self.get_actor_obs(obs)
            obs = self.actor_obs_normalizer(obs)
            return self.actor(obs)
