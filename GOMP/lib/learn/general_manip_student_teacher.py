from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Laplace
from omegaconf import OmegaConf
from rsl_rl.modules import StudentTeacher, StudentTeacherRecurrent
from rsl_rl.networks import Memory
from tensordict import TensorDict
from lib.utils.logger import logger
from lib.utils.misc import param_size
from lib.learn.icp import get_icp_model
from lib.learn.point_mae import MLP
from lib.learn.general_manip_actorcritic import (
    StableNormal,
    HierarchicalEmpiricalNormalizer,
    GeneralManipActorCritic,
    StateDependentCrossFeatNet,
)


class GeneralManipStudent(nn.Module):

    def __init__(self, cfg, num_actions: int):
        super().__init__()
        self.cfg = cfg
        self.is_recurrent = cfg.recurrent_student
        self.use_memory = self.is_recurrent
        self.obj_num_points = cfg.get("obj_num_points", 512)
        self.input_position = cfg.input_position
        self.predict_grasp_prob = cfg.predict_grasp_prob
        self.predict_grasp_posi = cfg.predict_grasp_posi
        self.predict_grasp_rot = cfg.predict_grasp_rot
        self.use_memory_pred_grasp = cfg.use_memory_pred_grasp
        self.use_joint_velocity = cfg.use_joint_velocity
        # B601 has six arm joints; allow other robot configs (e.g. Franka's
        # seven arm joints) to declare their own observation width.
        self.joint_state_dim = int(cfg.get("joint_state_dim", 7))

        icp_cfg_dict = {
            "keys": {
                'hand_state': 9,
                "joint_state": self.joint_state_dim * (2 if self.use_joint_velocity else 1),
                "last_action": num_actions
            },
        }
        if self.input_position:
            icp_cfg_dict["keys"]["object_init_posi_render"] = 2
        self.icp_net: nn.Module = get_icp_model(train_icp=cfg.train_icp, **icp_cfg_dict)
        feat_dim = 2048 + 128
        ctx_dim = 128
        query_keys = ['query_embed']
        self.query_embed = nn.Embedding(1, 128)
        self.state_encoder = StateDependentCrossFeatNet(ctx_dim=ctx_dim, query_keys=query_keys)
        self.mlp0 = MLP((feat_dim, 512, 256), 'elu', True, False, use_ln=True, bias=True, pre_ln_bias=True)

        if self.use_memory:
            self.rnn_type = cfg.get("rnn_type", "lstm")
            self.rnn_hidden_dim = cfg.get("rnn_hidden_dim", 256)
            self.rnn_num_layers = cfg.get("rnn_num_layers", 1)
            self.memory = Memory(256,
                                 type=self.rnn_type,
                                 num_layers=self.rnn_num_layers,
                                 hidden_dim=self.rnn_hidden_dim)
        else:
            assert False

        self.action_head = MLP([self.rnn_hidden_dim, 64, num_actions],
                               'elu',
                               False,
                               False,
                               use_ln=True,
                               bias=True,
                               pre_ln_bias=True)

        if self.predict_grasp_prob or self.predict_grasp_posi or self.predict_grasp_rot:
            self.graspdecoder = StateDependentCrossFeatNet(ctx_dim=128, query_keys=["query_embed_grasp"])
            output_dim = 0
            feat_dim_g = 2048 + 128
            if self.predict_grasp_prob:
                output_dim += 1
            if self.predict_grasp_posi:
                output_dim += 3
            if self.predict_grasp_rot:
                output_dim += 6
            self.mlp0_g = MLP((feat_dim_g, 512, 256), 'elu', True, False, use_ln=True, bias=True, pre_ln_bias=True)
            if self.use_memory_pred_grasp:
                self.grasp_memory = Memory(256,
                                           type=self.rnn_type,
                                           num_layers=self.rnn_num_layers,
                                           hidden_dim=self.rnn_hidden_dim)
            grasp_head_input_dim = self.rnn_hidden_dim if self.use_memory_pred_grasp else 128
            self.grasp_head = MLP([grasp_head_input_dim, 64, output_dim],
                                  'elu',
                                  False,
                                  False,
                                  use_ln=True,
                                  bias=True,
                                  pre_ln_bias=True)

    def get_object_pcd(self, obs):
        if "object_partial_cloud" in obs["sensor"].keys():
            object_pcd = obs["sensor"]["object_partial_cloud"]
            if object_pcd.shape[1] > self.obj_num_points:
                assert self.input_position, f"object points > {self.obj_num_points}, while input_position is False"
                assert object_pcd.shape[1] == self.obj_num_points + 1
                object_init_posi_render = object_pcd[:, -1, :2]  #  [N, 2]
                object_pcd = object_pcd[:, :self.obj_num_points]  # [N, obj_num_points, 3]
                return object_pcd, object_init_posi_render
            else:
                return object_pcd, None
        else:
            assert not self.input_position, "not supported"
            object_partial_cloud_1 = obs["sensor"]["object_partial_cloud_1"]  # [N, 512, 3]
            object_partial_cloud_2 = obs["sensor"]["object_partial_cloud_2"]  # [N, 512, 3]
            object_partial_cloud_3 = obs["sensor"]["object_partial_cloud_3"]  # [N, 512, 3]
            # merge and resample
            object_pcd = torch.cat([object_partial_cloud_1, object_partial_cloud_2, object_partial_cloud_3],
                                   dim=1)  # [N, 1536, 3]
            idx = torch.randperm(object_pcd.shape[1])[:self.obj_num_points]
            object_pcd = object_pcd[:, idx, :]  # [N, 512, 3]
            return object_pcd, None

    def forward(self, obs):
        object_pcd, object_init_posi_render = self.get_object_pcd(obs)  # [N, 512, 3]
        embed_input_dict = {
            "hand_state":
                obs["robot_state"]["ee_state"],
            "joint_state":
                obs["robot_state"]["joint_state"]
                if self.use_joint_velocity else obs["robot_state"]["joint_state"][:, :, 0],
            "last_action":
                obs["robot_state"]["last_action"],
        }
        if self.input_position:
            embed_input_dict["object_init_posi_render"] = object_init_posi_render
        _, icp_embed = self.icp_net(object_pcd, embed_input_dict)  # [N, n+16, 128]
        query_embed = self.query_embed.weight  # [1, 128]
        icp_embed_query = self.state_encoder(
            icp_embed,
            {"query_embed": query_embed.repeat(icp_embed.shape[0], 1)},
        )
        features = self.mlp0(icp_embed_query)  # [N, 256]
        if self.use_memory:
            features = self.memory(features).squeeze(0)  # [N, rnn_hidden_dim]
        actions = self.action_head(features)  # [N, num_actions]

        extras = {}
        if self.predict_grasp_prob or self.predict_grasp_posi:
            grasp_feat = self.graspdecoder(
                icp_embed[:, -16:, :],  # use the last 16 tokens (object) for grasp prediction
                {"query_embed_grasp": query_embed.repeat(icp_embed.shape[0], 1)},
            )
            grasp_feat = self.mlp0_g(grasp_feat)  # [N, 256]
            if self.use_memory_pred_grasp:
                grasp_feat = self.grasp_memory(grasp_feat).squeeze(0)  # [N, rnn_hidden_dim]
            grasp_output = self.grasp_head(grasp_feat)  # [N, output_dim]
            grasp_idx = 0
            if self.predict_grasp_prob:
                extras["grasp_dist"] = torch.relu(grasp_output[:, grasp_idx])
                grasp_idx += 1
            if self.predict_grasp_posi:
                extras["grasp_posi"] = grasp_output[:, grasp_idx:grasp_idx + 3]
                grasp_idx += 3
            if self.predict_grasp_rot:
                extras["grasp_rot6d"] = grasp_output[:, grasp_idx:grasp_idx + 6]
                grasp_idx += 6

        return actions, extras

    # Hidden state utilities for distillation loop
    def reset(self, dones=None, hidden_states=None):
        if not self.use_memory:
            return
        mem_state = None
        grasp_state = None
        if isinstance(hidden_states, (list, tuple)):
            if len(hidden_states) > 0:
                mem_state = hidden_states[0]
            if len(hidden_states) > 1:
                grasp_state = hidden_states[1]
        else:
            mem_state = hidden_states

        self.memory.reset(dones, mem_state)
        if hasattr(self, "grasp_memory") and self.grasp_memory is not None:
            self.grasp_memory.reset(dones, grasp_state)

    def detach_hidden_states(self, dones=None):
        if self.use_memory:
            self.memory.detach_hidden_state(dones)
        if hasattr(self, "grasp_memory") and self.grasp_memory is not None:
            self.grasp_memory.detach_hidden_state(dones)

    @property
    def hidden_states(self):
        if not self.use_memory:
            return None
        if hasattr(self, "grasp_memory") and self.grasp_memory is not None:
            return self.memory.hidden_state, self.grasp_memory.hidden_state
        return self.memory.hidden_state


class GeneralManipStudentTeacher(StudentTeacher):

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        student_obs_normalization=False,
        teacher_obs_normalization=False,
        student_hidden_dims=None,
        teacher_hidden_dims=None,
        activation="elu",
        init_noise_std=0.1,
        noise_std_type: str = "scalar",
        use_stable_norm=False,
        student_cfg=None,
        teacher_cfg=None,
        obs_norm_info=None,
        **kwargs,
    ):
        if kwargs:
            print("StudentTeacher.__init__ got unexpected arguments, which will be ignored: " +
                  str([key for key in kwargs.keys()]))
        super(StudentTeacher, self).__init__()

        self.loaded_teacher = False  # indicates if teacher has been loaded
        self.obs_groups = obs_groups

        # student
        student_cfg = OmegaConf.create(student_cfg)
        self.recurrent_student = getattr(student_cfg, "recurrent_student", False)
        self.predict_grasp_prob = getattr(student_cfg, "predict_grasp_prob", False)
        self.predict_grasp_posi = getattr(student_cfg, "predict_grasp_posi", False)
        self.predict_grasp_rot = getattr(student_cfg, "predict_grasp_rot", False)

        self.student = GeneralManipStudent(student_cfg, num_actions)
        self.is_recurrent = getattr(self.student, "is_recurrent", False)

        # student observation normalization
        self.student_obs_normalization = student_obs_normalization
        if student_obs_normalization:
            student_obs_norm_info, self.student_loaded_norm_keys = self._resolve_student_obs_norm_info(obs_norm_info)
            self.student_obs_normalizer = HierarchicalEmpiricalNormalizer(obs, student_obs_norm_info)
        else:
            self.student_obs_normalizer = torch.nn.Identity()
            self.student_loaded_norm_keys = []

        print(f"Student: {self.student}")

        # teacher
        self.teacher = self._build_teacher(obs, obs_groups, num_actions, teacher_cfg)
        self.teacher.eval()
        print(f"Teacher: {self.teacher}")

        # action noise
        self.noise_std_type = noise_std_type
        self.init_noise_std = init_noise_std
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # action distribution (populated in update_distribution)
        self.distribution = None
        # disable args validation for speedup
        self.use_stable_norm = use_stable_norm
        if self.use_stable_norm:
            StableNormal.set_default_validate_args(False)
        else:
            Normal.set_default_validate_args(False)
        logger.info(f"{type(self).__name__} has {param_size(self)}M parameters")

    def update_distribution(self, obs):
        # compute mean
        mean, _ = self.student(obs)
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

    def _prepare_student_input(self, obs):
        obs = self.get_student_obs(obs)
        obs = self.student_obs_normalizer(obs)
        return obs

    def act(self, obs):
        obs = self._prepare_student_input(obs)
        self.update_distribution(obs)
        return self.distribution.sample()

    def act_inference(self, obs):
        obs = self._prepare_student_input(obs)
        actions, extra = self.student(obs)
        if self.predict_grasp_posi:
            # unnomrm predict posi with object_partial_cloud norm key
            extra["grasp_posi"] = self.student_obs_normalizer.unnorm_with_obs_name("pred_grasp_posi",
                                                                                   extra["grasp_posi"])
        return actions, extra

    def evaluate(self, obs):
        obs = self.get_teacher_obs(obs)
        with torch.no_grad():
            return self._teacher_inference(obs)

    def get_student_obs(self, obs):
        obs_dict = TensorDict({}, batch_size=obs.batch_size, device=obs.device)
        for obs_group in self.obs_groups["policy"]:
            obs_dict[obs_group] = obs[obs_group]
        return obs_dict

    def get_teacher_obs(self, obs):
        obs_dict = TensorDict({}, batch_size=obs.batch_size, device=obs.device)
        for obs_group in self.obs_groups["teacher"]:
            obs_dict[obs_group] = obs[obs_group]
        return obs_dict

    def reset(self, dones=None, hidden_states=None):
        if hasattr(self.student, "reset"):
            self.student.reset(dones, None if hidden_states is None else hidden_states[0])

    def get_hidden_states(self):
        if not self.is_recurrent:
            return None
        return getattr(self.student, "hidden_states", None), None

    def detach_hidden_states(self, dones=None):
        if hasattr(self.student, "detach_hidden_states"):
            self.student.detach_hidden_states(dones)

    def train(self, mode=True):
        super(StudentTeacher, self).train(mode)
        if hasattr(self.student, "memory") and self.student.memory is not None:
            self.student.memory.train(mode)
        # make sure teacher is in eval mode
        self.teacher.eval()

    def update_normalization(self, obs):
        if self.student_obs_normalization:
            student_obs = self.get_student_obs(obs)
            self.student_obs_normalizer.update(student_obs)

    def load_state_dict(self, state_dict, strict=True):
        """Load the parameters of the student and teacher networks.

        Args:
            state_dict (dict): State dictionary of the model.
            strict (bool): Whether to strictly enforce that the keys in state_dict match the keys returned by this
                           module's state_dict() function.

        Returns:
            bool: Whether this training resumes a previous training. This flag is used by the `load()` function of
                  `OnPolicyRunner` to determine how to load further parameters.
        """

        # check if state_dict contains teacher and student or just teacher parameters
        if any(key.startswith("student.") or key.startswith("teacher.") for key in state_dict.keys()):
            super(StudentTeacher, self).load_state_dict(state_dict, strict=strict)
            # set flag for successfully loading the parameters
            self.loaded_teacher = True
            self.teacher.eval()
            self._sync_student_loaded_normalizers()
            return True  # training resumes
        if any("actor." in key or "backbone." in key or "obs_normalizer." in key
               for key in state_dict.keys()):  # loading parameters from rl training
            teacher_state_dict = self._remap_teacher_state_dict(state_dict)
            self.teacher.load_state_dict(teacher_state_dict, strict=strict)
            # set flag for successfully loading the parameters
            self.loaded_teacher = True
            self.teacher.eval()
            self._sync_student_loaded_normalizers()
            return False  # training does not resume
        else:
            raise ValueError("state_dict does not contain student or teacher parameters")

    def _build_teacher(self, obs, obs_groups, num_actions, teacher_cfg):
        merged_cfg = OmegaConf.create(teacher_cfg)
        teacher_kwargs = OmegaConf.to_container(merged_cfg, resolve=True)
        teacher = GeneralManipActorCritic(obs, obs_groups, num_actions, **teacher_kwargs)
        return teacher

    def _teacher_inference(self, obs: TensorDict):
        if getattr(self.teacher, "use_backbone", False):
            if getattr(self.teacher, "actor_obs_normalization", False):
                obs = self.teacher.obs_normalizer(obs)
            obs = self.teacher.backbone(obs)
            return self.teacher.actor(obs)
        else:
            obs = self.teacher.get_actor_obs(obs)
            if getattr(self.teacher, "actor_obs_normalization", False):
                obs = self.teacher.actor_obs_normalizer(obs)
            return self.teacher.actor(obs)

    def _resolve_student_obs_norm_info(self, obs_norm_info):
        if obs_norm_info is None:
            return {"empirical": [], "running": [], "fix": {}}, []

        loaded_keys = list(obs_norm_info.get("loaded", []))
        if not loaded_keys:
            return obs_norm_info, []

        merged = {
            "empirical": list(obs_norm_info.get("empirical", [])),
            "running": list(obs_norm_info.get("running", [])),
            "fix": dict(obs_norm_info.get("fix", {})),
        }

        for key in loaded_keys:
            if key in merged["empirical"]:
                merged["empirical"].remove(key)
            if key in merged["running"]:
                merged["running"].remove(key)
            if key in merged["fix"]:
                raise ValueError(f"Normalization key '{key}' cannot be in 'fix' if it is in 'loaded'.")
            merged["fix"].setdefault(key, (0.0, 1.0))

        merged["empirical"] = self._dedupe(merged["empirical"])
        merged["running"] = self._dedupe(merged["running"])
        return merged, loaded_keys

    def _dedupe(self, items):
        seen = set()
        result = []
        for item in items:
            if item in seen:
                continue
            result.append(item)
            seen.add(item)
        return result

    def _get_teacher_obs_normalizer(self):
        if getattr(self.teacher, "use_backbone", False):
            return getattr(self.teacher, "obs_normalizer", None)
        return getattr(self.teacher, "actor_obs_normalizer", None)

    def _sync_student_loaded_normalizers(self):
        if not self.student_obs_normalization or not self.student_loaded_norm_keys:
            return
        teacher_obs_normalizer = self._get_teacher_obs_normalizer()
        if teacher_obs_normalizer is None or not hasattr(teacher_obs_normalizer, "normalizers"):
            return
        for key in self.student_loaded_norm_keys:
            if key in teacher_obs_normalizer.normalizers:
                mean = teacher_obs_normalizer.normalizers[key].mean
                std = teacher_obs_normalizer.normalizers[key].std
                self.student_obs_normalizer.fix_normalizers[key] = torch.stack([mean, std], dim=0)
            elif key in teacher_obs_normalizer.fix_normalizers:
                self.student_obs_normalizer.fix_normalizers[key] = teacher_obs_normalizer.fix_normalizers[key].clone()
            else:
                logger.warning(f"Loaded norm key '{key}' not found in teacher normalizer.")

    def _remap_teacher_state_dict(self, state_dict):
        teacher_state_dict = {}
        has_obs_normalizer = hasattr(self.teacher, "obs_normalizer")
        has_actor_obs_normalizer = hasattr(self.teacher, "actor_obs_normalizer")
        for key, value in state_dict.items():
            if key.startswith("actor_obs_normalizer.") and has_obs_normalizer:
                teacher_state_dict[key.replace("actor_obs_normalizer.", "obs_normalizer.")] = value
            elif key.startswith("critic_obs_normalizer.") and has_obs_normalizer:
                teacher_state_dict[key.replace("critic_obs_normalizer.", "obs_normalizer.")] = value
            elif key.startswith("obs_normalizer.") and has_actor_obs_normalizer:
                teacher_state_dict[key.replace("obs_normalizer.", "actor_obs_normalizer.")] = value
            else:
                teacher_state_dict[key] = value
        return teacher_state_dict
