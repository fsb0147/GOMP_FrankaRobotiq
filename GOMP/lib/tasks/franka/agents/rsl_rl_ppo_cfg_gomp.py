# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
import math


@configclass
class ActorCfg:
    num_arm_actions: int = 12
    num_gripper_actions: int = 0


@configclass
class CriticCfg:
    pass


@configclass
class BackboneCfg:
    train_icp = True
    auto_target = True
    input_position = True
    use_goal_embed = True
    num_arms = 2
    hand_state_dim = 9
    joint_state_dim = 14
    arm_action_dim = 6
    num_object_tokens = 16
    token_dim = 128
    num_state_queries = 16


@configclass
class FrankaGOMPRslRlPpoActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "GeneralManipActorCritic"
    init_noise_std = 1.0
    noise_std_type = "log"
    actor_obs_normalization = True
    critic_obs_normalization = True
    actor_hidden_dims = None
    critic_hidden_dims = None
    activation = "elu"

    use_stable_norm = True
    use_backbone = True

    backbone_cfg: BackboneCfg = BackboneCfg()
    actor_cfg: ActorCfg = ActorCfg()
    critic_cfg: CriticCfg = CriticCfg()
    obs_norm_info = {
        "empirical": [],
        "running": [
            "joint_state",
            "last_action",
            "joint_state_2",
            "last_action_2",
            "object_state",
            "object_goal",
            "object_init_position",
        ],
        "fix": {
            "object_pcd": ((0.5, 0.0, 0.15), (0.4, 0.4, 0.4)),
            # "object_pcd": ((0.5, 0.0, 0.137), (0.4, 0.4, 0.4)),
            "ee_state": ((0.5, 0.0, 0.15, 0, 0, 0, 0, 0, 0), (0.4, 0.4, 0.4, 1, 1, 1, 1, 1, 1)),
            "ee_state_2": ((0.5, 0.0, 0.15, 0, 0, 0, 0, 0, 0), (0.4, 0.4, 0.4, 1, 1, 1, 1, 1, 1)),
        },
    }


@configclass
class FrankaGOMPActionCurriRslRlPpoActorCriticCfg(FrankaGOMPRslRlPpoActorCriticCfg):
    init_noise_std = 0.5


@configclass
class FrankaGOMPRslRlPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "GeneralManipPPO"
    value_loss_coef = 4.0
    use_clipped_value_loss = False
    clip_param = 0.3
    entropy_coef = 0.0
    num_learning_epochs = 8
    num_mini_batches = 1
    learning_rate = 3.0e-4
    schedule = "adaptive"
    gamma = 0.99
    lam = 0.95
    desired_kl = 0.016
    max_grad_norm = 1.0
    distill_loss_coef = 100.0
    reward_normalization = True


@configclass
class FrankaGOMPPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 10
    max_iterations = 15000
    save_interval = 500
    experiment_name = "franka_gomp"
    obs_groups = {
        'policy': ['robot_state', 'object_state'],
        'critic': ['robot_state', 'object_state'],
    }
    run_name = ""
    resume = False
    empirical_normalization = False
    policy = FrankaGOMPRslRlPpoActorCriticCfg()
    algorithm = FrankaGOMPRslRlPpoAlgorithmCfg()


@configclass
class FrankaGOMPActionCurriPPORunnerCfg(FrankaGOMPPPORunnerCfg):
    max_iterations = 10000
    policy = FrankaGOMPActionCurriRslRlPpoActorCriticCfg()
