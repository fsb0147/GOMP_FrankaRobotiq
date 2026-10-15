# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlDistillationAlgorithmCfg, RslRlDistillationStudentTeacherCfg
from lib.tasks.franka.agents.rsl_rl_ppo_cfg_gomp import (
    FrankaGOMPRslRlPpoActorCriticCfg as TeacherActorCriticCfg,)
import math
import os


_POLICY_CENTER_Y = float(os.environ.get("GOMP_POLICY_CENTER_Y", "0.9525"))


@configclass
class StudentCfg:
    recurrent_student = True
    rnn_type = "gru"
    rnn_hidden_dim = 128
    rnn_num_layers = 2

    train_icp = True
    obj_num_points = 512
    input_position = True  # this should be same as cat_init_posi in SensorObserveCfg
    predict_grasp_prob = True
    predict_grasp_posi = True
    predict_grasp_rot = True  # this should be same as return_quat in mdp.active_grasp_pose
    use_memory_pred_grasp = True
    joint_state_dim = 6  # B601 arm joints; use 7 for Franka
    use_joint_velocity = False


@configclass
class FrankaGOMPRslRlDistillStudentTeacherCfg(RslRlDistillationStudentTeacherCfg):
    class_name: str = "GeneralManipStudentTeacher"
    init_noise_std = 0.1  # keep it small, will not be updated
    noise_std_type = "log"
    student_obs_normalization = True
    teacher_obs_normalization = True
    student_hidden_dims = None
    teacher_hidden_dims = None
    activation = "elu"

    use_stable_norm = True
    student_cfg: StudentCfg = StudentCfg()
    teacher_cfg: TeacherActorCriticCfg = TeacherActorCriticCfg()
    obs_norm_info = {
        "empirical": [],
        "running": [],
        "fix": {
            "object_pcd": ((0.5, _POLICY_CENTER_Y, 0.15), (0.4, 0.4, 0.4)),
            "ee_state": ((0.5, _POLICY_CENTER_Y, 0.15, 0, 0, 0, 0, 0, 0), (0.4, 0.4, 0.4, 1, 1, 1, 1, 1, 1)),
            "object_partial_cloud": ((0.5, _POLICY_CENTER_Y, 0.15), (0.4, 0.4, 0.4)),
            "object_partial_cloud_1": ((0.5, _POLICY_CENTER_Y, 0.15), (0.4, 0.4, 0.4)),
            "object_partial_cloud_2": ((0.5, _POLICY_CENTER_Y, 0.15), (0.4, 0.4, 0.4)),
            "object_partial_cloud_3": ((0.5, _POLICY_CENTER_Y, 0.15), (0.4, 0.4, 0.4)),
            "pred_grasp_posi": ((0.0, 0.0, 0.0), (0.4, 0.4, 0.4)),  # use for unnorm
        },
        "loaded": [
            "joint_state",
            "last_action",
            # "object_state",
            # "object_goal",
            # "object_init_position",
        ],
    }


@configclass
class FrankaGOMPRslRlDistillAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    class_name: str = "GeneralManipDistillation"
    num_learning_epochs = 8
    learning_rate = 3.0e-4
    max_grad_norm = 1.0
    gradient_length: int = 8
    optimizer = "adam"
    loss_type = "mse"
    lambda_grasp_prob = 100.0
    lambda_grasp_posi = 100.0
    lambda_grasp_rot = 10.0


@configclass
class FrankaGOMPStuDistillRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "DistillationRunner"
    num_steps_per_env = 10
    max_iterations = 20000
    save_interval = 500
    experiment_name = "franka_gomp"
    obs_groups = {
        'policy': ['robot_state', 'sensor'],
        'teacher': ['robot_state', 'object_state'],
    }
    run_name = ""
    resume = False
    empirical_normalization = False
    policy = FrankaGOMPRslRlDistillStudentTeacherCfg()
    algorithm = FrankaGOMPRslRlDistillAlgorithmCfg()
