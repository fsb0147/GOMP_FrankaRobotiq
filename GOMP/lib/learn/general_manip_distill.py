import torch
import torch.nn as nn

from rsl_rl.algorithms import Distillation
from rsl_rl.utils import resolve_optimizer
from lib.learn.general_manip_student_teacher import GeneralManipStudentTeacher
from lib.learn.general_manip_ppo import GeneralManipRolloutStorage
from lib.utils.transforms import quat_to_rot6d


class GeneralManipDistillation(Distillation):

    policy: GeneralManipStudentTeacher
    """The student teacher model."""

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        gradient_length=15,
        learning_rate=1e-3,
        max_grad_norm=None,
        loss_type="mse",
        optimizer="adam",
        device="cpu",
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
        lambda_grasp_prob: float = 0.0,
        lambda_grasp_posi: float = 0.0,
        lambda_grasp_rot: float = 0.0,
    ):
        # device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # distillation components
        self.policy = policy
        self.policy.to(self.device)
        self.storage = None  # initialized later

        # initialize the optimizer
        trainable_params = [param for param in self.policy.parameters() if param.requires_grad]
        self.optimizer = resolve_optimizer(optimizer)(trainable_params, lr=learning_rate)

        # initialize the transition
        self.transition = GeneralManipRolloutStorage.Transition()
        self.last_hidden_states = None

        # distillation parameters
        self.num_learning_epochs = num_learning_epochs
        self.gradient_length = gradient_length
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm

        # initialize the loss function
        loss_fn_dict = {
            "mse": nn.functional.mse_loss,
            "huber": nn.functional.huber_loss,
        }
        if loss_type in loss_fn_dict:
            self.loss_fn = loss_fn_dict[loss_type]
        else:
            raise ValueError(f"Unknown loss type: {loss_type}. Supported types are: {list(loss_fn_dict.keys())}")

        self.num_updates = 0

        self.lambda_grasp_prob = lambda_grasp_prob
        self.lambda_grasp_posi = lambda_grasp_posi
        self.lambda_grasp_rot = lambda_grasp_rot
        # classification loss for grasping probability
        if self.lambda_grasp_prob > 0.0:
            self.loss_fn_grasp_prob = nn.functional.huber_loss

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape):
        # create rollout storage
        self.storage = GeneralManipRolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            self.device,
        )

    def act(self, obs):
        # compute the actions
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.privileged_actions = self.policy.evaluate(obs).detach()
        # record the observations
        self.transition.observations = obs
        return self.transition.actions

    def update(self):
        self.num_updates += 1
        mean_behavior_loss = 0
        mean_grasp_prob_loss = 0
        mean_grasp_posi_loss = 0
        mean_grasp_rot_loss = 0
        loss = 0
        cnt = 0

        for epoch in range(self.num_learning_epochs):
            self.policy.reset(hidden_states=self.last_hidden_states)
            self.policy.detach_hidden_states()
            for obs, _, privileged_actions, dones in self.storage.generator():

                # inference the student for gradient computation
                actions, extras = self.policy.act_inference(obs)

                # behavior cloning loss
                behavior_loss = self.loss_fn(actions, privileged_actions)

                # total loss
                loss = loss + behavior_loss
                mean_behavior_loss += behavior_loss.item()
                cnt += 1

                # grasp probability loss
                if self.lambda_grasp_prob > 0.0 and self.policy.predict_grasp_prob:
                    grasp_dist_pred = extras["grasp_dist"]
                    grasp_dist_gt = obs["sensor"]["object_grasp_implicit_dist"]
                    grasp_prob_loss = self.loss_fn_grasp_prob(grasp_dist_pred, grasp_dist_gt)
                    loss = loss + self.lambda_grasp_prob * grasp_prob_loss
                    mean_grasp_prob_loss += grasp_prob_loss.item()

                if self.lambda_grasp_posi > 0.0 and self.policy.predict_grasp_posi:
                    grasp_posi_pred = extras["grasp_posi"]
                    grasp_posi_gt_world = obs["sensor"]["object_grasp_pose"][:, :3]  # [B, 3]
                    grasp_posi_gt = grasp_posi_gt_world - torch.mean(obs["sensor"]["object_partial_cloud"], dim=1)
                    grasp_posi_loss = self.loss_fn(grasp_posi_pred, grasp_posi_gt)
                    loss = loss + self.lambda_grasp_posi * grasp_posi_loss
                    mean_grasp_posi_loss += grasp_posi_loss.item()
                if self.lambda_grasp_rot > 0.0 and self.policy.predict_grasp_rot:
                    grasp_pose_gt_world = obs["sensor"]["object_grasp_pose"]
                    assert grasp_pose_gt_world.shape[1] == 7, "Expected quaternion representation for grasp pose"
                    grasp_quat_gt_world = grasp_pose_gt_world[:, 3:]  # [B, 4]
                    grasp_rot6d_gt = quat_to_rot6d(grasp_quat_gt_world)
                    grasp_rot6d_pred = extras["grasp_rot6d"]
                    grasp_rot_loss = self.loss_fn(grasp_rot6d_pred, grasp_rot6d_gt)
                    loss = loss + self.lambda_grasp_rot * grasp_rot_loss
                    mean_grasp_rot_loss += grasp_rot_loss.item()

                # gradient step
                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.policy.student.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.policy.detach_hidden_states()
                    loss = 0

                # reset dones
                self.policy.reset(dones.view(-1))
                self.policy.detach_hidden_states(dones.view(-1))

        mean_behavior_loss /= cnt
        self.storage.clear()
        self.last_hidden_states = self.policy.get_hidden_states()
        self.policy.detach_hidden_states()

        # construct the loss dictionary
        loss_dict = {"behavior": mean_behavior_loss}
        if self.lambda_grasp_prob > 0.0:
            mean_grasp_prob_loss /= cnt
            loss_dict["grasp_prob"] = mean_grasp_prob_loss
        if self.lambda_grasp_posi > 0.0:
            mean_grasp_posi_loss /= cnt
            loss_dict["grasp_posi"] = mean_grasp_posi_loss
        if self.lambda_grasp_rot > 0.0:
            mean_grasp_rot_loss /= cnt
            loss_dict["grasp_rot"] = mean_grasp_rot_loss

        return loss_dict
