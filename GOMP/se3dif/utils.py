import numpy as np
import torch
import math
import json

from pytorch3d.transforms import (
    matrix_to_quaternion,
    random_rotations,
    so3_exp_map,
    so3_log_map,
)


class SO3_R3():

    def __init__(self, R=None, t=None):
        self.R = None
        self.t = None
        if R is not None:
            self.set_rotation(R)
        if t is not None:
            self.set_translation(t)

    def log_map(self):
        if self.R is None or self.t is None:
            raise ValueError("Rotation and translation must be set before calling log_map.")
        rot_vec = so3_log_map(self.R)
        return torch.cat((self.t, rot_vec), -1)

    def exp_map(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        self.t = x[..., :3]
        rot_vec = x[..., 3:]
        self.R = so3_exp_map(rot_vec)
        return self

    def to_matrix(self):
        if self.R is None or self.t is None:
            raise ValueError("Rotation and translation must be set before converting to matrix.")
        batch = self.t.shape[0]
        H = torch.eye(4, device=self.t.device, dtype=self.t.dtype).unsqueeze(0).repeat(batch, 1, 1)
        H[:, :3, :3] = self.R
        H[:, :3, -1] = self.t
        return H

    # The quaternion takes the [w x y z] convention
    def to_quaternion(self):
        if self.R is None:
            raise ValueError("Rotation must be set before converting to quaternion.")
        return matrix_to_quaternion(self.R)

    def sample(self, batch=1):
        R = random_rotations(batch)
        t = torch.randn(batch, 3, dtype=R.dtype, device=R.device)
        H = torch.eye(4, device=R.device, dtype=R.dtype).unsqueeze(0).repeat(batch, 1, 1)
        H[:, :3, :3] = R
        H[:, :3, -1] = t
        return H

    def set_rotation(self, R):
        if R.dim() == 2:
            R = R.unsqueeze(0)
        self.R = R

    def set_translation(self, t):
        if t.dim() == 1:
            t = t.unsqueeze(0)
        self.t = t


# import theseus as th
# from theseus.geometry import SO3

# class SO3_R3():

#     def __init__(self, R=None, t=None):
#         self.R = SO3()
#         if R is not None:
#             self.R.update(R)
#         self.w = self.R.log_map()
#         if t is not None:
#             self.t = t

#     def log_map(self):
#         return torch.cat((self.t, self.w), -1)

#     def exp_map(self, x):
#         self.t = x[..., :3]
#         self.w = x[..., 3:]
#         self.R = SO3().exp_map(self.w)
#         return self

#     def to_matrix(self):
#         H = torch.eye(4).unsqueeze(0).repeat(self.t.shape[0], 1, 1).to(self.t)
#         H[:, :3, :3] = self.R.to_matrix()
#         H[:, :3, -1] = self.t
#         return H

#     # The quaternion takes the [w x y z] convention
#     def to_quaternion(self):
#         return self.R.to_quaternion()

#     def sample(self, batch=1):
#         R = SO3().rand(batch)
#         t = torch.randn(batch, 3)
#         H = torch.eye(4).unsqueeze(0).repeat(batch, 1, 1).to(t)
#         H[:, :3, :3] = R.to_matrix()
#         H[:, :3, -1] = t
#         return H
