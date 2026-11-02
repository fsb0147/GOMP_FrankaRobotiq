"""Calibration copied from create_d435_rgb_1920x1080_camera_{back,side}.py.

USD camera axes are right/up/backward; NVDR's pre-projection coordinates here
are OpenCV right/down/forward. observations.py flips Y before projection.
"""
import math
import numpy as np

RESOLUTION = (1920, 1080)  # width, height
INTRINSICS = (1365.969970703125, 1363.814208984375,
              973.6681518554688, 555.0886840820312)
CAMERAS = (
    ("back", (-0.8, 0.35, 1.05),
     (0.6532814824381883, 0.27059805007309845,
      -0.2705980500730985, -0.6532814824381882)),
    ("side", (0.91, -0.55, 0.75),
     (0.9189865357863118, 0.3765774575668032,
      0.08343963915576202, 0.0817984847876325)),
)


def camera_parameters(name, position, quaternion_wxyz, image_scale=1.0):
    if not math.isfinite(image_scale) or image_scale <= 0:
        raise ValueError("GOMP_NVDR_IMAGE_SCALE must be finite and positive")
    width = max(1, round(RESOLUTION[0] * image_scale))
    height = max(1, round(RESOLUTION[1] * image_scale))
    sx, sy = width / RESOLUTION[0], height / RESOLUTION[1]
    fx, fy, cx, cy = INTRINSICS
    intrinsics = (fx * sx, fy * sy, cx * sx, cy * sy)
    w, x, y, z = np.asarray(quaternion_wxyz) / np.linalg.norm(quaternion_wxyz)
    rotation_usd = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    c2w = np.eye(4)
    c2w[:3, :3] = rotation_usd @ np.diag([1., -1., -1.])
    c2w[:3, 3] = position
    return dict(name=f"nvdr_d435_{name}", img_size=(height, width),
                intrinsics=intrinsics, matrix_c2w=c2w.tolist(),
                fov=2 * math.atan(height / (2 * intrinsics[1])),
                aspect=width / height, z_near=0.01, z_far=10000000.0,
                track_object=False)
