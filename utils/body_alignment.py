"""Align 3D keypoints with the horizontal shoulder axis of each window."""
import numpy as np


def align_windows(windows):
    joints = windows.copy().reshape(*windows.shape[:2], 33, 3)
    shoulders = joints[:, :, 12] - joints[:, :, 11]
    axis = np.median(shoulders[..., [0, 2]], axis=1)
    length = np.linalg.norm(axis, axis=1)
    valid = length > 1e-6
    axis[valid] /= length[valid, None]
    axis[~valid] = (1.0, 0.0)

    cos_yaw = axis[:, 0, None, None]
    sin_yaw = axis[:, 1, None, None]
    x = joints[..., 0].copy()
    z = joints[..., 2].copy()
    joints[..., 0] = cos_yaw * x + sin_yaw * z
    joints[..., 2] = -sin_yaw * x + cos_yaw * z
    return joints.reshape(windows.shape)
