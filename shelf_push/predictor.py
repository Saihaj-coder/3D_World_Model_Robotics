"""One-push translation predictor. Inference requires only NumPy and the saved weights."""

from dataclasses import dataclass

import numpy as np


# The commands in this experiment span roughly a decimeter. Scale both the
# inputs and the regression targets to comparable units during optimization.
LENGTH_UNIT_M = .1


def state_action_features(before_pose, action_xyz):
    """Accept (..., 2, 7) initial poses and (..., 2, 3) push start/end coordinates."""
    poses = np.asarray(before_pose, dtype=np.float64)
    action = np.asarray(action_xyz, dtype=np.float64)
    if poses.shape[-2:] != (2, 7) or action.shape != poses.shape[:-2] + (2, 3):
        raise ValueError("Expected matching initial box/target poses and push endpoints")
    box = poses[..., 0, :3]
    target = poses[..., 1, :3]
    start, end = action[..., 0, :], action[..., 1, :]
    geometry = np.concatenate((target - box, start - box, end - start), axis=-1)
    w, x, y, z = np.moveaxis(poses[..., 3:], -1, 0)
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return np.concatenate((geometry / LENGTH_UNIT_M, np.sin(yaw), np.cos(yaw)), axis=-1)


@dataclass
class PushPredictor:
    hidden_weights: np.ndarray
    hidden_bias: np.ndarray
    output_weights: np.ndarray
    output_bias: np.ndarray

    def predict_delta(self, before_pose, action_xyz):
        """Return predicted box and target displacements in world XYZ meters."""
        features = state_action_features(before_pose, action_xyz)
        hidden = np.tanh(features @ self.hidden_weights + self.hidden_bias)
        delta = (hidden @ self.output_weights + self.output_bias) * LENGTH_UNIT_M
        return delta.reshape(features.shape[:-1] + (2, 3))

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as weights:
            return cls(**dict(weights))
