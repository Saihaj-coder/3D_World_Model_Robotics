"""Check whether Push-T hides a mass offset until contact.

Install with `python -m pip install gym-pusht==0.1.8` and run this file.
"""

import math

import gymnasium as gym
import gym_pusht  # Registers the Push-T environment with Gymnasium.
import numpy as np


# Simulator coordinates span 512 units per side. The first two values set
# the pusher position. The last three set the T's origin and angle.
START = [260.0, 145.0, 260.0, 200.0, 0.0]
CENTERS = [(-24.0, 15.0), (24.0, 15.0)]  # Inside the T's crossbar.
STEPS = 6


def run_push(center, target):
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels", block_cog=center)
    try:
        initial_rgb, _ = env.reset(seed=7, options={"reset_to_state": START})
        action = np.array(target, dtype=np.float32)
        contacts = 0
        for _ in range(STEPS):
            final_rgb, _, terminated, truncated, info = env.step(action)
            contacts += info["n_contacts"]
            if terminated or truncated:
                raise RuntimeError("Episode ended before the matched action sequence finished")
        return initial_rgb, final_rgb, info["block_pose"][2], contacts
    finally:
        env.close()


def changed_pixels(left, right):
    return int(np.any(left != right, axis=2).sum())


def main():
    targets = {"no contact": (260, 150), "center push": (260, 240), "oblique push": (290, 240)}
    for name, target in targets.items():
        left, right = [run_push(center, target) for center in CENTERS]
        initial_difference = changed_pixels(left[0], right[0])
        final_difference = changed_pixels(left[1], right[1])
        angle_difference = abs(math.degrees(math.remainder(left[2] - right[2], 2 * math.pi)))
        print(
            f"{name:12}  initial RGB pixels different={initial_difference:3}  "
            f"final RGB pixels different={final_difference:3}  "
            f"final angle gap={angle_difference:6.2f} deg"
        )
        if initial_difference:
            raise AssertionError("The hidden mass offset is visible at reset")
        if name == "no contact":
            if any((left[3], right[3], final_difference)) or angle_difference > 1e-6:
                raise AssertionError("The control should have no contact or divergence")
        elif min(left[3], right[3]) == 0 or final_difference == 0 or angle_difference < 1e-6:
            raise AssertionError("The push should make contact and reveal a different response")


if __name__ == "__main__":
    main()
