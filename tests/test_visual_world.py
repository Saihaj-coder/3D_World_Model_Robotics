import unittest
from pathlib import Path

import numpy as np
import torch

from shelf_push.collect_retrieval import commands, scene
from shelf_push.retrieval import RetrievalTask
from shelf_push.visual_state import VisualEncoder
from shelf_push.visual_world import WorldModel


class VisualWorldTests(unittest.TestCase):
    def test_look_is_position_invariant_and_action_baseline_is_blind(self):
        model = WorldModel("action").eval()
        command = torch.zeros(2, 31)
        command[0, 0] = command[1, 1] = 1
        nodes, appearance = torch.randn(2, 2, 16), torch.randn(2, 2, 384)
        first = model(nodes, appearance, command)
        second = model(-nodes, -appearance, command)
        self.assertTrue(torch.equal(first[0][0], torch.zeros(2, 3)))
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b)

    @unittest.skipUnless(Path("data/dinov2-small.onnx").exists(), "Download encoder for live replay")
    def test_live_candidate_matches_held_out_forecast(self):
        root = Path("results/visual_v1")
        model = WorldModel.load(root / "world.pt")
        encoder = VisualEncoder("data/dinov2-small.onnx")
        with np.load("datasets/retrieval-v1/test.npz") as d, np.load(root / "held_out.npz") as saved:
            j = next(j for j, i in enumerate(saved["row"]) if d["action"][i] == "push")
            i = saved["row"][j]
            seed, goal, branch = d["seed"][i], d["goal"][i], d["branch"][i]
            _, sizes, xy = scene(seed)
            env = RetrievalTask(half_sizes=sizes)
            env.reset(seed=seed, goal=goal, layout_xy=xy)
            script = commands(env, sizes, seed, branch, goal)
            obs, *_ = env.step(next(script))
            action = next(script)
            clock = env.data.time
            prediction = model.forecast(encoder, obs, action)
            self.assertEqual(clock, env.data.time)
            np.testing.assert_allclose(prediction["delta_xyz_m"], saved["delta_m"][j], atol=1e-6)
            self.assertIsNone(prediction["retrieval_probability"])
